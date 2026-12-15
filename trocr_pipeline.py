from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

ImageInput = Union[str, bytes, Path, Image.Image, np.ndarray]
Box = Tuple[int, int, int, int]

@dataclass
class LinePrediction:
    box: Box
    text: str

def to_rgb_pil(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        pil_img = image
    elif isinstance(image, (str, Path)):
        pil_img = Image.open(image)
    elif isinstance(image, bytes):
        pil_img = Image.open(io.BytesIO(image))
    elif isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image).convert('RGB')
        if image.ndim == 3:
            return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        raise TypeError(f'Unsuported 3D array shape: {image.shape}')
    else:
        raise TypeError(f'Unsupported image type: {type(image)}')

    pil_img = ImageOps.exif_transpose(pil_img)
    return pil_img.convert('RGB')

def segment_lines_opencv(
    pil_image: Image.Image,
    pad_x: int = 8,
    pad_y: int = 4,
    min_line_height: int = 12,
    min_line_width: int = 25,
)-> List[Box]:
    rgb = np.array(pil_image)
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=15,
    )

    kernel_w = max(15, w // 35)
    kernel_h = max(2, h // 250)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: List[Box] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch < min_line_height or cw < min_line_width:
            continue
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)
        raw_boxes.append((x1, y1, x2, y2))

    if not raw_boxes:
        return [(0, 0, w, h)]

    raw_boxes.sort(key=lambda b: ((b[1] + b[3]) // 2, b[0]))
    sorted_boxes: List[Box] = []
    row_group: List[Box] = []
    row_center_y: Optional[float] = None

    for box in raw_boxes:
        cy = (box[1] + box[3]) / 2.0
        box_h = box[3] - box[1]
        if row_center_y is None or abs(cy - row_center_y) <= max(10.0, box_h * 0.5):
            row_group.append(box)
            row_center_y = sum((b[1] + b[3]) / 2.0 for b in row_group) / len(row_group)
        else:
            row_group.sort(key=lambda b: b[0])
            sorted_boxes.extend(row_group)
            row_group = [box]
            row_center_y = cy

    if row_group:
        row_group.sort(key=lambda b: b[0])
        sorted_boxes.extend(row_group)

    return sorted_boxes

def stitch_lines_to_paragraph(lines: Sequence[str]) -> str:
    cleaned = [line.strip() for line in lines if line and line.strip()]
    if not cleaned:
        return ''

    paragraph_parts: List[str] = []
    for line in cleaned:
        if paragraph_parts and paragraph_parts[-1].endswith('-') and not paragraph_parts[-1].endswith('--'):
            paragraph_parts[-1] = paragraph_parts[-1][:-1] + line
        else:
            paragraph_parts.append(line)

    return ' '.join(paragraph_parts)

class HandwritingOCR:
    def __init__(
        self,
        model_dir: Union[str, Path],
        device: Optional[str] = None,
        batch_size: int = 8,
        max_new_tokens: int = 128,
        line_segmenter = segment_lines_opencv,
    ) -> None:
        self.model_dir=str(model_dir)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.line_segmenter = line_segmenter

        self.processor = TrOCRProcessor.from_pretrained(self.model_dir, use_fast=True)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()
        self.use_amp = self.device.startswith('cuda')
        print(f'[HandwritingOCR] device={self.device}, amp={self.use_amp}')##

    def crop_lines(self, pil_image: Image.Image) -> Tuple[List[Box], List[Image.Image]]:
        boxes = self.line_segmenter(pil_image)
        print("DEBUG boxes from segmenter:", boxes) ##
        valid_boxes: List[Box] = []
        crops: List[Image.Image] = []

        for x1, y1, x2, y2 in boxes:
            if x2 <= x1 or y2 <= y1:
                continue
            crop = pil_image.crop((x1, y1, x2, y2))
            if crop.width > 0 and crop.height > 0:
                valid_boxes.append((x1, y1, x2, y2))
                crops.append(crop)

        return valid_boxes, crops

    def recognize_crops(self, crops: Sequence[Image.Image]) -> List[str]:
        if not crops:
            return[]

        predictions: List[str] = []
        with torch.inference_mode():
            for i in range(0, len(crops), self.batch_size):
                batch_crops = list(crops[i : i + self.batch_size])
                pixel_values = self.processor(
                    images=batch_crops,
                    return_tensors='pt',
                ).pixel_values.to(self.device)

                if self.use_amp:
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        generated_ids = self.model.generate(
                            pixel_values,
                            max_new_tokens=self.max_new_tokens,
                        )
                else:
                    generated_ids = self.model.generate(
                        pixel_values,
                        max_new_tokens=self.max_new_tokens,
                    )

                decoded = self.processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                )
                predictions.extend(text.strip() for text in decoded)

        return predictions

    def predict_lines(self, image: ImageInput) -> List[LinePrediction]:
        pil_image = to_rgb_pil(image)
        boxes, crops = self.crop_lines(pil_image)
        texts = self.recognize_crops(crops)
        return [LinePrediction(box=box, text=text) for box, text in zip(boxes, texts)]

    def predict_paragraph(self, image: ImageInput) -> str:
        line_preds = self.predict_lines(image)
        return stitch_lines_to_paragraph([lp.text for lp in line_preds])

    def predict_batch(self, images: Iterable[ImageInput]) -> List[str]:
        return [self.predict_paragraph(img) for img in images]

