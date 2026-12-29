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
        raise TypeError(f'Unsupported 3D array shape: {image.shape}')
    else:
        raise TypeError(f'Unsupported image type: {type(image)}')

    pil_img = ImageOps.exif_transpose(pil_img)
    return pil_img.convert('RGB')

def merge_and_suppress_box(boxes: List[Box], img_w: int) -> List[Box]:
    if not boxes:
        return[]

    #Group boxes belonging to same line
    boxes = sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    rows: List[List[Box]] = []
    for box in boxes:
        cy = (box[1] + box[3]) / 2.0
        bh = box[3] - box[1]
        placed = False
        for row in rows:
            row_cy = sum((b[1] + b[3]) / 2.0 for b in row) / len(row)
            row_h = max(b[3] - b[1] for b in row)
            if abs(cy-row_cy) <= max(25.0, min (bh, row_h) * 0.45):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    #merge split fragments in each row
    max_word_gap = max(180, img_w // 8)
    merged_all: List[Box] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        cur = row[0]
        for nxt in row[1:]:
            gap = nxt[0] - cur[2]
            y_overlap = max(0, min(cur[3], nxt[3]) - max(cur[1], nxt[1]))
            min_h = max(1, min(cur[3] - cur[1], nxt[3] - nxt[1]))
            same_band_bridge = (y_overlap / float (min_h)) >= 0.35 and gap <= int(max_word_gap * 1.5)
            if gap <= max_word_gap or same_band_bridge:
                cur=(
                    min(cur[0], nxt[0]),
                    min(cur[1], nxt[1]),
                    max(cur[2], nxt[2]),
                    max(cur[3], nxt[3]),
                )
            else:
                merged_all.append(cur)
                cur = nxt
        merged_all.append(cur)

    #supress smaller boxes that intersect with larger ones
    cleaned: List[Box] = []
    for i, a in enumerate(merged_all):
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        swallowed = False
        for j, b in enumerate(merged_all):
            if i == j:
                continue
            area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
            if area_b <= area_a:
                continue
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2  - iy1)
                if inter / area_a >= 0.5:
                    swallowed = True
                    break
        if not swallowed:
            cleaned.append(a)

    cleaned.sort(key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    return cleaned

def split_merged_line_box(
        binary: np.ndarray,
        box: Box,
        median_h: float,
        min_line_height: int,
        img_w: int,
)-> List[Box]:
    x1, y1, x2, y2 = box
    bh = y2 - y1
    if bh <= max(min_line_height * 2.5, median_h * 1.85):
        return[box]

    text_x1 = max(x1, int(img_w * 0.11))
    if x2 - text_x1 < 120:
        return[box]

    band = binary[y1:y2, text_x1:x2]
    if band.size == 0:
        return [box]

    profile = np.count_nonzero(band > 0, axis=1) / float(max(1, band.shape[1]))
    smooth = cv2.blur(profile.reshape(-1, 1), (1, 15)).ravel()

    guard = max(18, int(median_h * 0.55))
    valley_thresh = max(0.015, float(np.percentile(smooth, 20)) * 1.2)

    cuts: List[int] = []
    last_cut = 0
    i = guard
    while i < bh - guard:
        if smooth[i] <= valley_thresh:
            j = i
            while j < bh- guard and smooth[j] <= valley_thresh:
                j += 1
            best_rel = i + int(np.argmin(smooth[i:j]))
            if best_rel - last_cut >= min_line_height:
                cuts.append(best_rel)
                last_cut = best_rel
            i = j + guard
        else:
            i += 1

    if not cuts:
        return[box]

    bounds = [0] + cuts +[bh]
    parts: List[Box] = []
    pad = 4
    for a, b in zip(bounds[:-1], bounds[1:]):
        py1 = max(y1, y1 + a - pad)
        py2 = min(y2, y1 + b + pad)
        if (py2 - py1) >= min_line_height:
            parts.append((x1, py1, x2, py2))

    return parts if len(parts) > 1 else [box]

def is_plausible_line_box(
        binary: np.ndarray,
        box: Box,
        img_w: int,
        min_ink_ratio: float = 0.015,
        min_aspect_ratio: float = 2.0,
        min_vert_span_ratio: float = 0.35,
        debug: bool = False,
) -> bool:
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return False

    #reject non-line blobs on page unless nearly full-width
    aspect = bw / float (bh)
    if aspect < min_aspect_ratio and bw < img_w * 0.75:
        return False

    crop = binary[y1:y2, x1:x2]
    if crop.size == 0:
        return False

    #drop nearly empty boxes
    ink_ratio = float(np.count_nonzero(crop)) / float(crop.size)
    if ink_ratio < min_ink_ratio:
        return False

    #drop very thin horizontal lines
    row_counts = np.count_nonzero(crop > 0, axis=1)
    active_rows = int(np.count_nonzero(row_counts))
    if (active_rows / float(bh)) < min_vert_span_ratio:
        return False

    if active_rows <= 6 and (row_counts.max() / float(bw)) >= 0.70:
        return False

    max_row = row_counts.max() / float(bw)
    if bw >= img_w * 0.5 and max_row < 0.06:
        return False

    mean_active_ink = ink_ratio / max(1e-6, active_rows / float(bh))
    if bw >= img_w * 0.8 and bh < 110 and mean_active_ink < 0.06:
        return False

    ##debug
    if debug:
        print(
            f'BOX {box}: ink= {ink_ratio:.4f} vspan= {active_rows / float(bh):.3f} '
            f'max_row= {row_counts.max() / float(bw):.3f}'
        )

    return True

def segment_lines_opencv(
    pil_image: Image.Image,
    pad_x: int = 20,
    pad_y: int = 4,
    min_line_height: int = 28,
    min_line_width: int = 80,
    debug: bool = False,
)-> List[Box]:
    rgb = np.array(pil_image)
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=35,
        C=12,
    )

    #mask outer binder noise
    left_mask_w = int(w * 0.04)
    right_mask_w = int(w*0.03)
    work = binary.copy()
    work[:, :left_mask_w] = 0
    work[:, w - right_mask_w :] = 0

    kernel_w = max(17, min(45, w // 85))
    kernel_h = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
    dilated = cv2.dilate(work, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: List[Box] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch < min_line_height or cw < min_line_width:
            continue
        if ch > h * 0.75 and (x <= left_mask_w + 4 or (x + cw) >= w - right_mask_w - 4):
            continue
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)
        raw_boxes.append((x1, y1, x2, y2))

    if not raw_boxes:
        return [(0, 0, w, h)]
    if debug:
        print('DEBUG raw_boxes:', raw_boxes)## debug

    filtered_raw: List[Box] = []
    hole_edge_x = int(w * 0.11)
    for box in raw_boxes:
        bx1, by1, bx2, by2 = box
        bw = bx2 - bx1
        bh = by2 - by1
        aspect = bw / float(max(1,bh))
        #drop chunky fragments on the left side to account for binder holes
        if bx2 <= hole_edge_x and aspect < 2.2:
            continue
        filtered_raw.append(box)

    merged = [
        b for b in merge_and_suppress_box(filtered_raw or raw_boxes, img_w=w)
        if is_plausible_line_box(work, b, img_w=w, debug=debug)
    ]
    if not merged:
        return [(0, 0, w, h)]

    hole_edge_x = int(w * 0.105)
    left_pad = int(w * 0.018)
    right_pad = int(w * 0.025)
    trimmed: List[Box] = []
    for x1, y1, x2, y2 in merged:
        if x1 < int(w * 0.055) and (x2 - hole_edge_x) > min_line_width:
            left_crop = work[y1:y2, x1:hole_edge_x]
            body_crop = work[y1:y2, hole_edge_x:x2]
            if left_crop.size and body_crop.size:
                left_ink = float(np.count_nonzero(left_crop)) / left_crop.size
                body_ink = float(np.count_nonzero(body_crop)) / body_crop.size
                if body_ink > 0.04 and left_ink < 0.035 and (left_ink / body_ink) < 0.35:
                    x1 = hole_edge_x
        if x1 >= int(w * 0.06):
            x1 = max(0, x1 - left_pad)
        x2 = min(w - int(w * 0.02), x2 + right_pad)
        trimmed.append((x1, y1, x2, y2))

    heights = sorted(b[3] - b[1] for b in trimmed)
    median_h = float(heights[len(heights) // 2]) if heights else 120.0
    split_boxes: List[Box] = []
    for box in trimmed:
        split_boxes.extend(
            split_merged_line_box(
                work, 
                box,
                median_h=median_h,
                min_line_height=min_line_height,
                img_w=w,
            )
        )
    return split_boxes or [(0, 0, w, h)]

def median_vert_gap(boxes: Sequence[Box]) -> float:
    if len(boxes) < 2:
        return 0
    gaps = [
        max(0, nxt[1] - cur[3])
        for cur, nxt in zip (boxes[:-1], boxes[1:])
        if nxt[1] >= cur[3] - 4
    ]
    return float(np.median(gaps)) if gaps else 0.0

def is_para_break(prev_box: Box, curr_box: Box, median_gap: float, median_h: float) -> bool:
    gap = curr_box[1] - prev_box[3]
    if median_gap > 0:
        return gap > max(median_gap * 1.65, median_h * 0.55)
    return gap > median_h *0.75 

def stitch_line_preds(
        line_preds: Sequence[str],
        *,
        preserve_hyphens: bool = True,
        line_joiner: str = ' ',
        para_joiner: str = '\n\n'
) -> str:
    cleaned = [(line.box, line.text.strip()) for line in line_preds if line.text and line.text.strip()]
    if not cleaned:
        return ''

    boxes = [b for b, _ in cleaned]
    heights = sorted(max(1, b[3] - b[1]) for b in boxes)
    median_h = float(heights[len(heights) // 2])
    median_gap = median_vert_gap(boxes)

    paragraphs: List[List[str]] = [[cleaned[0][1]]]
    for(prev_box, _), (curr_box, text) in zip(cleaned[:-1], cleaned[1:]):
        if is_para_break(prev_box, curr_box, median_gap, median_h):
            paragraphs.append([text])
        else:
            paragraphs[-1].append(text)

    rendered_para: List[str] = []
    for para_lines in paragraphs:
        parts: List[str] = []
        for line in para_lines:
            if (
                not preserve_hyphens
                and parts
                and parts[-1].endswith('-')
                and not parts[-1].endswith('--')
                and line[:1].islower()
            ):
                parts[-1] = parts[-1][:-1] + line
            else:
                parts.append(line)
        rendered_para.append(line_joiner.join(parts))

    return para_joiner.join(rendered_para)

class HandwritingOCR:
    def __init__(
        self,
        model_dir: Union[str, Path],
        device: Optional[str] = None,
        batch_size: int = 8,
        max_new_tokens: int = 128,
        line_segmenter = segment_lines_opencv,
        debug: bool = False,
        debug_overlay_path: str = 'debug_boxes.png'
    ) -> None:
        self.model_dir=str(model_dir)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.line_segmenter = line_segmenter
        self.debug = debug
        self.debug_overlay_path = debug_overlay_path

        self.processor = TrOCRProcessor.from_pretrained(self.model_dir, backend ='torchvision')
        self.model = VisionEncoderDecoderModel.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()
        self.use_amp = self.device.startswith('cuda')
        print(f'[HandwritingOCR] device={self.device}, amp={self.use_amp}')## gpu use check

    def crop_lines(self, pil_image: Image.Image) -> Tuple[List[Box], List[Image.Image]]:
        if self.line_segmenter is segment_lines_opencv:
            boxes = self.line_segmenter(pil_image, debug=self.debug)
        else:
            boxes = self.line_segmenter(pil_image)

        if self.debug:
            print("DEBUG boxes from segmenter:", boxes) ## debug
            self.save_box_overlay(pil_image, boxes, out_path='debug_boxes.png')## debug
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

    def predict_paragraphs(
            self,
            image: ImageInput,
            *,
            preserve_hyphens: bool = True,
            paragraph_joiner: str = '\n\n'
    ) -> str:
        line_preds = self.predict_lines(image)
        return stitch_line_preds(
            line_preds,
            preserve_hyphens=preserve_hyphens,
            para_joiner=paragraph_joiner,
        )

    def predict_batch(self, images: Iterable[ImageInput]) -> List[str]:
        return [self.predict_paragraphs(img) for img in images]

    ## debug function
    def save_box_overlay(
        self,
        pil_image: Image.Image,
        boxes: Sequence[Box],
        out_path: str = "debug_boxes.png",
    ) -> None:
        arr = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
        vis = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR).copy()

        for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(
                vis,
                f"L{idx}",
                (x1 + 6, max(28, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                2,
            )
        cv2.imwrite(out_path, vis)