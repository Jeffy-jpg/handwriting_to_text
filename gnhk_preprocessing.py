from collections import defaultdict
import json
from pathlib import Path
from typing import Any
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_SKIP_TOKENS = {"%na%", "%sc%", "%unk%", "%math%"}


def extract_polygon_bbox(polygon: dict[str, Any]) -> tuple[int, int, int, int]:
    xs = [int(polygon[f"x{i}"]) for i in range(4)]
    ys = [int(polygon[f"y{i}"]) for i in range(4)]
    return min(xs), min(ys), max(xs), max(ys)


def load_verified_image(image_path: str | Path) -> Image.Image:
    """Opens an image safely, applies EXIF orientation, and checks integrity."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing image: {path}")

    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            if im.width <= 0 or im.height <= 0:
                raise ValueError(f"Empty image dimensions: {path}")
            return im.copy()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise RuntimeError(f"Corrupted image: {path}") from exc


def group_gnhk_words_by_line(
    annotations: list[dict[str, Any]],
    handwritten_only: bool = True,
    skip_tokens: set[str] | None = DEFAULT_SKIP_TOKENS,
) -> list[dict[str, Any]]:
    """
    Groups GNHK word annotations by 'line_idx', sorts words left-to-right,
    and builds a combined line text + bounding box.
    """
    skip_set = {t.lower() for t in (skip_tokens or set())}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for item in annotations:
        if handwritten_only and item.get("type", "H") != "H":
            continue

        text = str(item.get("text", "")).strip()
        if not text or text.lower() in skip_set:
            continue

        polygon = item.get("polygon")
        if not isinstance(polygon, dict):
            continue

        bbox = extract_polygon_bbox(polygon)
        line_idx = int(item.get("line_idx", 0))
        grouped[line_idx].append({"text": text, "bbox": bbox})

    lines: list[dict[str, Any]] = []
    for line_idx, words in grouped.items():
        # Sort left-to-right using x_min, tie-breaking with y_min
        words.sort(key=lambda w: (w["bbox"][0], w["bbox"][1]))

        line_text = " ".join(w["text"] for w in words)
        x_min = min(w["bbox"][0] for w in words)
        y_min = min(w["bbox"][1] for w in words)
        x_max = max(w["bbox"][2] for w in words)
        y_max = max(w["bbox"][3] for w in words)

        lines.append({
            "line_idx": line_idx,
            "label": line_text,
            "bbox": (x_min, y_min, x_max, y_max),
            "word_count": len(words),
        })

    # Order lines top-to-bottom on the page
    lines.sort(key=lambda ln: (ln["bbox"][1], ln["line_idx"]))
    return lines


def crop_line_with_padding(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    pad_x: int = 20,
    pad_y: int = 15,
) -> Image.Image:
    """
    Crops a line region from a high-resolution GNHK page with padding
    clamped to image boundaries.
    """
    x_min, y_min, x_max, y_max = bbox
    left = max(0, x_min - pad_x)
    top = max(0, y_min - pad_y)
    right = min(image.width, x_max + pad_x)
    bottom = min(image.height, y_max + pad_y)

    if right <= left or bottom <= top:
        raise ValueError(f"Invalid crop box {(left, top, right, bottom)}")

    return image.crop((left, top, right, bottom))


def standardize_line_image(
    line_img: Image.Image,
    color_mode: str = "RGB",
    target_height: int = 64,
    max_width: int = 1024,
    pad_value: int = 255,
) -> Image.Image:
    """
    Converts color mode ('RGB' or 'L'), scales to target_height while keeping
    aspect ratio, and right-pads width to max_width so all tensors share a shape.
    """
    img = line_img.convert(color_mode)
    scale = target_height / max(1, img.height)
    new_w = max(1, min(max_width, int(round(img.width * scale))))
    resized = img.resize((new_w, target_height), Image.Resampling.BILINEAR)

    fill = pad_value if color_mode == "L" else (pad_value, pad_value, pad_value)
    pad_right = max(0, max_width - new_w)
    return ImageOps.expand(resized, border=(0, 0, pad_right, 0), fill=fill)


def build_gnhk_line_split(
    raw_dir: str | Path,
    output_dir: str | Path,
    split_name: str,
    color_mode: str = "RGB",
    target_height: int = 64,
    max_width: int = 1024,
) -> pd.DataFrame:
    """
    Processes all (image, json) pairs in a GNHK folder, saves standardized
    line PNGs, and writes a verified CSV manifest.
    """
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    lines_img_dir = out_path / split_name / "images"
    lines_img_dir.mkdir(parents=True, exist_ok=True)

    records = []
    skipped_files = 0

    for json_file in sorted(raw_path.glob("*.json")):
        img_file = json_file.with_suffix(".jpg")
        if not img_file.is_file():
            img_file = json_file.with_suffix(".png")
        if not img_file.is_file():
            skipped_files += 1
            continue

        try:
            page_img = load_verified_image(img_file)
            with open(json_file, "r", encoding="utf-8") as f:
                annotations = json.load(f)

            lines = group_gnhk_words_by_line(annotations)
            for line in lines:
                cropped = crop_line_with_padding(page_img, line["bbox"])
                formatted = standardize_line_image(
                    cropped,
                    color_mode=color_mode,
                    target_height=target_height,
                    max_width=max_width,
                )

                out_name = f"{json_file.stem}_line{line['line_idx']:02d}.png"
                out_img_path = lines_img_dir / out_name
                formatted.save(out_img_path, format="PNG")

                records.append({
                    "image_path": str(out_img_path.resolve()),
                    "label": line["label"],
                    "source_page": json_file.stem,
                    "line_idx": line["line_idx"],
                    "word_count": line["word_count"],
                })
        except Exception as exc:
            print(f"Warning: skipped {json_file.name} ({exc})")
            skipped_files += 1

    df = pd.DataFrame(records)
    csv_path = out_path / f"{split_name}_lines.csv"
    df.to_csv(csv_path, index=False)
    print(f"[{split_name}] Saved {len(df)} line images -> {csv_path} (skipped pages: {skipped_files})")
    return df


if __name__ == "__main__":
    # Update the BASE path to point to your local GNHK dataset directory
    BASE = Path(r"C:\Users\wtenz\Downloads\GNHK-dataset")
    OUT = BASE / "processed_lines"

    build_gnhk_line_split(BASE / "train_data" / "train", OUT, split_name="train")
    build_gnhk_line_split(BASE / "test_data" / "test", OUT, split_name="test")
