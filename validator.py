"""Core validation logic for YOLO-format object detection datasets.

Supported layouts (found automatically):
  Roboflow   root/{train,valid,test}/{images,labels}
  Ultralytics root/images/{train,val}  +  root/labels/{train,val}
  Flat       root/images  +  root/labels
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_NAMES = ("train", "valid", "val", "test")
TOL = 1e-4  # tolerance for rounding noise in normalised coordinates

ERROR = "error"
WARNING = "warning"

MISSING_LABEL = "Missing label"
ORPHAN_LABEL = "Orphan label"
LABEL_FORMAT = "Malformed line"
INVALID_CLASS = "Invalid class id"
BBOX = "Bounding box"
DUPLICATE = "Duplicate annotation"
EMPTY_LABEL = "Empty label"
CORRUPT_IMAGE = "Unreadable image"
CHECKS = (MISSING_LABEL, ORPHAN_LABEL, LABEL_FORMAT, INVALID_CLASS, BBOX,
          DUPLICATE, EMPTY_LABEL, CORRUPT_IMAGE)


# ---- data model ------------------------------------------------------------
@dataclass
class Box:
    class_id: int
    x: float  # centre x, normalised 0-1
    y: float  # centre y
    w: float
    h: float
    line: int
    polygon: bool = False  # True if converted from a segmentation polygon


@dataclass
class LabelFile:
    path: Path
    boxes: list
    errors: list  # (line number, message) for lines that could not be parsed


@dataclass
class Split:
    name: str
    images: dict  # stem -> image path
    labels: dict  # stem -> LabelFile


@dataclass
class Dataset:
    root: Path
    names: list
    splits: list

    @property
    def num_classes(self) -> int:
        return len(self.names)


@dataclass
class Issue:
    check: str
    severity: str
    split: str
    file: str
    stem: str
    line: int | None
    message: str


def _issue(check, severity, split, file, stem, line, message) -> Issue:
    return Issue(check, severity, split, file, stem, line, message)


# ---- loading ---------------------------------------------------------------
def parse_line(text: str, line_no: int) -> Box:
    """Parse one label line. Raises ValueError with a readable message."""
    parts = text.split()
    n = len(parts)
    is_polygon = n >= 7 and n % 2 == 1  # class + at least 3 (x, y) points
    if n != 5 and not is_polygon:
        raise ValueError(f"expected 5 values (class x y w h), found {n}")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        raise ValueError("contains a non-numeric value") from None
    if not all(math.isfinite(v) for v in values):
        raise ValueError("contains NaN or infinity")
    if not values[0].is_integer():
        raise ValueError(f"class id {parts[0]} is not an integer")
    class_id = int(values[0])
    if is_polygon:
        xs, ys = values[1::2], values[2::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return Box(class_id, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0,
                   line_no, polygon=True)
    return Box(class_id, *values[1:], line_no)


def parse_label_file(path: Path) -> LabelFile:
    boxes, errors = [], []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            boxes.append(parse_line(line, line_no))
        except ValueError as exc:
            errors.append((line_no, str(exc)))
    return LabelFile(path, boxes, errors)


def load_names(root: Path) -> list:
    """Read class names from data.yaml (list or dict form), if present."""
    for fname in ("data.yaml", "data.yml", "dataset.yaml"):
        path = root / fname
        if not path.is_file():
            continue
        try:
            import yaml
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            return []
        names = data.get("names")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
        if isinstance(names, list):
            return [str(n) for n in names]
        if isinstance(data.get("nc"), int):
            return [f"class_{i}" for i in range(data["nc"])]
    return []


def _discover_splits(root: Path) -> list:
    found = [(s, root / s / "images", root / s / "labels")
             for s in SPLIT_NAMES if (root / s / "images").is_dir()]
    if found:
        return found
    found = [(s, root / "images" / s, root / "labels" / s)
             for s in SPLIT_NAMES if (root / "images" / s).is_dir()]
    if found:
        return found
    if (root / "images").is_dir():
        return [("all", root / "images", root / "labels")]
    return []


def _resolve_root(root: Path) -> Path:
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    if _discover_splits(root):
        return root
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        if _discover_splits(child):  # e.g. a zip with one top-level folder
            return child
    raise FileNotFoundError(
        "No YOLO dataset layout found. Expected train/valid/test folders "
        "with images/ and labels/ inside, or top-level images/ and labels/."
    )


def load_dataset(root, num_classes: int | None = None) -> Dataset:
    root = _resolve_root(Path(root))
    names = load_names(root)
    if not names and num_classes:
        names = [f"class_{i}" for i in range(num_classes)]
    splits = []
    for name, img_dir, lab_dir in _discover_splits(root):
        images = {p.stem: p for p in sorted(img_dir.iterdir())
                  if p.suffix.lower() in IMAGE_EXTS}
        labels = {}
        if lab_dir.is_dir():
            for p in sorted(lab_dir.glob("*.txt")):
                if p.stem.lower() != "classes":
                    labels[p.stem] = parse_label_file(p)
        splits.append(Split(name, images, labels))
    return Dataset(root, names, splits)


def read_image(path: Path):
    """Decode an image (works with non-ASCII paths on Windows). None if unreadable."""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---- checks ----------------------------------------------------------------
def check_missing_labels(ds: Dataset) -> list:
    """Images that have no label file."""
    out = []
    for sp in ds.splits:
        for stem, img in sp.images.items():
            if stem not in sp.labels:
                out.append(_issue(
                    MISSING_LABEL, ERROR, sp.name, img.name, stem, None,
                    "No label file for this image (YOLO would silently "
                    "treat it as a background image).",
                ))
    return out


def check_orphan_labels(ds: Dataset) -> list:
    """Label files that have no matching image."""
    out = []
    for sp in ds.splits:
        for stem, lf in sp.labels.items():
            if stem not in sp.images:
                out.append(_issue(
                    ORPHAN_LABEL, WARNING, sp.name, lf.path.name, stem, None,
                    "Label file has no matching image.",
                ))
    return out


def check_label_format(ds: Dataset) -> list:
    """Lines that cannot be parsed as YOLO annotations."""
    return [
        _issue(LABEL_FORMAT, ERROR, sp.name, lf.path.name, stem, line_no, msg)
        for sp in ds.splits
        for stem, lf in sp.labels.items()
        for line_no, msg in lf.errors
    ]


def check_invalid_class_ids(ds: Dataset, num_classes: int | None = None) -> list:
    """Class ids that are negative or not defined in data.yaml."""
    nc = num_classes or ds.num_classes
    if nc == 0:
        return []
    out = []
    for sp in ds.splits:
        for stem, lf in sp.labels.items():
            for b in lf.boxes:
                if b.class_id < 0 or b.class_id >= nc:
                    out.append(_issue(
                        INVALID_CLASS, ERROR, sp.name, lf.path.name, stem, b.line,
                        f"Class id {b.class_id} is outside 0-{nc - 1}.",
                    ))
    return out


def check_bbox_coordinates(ds: Dataset, min_area: float = 1e-4) -> list:
    """Values outside 0-1, zero-size boxes, boxes leaving the image, tiny boxes."""
    out = []
    for sp in ds.splits:
        for stem, lf in sp.labels.items():
            for b in lf.boxes:
                problems = []
                for name, v in (("x", b.x), ("y", b.y), ("width", b.w), ("height", b.h)):
                    if v < -TOL or v > 1 + TOL:
                        problems.append(f"{name}={v:.4f} is outside 0-1")
                if b.w <= 0 or b.h <= 0:
                    problems.append("width and height must be greater than 0")
                if not problems and (
                    b.x - b.w / 2 < -TOL or b.x + b.w / 2 > 1 + TOL
                    or b.y - b.h / 2 < -TOL or b.y + b.h / 2 > 1 + TOL
                ):
                    problems.append("box extends beyond the image edge")
                if problems:
                    out.append(_issue(BBOX, ERROR, sp.name, lf.path.name, stem,
                                      b.line, "; ".join(problems) + "."))
                elif b.w * b.h < min_area:
                    out.append(_issue(
                        BBOX, WARNING, sp.name, lf.path.name, stem, b.line,
                        f"Very small box ({b.w * b.h * 100:.4f}% of the image).",
                    ))
    return out


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.x - a.w / 2, a.y - a.h / 2, a.x + a.w / 2, a.y + a.h / 2
    bx1, by1, bx2, by2 = b.x - b.w / 2, b.y - b.h / 2, b.x + b.w / 2, b.y + b.h / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def check_duplicate_annotations(ds: Dataset, iou_threshold: float = 0.95) -> list:
    """Same-class boxes in one file that overlap almost completely."""
    out = []
    for sp in ds.splits:
        for stem, lf in sp.labels.items():
            for j, b in enumerate(lf.boxes):
                for a in lf.boxes[:j]:
                    if a.class_id == b.class_id and (v := iou(a, b)) >= iou_threshold:
                        out.append(_issue(
                            DUPLICATE, WARNING, sp.name, lf.path.name, stem, b.line,
                            f"Duplicates line {a.line} (IoU {v:.2f}).",
                        ))
                        break
    return out


def check_empty_labels(ds: Dataset) -> list:
    """Label files with no annotations (may be intentional background images)."""
    return [
        _issue(EMPTY_LABEL, WARNING, sp.name, lf.path.name, stem, None,
               "Label file is empty. Fine for a background image, "
               "a problem if objects are visible.")
        for sp in ds.splits
        for stem, lf in sp.labels.items()
        if not lf.boxes and not lf.errors
    ]


def check_corrupt_images(ds: Dataset) -> list:
    """Images that cannot be decoded (slow on large datasets)."""
    out = []
    for sp in ds.splits:
        for stem, path in sp.images.items():
            try:
                ok = read_image(path) is not None
            except Exception:
                ok = False
            if not ok:
                out.append(_issue(CORRUPT_IMAGE, ERROR, sp.name, path.name, stem,
                                  None, "Image could not be opened."))
    return out


def calculate_class_distribution(ds: Dataset, split: str | None = None) -> pd.DataFrame:
    """Boxes, images and share per class, optionally for a single split."""
    box_counts, image_counts = Counter(), Counter()
    for sp in ds.splits:
        if split not in (None, sp.name):
            continue
        for lf in sp.labels.values():
            ids = [b.class_id for b in lf.boxes]
            box_counts.update(ids)
            image_counts.update(set(ids))
    ids = sorted(set(range(ds.num_classes)) | set(box_counts))
    total = sum(box_counts.values())
    rows = []
    for cid in ids:
        name = ds.names[cid] if 0 <= cid < ds.num_classes else "(invalid id)"
        rows.append({
            "class_id": cid, "class_name": name,
            "boxes": box_counts[cid], "images": image_counts[cid],
            "share_pct": round(100 * box_counts[cid] / total, 1) if total else 0.0,
        })
    return pd.DataFrame(rows, columns=["class_id", "class_name", "boxes", "images", "share_pct"])


def imbalance_ratio(dist: pd.DataFrame):
    """Largest class / smallest class (ignoring classes with no boxes). None if n/a."""
    counts = dist[(dist["class_name"] != "(invalid id)") & (dist["boxes"] > 0)]["boxes"]
    if len(counts) < 2:
        return None
    return round(counts.max() / counts.min(), 1)


# ---- running everything ----------------------------------------------------
@dataclass
class ValidationResult:
    dataset: Dataset
    issues: list
    skipped: list = field(default_factory=list)

    def issues_df(self) -> pd.DataFrame:
        cols = ["severity", "check", "split", "file", "line", "message"]
        rows = [{c: getattr(i, c) for c in cols} for i in self.issues]
        return pd.DataFrame(rows, columns=cols)

    def summary(self) -> dict:
        ds = self.dataset
        images = sum(len(sp.images) for sp in ds.splits)
        image_keys = {(sp.name, stem) for sp in ds.splits for stem in sp.images}
        bad = {(i.split, i.stem) for i in self.issues if i.severity == ERROR} & image_keys
        return {
            "images": images,
            "label_files": sum(len(sp.labels) for sp in ds.splits),
            "boxes": sum(len(lf.boxes) for sp in ds.splits for lf in sp.labels.values()),
            "errors": sum(i.severity == ERROR for i in self.issues),
            "warnings": sum(i.severity == WARNING for i in self.issues),
            "images_with_errors": len(bad),
            "clean_pct": round(100 * (images - len(bad)) / images, 1) if images else 100.0,
        }

    def status(self) -> str:
        s = self.summary()
        if s["errors"] == 0:
            return "Healthy"
        return "Minor issues" if s["clean_pct"] >= 95 else "Needs attention"

    def by_check_df(self) -> pd.DataFrame:
        rows = []
        for check in CHECKS:
            errs = sum(i.check == check and i.severity == ERROR for i in self.issues)
            warns = sum(i.check == check and i.severity == WARNING for i in self.issues)
            rows.append({"check": check, "errors": errs, "warnings": warns})
        return pd.DataFrame(rows)


def run_all_checks(ds: Dataset, verify_images: bool = False,
                   iou_threshold: float = 0.95, min_area: float = 1e-4) -> ValidationResult:
    issues, skipped = [], []
    issues += check_missing_labels(ds)
    issues += check_orphan_labels(ds)
    issues += check_label_format(ds)
    if ds.num_classes:
        issues += check_invalid_class_ids(ds)
    else:
        skipped.append("Invalid class ids: no data.yaml found and no class count given.")
    issues += check_bbox_coordinates(ds, min_area)
    issues += check_duplicate_annotations(ds, iou_threshold)
    issues += check_empty_labels(ds)
    if verify_images:
        issues += check_corrupt_images(ds)
    else:
        skipped.append("Unreadable images: turned off (enable 'Verify images' to run it).")
    issues.sort(key=lambda i: (i.split, i.file, i.line or 0))
    return ValidationResult(ds, issues, skipped)


# ---- report ----------------------------------------------------------------
def _md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    divider = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def report_markdown(result: ValidationResult) -> str:
    s, ds = result.summary(), result.dataset
    dist = calculate_class_distribution(ds)
    ratio = imbalance_ratio(dist)
    lines = [
        "# Dataset health report", "",
        f"**Dataset:** `{ds.root.name}`  ",
        f"**Status:** {result.status()}", "",
        "| Metric | Value |", "|---|---|",
        f"| Images | {s['images']} |",
        f"| Label files | {s['label_files']} |",
        f"| Bounding boxes | {s['boxes']} |",
        f"| Images without errors | {s['clean_pct']}% |",
        f"| Errors | {s['errors']} |",
        f"| Warnings | {s['warnings']} |", "",
        "## Results by check", "", _md_table(result.by_check_df()), "",
        "## Class distribution", "", _md_table(dist), "",
    ]
    if ratio:
        lines += [f"Imbalance ratio (largest / smallest class): **{ratio}x**", ""]
    if result.issues:
        lines += ["## First 25 issues", "", _md_table(result.issues_df().head(25)), ""]
    for note in result.skipped:
        lines.append(f"_Skipped: {note}_")
    return "\n".join(lines) + "\n"
