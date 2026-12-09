import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from validator import (  # noqa: E402
    Box,
    calculate_class_distribution,
    check_bbox_coordinates,
    check_duplicate_annotations,
    check_empty_labels,
    check_invalid_class_ids,
    check_label_format,
    check_missing_labels,
    check_orphan_labels,
    check_corrupt_images,
    imbalance_ratio,
    iou,
    load_dataset,
    parse_line,
    run_all_checks,
)
from visualize import draw_annotations  # noqa: E402

DEMO = ROOT / "sample_data" / "demo_dataset"


def make_dataset(tmp_path, files, layout="roboflow", yaml="names: ['a', 'b']\nnc: 2\n"):
    """files: {"train": {"img1": "0 0.5 0.5 0.2 0.2", "img2": None}} -> None = no label file."""
    for split, items in files.items():
        for stem, text in items.items():
            if layout == "roboflow":
                img_dir, lab_dir = tmp_path / split / "images", tmp_path / split / "labels"
            else:
                img_dir, lab_dir = tmp_path / "images" / split, tmp_path / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lab_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), np.full((40, 60, 3), 90, np.uint8))
            if text is not None:
                (lab_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    if yaml:
        (tmp_path / "data.yaml").write_text(yaml, encoding="utf-8")
    return tmp_path


# ---- parsing ---------------------------------------------------------------
def test_parse_valid_line():
    b = parse_line("1 0.5 0.4 0.2 0.1", 3)
    assert (b.class_id, b.x, b.y, b.w, b.h, b.line) == (1, 0.5, 0.4, 0.2, 0.1, 3)


def test_parse_polygon_becomes_box():
    b = parse_line("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5", 1)
    assert b.polygon and b.x == pytest.approx(0.3) and b.w == pytest.approx(0.4)


@pytest.mark.parametrize("text", ["0 0.5 0.5 0.2", "a 0.5 0.5 0.2 0.2",
                                  "0 0.5 0.5 x 0.2", "0.5 0.5 0.5 0.2 0.2",
                                  "0 nan 0.5 0.2 0.2"])
def test_parse_rejects_bad_lines(text):
    with pytest.raises(ValueError):
        parse_line(text, 1)


# ---- individual checks -----------------------------------------------------
def test_missing_and_orphan_labels(tmp_path):
    root = make_dataset(tmp_path, {"train": {"a": "0 0.5 0.5 0.2 0.2", "b": None}})
    (root / "train" / "labels" / "ghost.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    ds = load_dataset(root)
    missing, orphan = check_missing_labels(ds), check_orphan_labels(ds)
    assert [i.stem for i in missing] == ["b"] and missing[0].severity == "error"
    assert [i.stem for i in orphan] == ["ghost"] and orphan[0].severity == "warning"


def test_malformed_lines_reported_with_line_number(tmp_path):
    root = make_dataset(tmp_path, {"train": {"a": "0 0.5 0.5 0.2 0.2\n0 0.5 0.5\n"}})
    issues = check_label_format(load_dataset(root))
    assert len(issues) == 1 and issues[0].line == 2


def test_invalid_class_ids(tmp_path):
    root = make_dataset(tmp_path, {"train": {"a": "0 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n-1 0.5 0.5 0.2 0.2"}})
    issues = check_invalid_class_ids(load_dataset(root))
    assert sorted(i.line for i in issues) == [2, 3]


def test_invalid_class_check_skipped_without_names(tmp_path):
    root = make_dataset(tmp_path, {"train": {"a": "9 0.5 0.5 0.2 0.2"}}, yaml=None)
    ds = load_dataset(root)
    assert check_invalid_class_ids(ds) == []
    assert any("Invalid class ids" in n for n in run_all_checks(ds).skipped)
    assert len(check_invalid_class_ids(load_dataset(root, num_classes=2))) == 1


@pytest.mark.parametrize("line, severity", [
    ("0 1.2 0.5 0.2 0.2", "error"),     # x outside 0-1
    ("0 0.5 0.5 0.0 0.2", "error"),     # zero width
    ("0 0.95 0.5 0.2 0.2", "error"),    # extends past right edge
    ("0 0.5 0.5 0.005 0.005", "warning"),  # tiny (area 0.0025%)
    ("0 0.5 0.5 0.2 0.2", None),        # fine
    ("0 0.1 0.5 0.2 0.2", None),        # touches left edge exactly: fine
])
def test_bbox_coordinates(tmp_path, line, severity):
    ds = load_dataset(make_dataset(tmp_path, {"train": {"a": line}}))
    issues = check_bbox_coordinates(ds)
    assert [i.severity for i in issues] == ([severity] if severity else [])


def test_duplicates_use_iou_and_same_class(tmp_path):
    text = ("0 0.5 0.5 0.2 0.2\n"
            "0 0.5 0.5 0.2 0.2\n"        # exact duplicate of line 1
            "1 0.5 0.5 0.2 0.2\n"        # same box, different class: allowed
            "0 0.8 0.8 0.1 0.1\n")
    issues = check_duplicate_annotations(load_dataset(make_dataset(tmp_path, {"train": {"a": text}})))
    assert [i.line for i in issues] == [2]


def test_iou_values():
    a = Box(0, 0.5, 0.5, 0.4, 0.4, 1)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(0, 0.9, 0.9, 0.1, 0.1, 2)) == 0.0


def test_empty_label_is_a_warning(tmp_path):
    ds = load_dataset(make_dataset(tmp_path, {"train": {"a": "", "b": "0 0.5 0.5 0.2 0.2"}}))
    issues = check_empty_labels(ds)
    assert [i.stem for i in issues] == ["a"]


def test_corrupt_image_detected(tmp_path):
    root = make_dataset(tmp_path, {"train": {"good": "0 0.5 0.5 0.2 0.2"}})
    (root / "train" / "images" / "bad.jpg").write_bytes(b"not an image")
    issues = check_corrupt_images(load_dataset(root))
    assert [i.stem for i in issues] == ["bad"]


# ---- distribution ----------------------------------------------------------
def test_class_distribution(tmp_path):
    root = make_dataset(tmp_path, {
        "train": {"a": "0 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n1 0.7 0.7 0.1 0.1",
                  "b": "0 0.5 0.5 0.2 0.2"},
        "valid": {"c": "1 0.5 0.5 0.2 0.2"},
    })
    ds = load_dataset(root)
    all_ = calculate_class_distribution(ds).set_index("class_id")
    assert all_.loc[0, "boxes"] == 3 and all_.loc[0, "images"] == 2
    assert all_.loc[1, "boxes"] == 2 and all_.loc[1, "images"] == 2
    assert all_["share_pct"].sum() == pytest.approx(100, abs=0.2)
    valid_only = calculate_class_distribution(ds, "valid").set_index("class_id")
    assert valid_only.loc[0, "boxes"] == 0 and valid_only.loc[1, "boxes"] == 1
    assert imbalance_ratio(calculate_class_distribution(ds)) == 1.5


# ---- layouts ---------------------------------------------------------------
def test_ultralytics_layout(tmp_path):
    root = make_dataset(tmp_path, {"train": {"a": "0 0.5 0.5 0.2 0.2"}, "val": {"b": "0 0.5 0.5 0.2 0.2"}},
                        layout="ultralytics")
    assert [sp.name for sp in load_dataset(root).splits] == ["train", "val"]


def test_zip_style_nested_root(tmp_path):
    inner = tmp_path / "my_export"
    inner.mkdir()
    make_dataset(inner, {"train": {"a": "0 0.5 0.5 0.2 0.2"}})
    assert load_dataset(tmp_path).root == inner


def test_bad_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path)


def test_names_from_dict_yaml(tmp_path):
    root = make_dataset(tmp_path, {"train": {"a": "0 0.5 0.5 0.2 0.2"}},
                        yaml="names:\n  0: coral\n  1: fish\n")
    assert load_dataset(root).names == ["coral", "fish"]


# ---- demo dataset end to end ----------------------------------------------
def test_demo_dataset_counts():
    result = run_all_checks(load_dataset(DEMO))
    by_check = result.by_check_df().set_index("check")
    assert by_check.loc["Missing label", "errors"] == 1
    assert by_check.loc["Orphan label", "warnings"] == 1
    assert by_check.loc["Malformed line", "errors"] == 1
    assert by_check.loc["Invalid class id", "errors"] == 1
    assert by_check.loc["Bounding box", "errors"] == 2
    assert by_check.loc["Bounding box", "warnings"] == 1
    assert by_check.loc["Duplicate annotation", "warnings"] == 1
    assert by_check.loc["Empty label", "warnings"] == 1
    s = result.summary()
    assert (s["errors"], s["warnings"], s["images"]) == (5, 4, 14)
    assert s["clean_pct"] == 71.4 and result.status() == "Needs attention"


def test_misplaced_box_passes_every_check():
    """img_012 is wrong visually but geometrically valid: only the preview shows it."""
    result = run_all_checks(load_dataset(DEMO))
    assert not [i for i in result.issues if i.stem == "img_012"]


def test_healthy_dataset(tmp_path):
    ds = load_dataset(make_dataset(tmp_path, {"train": {"a": "0 0.5 0.5 0.2 0.2"}}))
    result = run_all_checks(ds)
    assert result.status() == "Healthy" and result.summary()["clean_pct"] == 100.0


# ---- preview and CLI -------------------------------------------------------
def test_draw_annotations_returns_rgb_image():
    ds = load_dataset(DEMO)
    sp = ds.splits[0]
    stem = "img_002"
    out = draw_annotations(sp.images[stem], sp.labels[stem].boxes, ds.names, {1})
    assert out is not None and out.ndim == 3 and out.shape[2] == 3


def test_draw_annotations_unreadable_image(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"nope")
    assert draw_annotations(bad, [], []) is None


def test_cli_exit_codes_and_outputs(tmp_path, capsys):
    report, csv = tmp_path / "r.md", tmp_path / "i.csv"
    assert cli.main([str(DEMO), "--report", str(report), "--csv", str(csv)]) == 1
    assert "Dataset health report" in report.read_text(encoding="utf-8")
    assert csv.read_text(encoding="utf-8").startswith("severity,check")
    clean = make_dataset(tmp_path / "clean", {"train": {"a": "0 0.5 0.5 0.2 0.2"}})
    assert cli.main([str(clean)]) == 0
    assert cli.main([str(tmp_path / "nope")]) == 2
