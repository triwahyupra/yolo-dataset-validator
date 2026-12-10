# YOLO Dataset Validator

Automated quality checks for YOLO object detection datasets, run **before** training. It finds missing labels, invalid class ids, broken bounding boxes, duplicates and empty files, builds a dataset health report, and previews the boxes on the images so you can catch mistakes that no rule can.

Built while working with coral and reef fish detection datasets, where a few bad labels can quietly hurt a model.

**Live demo:** _add your Streamlit Cloud link here_

## Preview

Left: correct boxes. Middle: an out-of-range box and a zero-width box, flagged in red. Right: a box that passes every check but sits above the fish instead of on it.

![Bounding-box preview](assets/demo-preview.png)

| Health report | Empty label with visible coral | Class distribution |
|---|---|---|
| ![Health report](assets/01-health-report.png) | ![Empty label](assets/02-issues.png) | ![Class distribution](assets/03-class-distribution.png) |

The screenshots above come from a real run on the ABZU coral dataset (see results below). The first image in this section uses the synthetic demo dataset.

## Why a preview matters

Geometric checks only prove a box is *possible*. A box can have valid coordinates, no duplicates and the right class, and still be in the wrong place. Only looking at it shows that, so the app draws every box on its image: **green** for no issue found, **red dashed** for flagged.

## Checks

| Function | What it finds | Severity |
|---|---|---|
| `check_missing_labels()` | Image with no label file | Error |
| `check_orphan_labels()` | Label file with no image | Warning |
| `check_label_format()` | Lines that are not valid YOLO (wrong field count, non-numeric, non-integer class) | Error |
| `check_invalid_class_ids()` | Class id negative or not in `data.yaml` | Error |
| `check_bbox_coordinates()` | Values outside 0-1, zero or negative size, box leaving the image | Error |
| `check_bbox_coordinates()` | Very small boxes (default under 0.01% of the image) | Warning |
| `check_duplicate_annotations()` | Same-class boxes with IoU of 0.95 or more | Warning |
| `check_empty_labels()` | Label file with no annotations | Warning |
| `check_corrupt_images()` | Image that cannot be opened (optional, slower) | Error |
| `calculate_class_distribution()` | Boxes, images and share per class, plus imbalance ratio | Info |

**Health status.** *Healthy* means zero errors. *Minor issues* means errors exist but at least 95% of images are error-free. Anything lower is *Needs attention*. Warnings never change the status, because an empty label can be a deliberate background image.

## Supported dataset layouts

The layout is detected automatically.

```
Roboflow / YOLOv8 export          Ultralytics                 Flat
data.yaml                         data.yaml                   data.yaml
train/images, train/labels        images/train, labels/train  images/
valid/images, valid/labels        images/val,   labels/val    labels/
test/images,  test/labels
```

Segmentation polygons are converted to their bounding box so they can be checked too.

## Try it with your own data

1. Export the dataset from Roboflow in **YOLOv8** format (or any YOLO txt format) and unzip it.
2. Run the app and choose **Local folder**, or upload the ZIP.

## Run locally

```powershell
git clone https://github.com/triwahyupra/yolo-dataset-validator.git
cd yolo-dataset-validator
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Command line

Useful as a gate before training. The exit code is 1 when errors are found.

```powershell
python cli.py C:\datasets\coral --report coral_report.md --csv coral_issues.csv
```

Options: `--classes N` (if there is no `data.yaml`), `--verify-images`, `--iou 0.95`, `--min-area 0.0001`.

## Demo dataset

`sample_data/demo_dataset` is a small **synthetic** reef dataset (fish and coral drawn with OpenCV) with errors planted on purpose, so every check fires. Regenerate it with `python scripts/make_demo_dataset.py`.

| Image | Planted problem |
|---|---|
| train/img_005 | label file missing |
| train/img_006 | empty label (background image) |
| train/img_007 | class id 5 when only 0-1 exist |
| train/img_008 | x = 1.12 and a zero-width box |
| train/img_009 | duplicated line |
| train/img_010 | malformed line (4 values) |
| valid/img_012 | valid-looking box in the wrong place |
| valid/img_013 | tiny box |
| valid/labels/img_099 | label with no image |

## Results on real datasets

| Dataset | Images | Boxes | Errors | Warnings | Clean images |
|---|---|---|---|---|---|
| ABZU Coral Live Forms (7 classes) | 330 | 1,718 | 0 | 2 | 100% |
| Reef fish identification (YOLOv11 export) | 37 | 1,814 | 0 | 0 | 100% |

**What the coral run found**

- **2 images with an empty label file** (`latc-19` and `les2-181`). In the preview, `latc-19` clearly shows coral formations, so these look like missed annotations rather than intentional background images. Left uncorrected, they teach a model that coral is background.
- **Moderate class imbalance, 4.1x.** `Branching` has 423 boxes and `Submassive` has 104, so the rarer classes may get lower accuracy.
- **Inconsistent class naming.** `massive` is lowercase while the other six names are capitalized. The validator reads names as written, so this is a possible future check.
- No errors: Roboflow exports are already normalised, so structural problems are rare. The planted-error demo dataset shows what the checks catch.

**What the reef fish run found**

The dataset passes every structural check (0 errors, 0 warnings), but the class distribution shows the real problem:

- **Extreme class imbalance, 460x.** *Chaetodon adiergastos* has 460 boxes while *Chromis flavomaculata* has 1.
- **Five classes hold about 96% of all boxes** (*Chaetodon adiergastos*, *Chromis ternatensis*, *Pomacentrus lepidogenys*, *Pomacentrus moluccensis*, *Chromis margaritifer*).
- **Very rare classes:** *Chromis flavomaculata* (1 box in 1 image), *Amanses scopas* and *Lutjanus bohar* (3 each), *Cheilinus fasciatus* (7). A model cannot learn a species from one example.
- **Dense annotations:** about 49 boxes per image (1,814 boxes in 37 images).

A dataset can be structurally clean and still be a poor choice for training, which is why the validator reports class distribution next to the error checks.

![Reef fish class distribution](assets/04-fish-class-distribution.png)

## Project structure

```
├── app.py            # Streamlit interface
├── validator.py      # Checks, dataset loading, health report
├── visualize.py      # Bounding-box drawing
├── cli.py            # Command-line interface
├── scripts/          # Demo dataset generator
├── sample_data/      # Synthetic demo dataset
├── tests/            # 32 unit tests
└── assets/           # Screenshots
```

Run the tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

## Limitations

- It checks annotation files and optionally whether images open. It does not judge whether a box is placed correctly, which is why the preview exists.
- Missing label files are reported as errors even though YOLO treats them as background images.
- Very large datasets are checked in one pass in memory. Uploading a ZIP is limited by Streamlit's upload size, so use the local folder option for big datasets.

## Tech

Python, OpenCV, Streamlit, pandas, NumPy, PyYAML, pytest

## Next steps

- Detect images with duplicate or near-duplicate content across train and valid splits (data leakage)
- Compare box size and aspect-ratio distributions per class
- Flag boxes that are statistical outliers for their class
- Image checks: resolution, blur and brightness

## Data credits

The coral images shown in the screenshots come from the [ABZU Coral Live Forms Detection dataset](https://universe.roboflow.com/lini-foundation/abzu-coral-live-forms-detection) by LINI Foundation, published on Roboflow Universe under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reef fish results use the [Fish Identification Model](https://universe.roboflow.com/owen-n-leon-workspace/fish-identification-g5e6n) project on Roboflow Universe (see its page for license terms). Neither dataset is included in this repository. The demo dataset in `sample_data/` is synthetic and generated by `scripts/make_demo_dataset.py`.

## License

MIT
