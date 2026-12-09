"""Command-line interface: validate a dataset before training.

    python cli.py path/to/dataset --report report.md --csv issues.csv

Exit code is 1 if any errors are found, so it can gate a training script or CI job.
"""
import argparse
import sys
from pathlib import Path

from validator import ERROR, load_dataset, report_markdown, run_all_checks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate a YOLO-format dataset.")
    p.add_argument("dataset", help="dataset root folder")
    p.add_argument("--classes", type=int, default=None,
                   help="number of classes (only needed if there is no data.yaml)")
    p.add_argument("--verify-images", action="store_true", help="also try to open every image")
    p.add_argument("--iou", type=float, default=0.95, help="duplicate IoU threshold")
    p.add_argument("--min-area", type=float, default=1e-4,
                   help="tiny-box threshold as a fraction of the image area")
    p.add_argument("--report", help="write a Markdown health report to this file")
    p.add_argument("--csv", help="write all issues to this CSV file")
    args = p.parse_args(argv)

    try:
        ds = load_dataset(args.dataset, args.classes)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    result = run_all_checks(ds, args.verify_images, args.iou, args.min_area)
    s = result.summary()

    print(f"Dataset: {ds.root}")
    print(f"Status:  {result.status()}")
    print(f"Images: {s['images']}  Labels: {s['label_files']}  Boxes: {s['boxes']}")
    print(f"Clean images: {s['clean_pct']}%  Errors: {s['errors']}  Warnings: {s['warnings']}\n")
    print(result.by_check_df().to_string(index=False))
    for note in result.skipped:
        print(f"Skipped: {note}")

    if args.report:
        Path(args.report).write_text(report_markdown(result), encoding="utf-8")
        print(f"\nReport written to {args.report}")
    if args.csv:
        result.issues_df().to_csv(args.csv, index=False)
        print(f"Issues written to {args.csv}")
    return 1 if any(i.severity == ERROR for i in result.issues) else 0


if __name__ == "__main__":
    sys.exit(main())
