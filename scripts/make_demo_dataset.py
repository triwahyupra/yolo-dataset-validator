"""Generate a small synthetic reef dataset with deliberate annotation errors.

    python scripts/make_demo_dataset.py

The planted problems let you see every check fire. One box is wrong but
geometrically valid (img_012), which only the preview can reveal.
"""
from pathlib import Path

import cv2
import numpy as np

W, H = 320, 240
OUT = Path(__file__).resolve().parent.parent / "sample_data" / "demo_dataset"
FISH, CORAL = 0, 1


def background():
    img = np.zeros((H, W, 3), np.uint8)
    top, bottom = np.array([120, 70, 20]), np.array([110, 120, 40])  # BGR
    for y in range(H):
        img[y] = top + (bottom - top) * (y / (H - 1))
    pts = [(x, int(H - 22 + 6 * np.sin(x / 22))) for x in range(0, W + 1, 8)]
    cv2.fillPoly(img, [np.array(pts + [(W, H), (0, H)], np.int32)], (90, 140, 170))
    return img


def random_objects(rng, n_fish, n_coral):
    objs = []
    for _ in range(n_fish):
        a = int(rng.integers(28, 46))
        b = int(rng.integers(14, 22))
        tw = int(a * 0.6)
        cx = int(rng.integers(a + tw + 6, W - a - 6))
        cy = int(rng.integers(45, 150))
        objs.append(("fish", cx, cy, a, b))
    for _ in range(n_coral):
        cx = int(rng.integers(45, W - 45))
        base = H - 16
        circles = [(cx + int(rng.integers(-14, 15)), base - int(rng.integers(0, 22)),
                    int(rng.integers(9, 16))) for _ in range(4)]
        objs.append(("coral", circles))
    return objs


def render(objs):
    img, boxes = background(), []
    for o in objs:
        if o[0] == "fish":
            _, cx, cy, a, b = o
            tw, th = int(a * 0.6), b + 4
            cv2.ellipse(img, (cx, cy), (a, b), 0, 0, 360, (200, 190, 90), -1)
            cv2.fillPoly(img, [np.array([(cx - a, cy), (cx - a - tw, cy - th),
                                         (cx - a - tw, cy + th)], np.int32)], (200, 190, 90))
            cv2.circle(img, (cx + a // 2, cy - b // 3), 3, (30, 30, 30), -1)
            boxes.append((FISH, cx - a - tw, cy - max(b, th), cx + a, cy + max(b, th)))
        else:
            circles = o[1]
            for cx, cy, r in circles:
                cv2.circle(img, (cx, cy), r, (110, 90, 230), -1)
            boxes.append((CORAL, min(c[0] - c[2] for c in circles), min(c[1] - c[2] for c in circles),
                          max(c[0] + c[2] for c in circles), max(c[1] + c[2] for c in circles)))
    return img, boxes


def to_line(cls, x1, y1, x2, y2):
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    return (f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")


def write(split, name, img, lines):
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / split / "images" / f"{name}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, 80])
    if lines is not None:  # None = leave the label file out entirely
        (OUT / split / "labels" / f"{name}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main():
    rng = np.random.default_rng(7)

    def scene(n_fish, n_coral):
        img, boxes = render(random_objects(rng, n_fish, n_coral))
        return img, [to_line(*b) for b in boxes]

    # --- train ---
    for i, spec in enumerate([(1, 0), (2, 1), (1, 1), (0, 2)], start=1):
        write("train", f"img_{i:03d}", *scene(*spec))                  # 001-004 clean

    img, lines = scene(1, 1)
    write("train", "img_005", img, None)                               # missing label

    write("train", "img_006", background(), [])                        # empty label (background)

    img, lines = scene(2, 0)
    lines[1] = "5" + lines[1][1:]
    write("train", "img_007", img, lines)                              # invalid class id

    img, lines = scene(1, 1)
    p = lines[0].split(); p[1] = "1.120000"; lines[0] = " ".join(p)    # x out of range
    p = lines[1].split(); p[3] = "0.000000"; lines[1] = " ".join(p)    # zero width
    write("train", "img_008", img, lines)

    img, lines = scene(1, 1)
    write("train", "img_009", img, lines + [lines[0]])                 # duplicate

    img, lines = scene(2, 0)
    write("train", "img_010", img, lines + ["0 0.500000 0.500000 0.200000"])  # malformed

    # --- valid ---
    write("valid", "img_011", *scene(1, 1))                            # clean

    img, boxes = render([("fish", 200, 150, 40, 20)])                  # misplaced but valid
    c, x1, y1, x2, y2 = boxes[0]
    write("valid", "img_012", img, [to_line(c, x1, y1 - 72, x2, y2 - 72)])

    img, lines = scene(1, 0)
    write("valid", "img_013", img, lines + ["0 0.300000 0.300000 0.004000 0.004000"])  # tiny box

    write("valid", "img_014", *scene(1, 1))                            # clean
    (OUT / "valid" / "labels" / "img_099.txt").write_text(
        "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")   # orphan label

    (OUT / "data.yaml").write_text(
        "train: train/images\nval: valid/images\nnc: 2\nnames: ['fish', 'coral']\n",
        encoding="utf-8")
    print(f"Demo dataset written to {OUT}")


if __name__ == "__main__":
    main()
