"""Draw YOLO bounding boxes on an image for manual review."""
import cv2
import numpy as np

from validator import read_image

GREEN = (46, 204, 113)   # RGB: no problem found
RED = (231, 76, 60)      # RGB: flagged by a check


def _dashed_rect(img, p1, p2, color, thickness, dash=10):
    (x1, y1), (x2, y2) = p1, p2
    for (ax, ay), (bx, by) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                               ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(int(np.hypot(bx - ax, by - ay)), 1)
        for start in range(0, length, dash * 2):
            end = min(start + dash, length)
            s = (int(ax + (bx - ax) * start / length), int(ay + (by - ay) * start / length))
            e = (int(ax + (bx - ax) * end / length), int(ay + (by - ay) * end / length))
            cv2.line(img, s, e, color, thickness)


def draw_annotations(image_path, boxes, names, flagged_lines=()):
    """Return an RGB array with every box drawn.

    Green solid = no issue found. Red dashed = flagged by a check.
    A box can pass every check and still be wrong, so always look at the picture.
    """
    img = read_image(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    thickness = max(2, round(min(h, w) / 300))
    scale = max(0.4, min(h, w) / 900)

    for b in boxes:
        x1 = int(np.clip((b.x - b.w / 2) * w, 0, w - 1))
        y1 = int(np.clip((b.y - b.h / 2) * h, 0, h - 1))
        x2 = int(np.clip((b.x + b.w / 2) * w, 0, w - 1))
        y2 = int(np.clip((b.y + b.h / 2) * h, 0, h - 1))
        flagged = b.line in flagged_lines
        color = RED if flagged else GREEN
        if flagged:
            _dashed_rect(img, (x1, y1), (x2, y2), color, thickness)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        label = names[b.class_id] if 0 <= b.class_id < len(names) else f"id {b.class_id}?"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        top = max(y1 - th - base - 2, 0)
        cv2.rectangle(img, (x1, top), (x1 + tw + 6, top + th + base + 2), color, -1)
        cv2.putText(img, label, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), 1, cv2.LINE_AA)
    return img
