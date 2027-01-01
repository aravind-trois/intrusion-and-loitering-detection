"""Annotated frames: ROI outlines, boxes of what is inside them, and a title line."""

from __future__ import annotations

import cv2
import numpy as np

from .detector import CLASS_NAMES

COLORS = {"person_intrusion": (0, 0, 255), "animal_intrusion": (0, 165, 255), "person_loitering": (255, 0, 255)}
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def text_box(img: np.ndarray, text: str, x: int, y: int, scale: float, background=BLACK) -> None:
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = max(3, int(scale * 6))
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))
    y = max(0, min(y, img.shape[0] - th - base - 2 * pad))
    cv2.rectangle(img, (x, y), (x + tw + 2 * pad, y + th + base + 2 * pad), background, -1)
    cv2.putText(img, text, (x + pad, y + pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, thick, cv2.LINE_AA)


def annotate(image: np.ndarray, rois: dict, current: dict, title: str) -> np.ndarray:
    """rois: {event name: RoiSet (prepared)}; current: {event name: detection records}."""
    out = image.copy()
    ui = max(0.5, out.shape[1] / 1920.0)
    thick = max(2, int(round(3 * ui)))
    for name, roi in rois.items():
        for poly, r in zip(roi.polygons, roi.rois):
            cv2.polylines(out, [poly], True, COLORS[name], thick, cv2.LINE_AA)
            top = poly[np.argmin(poly[:, 1])]
            text_box(out, f"{name}: {r.name}", int(top[0]), int(top[1]), 0.6 * ui, COLORS[name])
    for name, found in current.items():
        for d in found:
            x1, y1, x2, y2 = (int(v) for v in d["box"])
            cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[name], thick)
            tag = f"{CLASS_NAMES[d['class_id']]} {d['confidence']:.2f}"
            if "track_id" in d:
                tag += f" id{d['track_id']} {d['dwell_seconds']:.0f}s"
            text_box(out, tag, x1, y1 - int(25 * ui), 0.5 * ui, COLORS[name])
    text_box(out, title, 8, 8, 0.8 * ui)
    return out
