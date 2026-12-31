"""ROI test, loitering timers and per-event reporting. Pure numpy/OpenCV, no model needed.

A detection is inside a ROI when the bottom-centre of its box (the feet) is inside the polygon.
All timing uses the camera timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import CameraCfg, Config, EventCfg
from .detector import ANIMALS, PERSON

INTRUSION, LOITERING = "INTRUSION", "LOITERING"
STREAM_GAP_S = 10.0  # no frame for this long (or grace_s if larger): the stream stopped
CLOCK_RESET_S = 60.0  # a timestamp this far in the past means the camera clock was changed


class RoiSet:
    """The union of one event's ROIs, rasterised for the current frame size."""

    def __init__(self, event: EventCfg, normalized: bool, where: str):
        self.rois, self.normalized, self.where = event.rois, normalized, where
        self._size = None
        self.polygons: list = []
        self._mask: Optional[np.ndarray] = None

    def prepare(self, w: int, h: int) -> None:
        if self._size == (w, h):
            return
        scale = [w, h] if self.normalized else [1, 1]
        self.polygons = [np.round(np.array(r.polygon) * scale).astype(np.int32) for r in self.rois]
        mask = np.zeros((h, w), np.uint8)
        for poly in self.polygons:
            cv2.fillPoly(mask, [poly], 1)  # one call per polygon: overlaps stay filled
        if not mask.any():
            raise ValueError(f"{self.where}: the ROIs do not overlap the {w}x{h} frame: "
                             "check 'coordinates' and the polygon values")
        self._size, self._mask = (w, h), mask.astype(bool)

    def contains(self, boxes: np.ndarray) -> np.ndarray:
        """boxes: (N, 4+) x1, y1, x2, y2. Returns a bool per box."""
        h, w = self._mask.shape
        if len(boxes) == 0:
            return np.zeros(0, bool)
        x = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2).astype(int), 0, w - 1)
        y = np.clip(boxes[:, 3].astype(int), 0, h - 1)
        return self._mask[y, x]


class Reporter:
    """When to publish: at once when an event starts, then every interval while it lasts.

    Nothing is published on frames where nothing is in the ROI. The event is over after clear_s
    without anything, so a single missed detection does not count as a new event. It only ends on a
    frame that shows an empty ROI: slow processing (frames far apart) does not end it.
    """

    def __init__(self, interval_s: float, clear_s: float):
        self.interval, self.clear = interval_s, clear_s
        self.reset()

    def reset(self) -> None:
        self.active = False
        self._last_seen = self._last_sent = float("-inf")

    def update(self, t: float, present: bool) -> bool:
        if not present:
            if self.active and t - self._last_seen >= self.clear:
                self.active = False
            return False
        self._last_seen = t
        if not self.active or t - self._last_sent >= self.interval:
            self.active, self._last_sent = True, t
            return True
        return False


@dataclass
class _Stay:
    since: float
    last_inside: float


class LoiterTimers:
    """How long each tracked person has been in the ROI."""

    def __init__(self, min_duration_s: float, grace_s: float):
        self.min_duration, self.grace = min_duration_s, grace_s
        self.stays: dict[int, _Stay] = {}

    def update(self, t: float, inside_ids: list) -> dict:
        """inside_ids: tracks in the ROI in this frame. Returns {track_id: dwell_s} of the loiterers."""
        # a timer is only dropped by a frame in which the person is missing, never just because frames are slow
        self.stays = {i: s for i, s in self.stays.items() if i in inside_ids or t - s.last_inside <= self.grace}
        loitering = {}
        for i in inside_ids:
            stay = self.stays.setdefault(i, _Stay(t, t))
            stay.last_inside = t
            if t - stay.since >= self.min_duration:
                loitering[i] = t - stay.since
        return loitering


@dataclass
class Event:
    name: str  # person_intrusion | animal_intrusion | person_loitering
    event_type: str  # INTRUSION | LOITERING
    detections: list  # [{"box", "confidence", "class_id", optionally "track_id", "dwell_seconds"}]


def _record(row, **extra) -> dict:
    return {"box": [float(v) for v in row[:4]], "confidence": float(row[4]), "class_id": int(row[5]), **extra}


class CameraAnalytics:
    def __init__(self, cfg: Config, camera: CameraCfg, tracker=None):
        normalized = cfg.coordinates == "normalized"
        self.events = camera.events
        self.rois = {n: RoiSet(e, normalized, f"cameras[{camera.id}].{n}") for n, e in self.events.items()}
        self.reporters = {n: Reporter(e.report_interval_s, e.clear_s) for n, e in self.events.items()}
        self.tracker = None
        loiter = camera.person_loitering
        if loiter:
            if tracker is None:
                from .tracker import PersonTracker

                tracker = PersonTracker(loiter.confidence, loiter.grace_s, cfg.processing.max_fps)
            self.tracker = tracker
            self.timers = LoiterTimers(loiter.min_duration_s, loiter.grace_s)
        self.last_t = float("-inf")
        self.current: dict = {}  # event name -> detections of the last frame (for drawing)

    def is_old(self, t: float) -> bool:
        """True for duplicate or out-of-order frames, which must be skipped."""
        return self.last_t - CLOCK_RESET_S < t <= self.last_t

    def _restart_if_needed(self, t: float) -> None:
        if t <= self.last_t:  # the clock jumped back
            for r in self.reporters.values():
                r.reset()
        if self.tracker and (t <= self.last_t or t - self.last_t > max(STREAM_GAP_S, self.events["person_loitering"].grace_s)):
            if self.last_t != float("-inf"):
                self.tracker.reset()  # the stream stopped: old identities and timers are meaningless
                self.timers.stays.clear()

    def update(self, t: float, detections: np.ndarray, width: int, height: int) -> list:
        """Feed one frame's detections. Returns the events to publish now."""
        self._restart_if_needed(t)
        self.last_t = t
        for r in self.rois.values():
            r.prepare(width, height)
        persons = detections[detections[:, 5] == PERSON]
        animals = detections[np.isin(detections[:, 5], ANIMALS)]

        self.current = {}
        for name, rows in (("person_intrusion", persons), ("animal_intrusion", animals)):
            if name not in self.events:
                continue
            rows = rows[rows[:, 4] >= self.events[name].confidence]
            self.current[name] = [_record(r) for r in rows[self.rois[name].contains(rows)]]

        if self.tracker:
            tracks = self.tracker.update(persons, (height, width))
            inside = self.rois["person_loitering"].contains(np.array([row[:4] for _, row in tracks]).reshape(-1, 4))
            rows = {i: row for (i, row), ok in zip(tracks, inside) if ok}
            self.current["person_loitering"] = [
                _record(rows[i], track_id=i, dwell_seconds=round(dwell, 1))
                for i, dwell in self.timers.update(t, list(rows)).items()
            ]

        return [
            Event(name, LOITERING if name == "person_loitering" else INTRUSION, found)
            for name, found in self.current.items()
            if self.reporters[name].update(t, bool(found))
        ]
