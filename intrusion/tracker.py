"""ByteTrack (from ultralytics), one instance per camera so cameras never share identities."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

LOW_CONFIDENCE = 0.1  # ByteTrack also matches weak detections to existing tracks


class PersonTracker:
    def __init__(self, confidence: float, grace_s: float, fps: float):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.args = SimpleNamespace(
            track_high_thresh=confidence, track_low_thresh=LOW_CONFIDENCE, new_track_thresh=confidence,
            track_buffer=max(1, math.ceil(grace_s * fps)),  # frames a lost track is remembered
            match_thresh=0.8, fuse_score=True,
        )
        self._cls = BYTETracker
        self.reset()

    def reset(self) -> None:
        self._tracker = self._cls(self.args)

    def update(self, detections: np.ndarray, shape: tuple) -> list:
        """detections: (N, 6) person boxes. Returns [(track_id, detection_row), ...]."""
        from ultralytics.engine.results import Boxes

        # rows: x1, y1, x2, y2, track_id, score, cls, index of the matched detection
        tracks = self._tracker.update(Boxes(detections, shape))
        return [(int(t[4]), detections[int(t[-1])]) for t in tracks]
