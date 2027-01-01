"""The processing loop: ZMQ frames -> YOLO26 -> per-camera events -> published JSON messages."""

from __future__ import annotations

import json
import logging
import re
import signal
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

import cv2

from .analytics import CameraAnalytics, Event
from .config import Config
from .detector import CLASS_NAMES, PERSON
from .draw import annotate
from .tracker import LOW_CONFIDENCE
from .zmq_io import Frame

log = logging.getLogger("intrusion")


def build_message(camera: str, frame_id: str, timestamp, event: Event) -> dict:
    """The object_intrusion message. `timestamp` is a timezone-aware datetime (local time is printed)."""
    detections = []
    for d in event.detections:
        item = {
            "confidence": round(d["confidence"], 2),
            "event_type": event.event_type,
            "class_id": d["class_id"],
            "class_name": CLASS_NAMES[d["class_id"]],
            "bbox": dict(zip(("x1", "y1", "x2", "y2"), (round(v, 1) for v in d["box"]))),
        }
        if "track_id" in d:
            item["track_id"], item["dwell_seconds"] = d["track_id"], d["dwell_seconds"]
        detections.append(item)
    people = sum(d["class_id"] == PERSON for d in event.detections)
    return {
        "frame_info": {
            "camera_id": camera,
            "frame_id": frame_id,
            "timestamp": timestamp.astimezone().strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "payload_type": "object_intrusion",
        "classwise_object_count": {"people_count": people, "animal_count": len(detections) - people},
        "detections": detections,
    }


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)


def run(cfg: Config, base_dir: Path = Path("."), detector=None, frames: Optional[Iterable[Frame]] = None,
        publisher=None, stop: Optional[threading.Event] = None, install_signals: bool = False) -> dict:
    """Process frames until the source ends or `stop` is set. Returns counters.

    `detector`, `frames` and `publisher` can be injected (tests); otherwise they come from the config.
    """
    stop = stop or threading.Event()
    if install_signals:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())  # finish the current frame, then clean up

    if detector is None:
        from .detector import Detector  # imported late: torch is slow to import

        # one model pass serves all events, so it runs at the lowest confidence any of them needs
        lowest = min(e.confidence for c in cfg.cameras for e in c.events.values())
        if any(c.person_loitering for c in cfg.cameras):
            lowest = min(lowest, LOW_CONFIDENCE)
        detector = Detector(cfg.model, base_dir, lowest)
    cameras = {c.id: CameraAnalytics(cfg, c) for c in cfg.cameras}
    source = None
    if frames is None:
        from .zmq_io import ZmqSource

        source = frames = ZmqSource(cfg.input, list(cameras), cfg.processing.max_fps, stop)
    if publisher is None:
        from .zmq_io import Publisher

        publisher = Publisher(cfg.output.endpoint, cfg.output.topic)

    out_dir = Path(cfg.output.dir)
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    log_fh = None
    if cfg.output.log_messages:
        out_dir.mkdir(parents=True, exist_ok=True)
        log_fh = open(out_dir / "messages.jsonl", "a", encoding="utf-8")
    save_images = cfg.output.save_annotated == "events"

    summary = {"frames": 0, "published": 0, "skipped_old": 0}
    last_stats = time.monotonic()
    try:
        for frame in frames:
            if stop.is_set():
                break
            cam = cameras.get(frame.camera)
            if cam is None:
                continue
            if cam.is_old(frame.t):
                summary["skipped_old"] += 1  # duplicate or out-of-order timestamp
                continue
            h, w = frame.image.shape[:2]
            started = time.perf_counter()
            detections = detector.detect(frame.image)
            events = cam.update(frame.t, detections, w, h)
            summary["frames"] += 1
            log.debug("%s %s: %d detections, in ROI %s, %.0f ms", frame.camera, frame.frame_id, len(detections),
                      {n: len(v) for n, v in cam.current.items()}, (time.perf_counter() - started) * 1000)

            for event in events:
                message = build_message(frame.camera, frame.frame_id, frame.timestamp, event)
                publisher.publish(message)
                summary["published"] += 1
                log.info("%s %s: %d object(s)", frame.camera, event.name, len(event.detections))
                if log_fh:
                    log_fh.write(json.dumps(message, separators=(",", ":")) + "\n")
                    log_fh.flush()
                if save_images:
                    title = f"{frame.camera}  {frame.timestamp:%Y-%m-%d %H:%M:%S}  {event.name}"
                    img = annotate(frame.image, cam.rois, cam.current, title)
                    d = out_dir / "annotated" / _safe(frame.camera)
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{frame.timestamp:%Y%m%d_%H%M%S}_{event.name}.jpg"), img,
                                [cv2.IMWRITE_JPEG_QUALITY, cfg.output.jpeg_quality])

            if source is not None and time.monotonic() - last_stats > 60:
                last_stats = time.monotonic()
                log.info("input stats: %s", source.stats)
    finally:
        stop.set()
        if log_fh:
            log_fh.close()
        publisher.close()
        if source is not None:
            source.close()
    log.info("done: %(frames)d frames processed, %(published)d messages published", summary)
    return summary
