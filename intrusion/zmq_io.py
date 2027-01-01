"""ZeroMQ input (SUB, many cameras on one socket) and output (PUB, multipart messages).

Input messages are multipart: topic, frame_id, timestamp (epoch ms), image_size, JPEG, radar.
The receiving thread does almost nothing per message: it looks at the topic, drops frames of
cameras that are not configured, applies the per-camera max_fps, and keeps only the NEWEST
pending frame of each camera. The JPEG is decoded later, in the processing loop, and only for
frames that will actually be used. A slow model therefore never builds up a queue or latency.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator, Optional

import cv2
import numpy as np
import zmq

from .config import InputCfg

log = logging.getLogger("intrusion")


@dataclass
class Frame:
    camera: str
    frame_id: str
    t: float  # camera time in seconds (epoch)
    timestamp: datetime  # same instant as local time, timezone-aware
    image: np.ndarray  # BGR uint8


class ZmqSource:
    def __init__(self, cfg: InputCfg, cameras: list[str], max_fps: float,
                 stop: Optional[threading.Event] = None, ctx: Optional[zmq.Context] = None):
        self.cfg = cfg
        self.cameras = set(cameras)
        self.interval = 1.0 / max_fps
        self.stop = stop or threading.Event()
        self.ctx = ctx or zmq.Context.instance()
        self._sock = self.ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVHWM, 1000)
        self._sock.connect(cfg.endpoint)
        self._cond = threading.Condition()
        self._pending: dict[str, list] = {}  # camera -> newest raw message
        self._order: deque = deque()  # cameras with a pending message, oldest first (fair round robin)
        self._last_taken: dict[str, float] = {}
        self.stats = {"received": 0, "other_cameras": 0, "rate_limited": 0, "replaced": 0, "bad": 0, "decoded": 0}
        self._thread = threading.Thread(target=self._receive, daemon=True, name="zmq-recv")
        self._thread.start()
        log.info("listening on %s for cameras %s (max %.3g fps each)", cfg.endpoint, sorted(self.cameras),
                 max_fps)

    def _camera_of(self, topic: str) -> Optional[str]:
        p, s = self.cfg.topic_prefix, self.cfg.topic_suffix
        if topic.startswith(p) and topic.endswith(s) and len(topic) > len(p) + len(s):
            return topic[len(p):len(topic) - len(s)]
        return None

    def _receive(self) -> None:
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        st = self.stats
        while not self.stop.is_set():
            if not poller.poll(200):
                continue
            try:
                parts = self._sock.recv_multipart()
            except zmq.ZMQError:
                continue
            st["received"] += 1
            if len(parts) < 5:
                st["bad"] += 1
                continue
            cam = self._camera_of(parts[0].decode("utf-8", "replace"))
            if cam not in self.cameras:
                st["other_cameras"] += 1
                continue
            now = time.monotonic()
            if now - self._last_taken.get(cam, -1e9) < self.interval:
                st["rate_limited"] += 1
                continue
            self._last_taken[cam] = now
            with self._cond:
                if cam in self._pending:
                    st["replaced"] += 1  # the consumer has not got to the previous one: drop it
                else:
                    self._order.append(cam)
                self._pending[cam] = parts
                self._cond.notify()
        with self._cond:
            self._cond.notify_all()

    def __iter__(self) -> Iterator[Frame]:
        try:
            while not self.stop.is_set():
                with self._cond:
                    if not self._order:
                        self._cond.wait(0.5)
                        continue
                    cam = self._order.popleft()
                    parts = self._pending.pop(cam)
                frame = self._decode(cam, parts)
                if frame is not None:
                    yield frame
        finally:
            self.close()

    def _decode(self, cam: str, parts: list) -> Optional[Frame]:
        try:
            frame_id = parts[1].decode("utf-8")
            ms = int(parts[2].decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self.stats["bad"] += 1
            log.warning("%s: unreadable frame_id/timestamp, frame skipped", cam)
            return None
        image = cv2.imdecode(np.frombuffer(parts[4], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.stats["bad"] += 1
            log.warning("%s: JPEG decode failed (frame %s), frame skipped", cam, frame_id)
            return None
        self.stats["decoded"] += 1
        return Frame(cam, frame_id, ms / 1000.0, datetime.fromtimestamp(ms / 1000.0).astimezone(), image)

    def close(self) -> None:
        self.stop.set()
        self._thread.join(timeout=2)
        self._sock.close(linger=0)


class Publisher:
    """PUB socket we bind; consumers connect with SUB.

    Every message is multipart: topic, frame_id, timestamp (epoch ms), JSON payload.
    """

    def __init__(self, endpoint: str, topic: str, ctx: Optional[zmq.Context] = None):
        self.topic = topic
        self.ctx = ctx or zmq.Context.instance()
        self._sock = self.ctx.socket(zmq.PUB)
        self._sock.setsockopt(zmq.SNDHWM, 1000)
        self._sock.bind(endpoint)
        log.info("publishing on %s", endpoint)

    def publish(self, message: dict) -> None:
        frame_id = message["frame_info"]["frame_id"]  # cam1_1798780927774
        camera_id, timestamp = message["frame_info"]["camera_id"], frame_id.rsplit("_", 1)[-1]
        self._sock.send_multipart([
            self.topic.format(camera_id=camera_id).encode("utf-8"),
            frame_id.encode("utf-8"),
            timestamp.encode("utf-8"),
            json.dumps(message, separators=(",", ":")).encode("utf-8"),
        ])

    def close(self) -> None:
        self._sock.close(linger=1000)  # give queued messages a second to leave
