#!/usr/bin/env python3
"""Save one frame of a camera with its configured ROIs drawn on it, to set up the polygons.

  python scripts/snapshot.py cam32                  # from the live feed -> snapshot_cam32.jpg
  python scripts/snapshot.py cam32 -o /tmp/a.jpg
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import zmq

from intrusion.analytics import RoiSet
from intrusion.config import load_config
from intrusion.draw import annotate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("camera")
    ap.add_argument("-c", "--config", default=ROOT / "config.json")
    ap.add_argument("-o", "--output")
    ap.add_argument("--timeout", type=float, default=15.0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    topic = f"{cfg.input.topic_prefix}{args.camera}{cfg.input.topic_suffix}".encode()
    sock = zmq.Context().socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, topic)
    sock.connect(cfg.input.endpoint)
    if not sock.poll(int(args.timeout * 1000)):
        raise SystemExit(f"no frame on topic {topic.decode()} within {args.timeout:g} s")
    image = cv2.imdecode(np.frombuffer(sock.recv_multipart()[4], np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("the frame is not a readable JPEG")
    h, w = image.shape[:2]
    rois = {}
    for cam in cfg.cameras:
        if cam.id == args.camera:
            for name, event in cam.events.items():
                rois[name] = RoiSet(event, cfg.coordinates == "normalized", name)
                rois[name].prepare(w, h)
    out = args.output or f"snapshot_{args.camera}.jpg"
    cv2.imwrite(out, annotate(image, rois, {}, f"{args.camera}  {w}x{h}"))
    print(f"wrote {out} ({w}x{h})")


if __name__ == "__main__":
    main()
