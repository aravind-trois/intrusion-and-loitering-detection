#!/usr/bin/env python3
"""Test helper: publish the images of a folder in the same multipart format as the real feed.

  python scripts/replay_folder.py                  # data/frames, every camera in config.json, 5 fps
  python scripts/replay_folder.py other_dir --camera cam32 --fps 2 --loops 1

Binds the PUB socket itself (the real feed's publisher does that) and loops over the images until
Ctrl-C. Only use it when the real publisher is NOT running on the same endpoint (stop it first).
"""
import argparse
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import zmq


def natural(p: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", p.name)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT / "data" / "frames",
                    help="folder with .jpg files (default: data/frames)")
    ap.add_argument("--camera", action="append",
                    help="camera id, repeat for several (default: all cameras listed in config.json)")
    ap.add_argument("--config", type=Path, default=ROOT / "config.json")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--endpoint", default="ipc:///tmp/mdm_irm.sock")
    ap.add_argument("--loops", type=int, default=0, help="0 = forever")
    ap.add_argument("--wait", type=float, default=1.0, help="seconds to wait for subscribers to connect")
    args = ap.parse_args()

    if not args.camera:
        args.camera = [c["id"] for c in json.loads(args.config.read_text()).get("cameras", [])]
        if not args.camera:
            raise SystemExit("no cameras: pass --camera or list cameras in config.json")
    if not args.folder.is_dir():
        raise SystemExit(f"folder not found: {args.folder}")
    files = sorted((p for p in args.folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}), key=natural)
    if not files:
        raise SystemExit(f"no jpg files in {args.folder}")
    jpegs = [f.read_bytes() for f in files]
    sock = zmq.Context().socket(zmq.PUB)
    sock.bind(args.endpoint)
    time.sleep(args.wait)
    print(f"publishing {len(files)} image(s) from {args.folder} as {args.camera} on {args.endpoint} at {args.fps} fps "
          "(Ctrl-C to stop)")
    n, loop = 0, 0
    try:
        while args.loops == 0 or loop < args.loops:
            for data in jpegs:
                ms = int(time.time() * 1000)
                for cam in args.camera:
                    sock.send_multipart([f"mdm_irm/{cam}/stream".encode(), f"{cam}_{ms}".encode(), str(ms).encode(),
                                         str(len(data)).encode(), data, b"{}"])
                n += 1
                time.sleep(1.0 / args.fps)
            loop += 1
    except KeyboardInterrupt:
        pass
    print(f"sent {n} frames per camera")


if __name__ == "__main__":
    main()
