#!/usr/bin/env python3
"""python run.py [-c config.json]   -- see README.md"""

import argparse
import logging
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO26 intrusion and loitering detection over ZeroMQ")
    ap.add_argument("-c", "--config", default="config.json", help="path to config.json (default: ./config.json)")
    ap.add_argument("--check", action="store_true", help="validate the config and exit")
    ap.add_argument("-v", "--verbose", action="store_true", help="log the counts of every processed frame")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    from intrusion.config import ConfigError, load_config

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if not cfg.cameras:
        print("config error: 'cameras' is empty; list the camera ids to process", file=sys.stderr)
        return 2
    if args.check:
        print(f"{args.config}: OK ({len(cfg.cameras)} camera(s): {', '.join(c.id for c in cfg.cameras)})",
              file=sys.stderr)
        return 0

    from intrusion.app import run
    from intrusion.detector import DetectorError

    # relative paths in config.json are relative to the repo folder, whatever the cwd is
    try:
        run(cfg, base_dir=Path(__file__).resolve().parent, install_signals=True)
    except (DetectorError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # zmq.ZMQError e.g. address in use / permission denied on the socket path
        if type(exc).__module__.startswith("zmq"):
            print(f"error: ZeroMQ: {exc} (check the endpoints in config.json and the socket file permissions)",
                  file=sys.stderr)
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
