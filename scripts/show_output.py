#!/usr/bin/env python3
import json
import sys

import zmq

NAMES = ["topic", "frame_id", "timestamp", "payload"]
endpoint = sys.argv[1] if len(sys.argv) > 1 else "ipc:///tmp/object_classification.sock"
sock = zmq.Context().socket(zmq.SUB)
sock.setsockopt(zmq.SUBSCRIBE, b"")
sock.connect(endpoint)
while True:
    parts = sock.recv_multipart()
    print("-" * 40)
    print(f"parts received: {len(parts)}")
    for name, part in zip(NAMES, parts):
        if name == "payload":
            print(f"{name}: {json.dumps(json.loads(part), indent=2)}")
        else:
            print(f"{name}: {part.decode('utf-8', 'replace')}")