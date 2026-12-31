#!/usr/bin/env python3
"""Test helper: print what the service publishes (like show.py for the input)."""
import json
import sys

import zmq

endpoint = sys.argv[1] if len(sys.argv) > 1 else "ipc:///tmp/object_intrusion.sock"
sock = zmq.Context().socket(zmq.SUB)
sock.setsockopt(zmq.SUBSCRIBE, b"")
sock.connect(endpoint)
while True:
    print(json.dumps(json.loads(sock.recv()), indent=2))
