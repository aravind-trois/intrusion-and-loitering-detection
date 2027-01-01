import json
import threading
import time

import cv2
import numpy as np
import pytest

zmq = pytest.importorskip("zmq")

from intrusion.config import InputCfg, OutputCfg  # noqa: E402
from intrusion.zmq_io import Publisher, ZmqSource  # noqa: E402


def jpeg(value=100):
    return cv2.imencode(".jpg", np.full((48, 64, 3), value, np.uint8))[1].tobytes()


def send(sock, cam, ms, data=None, topic=None):
    data = data or jpeg()
    sock.send_multipart([(topic or f"mdm_irm/{cam}/stream").encode(), f"{cam}_{ms}".encode(), str(ms).encode(),
                         str(len(data)).encode(), data, b"{}"])


@pytest.fixture
def feed(tmp_path):
    ctx = zmq.Context()
    ep = f"ipc://{tmp_path}/in.sock"
    pub = ctx.socket(zmq.PUB)
    pub.bind(ep)
    sources = []

    def make(cams, max_fps=1000, stop=None):
        src = ZmqSource(InputCfg(endpoint=ep), cams, max_fps=max_fps, stop=stop, ctx=ctx)
        sources.append(src)
        time.sleep(0.3)  # slow joiner: let the subscription reach the publisher
        return src

    yield pub, make
    for src in sources:  # always close, or ctx.term() below would block forever after a failed assert
        src.close()
    pub.close(linger=0)
    ctx.term()


def read(source, n, timeout=5):
    got, done = [], threading.Event()

    def run():
        for f in source:
            got.append(f)
            if len(got) >= n:
                break
        done.set()

    threading.Thread(target=run, daemon=True).start()
    done.wait(timeout)
    return got


def test_only_configured_cameras_and_frame_fields(feed):
    pub, make = feed
    src = make(["cam32"])
    for cam in ("Cam11", "cam32", "cam28", "cam32"):
        send(pub, cam, 1798529205196)
        time.sleep(0.01)
    frames = read(src, 1)
    assert [f.camera for f in frames] == ["cam32"]  # exact id match; Cam11/cam28 skipped
    assert src.stats["replaced"] == 1  # nobody was consuming yet: the second cam32 frame replaced the first
    f = frames[0]
    assert f.frame_id == "cam32_1798529205196" and f.t == pytest.approx(1798529205.196)
    assert f.image.shape == (48, 64, 3)
    assert f.timestamp.strftime("%Y-%m-%dT%H:%M:%S") == __import__("datetime").datetime.fromtimestamp(
        1798529205.196).strftime("%Y-%m-%dT%H:%M:%S")
    assert src.stats["other_cameras"] == 2


def test_per_camera_rate_limit(feed):
    pub, make = feed
    src = make(["a", "b"], max_fps=2.0)  # one frame per 0.5 s per camera
    for i in range(10):  # a burst of 10 frames from each camera within a few ms
        send(pub, "a", 1000 + i)
        send(pub, "b", 2000 + i)
    time.sleep(0.3)
    frames = read(src, 2)
    assert sorted(f.camera for f in frames) == ["a", "b"]  # one each, the rest were rate limited
    assert src.stats["rate_limited"] == 18


def test_slow_consumer_gets_only_the_newest_frame(feed):
    pub, make = feed
    src = make(["a"])
    for i in range(1, 4):
        send(pub, "a", i)
        time.sleep(0.02)
    time.sleep(0.2)  # nobody is consuming yet
    frames = read(src, 1)
    assert frames[0].frame_id == "a_3" and src.stats["replaced"] == 2


def test_bad_messages_are_skipped_not_fatal(feed):
    pub, make = feed
    src = make(["a"])
    got = []
    threading.Thread(target=lambda: [got.append(f) for f in src], daemon=True).start()  # consume from the start
    for send_bad in (
        lambda: send(pub, "a", 1, data=b"not a jpeg"),
        lambda: pub.send_multipart([b"mdm_irm/a/stream", b"only", b"three"]),
        lambda: pub.send_multipart([b"mdm_irm/a/stream", b"id", b"notanumber", b"1", jpeg(), b"{}"]),
    ):
        send_bad()
        time.sleep(0.1)
    send(pub, "a", 2)
    deadline = time.time() + 3
    while not got and time.time() < deadline:
        time.sleep(0.02)
    assert [f.frame_id for f in got] == ["a_2"]
    assert src.stats["bad"] == 3


def test_stop_ends_iteration(feed):
    pub, make = feed
    stop = threading.Event()
    src = make(["a"], max_fps=10, stop=stop)
    t = threading.Thread(target=lambda: list(src), daemon=True)
    t.start()
    time.sleep(0.2)
    stop.set()
    t.join(3)
    assert not t.is_alive()


def test_publisher_sends_multipart(tmp_path):
    ctx = zmq.Context()
    ep = f"ipc://{tmp_path}/out.sock"
    pub = Publisher(ep, OutputCfg().topic, ctx)
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(ep)
    time.sleep(0.3)
    message = {"frame_info": {"camera_id": "cam_a", "frame_id": "cam_a_1798780927774"}}
    pub.publish(message)
    assert sub.poll(2000)
    topic, frame_id, timestamp, payload = sub.recv_multipart()
    assert topic == b"object_classification/cam_a/inference"
    assert (frame_id, timestamp) == (b"cam_a_1798780927774", b"1798780927774")
    assert json.loads(payload) == message
    sub.close(linger=0)
    pub.close()
    ctx.term()
