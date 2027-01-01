from datetime import datetime

import numpy as np

from intrusion.analytics import CameraAnalytics, LoiterTimers, Reporter
from intrusion.app import build_message, run
from intrusion.config import parse_config
from intrusion.zmq_io import Frame

LEFT = [{"name": "l", "polygon": [[0, 0], [99, 0], [99, 199], [0, 199]]}]
RIGHT = [{"name": "r", "polygon": [[100, 0], [199, 0], [199, 199], [100, 199]]}]
BASE_MS = 1798529205196


def box(x, cls=0, conf=0.9, y=50):
    return [x - 10, y, x + 10, y + 100, conf, cls]


def dets(*rows):
    return np.array(rows, np.float32).reshape(-1, 6)


def camera(**events):
    return {"id": "cam1", **events}


class FakeDetector:
    def __init__(self, script):
        self.script, self.calls = script, 0

    def detect(self, image):
        out = self.script(self.calls)
        self.calls += 1
        return out


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, m):
        self.messages.append(m)

    def close(self):
        pass


def frames(n, dt=1.0, cam="cam1"):
    out = []
    for i in range(n):
        ms = BASE_MS + int(i * dt * 1000)
        out.append(Frame(cam, f"{cam}_{ms}", ms / 1000, datetime.fromtimestamp(ms / 1000).astimezone(),
                         np.zeros((200, 200, 3), np.uint8)))
    return out


def test_reporter_start_interval_and_clear():
    r = Reporter(interval_s=10, clear_s=3)
    sent = [t for t in range(40) if r.update(t, t < 25 or t == 27 or t >= 35)]
    # 27 is within clear_s of 24 (same event, next report not due); 35 is a new event
    assert sent == [0, 10, 20, 35]


def test_loiter_timer_grace():
    timers = LoiterTimers(min_duration_s=10, grace_s=3)
    for t in (0, 2, 4, 6, 9):
        assert timers.update(t, [1]) == {}
    assert timers.update(11, [1]) == {1: 11}  # short gaps kept the timer
    assert timers.update(20, []) == {}  # seen to be away longer than grace
    assert timers.update(21, [1]) == {}  # so it starts again


def test_events_use_their_own_roi_and_classes():
    cfg = parse_config({"cameras": [camera(person_intrusion={"rois": LEFT}, animal_intrusion={"rois": RIGHT})]})
    cam = CameraAnalytics(cfg, cfg.cameras[0])
    events = cam.update(0, dets(box(50), box(150), box(50, 16), box(150, 19), box(160, 20), box(40, conf=0.3)), 200, 200)
    assert [(e.name, [d["class_id"] for d in e.detections]) for e in events] == [
        ("person_intrusion", [0]), ("animal_intrusion", [19, 20])]


def test_feet_decide_whether_inside():
    low = [{"name": "floor", "polygon": [[0, 140], [199, 140], [199, 199], [0, 199]]}]
    cfg = parse_config({"cameras": [camera(person_intrusion={"rois": low})]})
    cam = CameraAnalytics(cfg, cfg.cameras[0])
    assert cam.update(0, dets(box(50, y=10)), 200, 200) == []  # feet at y=110
    assert len(cam.update(1, dets(box(50, y=60)), 200, 200)) == 1  # feet at y=160


def test_message_format():
    cfg = parse_config({"cameras": [camera(animal_intrusion={"rois": LEFT})]})
    event = CameraAnalytics(cfg, cfg.cameras[0]).update(0, dets(box(50, 16, conf=0.954)), 200, 200)[0]
    ts = datetime.fromtimestamp(BASE_MS / 1000).astimezone()
    assert build_message("cam1", "cam1_1", ts, event) == {
        "frame_info": {"camera_id": "cam1", "frame_id": "cam1_1", "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S")},
        "payload_type": "object_intrusion",
        "classwise_object_count": {"people_count": 0, "animal_count": 1},
        "detections": [{"confidence": 0.95, "event_type": "INTRUSION", "class_id": 16, "class_name": "dog",
                        "bbox": {"x1": 40.0, "y1": 50.0, "x2": 60.0, "y2": 150.0}}],
    }


def test_loitering_end_to_end_with_bytetrack(tmp_path):
    cfg = parse_config({
        "cameras": [camera(person_loitering={"rois": LEFT, "min_duration_s": 5, "report_interval_s": 4})],
        "processing": {"max_fps": 1}, "output": {"dir": str(tmp_path), "save_annotated": "events"},
    })
    pub = FakePublisher()

    def script(i):  # one person, missed in frame 3
        return dets() if i == 3 else dets(box(50 + i % 2))

    run(cfg, detector=FakeDetector(script), frames=frames(12), publisher=pub)
    assert [m["detections"][0]["dwell_seconds"] for m in pub.messages] == [5.0, 9.0]
    assert {m["detections"][0]["track_id"] for m in pub.messages} == {1}
    assert pub.messages[0]["detections"][0]["event_type"] == "LOITERING"
    assert pub.messages[0]["classwise_object_count"] == {"people_count": 1, "animal_count": 0}
    assert list((tmp_path / "annotated" / "cam1").iterdir())


def test_stream_gap_restarts_loiter_timer():
    cfg = parse_config({"cameras": [camera(person_loitering={"rois": LEFT, "min_duration_s": 3})]})
    cam = CameraAnalytics(cfg, cfg.cameras[0])
    assert all(not cam.update(t, dets(box(50)), 200, 200) for t in (0, 1, 2))
    assert all(not cam.update(t, dets(box(50)), 200, 200) for t in (100, 101, 102))
    assert cam.update(103, dets(box(50)), 200, 200)


def test_old_frames_skipped_and_unlisted_cameras_ignored():
    cfg = parse_config({"cameras": [camera(person_intrusion={"rois": LEFT})]})
    fs = frames(3)
    fs = [fs[0], fs[2], fs[1], fs[2], *frames(2, cam="other")]
    summary = run(cfg, detector=FakeDetector(lambda i: dets(box(50))), frames=fs, publisher=FakePublisher())
    assert summary == {"frames": 2, "published": 1, "skipped_old": 2}


def test_slow_frames_do_not_restart_events_or_timers():
    cfg = parse_config({"cameras": [camera(
        person_intrusion={"rois": LEFT, "report_interval_s": 20, "clear_s": 3},
        person_loitering={"rois": LEFT, "min_duration_s": 10, "report_interval_s": 100, "grace_s": 3})]})
    cam = CameraAnalytics(cfg, cfg.cameras[0])
    sent = [(t, e.event_type) for t in range(0, 25, 4) for e in cam.update(t, dets(box(50)), 200, 200)]
    assert sent == [(0, "INTRUSION"), (12, "LOITERING"), (20, "INTRUSION")]
