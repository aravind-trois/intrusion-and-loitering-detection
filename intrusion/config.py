"""Load and validate config.json.

Strict on purpose: an unknown key is an error (so a typo cannot silently do nothing), and
every value is range-checked with a message that names the key. Keys that start with "_" are
treated as comments and ignored, since JSON has no comment syntax.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional


class ConfigError(ValueError):
    """The config file is missing, not valid JSON, or has an invalid value."""


def _number(name: str, value: Any, lo: Optional[float] = None, hi: Optional[float] = None,
            integer: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (integer and value != int(value)):
        raise ValueError(f"{name} must be {'an integer' if integer else 'a number'}, got {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")


def _choice(name: str, value: Any, options: tuple) -> None:
    if value not in options:
        raise ValueError(f"{name} must be one of {list(options)}, got {value!r}")


@dataclass
class InputCfg:
    endpoint: str = "ipc:///tmp/mdm_irm.sock"  # ZeroMQ SUB socket the frames are read from (we connect)
    # Messages are multipart: topic, frame_id, timestamp (epoch ms), image_size, JPEG, radar.
    # The topic looks like "mdm_irm/cam32/stream"; what sits between prefix and suffix is the camera id.
    topic_prefix: str = "mdm_irm/"
    topic_suffix: str = "/stream"

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint, str) or "://" not in self.endpoint:
            raise ValueError(f"endpoint must look like ipc:///tmp/x.sock or tcp://host:port, got {self.endpoint!r}")
        if not isinstance(self.topic_prefix, str) or not isinstance(self.topic_suffix, str):
            raise ValueError("topic_prefix and topic_suffix must be strings")


@dataclass
class ProcessingCfg:
    # Upper limit on frames per second sent to the model, PER CAMERA. Frames above that are dropped
    # before they are decoded. Tracking (loitering) gets unreliable much below 3-5 fps.
    max_fps: float = 5.0

    def __post_init__(self) -> None:
        _number("max_fps", self.max_fps, lo=0.01)


@dataclass
class ModelCfg:
    weights: str = "weights/yolo26l.pt"  # downloaded on first run if missing
    device: str = "auto"  # auto | cpu | cuda | cuda:1 ...
    fp16: bool = True  # half precision on NVIDIA GPUs; ignored on cpu
    imgsz: int = 1280  # model input size (long side). Smaller is faster but misses far objects
    iou: float = 0.7  # only used by models that need NMS (YOLO26 does not by default)

    def __post_init__(self) -> None:
        if not isinstance(self.weights, str) or not self.weights:
            raise ValueError("weights must be a file path")
        if not re.fullmatch(r"auto|cpu|cuda(:\d+)?", str(self.device)):
            raise ValueError(f"device must be auto, cpu, cuda or cuda:N, got {self.device!r}")
        if not isinstance(self.fp16, bool):
            raise ValueError(f"fp16 must be true or false, got {self.fp16!r}")
        _number("imgsz", self.imgsz, lo=320, hi=4096, integer=True)
        _number("iou", self.iou, lo=0.05, hi=0.95)


@dataclass
class RoiCfg:
    name: str
    polygon: list  # [[x, y], ...] at least 3 points

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        ok = isinstance(self.polygon, list) and len(self.polygon) >= 3 and all(
            isinstance(p, (list, tuple)) and len(p) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p)
            for p in self.polygon
        )
        if not ok:
            raise ValueError("polygon must be a list of at least 3 [x, y] points")
        self.polygon = [(float(x), float(y)) for x, y in self.polygon]


@dataclass
class EventCfg:
    """Settings of one event type on one camera (global "events" defaults merged with the camera's)."""

    rois: list = field(default_factory=list)
    confidence: float = 0.5  # minimum detection confidence
    report_interval_s: float = 10.0  # while the event lasts, repeat the message every N seconds
    clear_s: float = 3.0  # the event is over after nothing has been in the ROI this long

    def __post_init__(self) -> None:
        if not isinstance(self.rois, list) or not self.rois:
            raise ValueError("rois must be a non-empty list")
        self.rois = [_build(RoiCfg, r, f"rois[{i}]") for i, r in enumerate(self.rois)]
        names = [r.name for r in self.rois]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate ROI names in {names}")
        _number("confidence", self.confidence, lo=0.05, hi=0.99)
        _number("report_interval_s", self.report_interval_s, lo=0.1)
        _number("clear_s", self.clear_s, lo=0)


@dataclass
class LoiteringCfg(EventCfg):
    confidence: float = 0.4
    report_interval_s: float = 30.0
    min_duration_s: float = 30.0  # a person must stay in the ROI this long to be loitering
    grace_s: float = 3.0  # missed detections / short steps outside up to this long do not reset the timer

    def __post_init__(self) -> None:
        super().__post_init__()
        _number("min_duration_s", self.min_duration_s, lo=0)
        _number("grace_s", self.grace_s, lo=0)


EVENT_TYPES = {"person_intrusion": EventCfg, "animal_intrusion": EventCfg, "person_loitering": LoiteringCfg}


@dataclass
class OutputCfg:
    endpoint: str = "ipc:///tmp/object_intrusion.sock"  # ZeroMQ PUB socket (we bind, consumers connect)
    topic: str = "object_classification/{camera_id}/inference"  # first part of every message
    dir: str = "output"  # messages.jsonl and annotated/ go here
    log_messages: bool = False  # true: append every published message to <dir>/messages.jsonl
    save_annotated: str = "none"  # none | events (a picture for every published message)
    jpeg_quality: int = 90

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint, str) or "://" not in self.endpoint:
            raise ValueError(f"endpoint must look like ipc:///tmp/x.sock or tcp://*:port, got {self.endpoint!r}")
        if not isinstance(self.topic, str) or "{camera_id}" not in self.topic:
            raise ValueError(f"topic must be a string containing {{camera_id}}, got {self.topic!r}")
        try:
            self.topic.format(camera_id="x")
        except (KeyError, IndexError, ValueError):
            raise ValueError(f"topic may only use the {{camera_id}} placeholder, got {self.topic!r}") from None
        if not isinstance(self.log_messages, bool):
            raise ValueError(f"log_messages must be true or false, got {self.log_messages!r}")
        _choice("save_annotated", self.save_annotated, ("none", "events"))
        _number("jpeg_quality", self.jpeg_quality, lo=1, hi=100, integer=True)


@dataclass
class CameraCfg:
    id: str  # exactly as it appears in the topic, e.g. "cam32"
    person_intrusion: Optional[EventCfg] = None  # None = this event is off for the camera
    animal_intrusion: Optional[EventCfg] = None
    person_loitering: Optional[LoiteringCfg] = None

    @property
    def events(self) -> dict:
        return {n: getattr(self, n) for n in EVENT_TYPES if getattr(self, n) is not None}


@dataclass
class Config:
    input: InputCfg = field(default_factory=InputCfg)
    cameras: list = field(default_factory=list)  # only these cameras are processed, the rest are ignored
    coordinates: str = "pixel"  # pixel | normalized (ROI points are 0..1 of width/height)
    processing: ProcessingCfg = field(default_factory=ProcessingCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    output: OutputCfg = field(default_factory=OutputCfg)


def _build(cls, data: Any, where: str):
    """Instantiate a section dataclass from a JSON object, rejecting unknown keys."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected an object, got {type(data).__name__}")
    data = {k: v for k, v in data.items() if not str(k).startswith("_")}
    allowed = [f.name for f in fields(cls)]
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}. Allowed: {allowed}")
    try:
        return cls(**data)
    except TypeError as exc:  # e.g. a required key is missing
        raise ConfigError(f"{where}: {exc}") from None
    except ValueError as exc:
        raise ConfigError(f"{where}: {exc}") from None


def _object(data: Any, where: str) -> dict:
    """A JSON object without its comment keys."""
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected an object, got {type(data).__name__}")
    return {k: v for k, v in data.items() if not str(k).startswith("_")}


def _camera(data: Any, defaults: dict, normalized: bool, where: str) -> CameraCfg:
    data = _object(data, where)
    cam_id = data.get("id")
    if not isinstance(cam_id, str) or not cam_id:
        raise ConfigError(f"{where}: id must be a non-empty string")
    where = f"cameras[{cam_id}]"
    unknown = sorted(set(data) - {"id", *EVENT_TYPES})
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}. Allowed: {['id', *EVENT_TYPES]}")
    events = {}
    for name, cls in EVENT_TYPES.items():
        if data.get(name) is None:
            continue
        section = f"{where}.{name}"
        events[name] = ev = _build(cls, {**defaults[name], **_object(data[name], section)}, section)
        if normalized and any(not 0.0 <= v <= 1.0 for r in ev.rois for p in r.polygon for v in p):
            raise ConfigError(f"{section}: coordinates are 'normalized' so every x and y must be between 0 and 1")
    if not events:
        raise ConfigError(f"{where}: enable at least one of {list(EVENT_TYPES)}")
    return CameraCfg(cam_id, **events)


def parse_config(data: Any) -> Config:
    if not isinstance(data, dict):
        raise ConfigError("config must be a JSON object")
    data = _object(data, "config")
    top = [f.name for f in fields(Config)] + ["events"]
    unknown = sorted(set(data) - set(top))
    if unknown:
        raise ConfigError(f"unknown top-level key(s) {unknown}. Allowed: {top}")

    coordinates = data.get("coordinates", "pixel")
    if coordinates not in ("normalized", "pixel"):
        raise ConfigError(f"coordinates: must be 'normalized' or 'pixel', got {coordinates!r}")

    raw_events = _object(data.get("events"), "events")
    unknown = sorted(set(raw_events) - set(EVENT_TYPES))
    if unknown:
        raise ConfigError(f"events: unknown key(s) {unknown}. Allowed: {list(EVENT_TYPES)}")
    defaults = {}
    for name, cls in EVENT_TYPES.items():
        defaults[name] = _object(raw_events.get(name), f"events.{name}")
        allowed = [f.name for f in fields(cls) if f.name != "rois"]
        unknown = sorted(set(defaults[name]) - set(allowed))
        if unknown:
            raise ConfigError(f"events.{name}: unknown key(s) {unknown}. Allowed: {allowed}")

    raw_cams = data.get("cameras", [])
    if not isinstance(raw_cams, list):
        raise ConfigError("cameras: expected a list")
    cameras = [_camera(c, defaults, coordinates == "normalized", f"cameras[{i}]") for i, c in enumerate(raw_cams)]
    ids = [c.id for c in cameras]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ConfigError(f"cameras: duplicate ids {dupes}")

    return Config(
        input=_build(InputCfg, data.get("input"), "input"),
        cameras=cameras,
        coordinates=coordinates,
        processing=_build(ProcessingCfg, data.get("processing"), "processing"),
        model=_build(ModelCfg, data.get("model"), "model"),
        output=_build(OutputCfg, data.get("output"), "output"),
    )


def load_config(path: str | Path) -> Config:
    path = Path(path).expanduser()
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: not valid JSON ({exc})") from None
    return parse_config(data)
