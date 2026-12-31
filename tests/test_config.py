import copy
from pathlib import Path

import pytest

from intrusion.config import ConfigError, load_config, parse_config

ROI = [{"name": "a", "polygon": [[0, 0], [10, 0], [10, 10]]}]
BASE = {"cameras": [{"id": "cam32", "person_intrusion": {"rois": ROI}}]}


def test_shipped_config_is_valid():
    cfg = load_config(Path(__file__).resolve().parent.parent / "config.json")
    assert set(cfg.cameras[0].events) == {"person_intrusion", "animal_intrusion", "person_loitering"}


def test_camera_overrides_global_defaults():
    data = copy.deepcopy(BASE)
    data["events"] = {"person_intrusion": {"report_interval_s": 20, "confidence": 0.6}}
    data["cameras"][0]["person_intrusion"]["report_interval_s"] = 5
    ev = parse_config(data).cameras[0].person_intrusion
    assert (ev.report_interval_s, ev.confidence) == (5, 0.6)


@pytest.mark.parametrize("change, message", [
    (lambda d: d["cameras"][0].pop("person_intrusion"), "enable at least one"),
    (lambda d: d["cameras"][0].update(person_loiter={}), "unknown key"),
    (lambda d: d["cameras"][0]["person_intrusion"].update(min_duration_s=3), "unknown key"),
    (lambda d: d["cameras"][0]["person_intrusion"].update(rois=[]), "non-empty"),
    (lambda d: d.update(events={"person_intrusion": {"rois": ROI}}), "unknown key"),
    (lambda d: d.update(coordinates="normalized"), "between 0 and 1"),
    (lambda d: d["cameras"].append(copy.deepcopy(d["cameras"][0])), "duplicate"),
])
def test_bad_configs_are_rejected(change, message):
    data = copy.deepcopy(BASE)
    change(data)
    with pytest.raises(ConfigError, match=message):
        parse_config(data)
