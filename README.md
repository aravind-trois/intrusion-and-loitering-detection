# Object intrusion and loitering

Reads camera frames from a ZeroMQ socket, detects persons, dogs, cows and elephants with YOLO26-large,
and publishes a JSON message on another ZeroMQ socket for:

| Event | `event_type` | Fires when | Classes (COCO id) |
|---|---|---|---|
| Person intrusion | `INTRUSION` | a person is in the person ROI | person (0) |
| Animal intrusion | `INTRUSION` | an animal is in the animal ROI | dog (16), cow (19), elephant (20) |
| Person loitering | `LOITERING` | the same person has stayed in the loitering ROI for `min_duration_s` | person (0) |

```
ipc:///tmp/mdm_irm.sock (SUB) --> configured cameras only --> YOLO26l --> box bottom-centre inside ROI?
   --> ByteTrack + dwell timer (loitering) --> report interval --> ipc:///tmp/object_intrusion.sock (PUB)
```

> **Licence:** Ultralytics (code and YOLO26 weights) is AGPL-3.0, or their paid Enterprise licence.
> Check which applies before shipping this.

## 1. Setup (Linux, NVIDIA GPU)

```bash
python3 -m venv .venv && source .venv/bin/activate

# CUDA build of PyTorch first (pick the index matching your driver: https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```
`weights/yolo26l.pt` (about 50 MB) is downloaded on the first run. On an offline machine copy it there yourself.

## 2. Run

```bash
python scripts/snapshot.py cam32   # a live frame with the ROIs drawn: adjust the polygons in config.json
python run.py --check              # validate config.json
python run.py                      # -v logs every processed frame
```
Stop with Ctrl-C or SIGTERM. If the input publisher runs as root (as with your `show.py`), run this as root too.

**The ROIs in the shipped `config.json` are examples. Set your own before using the results.**

**Input** (SUB, we connect): multipart `topic, frame_id, timestamp, image_size, image, radar`. The topic
`mdm_irm/<camera>/stream` gives the camera id (case-sensitive). Other cameras are dropped without being decoded.

**Output** (PUB, we bind): one JSON object per message, no topic frame.

```json
{
  "frame_info": {"camera_id": "cam32", "frame_id": "cam32_1798529205196", "timestamp": "2026-12-29T12:56:45"},
  "payload_type": "object_intrusion",
  "classwise_object_count": {"people_count": 1, "animal_count": 0},
  "detections": [
    {"confidence": 0.95, "event_type": "LOITERING", "class_id": 0,
     "bbox": {"x1": 30.0, "y1": 160.0, "x2": 225.0, "y2": 410.0},
     "track_id": 7, "dwell_seconds": 34.2}
  ]
}
```
* One message per event type: person intrusion and animal intrusion are separate messages even though both
  say `INTRUSION` (tell them apart by `class_id`).
* Counts are the objects listed in that message. For loitering, only the people who are loitering are counted.
* `track_id` and `dwell_seconds` appear on loitering detections only. `bbox` is in frame pixels.
* `timestamp` is the input epoch in this machine's local time, as in the crowd counter.

### When messages are sent (per camera, per event type)
1. At once when something first appears in the ROI (loitering: when a person first reaches `min_duration_s`).
2. Every `report_interval_s` while it is still there.
3. Never for an empty ROI; there is no "ended" message.

The event is over after a processed frame shows the ROI empty and `clear_s` has passed since it was last
occupied. The next appearance is then reported at once. A new person or animal joining an event that is
already active (including a second loiterer) appears in the next interval message.

## 3. config.json

Keys starting with `_` are comments. Unknown keys or bad values stop the program with a message.

| Key | Default | Meaning |
|---|---|---|
| `input.endpoint` | `ipc:///tmp/mdm_irm.sock` | SUB socket to read from |
| `input.topic_prefix` / `topic_suffix` | `mdm_irm/` / `/stream` | the camera id is between them |
| `coordinates` | `pixel` | ROI points in `pixel`s, or `normalized` (0..1 of width/height) |
| `events.<type>` | | defaults for all cameras; any key except `rois` |
| `cameras[].id` | | camera id exactly as in the topic |
| `cameras[].<type>` | off | `person_intrusion`, `animal_intrusion`, `person_loitering`. Leave one out to disable it |
| `...rois` | required | list of `{"name", "polygon": [[x,y],...]}`; several ROIs act as one area |
| `...confidence` | 0.5 / 0.4 / 0.4 | minimum detection confidence (person, animal, loitering) |
| `...report_interval_s` | 10 / 10 / 30 | repeat interval |
| `...clear_s` | 3 | see above |
| `person_loitering.min_duration_s` | 30 | time in the ROI before it counts as loitering |
| `person_loitering.grace_s` | 3 | missed detections or stepping out up to this long keep the timer running |
| `processing.max_fps` | 5 | frames per second per camera sent to the model |
| `model.weights` | `weights/yolo26l.pt` | |
| `model.device` | `auto` | `auto`, `cpu`, `cuda`, `cuda:1` |
| `model.fp16` | `true` | half precision on the GPU |
| `model.imgsz` | 1280 | model input size; lower is faster but misses far objects |
| `output.endpoint` | `ipc:///tmp/object_intrusion.sock` | PUB socket |
| `output.dir` / `log_messages` | `output` / `false` | append messages to `messages.jsonl` |
| `output.save_annotated` / `jpeg_quality` | `none` / 90 | `events`: save a picture per message |

A camera entry can override any `events` value, for example:

```json
{"id": "cam28",
 "animal_intrusion": {"rois": [{"name": "track", "polygon": [[0,500],[1919,500],[1919,1079],[0,1079]]}],
                      "report_interval_s": 5, "confidence": 0.5}}
```

## 4. Tuning and limits

* **Load:** GPU time per frame x cameras x `max_fps` must stay under 1 s per second. Frames that cannot be
  processed in time are dropped (newest is kept), see the `input stats` log line. Lower `max_fps` or
  `imgsz` if `replaced` keeps growing. Below about 3 fps per camera, tracking of walking people gets unreliable.
* **Loitering depends on the tracker.** Long occlusion or people crossing can change a `track_id`, which
  restarts that person's timer. Raise `grace_s` if detections drop out often.
* A stream silent for more than 10 s (or `grace_s` if larger) resets identities and loitering timers.
* Intrusion fires on a single detection. If false alarms appear, raise `confidence` or tighten the ROI.
* Animals far from the camera or at night can be missed or misclassified (COCO-trained model); a cow seen
  as a horse or sheep is ignored.
* PUB/SUB: a consumer that is not connected at that moment misses the message.

## 5. Testing without the live feed

`python scripts/replay_folder.py <folder>` publishes JPEGs in the input format for every camera in
`config.json` (stop the real publisher first). `python scripts/show_output.py` prints the output.
`python -m pytest -q` runs the tests; no GPU and no model weights needed.
