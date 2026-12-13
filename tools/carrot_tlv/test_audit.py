"""Round trips use local synthetic frames, including real asynchronous writes."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import crops, observations, recorder, tracker
from . import audit as audit_module
from .audit import Audit, attached, load_rgb, model_box


def test_direct_script_from_outside_an_installed_checkout(tmp_path):
  index = tmp_path / "index.jsonl"
  index.write_text("{}\n", encoding="utf8")
  script = Path(audit_module.__file__).resolve()
  result = subprocess.run([sys.executable, "-I", str(script), str(index)], cwd=tmp_path, capture_output=True,
                          text=True, check=True, timeout=30)
  assert json.loads(result.stdout)["unobserved_records"] == 1


def _row(step, selected=1):
  return {"t": step / 10., "step": step, "frame": step * 2, "epoch": 1, "selected": selected, "state": 1,
          "confirmed": -1, "strict": False, "detect": True, "left": False, "stopped": True, "view": [10, 20, 2],
          "votes": [], "jpeg": False}


def _packet(*frames):
  current = frames[-1]
  image = {k: current[k] for k in ("step", "frame", "epoch", "t")}
  current["jpeg"] = True
  return {"file": "0000000.jpg", "frame_id": current["frame"], "t_mono": current["t"] + .02, "state": 1,
          "relevant_track_id": current["selected"], "frame_source": "packet",
          "geom": {"x0": 10, "y0": 20, "scale": 2, "model_w": 640, "model_h": 320},
          "observations": {"version": 1, "lost": 0, "errors": 0, "image": image, "frames": list(frames)}}


def test_recorder_to_offline_analysis(tmp_path):
  recorder_ = recorder.TlvRecorder(root=str(tmp_path), statvfs_fn=lambda _: type("Storage", (), {"f_bavail": 2**24, "f_frsize": 4096})())
  pix = np.zeros((1, 3, 320, 640), dtype=np.uint8)
  geo = crops.near_geometry(600., 1928, 1208, 2648.)
  box = crops.map_model_box_to_full((122, 110, 150, 123), geo)
  tr = tracker.Track(1, 0, 0, 0, .9, box, "near", 2648.)
  try:
    for step in range(4):
      now = 30. + .2 * step
      probe = observations.Probe(now, step, True, False, False, 1)
      probe.votes.append((tr, box, 0, .97, "detect", True))
      tr.votes.append((now, 0, .97))
      ok = recorder_.offer(pix, now=now + .011, probe=probe, frame_id=100 + step, view="near", raised=False, geom=geo,
                           horizon_y=600., calib_rpy=None, v_ego=10., a_ego=0., yaw_rate=0., steering_angle_deg=0.,
                           left_blinker=False, right_blinker=False, dets=[], tracks=[tr], relevant_track_id=1,
                           state=1, state_conf=.95, red_likely=False, red_vote_boxes={1: box})
      assert ok == (step in (0, 3))
      assert recorder_.wait_idle()
  finally:
    recorder_.close()
  index, = tmp_path.glob("*/index.jsonl")
  audit = Audit(scorer=lambda image, rect: {"result": "test"})
  received = list(audit.read(index))
  assert [r["step"] for r in received] == [0, 1, 2, 3]
  assert [r["frame"] for r in received if "file" in r] == [100, 103]
  assert [r["step"] for r in received if "offline" in r["votes"][0]] == [0, 3]
  assert received[0]["votes"][0]["model_box"] == [122, 110, 150, 123]
  assert audit.counts["red_votes"] == 4 and audit.counts["red_with_pixels"] == 2
  assert audit.counts["checked_on_device"] == 4 and audit.counts["paired_checks"] == 2
  assert not audit.counts["compression_disagreements"]
  assert not audit.counts["malformed_records"]


def test_no_link_from_previous_or_unidentified_exposure():
  a, b = _row(1), _row(2)
  packet = _packet(a, b)
  assert not attached(packet, a) and attached(packet, b)
  for k in ("step", "frame", "epoch", "t"):
    bogus = copy.deepcopy(packet)
    bogus["observations"]["image"][k] += 1
    assert not attached(bogus, bogus["observations"]["frames"][-1])
  for key, value in (("state", 2), ("relevant_track_id", 2), ("frame_id", 9), ("t_mono", 0)):
    assert not attached(dict(packet, **{key: value}), b)
  assert model_box([12., 22., 14., 24.], packet["geom"]) == [1., 1., 2., 2.]
  packet["geom"]["scale"] = 1
  assert not attached(packet, b)
  packet["geom"]["scale"] = 2
  a["jpeg"] = True
  assert not attached(packet, b)
  a["jpeg"] = False
  del packet["observations"]["image"]
  assert not attached(packet, b)


@pytest.mark.parametrize("gap", [False, True])
def test_stopped_switch_needs_continuity_and_shift_is_in_box_units(tmp_path, gap):
  a, b, c = _row(4), _row(5, 2), _row(6 if not gap else 7)
  b["votes"].append({"predicted": [0, 0, 20, 10], "matched": [10, 1, 30, 11], "accepted": False, "source": "stale"})
  audit = Audit()
  one, two, three = audit.process(tmp_path, _packet(a, b, c))
  assert "returning_ids" not in one
  assert two["votes"][0]["shift"] == [.5, .1]
  assert three.get("returning_ids") == (None if gap else [1, 2, 1])
  assert audit.counts["missing_images"] == 1 and audit.counts["unaccepted_votes"] == 1


def test_near_conflict_keeps_latest_and_confirmed_classes_separate(tmp_path):
  a, b, c = _row(20), _row(21), _row(22)
  a["blocked"] = {"near": {"id": 1, "cls": 7, "vote_t": .1}, "far": {"id": 2, "cls": 7}, "far_confirmed_cls": 0}
  b["blocked"] = dict(a["blocked"], near={"id": 1, "cls": 7, "vote_t": 2.})
  c["blocked"] = dict(b["blocked"], far_confirmed_cls=2)
  audit = Audit()
  events = list(audit.process(tmp_path, _packet(a, b, c)))
  assert events[0]["blocked"]["near_vote_age"] == pytest.approx(1.9)
  assert audit.counts["near_off_far_red_frames"] == 1
  assert audit.counts["conflict_runs"] == 1 and audit.counts["conflict_frames"] == 3


def test_no_fabricated_pixels_or_coverage_on_old_broken_or_lost_rows(tmp_path):
  meta = _packet(_row(2))
  meta["observations"]["lost"] = 3
  meta["write_loss"] = {"images": 1, "frames": 7, "gaps": 2}
  meta["interruptions"] = {"spans": [[.1, .2, "suspended", "thermal"]], "lost": 0}
  index = tmp_path / "index.jsonl"
  index.write_text('{}\n{"bad":NaN}\n' + json.dumps(meta) + '\n{"unfinished"', encoding="utf8")
  audit = Audit()
  gap, event = list(audit.read(index))
  assert gap["type"] == "interruption" and "file" not in event
  assert audit.counts["write_lost_frames"] == 7 and audit.counts["overflow_frames"] == 3
  assert audit.counts["malformed_records"] == 2 and audit.counts["unobserved_records"] == 1
  assert not audit.counts["linked_images"]
  for path in ("../0000001.jpg", str(Path.cwd()), "bad.jpg", None):
    assert load_rgb(tmp_path, path) is None


def test_incomplete_record_cannot_leak_its_first_inference_or_summary(tmp_path):
  record = _packet(_row(1), _row(2))
  record["interruptions"] = {"spans": [[0., 1., "suspended", "hot"]]}
  del record["observations"]["frames"][-1]["votes"]
  index = tmp_path / "index.jsonl"
  valid = dict(_packet(_row(3)), invalid_metadata=True)
  index.write_text(json.dumps(record) + '\n{"t":1e999}\n' + json.dumps(valid), encoding="utf8")
  audit = Audit()
  one, = audit.read(index)
  assert one["step"] == 3
  assert audit.counts["inferences"] == audit.counts["index_records"] == 1
  assert audit.counts["repaired_records"] == 1 and audit.counts["malformed_records"] == 2
  assert not audit.counts["interruptions"]


def test_bad_scorer_cannot_silently_hide_a_negative_example(tmp_path, monkeypatch):
  row = _row(1)
  row["votes"] = [{"box": [24, 24, 64, 44], "id": 1, "cls": 0, "source": "detect", "accepted": True}]
  index = tmp_path / "index.jsonl"
  index.write_text(json.dumps(_packet(row)), encoding="utf8")
  monkeypatch.setattr(audit_module, "load_rgb", lambda *_: np.zeros((320, 640, 3), np.uint8))

  def bad(*args):
    raise ValueError("bad model")

  audit = Audit(scorer=bad)
  with pytest.raises(RuntimeError, match="offline scorer failed"):
    list(audit.read(index))
  assert not audit.counts


@pytest.mark.parametrize("change", [
  "none", "switch", "missing", "suspended", "left", "off", "held_only", "green",
  "mid_green", "new_stop", "gap", "stale_hold", "lost_hold", "invalid_red", "off_before_green", "rearmed",
  "short_pause", "later_pause",
])
def test_times_only_a_continuously_selected_stopped_head(tmp_path, change):
  frames = [_row(i) for i in range(7)]
  for i, row in enumerate(frames):
    row["published"] = {"t": row["t"] + .027, "id": 1, "state": "red", "status": "running",
                        "released": i >= 5, "movement": "straight" if i >= 5 else "none", "go_after_red": False}
    row["votes"] = [{"id": 1, "box": [12, 32, 64, 54], "source": "detect", "accepted": True, "cls": 2 if i else 0}]
  if change == "switch":
    frames[4]["selected"] = frames[4]["published"]["id"] = 2
  elif change == "missing":
    frames[4].pop("published")
  elif change == "suspended":
    frames[4]["published"]["status"] = "suspended"
  elif change == "left":
    frames[4]["left"] = True
  elif change == "off":
    frames[2]["votes"][0]["cls"] = 7
  elif change == "held_only":
    for row in frames[5:]:
      row["published"]["movement"] = "none"
  elif change == "green":
    for row in frames[5:]:
      row["published"].update(state="green", released=False, movement="none", go_after_red=True)
  elif change == "mid_green":
    frames[0]["votes"][0]["cls"] = 2
  elif change == "new_stop":
    frames[0]["stopped"] = False
  elif change == "gap":
    frames[2]["reset"] = True
  elif change == "stale_hold":
    frames[0]["votes"] = []
  elif change == "lost_hold":
    frames[3]["published"]["state"] = "none"
  elif change == "invalid_red":
    frames[0]["votes"][0]["accepted"] = False
  elif change == "off_before_green":
    frames[0]["votes"][0]["cls"] = 7
  elif change == "rearmed":
    frames[1]["reset"] = True
    frames[2]["votes"][0]["cls"] = 0
  audit = Audit()
  if change in ("short_pause", "later_pause"):
    # The recorder bundles several independent inferences. A one-tick
    # suspension between them doesn't have an inference of its own.
    pause = .25 if change == "short_pause" else .55
    events = audit.process(tmp_path, _packet(*frames[:2]))
    tail = _packet(*frames[2:])
    tail["interruptions"] = {"spans": [[pause, pause, "suspended", "thermal"]], "lost": 0}
    events.extend(audit.process(tmp_path, tail))
  else:
    events = audit.process(tmp_path, _packet(*frames))
  spans = [e["green_to_publish_s"] for e in events if "green_to_publish_s" in e]
  assert spans == ({"none": [.427], "green": [.427], "off": [.227], "rearmed": [.227], "later_pause": [.427]}.get(change, []))
  assert audit.counts["stopped_green_intervals"] == len(spans)


def test_short_pause_between_inferences_in_one_packet(tmp_path):
  record = _packet(_row(4), _row(5, 2), _row(6))
  record["interruptions"] = {"spans": [[.48, .48, "suspended", "thermal"]], "lost": 0}
  audit = Audit()
  events = audit.process(tmp_path, record)
  assert "returning_ids" not in events[-1]
  assert audit.counts["discontinuities"] == 1
