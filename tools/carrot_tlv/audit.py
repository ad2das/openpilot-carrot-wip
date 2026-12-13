"""Inspect a recorder index offline. Never borrow pixels across frames or tracks."""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import sys

import cv2

if __name__ == "__main__" and not __package__:
  # Support a direct script invocation from a checkout without installing it.
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
  __package__ = "tools.carrot_tlv"

from openpilot.selfdrive.carrot.tlv import signs, tracker

from .vehicle_lamps import vehicle_lamps


def _invalid(value):
  raise ValueError(f"invalid number {value}")


def _finite(value):
  number = float(value)
  return number if math.isfinite(number) else _invalid(value)


def attached(meta, row):
  """Require the exact producer link, geometry and JPEG owner.

  t_mono is taken after publication. Inferring ownership from nearest time
  would attach previous votes (including deferred requests) to later images.
  """
  try:
    obs = meta["observations"]
    view = meta["geom"]
    stamp = obs["image"]
    return (obs["version"] == 1 and row["jpeg"] is True and obs["frames"][-1] is row
            and sum(f["jpeg"] is True for f in obs["frames"]) == 1
            and all(row[key] == stamp[key] for key in ("step", "frame", "epoch", "t"))
            and row["frame"] == meta["frame_id"] and row["selected"] == meta["relevant_track_id"]
            and row["state"] == meta["state"] and row["view"] == [view["x0"], view["y0"], view["scale"]]
            and view["scale"] in (1, 2) and view["model_w"] == 640 and view["model_h"] == 320
            and math.isfinite(meta["t_mono"]) and 0 <= row["t"] <= meta["t_mono"])
  except (KeyError, TypeError, IndexError, ValueError):
    return False


def load_rgb(root, name):
  if not isinstance(name, str) or not name.endswith(".jpg") or not name[:-4].isdigit():
    return None
  path = (root / name).resolve()
  if path.parent != root.resolve() or not path.is_file():
    return None
  bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
  if bgr is None or bgr.shape != (320, 640, 3):
    return None
  return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def model_box(box, geom):
  return [(float(v) - geom[axis]) / geom["scale"] for v, axis in zip(box, ("x0", "y0", "x0", "y0"), strict=True)]


def movement(pred, match):
  w, h = pred[2] - pred[0], pred[3] - pred[1]
  if w <= 0 or h <= 0:
    return None
  return [round(((match[j] - pred[j]) + (match[j + 2] - pred[j + 2])) / (2 * d), 4) for j, d in enumerate((w, h))]


class Audit:
  def __init__(self, *, scorer=None):
    self.counts = Counter()
    self.scorer = scorer
    self.sequence = deque(maxlen=3)
    self._break()

  def _break(self):
    self.sequence.clear()
    self.last = self.block = None
    self.held = self.first_green = None

  def _publication(self, row, event):
    """Measure a vision interval, never infer a vehicle start from the lamp."""
    pub = row.get("published")
    if pub is not None:
      if pub["id"] != row["selected"] or not math.isfinite(pub["t"]) or pub["t"] < row["t"]:
        raise ValueError("publication is not associated with this inference")
      event["published"] = pub
      self.counts["publications"] += 1
    if not pub or pub["status"] != "running" or row["left"] or not row["stopped"] or row["selected"] < 0:
      self.held = self.first_green = None
      return
    tid = row["selected"]
    if self.held != tid:
      self.held = self.first_green = None
    allowed = pub["movement"] == "straight" or pub["go_after_red"]
    # A published hold can outlive its red evidence. After a gap or a
    # moving-to-stopped transition, a partial run of greens is left-censored.
    # Only an accepted red vote on this head can establish a fresh baseline.
    saw_red = False
    for v in row["votes"]:
      if v["id"] == tid and v["accepted"]:
        saw_red = v["cls"] in tracker.RED_FAMILY
        if v["cls"] not in tracker.GREEN_FAMILY:
          self.first_green = None
        elif self.held is not None and self.first_green is None:
          self.first_green = row["t"]
    if allowed:
      if self.held is not None and self.first_green is not None:
        event["green_to_publish_s"] = round(pub["t"] - self.first_green, 6)
        self.counts["stopped_green_intervals"] += 1
      self.held = self.first_green = None
    elif pub["state"] not in ("red", "redLeft", "green", "greenLeft"):
      self.held = self.first_green = None
    elif saw_red and pub["state"] in ("red", "redLeft") and not pub["released"]:
      self.held = tid

  def _continuity(self, row, event, gaps):
    prev = self.last
    if prev is not None and (row.get("reset") or row["epoch"] != prev["epoch"]
                             or row["step"] != prev["step"] + 1 or row["t"] <= prev["t"]
                             or row["t"] - prev["t"] > tracker.GREEN_CONFIRM_WINDOW_S
                             or any(start <= row["t"] and end >= prev["t"] for start, end in gaps)):
      self._break()
      self.counts["discontinuities"] += 1
    self.last = row
    blocked = row.get("blocked")
    if blocked:
      pair = (blocked["near"]["id"], blocked["far"]["id"])
      self.counts["conflict_frames"] += 1
      if pair != self.block:
        self.counts["conflict_runs"] += 1
      self.block = pair
      # An OFF observation can be stale. Retain its age and the alternative's
      # confirmed class separately from its latest colour.
      near = blocked["near"]
      age = row["t"] - near["vote_t"] if "vote_t" in near else None
      event["blocked"] = dict(blocked, near_vote_age=age)
      if (near.get("cls") == tracker.LampClass.OFF and blocked["far_confirmed_cls"] in tracker.RED_FAMILY
          and age is not None and 0 <= age < tracker.CLASSIFIER_RED_CONFIRM_WINDOW_S):
        self.counts["near_off_far_red_frames"] += 1
    else:
      self.block = None

    tid = row["selected"]
    if not row["stopped"] or row["left"] or tid < 0:
      self.sequence.clear()
    else:
      if not self.sequence or tid != self.sequence[-1][0]:
        self.sequence.append((tid, row["t"]))
        if len(self.sequence) == 3 and tid == self.sequence[0][0] and row["t"] - self.sequence[0][1] <= tracker.GREEN_CONFIRM_WINDOW_S:
          event["returning_ids"] = [int(v[0]) for v in self.sequence]
          self.counts["stopped_returns"] += 1
      else:
        self.sequence[-1] = (tid, row["t"])

  def process(self, root, meta):
    """Commit a whole index record or none of it, including the counters."""
    previous = self.counts.copy()
    try:
      return list(self._events(root, meta))
    except Exception:
      self.counts = previous
      self._break()
      raise

  def _events(self, root, meta):
    counts = self.counts
    counts["index_records"] += 1
    if meta.get("invalid_metadata"):
      counts["repaired_records"] += 1
      self._break()
    loss = meta.get("write_loss", {})
    for name in ("images", "frames", "gaps"):
      counts["write_lost_" + name] += int(loss.get(name, 0))
    spans = meta.get("interruptions", {})
    counts["gaps_lost"] += int(spans.get("lost", 0))
    gaps = []
    for start, end, status, reason in spans.get("spans", []):
      if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
        raise ValueError("invalid interruption interval")
      gaps.append((start, end))
      counts["interruptions"] += 1
      yield {"type": "interruption", "from": start, "last": end, "status": status, "reason": reason}
    obs = meta.get("observations")
    if not obs or obs.get("version") != 1:
      counts["unobserved_records"] += 1
      self._break()
      return
    counts["overflow_frames"] += obs["lost"]
    counts["observation_errors"] += obs["errors"]
    # A suspension can be shorter than an inference step and occur in
    # the middle of a packet. Cut at that time, not at the JPEG boundary.
    if loss or obs["lost"] or obs["errors"] or spans.get("lost"):
      self._break()
    for row in obs["frames"]:
      counts["inferences"] += 1
      image = None
      event = {"type": "inference", **{k: row[k] for k in ("t", "step", "epoch", "frame", "selected", "confirmed", "state",
                                                           "view", "detect", "stopped", "left", "strict")}}
      event.update({k: row[k] for k in ("capture", "comparison", "resume_veto", "other_confirmations", "reset", "deferred",
                                         "skipped", "dropped", "new_block", "retry_block") if k in row})
      self._continuity(row, event, gaps)
      self._publication(row, event)
      if "deferred" in row:
        counts["deferred_" + row["deferred"]] += 1
      if "comparison" in row:
        counts["stopped_comparisons"] += 1
      if row["jpeg"]:
        if attached(meta, row):
          image = load_rgb(root, meta["file"])
          if image is None:
            counts["missing_images"] += 1
          else:
            event["file"] = meta["file"]
            event["frame_source"] = meta.get("frame_source", "unknown")
            counts["linked_images"] += 1
        else:
          counts["invalid_links"] += 1
      votes = []
      for v in row["votes"]:
        counts["votes"] += 1
        vote = dict(v)
        if "predicted" in v and "matched" in v:
          vote["shift"] = movement(v["predicted"], v["matched"])
        if not v["accepted"]:
          counts["unaccepted_votes"] += 1
        elif v["cls"] in tracker.RED_FAMILY:
          counts["red_votes"] += 1
          if "pattern" in v:
            counts["checked_on_device"] += 1
            if v["pattern"]:
              counts["device_" + v["pattern"]] += 1
              counts["selected_device_hits"] += int(v["id"] == row["selected"])
            if v.get("red") and not v.get("shadow_red"):
              counts["changed_confirmation_votes"] += 1
              counts["changed_votes_with_multiple_marks"] += int(v["marked_votes"] >= 2)
          if image is not None:
            counts["red_with_pixels"] += 1
            vote["model_box"] = model_box(v["box"], meta["geom"])
            vote["jpeg_pattern"] = signs.sign_pattern(image, v["box"], meta["geom"])
            if "pattern" in v:
              counts["paired_checks"] += 1
              counts["compression_disagreements"] += int(vote["jpeg_pattern"] != v["pattern"])
            if vote["jpeg_pattern"]:
              counts["patterns_" + vote["jpeg_pattern"]] += 1
            # Supporting boxes exist only in this saved image. Keep them
            # out of the device-pattern and counterfactual vote counts.
            rear = vehicle_lamps(image, vote["model_box"])
            if rear is not None:
              vote["vehicle_lamps"] = rear
              counts["vehicle_lamp_candidates"] += 1
              counts["selected_vehicle_lamp_candidates"] += int(v["id"] == row["selected"])
            if self.scorer is not None:
              try:
                vote["offline"] = self.scorer(image, vote["model_box"])
              except Exception as exc:
                raise RuntimeError("offline scorer failed") from exc
        if v["source"] == "original" and v["accepted"]:
          counts["stopped_corrections"] += 1
        if "request" in v or "retry" in v:
          counts["requests" if "request" in v else "retries"] += 1
          counts["pictured_requests"] += int(image is not None)
        votes.append(vote)
      event["votes"] = votes
      yield event

  def read(self, path):
    self._break()
    with path.open(encoding="utf-8-sig") as index:
      for line in index:
        try:
          meta = json.loads(line, parse_constant=_invalid, parse_float=_finite)
          yield from self.process(path.parent, meta)
        except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError):
          self._break()
          self.counts["malformed_records"] += 1


def run(index, output, *, scorer=None):
  audit = Audit(scorer=scorer)
  events = audit.read(index)
  if output:
    with output.open("x", encoding="utf8") as dest:
      for event in events:
        print(json.dumps(event, separators=(",", ":"), allow_nan=False), file=dest)
  else:
    for _ in events:
      pass
  print(json.dumps(dict(audit.counts), indent=2, allow_nan=False))


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("index", type=Path, help="one session's index.jsonl")
  ap.add_argument("--events", type=Path, help="save a new local JSONL without copying images")
  args = ap.parse_args()
  run(args.index, args.events)


if __name__ == "__main__":
  main()
