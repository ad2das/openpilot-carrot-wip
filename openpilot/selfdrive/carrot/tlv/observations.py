"""Bounded, recorder-only account of the evidence behind an inference.

A Probe is valid until the next frame. Only History's primitive snapshots may
cross the writer queue. There is no feedback from either into signal selection.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

from openpilot.selfdrive.carrot.tlv import tracker

MAX_FRAMES = 32
EXTRA_IMAGES = 2
IMAGE_WINDOW_S = 10.0
LARGER_HEIGHT_PX = 12
MAX_IDS = 32
MAX_GAPS = 16


class Interruptions:
  """Coalesce consecutive status ticks, independently of JPEG admission."""
  def __init__(self):
    self.active: tuple | None = None
    self.finished: deque[tuple] = deque(maxlen=MAX_GAPS)
    self.lost = 0

  def tick(self, now, tag):
    if self.active and self.active[2:] != tag:
      if len(self.finished) == MAX_GAPS:
        self.lost += 1
      self.finished.append(self.active)
      self.active = None
    if tag is not None:
      self.active = (self.active[0] if self.active else now, now, *tag)

  def committed(self):
    self.finished.clear()
    self.lost = 0


@dataclass
class Probe:
  now: float
  index: int
  detect: bool
  stopped: bool
  left: bool
  previous_id: int
  epoch: int = 0
  refinements: dict = field(default_factory=dict)
  votes: list = field(default_factory=list)
  twins: set = field(default_factory=set)
  boards: set = field(default_factory=set)
  board_scores: dict = field(default_factory=dict)  # track id -> score of the picture (board_net.py)
  board_ms: float | None = None   # time that the board network took in this frame
  lookalikes: dict = field(default_factory=dict)  # track id -> class before the picture check
  comparison: tuple | None = None
  confirmed_id: int = -1
  selection: tuple | None = None
  vetoed_id: int = -1
  competitors: list | None = None
  publication: dict | None = None


def _geometry(track, odo, width, path_x, path_y, now, ahead_x):
  d = tracker.track_distance_m(track, odo)
  offset = tracker.lateral_offset_m(track.cx, width, track.focal_px, d, ahead_x)
  item = {"id": int(track.track_id), "distance_m": round(float(d), 2),
          "path_error_m": round(float(abs(offset - tracker.path_lateral_m(d, path_x, path_y))), 2),
          "box": list(map(float, track.box)), "support": int(track.det_support(now))}
  if track.votes:
    t, cls, p = track.votes[-1]
    item.update(cls=int(cls), p=round(float(p), 5), vote_t=float(t))
  return item


def _blocked(probe: Probe) -> dict | None:
  # Only called after publication. The real selector found no relevant
  # confirmation but did choose a live near candidate. Use exactly its same
  # path, odometry and arrow rules to identify a suppressed far confirmation.
  if probe.selection is None:
    return None
  near, confirmed, width, path_x, path_y, odo, ahead_x = probe.selection
  far = tracker.select_relevant(confirmed, probe.index, image_width=width, path_x=path_x, path_y=path_y,
                                left_intent=probe.left, odo=odo, ahead_x=ahead_x, min_distance_m=tracker.RELEVANT_MAX_DISTANCE_M,
                                max_distance_m=tracker.RELEVANT_FAR_MAX_DISTANCE_M)
  if far is None or tracker.track_distance_m(near, odo) > tracker.RELEVANT_MAX_DISTANCE_M:
    return None
  return {"near": _geometry(near, odo, width, path_x, path_y, probe.now, ahead_x),
          "far": _geometry(far[0], odo, width, path_x, path_y, probe.now, ahead_x),
          "far_confirmed_cls": int(far[1]), "far_confidence": round(float(far[2]), 5)}


def _looked_red(vote) -> bool:
  """Red to the classifier, also when the picture check called it something else: those need a photo too."""
  return vote["accepted"] and (vote["cls"] in tracker.RED_FAMILY or "read_as" in vote)


class History:
  def __init__(self):
    self.frames: deque[dict] = deque(maxlen=MAX_FRAMES)
    self.extra: deque[float] = deque(maxlen=EXTRA_IMAGES)
    self._red: dict[int, tuple[int, bool]] = {}
    self._pending: dict[int, tuple[float, str]] = {}
    self._attempts: dict[int, int] = {}
    self._pair_attempt = -1
    self._last_index = -1
    self._last_time = -math.inf
    self._epoch: int | None = None
    self._pair: tuple[int, int] | None = None
    self._pair_pending = False
    self.lost = 0
    self.errors = 0

  def interrupt(self):
    # A storage pause can span reboots of the tracker. Keep the image rate
    # limiter, but never append pre-pause records to a different session.
    self.lost += len(self.frames)
    self.frames.clear()
    self._red.clear()
    self._pending.clear()
    self._attempts.clear()
    self._pair_attempt = -1
    self._epoch = self._pair = None
    self._pair_pending = False

  def _request(self, tid: int, height: float) -> str | None:
    count, large = self._red.get(tid, (0, False))
    grew = height >= LARGER_HEIGHT_PX and not large
    if not count and len(self._red) >= MAX_IDS:
      drop = next(iter(self._red))
      del self._red[drop]
      self._pending.pop(drop, None)
      self._attempts.pop(drop, None)
    self._red[tid] = (min(2, count + 1), large or grew)
    return "first" if not count else "second" if count == 1 else "larger" if grew else None

  def observe(self, probe: Probe, *, frame_id, tracks, geom, selected, state, strict, exposure, skipped, dropped, checks=None) -> dict:
    # Reused numeric IDs after a reset must not consume a new track's slots.
    epoch = self._epoch != probe.epoch or probe.index <= self._last_index or probe.now <= self._last_time
    if epoch:
      self._red.clear()
      self._pending.clear()
      self._attempts.clear()
      self._pair_attempt = -1
      self._pair = None
      self._pair_pending = False
      self._epoch = probe.epoch
    self._last_index, self._last_time = probe.index, probe.now
    self._red = {t.track_id: self._red[t.track_id] for t in tracks if t.track_id in self._red}
    self._attempts = {tid: i for tid, i in self._attempts.items() if tid in self._red}
    self._pending = {tid: req for tid, req in self._pending.items()
                     if tid in self._red and probe.now - req[0] < tracker.CLASSIFIER_RED_CONFIRM_WINDOW_S}
    row = {"frame": int(frame_id), "t": float(probe.now), "step": int(probe.index),
           "detect": bool(probe.detect), "left": bool(probe.left), "stopped": bool(probe.stopped),
           "prev": int(probe.previous_id), "selected": int(selected), "confirmed": int(probe.confirmed_id),
           "state": int(state), "strict": bool(strict), "view": [int(geom.x0), int(geom.y0), int(geom.scale)],
           "skipped": int(skipped), "dropped": int(dropped), "jpeg": False, "votes": []}
    row["epoch"] = int(probe.epoch)
    if epoch:
      row["reset"] = True
    if probe.publication is not None:
      row["published"] = probe.publication
    if probe.vetoed_id >= 0:
      row["resume_veto"] = int(probe.vetoed_id)
    if probe.competitors:
      row["other_confirmations"] = [(int(t.track_id), int(cls), round(float(conf), 5))
                                    for t, cls, conf in probe.competitors if t.track_id != selected][:4]
    if exposure is not None and math.isfinite(exposure):
      row["capture"] = float(exposure)
    blocked = _blocked(probe)
    if blocked:
      row["blocked"] = blocked
      pair = (blocked["near"]["id"], blocked["far"]["id"])
      if pair != self._pair:
        row["new_block"] = True
        self._pair_attempt = -1
        self._pair_pending = True
      elif self._pair_pending:
        row["retry_block"] = True
      self._pair = pair
    else:
      self._pair = None
      self._pair_pending = False
    if probe.board_ms is not None:
      row["board_ms"] = round(probe.board_ms, 2)
    if probe.comparison:
      tid, box, cls, prob, other, alt, alt_prob = probe.comparison
      row["comparison"] = {"id": int(tid), "match": list(map(float, box)), "cls": int(cls), "p": round(float(prob), 5),
                           "original": list(map(float, other)), "alt": int(alt), "alt_p": round(float(alt_prob), 5)}
    for track, box, cls, p, source, accepted in probe.votes:
      tid = int(track.track_id)
      vote = {"id": tid, "cls": int(cls), "p": round(float(p), 5), "box": list(map(float, box)),
              "source": source, "accepted": accepted}
      if tid in probe.twins:
        vote["twin"] = True
      if tid in probe.boards:
        vote["board"] = True
      if tid in probe.board_scores:
        vote["board_score"] = round(probe.board_scores[tid], 3)
      if tid in probe.lookalikes:
        vote["read_as"] = int(probe.lookalikes[tid])
      if track.red_confirmed_s is not None:
        vote["red_t"] = float(track.red_confirmed_s)
        vote["hops"] = int(track.red_hops)
      if track.inherit_pending_since is not None:
        vote["pending"] = float(track.inherit_pending_since)
      if track.green_confirmed_s is not None:
        vote["green_t"] = float(track.green_confirmed_s)
      if tid in probe.refinements:
        pred, moved = probe.refinements[tid]
        vote["predicted"] = list(map(float, pred))
        vote["matched"] = list(map(float, moved))
      if _looked_red(vote):
        # Bind native RGB results before JPEG sampling. An explicit null
        # means checked with no hit. Absence means there is no exact match.
        if checks and tid in checks:
          t, rect, colour, audit = checks[tid]
          if probe.now == t and cls == colour and tuple(rect) == tuple(box):
            vote["pattern"] = audit["pattern"] if audit else None
            if audit:
              vote["red"] = bool(audit["red"])
              vote["shadow_red"] = bool(audit["shadow_red"])
              vote["marked_votes"] = sum(marked for _, _, _, marked in audit["votes"])
        height = (box[3] - box[1]) / geom.scale
        request = self._request(tid, height)
        if request:
          vote["request"] = request
          self._pending[tid] = (probe.now, request)
        elif tid in self._pending:
          when, kind = self._pending[tid]
          if kind != "larger" or height >= LARGER_HEIGHT_PX:
            vote["retry"] = kind
            vote["since"] = when
      elif accepted:
        # A new picture must support the same observation on its own.
        self._pending.pop(tid, None)
        self._attempts.pop(tid, None)
        if cls in tracker.GREEN_FAMILY and track.green_confirmed_s is not None:
          self._red.pop(tid, None)
      row["votes"].append(vote)
    if len(self.frames) == MAX_FRAMES:
      self.lost += 1
    self.frames.append(row)
    return row

  def wants_image(self, row, now, *, spare=True, busy=False):
    if not (row.get("new_block") or row.get("retry_block") or any("request" in v or "retry" in v for v in row["votes"])):
      return False
    # A classify-only exposure may have just a few rows converted to RGB.
    # Do not turn it into a full-frame colour conversion for an optional photo.
    if not row["detect"]:
      row["deferred"] = "partial"
    elif not spare:
      row["deferred"] = "budget"
    elif busy:
      row["deferred"] = "writer"
    elif len(self.extra) == EXTRA_IMAGES and now - self.extra[0] < IMAGE_WINDOW_S:
      row["deferred"] = "limit"
    else:
      return True
    return False

  def snapshot(self, current):
    # No row in the queue is ever edited, even if an offer fails.
    rows = [dict(r, jpeg=True) if r is current else r for r in self.frames]
    result = {"version": 1, "lost": self.lost, "errors": self.errors, "frames": rows}
    if current is not None:
      # t is inference start. The outer t_mono is sampled after publication.
      result["image"] = {k: current[k] for k in ("epoch", "step", "frame", "t")}
    return result

  def committed(self, now, extra, *, matched=True):
    if matched and self.frames:
      last = self.frames[-1]
      if "blocked" in last:
        self._pair_pending = False
        self._pair_attempt = last["step"]
      for vote in last["votes"]:
        if "request" in vote or "retry" in vote:
          if vote["id"] in self._red:
            self._attempts[vote["id"]] = last["step"]
          self._pending.pop(vote["id"], None)
    self.frames.clear()
    self.lost = self.errors = 0
    if extra:
      self.extra.append(now)

  def saved(self, row):
    """A later regular image supersedes a failed request only once written."""
    if self._epoch != row["epoch"] or not self._attempts:
      return
    for v in row["votes"]:
      tid = v["id"]
      if not (_looked_red(v) and tid in self._attempts):
        continue
      if self._attempts[tid] > row["step"]:
        continue
      if tid in self._pending:
        when, kind = self._pending[tid]
        if when > row["t"] or (kind == "larger" and (v["box"][3] - v["box"][1]) < LARGER_HEIGHT_PX * row["view"][2]):
          continue
        self._pending.pop(tid)
      self._attempts.pop(tid)

  def failed(self, row):
    """Only a newer picture of the same object supersedes a failed offer.

    Image attempts still cost CPU and count against the same rate limit.
    No old pixels or votes are used to justify the retry.
    """
    if self._epoch != row["epoch"] or row["step"] > self._last_index:
      return
    if self._last_time - row["t"] >= tracker.CLASSIFIER_RED_CONFIRM_WINDOW_S:
      return
    if "blocked" in row and self._pair_attempt == row["step"]:
      blocked = row["blocked"]
      if self._pair == (blocked["near"]["id"], blocked["far"]["id"]):
        self._pair_pending = True
    for vote in row["votes"]:
      tid = vote["id"]
      kind = vote.get("request", vote.get("retry"))
      if kind and self._attempts.get(tid) == row["step"] and tid not in self._pending:
        self._pending[tid] = (vote.get("since", row["t"]), kind)
