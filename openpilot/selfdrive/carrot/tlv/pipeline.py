"""Allocation-free per-frame pipeline for the carrot TLV detector.

crop -> CPU-only backend -> decoder -> full-frame mapping -> tracker -> signal
state machine. Holds only preallocated buffers (crops.FramePreprocessor) and
long-lived tracker/machine state, so it is usable directly by tlvd, the PC
allocation test and the PC soak runner.

The caller must copy the ROI out of the VisionIPC buffer with prepare() and may
then release the frame (the budget forbids holding it across inference).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from statistics import median

import numpy as np

from openpilot.selfdrive.carrot.tlv import beacons, crops, lookalikes, observations, refine, tracker

# CONTRACT.md "High-speed approach" view scheduling thresholds (km/h).
FAR_RATE_V_KPH = 50.0
NEAR_RATE_V_KPH = 20.0
STANDSTILL_V_KPH = 5.0
MAX_CLASSIFY_TRACKS = crops.MAX_LAMP_CROPS
# W153: at standstill the camera does not move, so the ego-motion predicted box
# equals the stored box and the W134 Addendum C "verified on this frame" rule
# cannot protect against drift that does not exist. After a red->green change
# the lit spot moves inside the housing, so the NCC refine fails and the track
# gets no vote until the next detector match (~1 s). This lets the relevant
# track vote on its LAST-VERIFIED box instead.
#
# The vote is recorded ONLY when it is green-family at high confidence. Any
# other class is discarded: a stale-box red/OFF vote would count as "a
# red-family vote newer than run_start" and break the W150b sticky release,
# which would DELAY starts versus today. Discarding it also makes a passing
# vehicle (which can only produce a non-green class) harmless.
STANDSTILL_BOX_KEEP_S = 3.0
STANDSTILL_BOX_MIN_S = 0.5
STANDSTILL_BOX_VOTE_PROB = 0.80
# At a stop the template can follow the lit spot from left to right inside
# a fixed housing. Check the last detector position on the SAME image.
STOPPED_MATCH_MAX_KPH = 0.3
STOPPED_MATCH_MAX_AGE_S = 0.3
STOPPED_MATCH_MIN_PROB = 0.95
OWN_RED_MAX_KPH = 15.0
# In a left-turn lane a light that is known keeps its place this far to the sides: its box moves by some decimetres.
OWN_RED_DRIFT_M = {"max_lateral_m": 6.0, "max_right_m": 9.0}
CHANGING_MAX_S = 3.0          # after the last confirmed red
# W134 Addendum C: the real-frame device CPU estimate for 4 refines (~12.9 ms)
# exceeds the 12 ms budget, so refine only the 2 relevance-first tracks.
REFINE_TRACKS_2 = True

# W139c red continuity: while the machine state stays red/redLeft, a strong red
# vote on the current relevant track can keep the red alive for up to this long
# after the last CONFIRMED red/published 1/5 (the fast classifier votes on the
# new relevant track faster than the state machine re-confirms it, e.g. after a
# relevance switch). It never creates red from none and never blocks a
# green/yellow/left transition (the machine still receives those).
RED_SUSTAIN_MAX_S = 10.0

# Signals often hang in pairs on one bar and change together. At a stop the sure green of the other head may
# vouch for a followed head that is green too, but not sure enough to end the red on its own.
VOUCHED_GREEN_PROB = 0.6
PAIR_SYNC_S = 0.35     # both red until the same look, two looks apart at most
PAIR_MAX_DY = 1.5      # in lamp heights
PAIR_MAX_DX = 10.0
PAIR_MAX_SIZE = 1.4

YELLOW_HEAD_LOOKS = 3
YELLOW_MIN_GREEN_PROB = 0.6
YELLOW_VOTE_MAX_AGE_S = 0.4
YELLOW_PRIOR_GREEN_S = 2.0
YELLOW_GREEN_SCALE_S = 3.0
YELLOW_BEHIND_GREEN_S = 2.0
YELLOW_PEER_MIN_RATIO = 0.8
YELLOW_EARLY_MAX_S = 4.0

# The heads hang over the lanes going straight: 4.2 to 6.5 m to the right of a car waiting to turn left (12-14 13:38,
# 12-21 12:25, 12-29 20:11), outside the 4 m either side of the path that count otherwise. The red that stopped the car
# was lost there, and the arrow that ends it was never seen. Stopped by a red, such a car goes on with a red head on the
# right. It never takes up a head that already shows something else: that can be the next crossing.
LEFT_TURN_LATERAL_M = 8.0
LEFT_TURN_AHEAD_M = 0.5     # a head straight ahead counts, too (12-30 10:10: 0.2 m to the left)
LEFT_TURN_MAX_M = 55.0      # 28 to 47 m when first in line
LEFT_TURN_RED_S = 10.0      # since a red was last followed (12-21 12:24: 5.0 s)
LEFT_TURN_FARTHER_M = 15.0  # than that red: the far heads of the same crossing (12-21 12:24: 32, then 42 m)
LEFT_TURN_BAR_M = 10.0      # heads on one bar
LEFT_CUE_FARTHER_M = 5.0    # after a start beside the path: only that light again
LEFT_TURN_MAX_KPH = 20.0    # from the stop until the car is under way

# Warning lamp pairs (beacons.py) and message boards are only looked for on a straight approach. In a
# turn the picture shows every lamp twice (seen at 0.23 rad/s). Below 20 km/h the
# car may be stopping for this very light. While the state is red nothing may lift
# it: another light's green could take its place at once.
TWIN_MIN_V_MPS = 20.0 / 3.6
TWIN_MAX_YAW_RPS = 0.05
# Signs and amber lights (lookalikes.py) are told apart at the same speeds, also in turns.
# A sign climbs out of the picture before it is passed; what it was is remembered this long.
SIGN_MEMORY_S = 1.5
# Below this the network holds nothing back: a missed red would cost more there than a wrong one.
JUDGE_MIN_V_MPS = 30. / 3.6
JUDGE_FAST_MPS = 50. / 3.6    # from here on a red waits until its pictures speak for a signal
LOOK_S = .48  # the picture network looks at a red light twice at once and then every half second
MIN_ELEVATION = .006   # a light nearer to the horizon says nothing about its distance

# Flat-road tail-light gate (user decision: every road is assumed FLAT). On flat
# ground anything whose whole box lies below the calibrated horizon is closer to
# the camera than the road plane at that image row, so it cannot be a traffic
# light (>= 4.5 m up); car tail lights always are below it. The 0.25 deg margin
# keeps boxes that merely touch the horizon.
TAIL_GATE_MARGIN_DEG = 0.25

# WCV4: the crop follows the model path. On a curve the lamp that decides the
# signal leaves the centred crop while the detector still has to see it, so aim
# each view's crop at where modelV2 says the road is at that view's look-ahead
# distance. Two limits: the relevant track's predicted box stays inside the crop
# (the keep rule only ever limits the shift, it can never move the crop away from
# the centred position on its own), and a straight/stale/empty path, standstill or
# the raised standstill view leaves the crop exactly where it was.
# Look-ahead FAR 50 / NEAR 30 m: WCV3 grid (25 cells) gave identical gains; tie-break = shorter look.
PATH_SHIFT_LOOK_M = {"far": 50.0, "near": 30.0}
PATH_SHIFT_MIN_M = 20.0
PATH_SHIFT_KEEP_MARGIN_PX = 16


def path_shift_px(view: str, path_x, path_y, focal_px: float) -> float:
  """Horizontal crop shift (px) that puts the path at this view's look-ahead.

  Positive is right. 0.0 when the path is missing/has fewer than two points,
  ends nearer than PATH_SHIFT_MIN_M (nothing out there to aim at) or is not
  finite.
  """
  xs = np.asarray(path_x, dtype=float).reshape(-1)
  ys = np.asarray(path_y, dtype=float).reshape(-1)
  if xs.size < 2 or ys.size < 2:
    return 0.0
  d = min(PATH_SHIFT_LOOK_M[view], float(xs[-1]))
  if not math.isfinite(d) or d < PATH_SHIFT_MIN_M:
    return 0.0
  lateral = float(tracker.path_lateral_m(d, xs, ys))
  if not math.isfinite(lateral):
    return 0.0
  return float(focal_px) * lateral / d


def shift_geometry(geom: crops.ViewGeometry, shift_px: float, width: int,
                   keep_box: tuple[float, float, float, float] | None = None) -> crops.ViewGeometry:
  """`geom` moved by shift_px, clamped into the frame and around keep_box.

  keep_box (full-frame x1, y1, x2, y2) can only limit the movement: it never
  pushes the crop past the requested position.
  """
  target = float(geom.x0) + float(shift_px)
  if keep_box is not None:
    lo = float(keep_box[2]) + PATH_SHIFT_KEEP_MARGIN_PX - geom.w
    hi = float(keep_box[0]) - PATH_SHIFT_KEEP_MARGIN_PX
    if lo <= hi:
      target = min(max(target, lo), hi)
  # The keep rule may only shorten the move, never reverse or extend it.
  target = min(max(target, min(float(geom.x0), float(geom.x0) + float(shift_px))),
               max(float(geom.x0), float(geom.x0) + float(shift_px)))
  x0 = crops._clamp_even(int(round(target)), 0, width - geom.w)
  return geom if x0 == geom.x0 else replace(geom, x0=x0)


class ViewScheduler:
  """Speed-aware FAR/NEAR pattern (CONTRACT.md High-speed approach).

  v >= 50: FAR on 3 of 4 inferences; v < 20: NEAR on 3 of 4; standstill
  (v < 5): NEAR every inference (the crop itself is raised, see geometry());
  otherwise the historical 1:1 alternation.
  """

  def __init__(self) -> None:
    self._frame = 0

  def next_view(self, v_ego_kph: float) -> str:
    idx = self._frame % 4
    self._frame += 1
    if v_ego_kph >= FAR_RATE_V_KPH:
      return "near" if idx == 3 else "far"
    if v_ego_kph < NEAR_RATE_V_KPH:
      if v_ego_kph < STANDSTILL_V_KPH:
        return "near"
      return "far" if idx == 3 else "near"
    return "far" if idx % 2 == 0 else "near"


def _softmax_rows_into(out: np.ndarray, logits) -> None:
  """Row softmax of `logits` (n, 8) into the preallocated `out`."""
  out[...] = logits
  out -= out.max(axis=1, keepdims=True)
  np.exp(out, out=out)
  out /= out.sum(axis=1, keepdims=True)


# A lamp vote may only be GREEN/GREEN_LEFT when the green family holds at least this
# probability mass; otherwise the vote falls back to the best non-green class.
# W110: r9 on cleaned val -> red->green 0/894 at 0.5 (green recall 95.1 %).
GREEN_VOTE_MIN_PROB = 0.5
_GREEN_IDX = (int(tracker.LampClass.GREEN), int(tracker.LampClass.GREEN_LEFT))
_NON_GREEN_IDX = tuple(i for i in range(8) if i not in _GREEN_IDX)


def vote_class(row) -> int:
  """Lamp vote class for one softmax row (8,), with the green-mass gate."""
  cls = int(np.argmax(row))
  if cls in _GREEN_IDX and float(row[_GREEN_IDX[0]] + row[_GREEN_IDX[1]]) < GREEN_VOTE_MIN_PROB:
    best = _NON_GREEN_IDX[0]
    for i in _NON_GREEN_IDX[1:]:
      if row[i] > row[best]:
        best = i
    cls = best
  return cls


@dataclass
class FrameOutput:
  view: str
  dets: list[tracker.Detection]
  matches: list[tuple[tracker.Detection, int]]
  state: tracker.SignalState
  state_conf: float
  track_id: int
  infer_ms: float
  proc_ms: float
  red_likely: bool = False
  # W150: the release flag leaves the held machine colour unchanged.
  released: bool = False
  # Flat-road tail-light gate: detections dropped this frame (below the
  # horizon + margin while calibrated), full-frame boxes like dets.
  gated: list[tracker.Detection] = field(default_factory=list)
  # True only while state == yellow comes solely from sibling-bar sharing before single-head confirmation.
  early_yellow: bool = False


def _same_bar(a: tracker.Track, b: tracker.Track) -> bool:
  low, high = sorted((a.height, b.height))
  return (0 < high <= PAIR_MAX_SIZE * low and abs(a.cx - b.cx) <= PAIR_MAX_DX * high
          and abs(a.box[1] + a.box[3] - b.box[1] - b.box[3]) / 2 <= PAIR_MAX_DY * high)


def travelled(view_args: dict) -> float:
  return view_args["odo"].s if view_args["odo"] is not None else 0.0


class FramePipeline:
  def __init__(self, backend, decoder, classifier=None, board_net=None) -> None:
    self.backend = backend
    self.decoder = decoder
    self.classifier = classifier
    self.board_net = board_net
    self.preprocess = crops.FramePreprocessor()
    self.lamp_crops = crops.LampCropBuffer()
    self.tracker = tracker.TrafficLightTracker()
    self.machine = tracker.SignalStateMachine()
    self.scheduler = ViewScheduler()
    self.frame_idx = 0
    self.observation_epoch = 0
    self.infer_ms = 0.0
    self.proc_ms = 0.0
    self.last_dets: list[tracker.Detection] = []
    self.last_gated: list[tracker.Detection] = []
    self.tail_gated_total = 0
    self.last_state = tracker.SignalState.none
    self.last_conf = 0.0
    self.last_track_id = -1
    self._green_scale: list[tuple[float, float]] = []
    self._behind_green: dict[int, float] = {}
    self.last_early_yellow = False
    self._early_yellow_since: float | None = None
    # W136: the relevant track's ego-predicted full-frame box for THIS frame
    # (None when there is no relevant track). Unlike dets[0] it never falls back
    # to an unrelated detection. Ego is already updated for this frame before
    # infer() runs (tlvd._update_odometry then FramePipeline.ego is set).
    self.last_relevant_box: tuple[float, float, float, float] | None = None
    self.last_red_likely = False
    # W175: monotonic time of the last publish of a red-family value (redLikely
    # or state red/redLeft); gates the onset-strict red rules off mid-red.
    self._last_red_pub_s: float | None = None
    # W150: the last infer() released a held red (see Track.released()).
    self.last_released = False
    # W150b: sticky release state -- the track it applies to and the first
    # vote of the run that released it.
    self.release_track_id = -1
    self.release_run_start = 0.0
    self.release_left_intent = False
    self._release_after = -math.inf
    self.confirmed_go_track_id = -1
    # W139c: monotonic time of the last confirmed red-family relevant track, and
    # cumulative frames a confirmed red was sustained by a red vote on the new
    # relevant track (telemetry), and the relevant track's detector support.
    self._last_red_confirm_s: float | None = None
    self.red_sustain_total = 0
    self.last_relevant_det_support = 0
    # Per-frame ego snapshot (tracker.EgoFrame) set by tlvd; None keeps the
    # legacy no-prediction behaviour (PC tools/tests).
    self.ego: tracker.EgoFrame | None = None
    self._classifier_probs = np.empty((MAX_CLASSIFY_TRACKS, 8), dtype=np.float32)
    # W134 Addendum A: full-resolution luma copy + NCC template re-localisation.
    # `luma` is a uint8[height, width] copy of the Y plane of the CURRENT frame,
    # owned here and never published/recorded; reallocated only on size change.
    self.luma: np.ndarray | None = None
    self.relocalizer = refine.TemplateRelocalizer()
    self.refine_ms = 0.0
    self.refine_locks = 0
    # Track IDs whose position on THIS frame is verified (detector match or
    # accepted refine). Only these get a lamp crop and a vote (W134 Addendum C).
    self._verified_ids: set[int] = set()
    self._slow = False
    # W153: monotonic time the ego has been continuously at standstill (None
    # when moving or when the speed is unknown), the resulting duration, and
    # the tracks voting on a stale box this frame (non-green votes discarded).
    self._standstill_since: float | None = None
    self._own_reds: set[int] = set()
    self._standstill_s = 0.0
    self._stopped_since: float | None = None
    self._left_light_id = -1
    self._left_red: tuple[float, float, int, float] | None = None  # the red last followed: (time, distance, track, way travelled)
    self._left_cue_id = -1     # the light beside the path that gave the start, see _left_beside_path
    self._left_first_red: tuple[float, int] | None = None  # nearest level red seen while standing: (odometer distance, track)
    self._red_lights: dict[int, tracker.Track] = {}  # the lights the red that is on came from
    self._left_stood = self._left_under_way = False
    self.stopped_match_votes = 0
    self._look_for_twins = self._look_for_boards = self._look_for_lookalikes = self._look_at_reds = self._fast = False
    self.stopped_match: dict | None = None
    self._stale_box_ids: set[int] = set()
    self.standstill_box_votes = 0
    # Only current, verified red votes are eligible for the recorder audit.
    self.red_vote_boxes: dict[int, tuple[float, float, float, float]] = {}
    self.red_vote_onset_strict = False
    self.probe: observations.Probe | None = None

  def reset(self) -> None:
    """Clear stale tracks and signal-state outputs after camera loss or suspension."""
    self.observation_epoch += 1
    self.probe = None
    self.tracker = tracker.TrafficLightTracker()
    self.machine = tracker.SignalStateMachine()
    self.relocalizer = refine.TemplateRelocalizer()
    self.last_dets = []
    self.last_gated = []
    self.last_state = tracker.SignalState.none
    self.last_conf = 0.0
    self.last_track_id = -1
    self._green_scale.clear()
    self._behind_green.clear()
    self.last_early_yellow = False
    self._early_yellow_since = None
    self.last_relevant_box = None
    self.last_red_likely = False
    self._last_red_pub_s = None
    self.last_released = False
    self.release_track_id = -1
    self.release_run_start = 0.0
    self.release_left_intent = False
    self._release_after = -math.inf
    self.confirmed_go_track_id = -1
    self._last_red_confirm_s = None
    self.last_relevant_det_support = 0
    self._verified_ids.clear()
    self._stale_box_ids.clear()
    self.red_vote_boxes.clear()
    self._standstill_since = None
    self._standstill_s = 0.0
    self._stopped_since = None
    self._left_light_id = -1
    self._left_red = None
    self._left_cue_id = -1
    self._left_first_red = None
    self._red_lights.clear()
    self._left_stood = self._left_under_way = False
    self._own_reds.clear()     # a new tracker numbers from 1 again
    self.stopped_match = None

  def capture_luma(self, y, width: int) -> None:
    """Copy the full-resolution luma of this frame (y is [height, stride])."""
    height = y.shape[0]
    if self.luma is None or self.luma.shape != (height, width):
      self.luma = np.empty((height, width), dtype=np.uint8)
    np.copyto(self.luma, y[:, :width])

  def _apply_refined(self, track, box, now: float) -> None:
    """Adopt a refined box and re-anchor the odometry to this frame."""
    track.box = box
    if self.ego is not None:
      track.anchor_box = box
      track.anchor_s = self.ego.odo.s
      track.anchor_psi = self.ego.odo.psi
      track.anchor_t = float(now)
    track.last_verified_s = float(now)

  def _check_stopped_match(self, track: tracker.Track, pred, match, now: float) -> bool:
    """Only the first refinement after a recent, directly confirmed red."""
    if (track.track_id != self.last_track_id or track.last_frame != self.frame_idx - 1
        or track.red_hops or track.inherit_pending_since is not None or not track.votes
        or track.det_support(now, STANDSTILL_BOX_MIN_S) < 2):
      return False
    t, cls, _ = track.votes[-1]
    if (cls not in tracker.RED_FAMILY or t != track.det_times[-1] or track.red_confirmed_s != t
        or not 0.0 < now - t <= STOPPED_MATCH_MAX_AGE_S):
      return False
    x, y, x2, y2 = pred
    w, h = x2 - x, y2 - y
    return (h >= 12.0 and w >= 2 * h and 0.5 * w <= match[0] - x <= w and abs(match[1] - y) <= 0.25 * h
            and abs(x - track.box[0]) <= 0.1 * w and abs(y - track.box[1]) <= 0.1 * h)

  def _isolated_crop(self, track: tracker.Track, box, geom: crops.ViewGeometry) -> bool:
    x, y, x2, y2 = box
    dx, dy = (x2 - x) * crops.LAMP_PAD_FRACTION, (y2 - y) * crops.LAMP_PAD_FRACTION
    padded = (x - dx, y - dy, x2 + dx, y2 + dy)
    return (geom.x0 <= padded[0] < padded[2] <= geom.x0 + geom.w
            and geom.y0 <= padded[1] < padded[3] <= geom.y0 + geom.h
            and all(t is track or tracker.iou(padded, self._predicted_box(t)) == 0.0 for t in self.tracker.tracks))

  def _relocalize(self, now: float, detect: bool, *, check_jump: bool = False):
    """NCC template re-localisation (W134 Addendum A 2A).

    Detect frames: refresh the template of every matched/created track from its
    detector box, then refine the tracks the detector did NOT match. Classify-only
    frames: refine up to MAX_REFINE_TRACKS relevance-first tracks. Refinement
    never refreshes a template and never resets the expiry counters, so a track
    with no detector match for > 2.0 s still expires by the existing rules.
    """
    started = time.perf_counter()
    rel = self.relocalizer
    # W134 Addendum C: a detector-matched box IS verified on this frame, even
    # without cv2/luma, so a cv2-less device still votes on detect frames. Only
    # the classify-only frames depend on an accepted refine.
    matched_ids = {tid for _det, tid in self.tracker.last_matches} if detect else set()
    self._verified_ids = set(matched_ids)
    pending = None
    self.refine_locks = 0
    if rel.enabled and self.luma is not None and self.tracker.tracks:
      rel.prune([t.track_id for t in self.tracker.tracks])
      if detect:
        for track in self.tracker.tracks:
          if track.track_id in matched_ids:
            rel.refresh(self.luma, track)
      locks = 0
      limit = rel.MAX_REFINE_TRACKS_2 if REFINE_TRACKS_2 else rel.MAX_REFINE_TRACKS
      for track in self._classify_order():
        if locks >= limit:
          break
        if track.track_id in matched_ids:
          continue
        pred = self._predicted_box(track)
        new_box = rel.refine(self.luma, track, pred)
        if new_box is not None:
          if self.probe is not None:
            self.probe.refinements[track.track_id] = (pred, new_box)
          if check_jump and self._check_stopped_match(track, pred, new_box, now):
            # Defer re-anchoring until both crops have been classified.
            pending = (track, new_box)
          else:
            self._apply_refined(track, new_box, now)
          self._verified_ids.add(track.track_id)
          locks += 1
      self.refine_locks = locks
    self.refine_ms = (time.perf_counter() - started) * 1000.0
    # W153: a classify-only frame at standstill lets the relevant track vote on
    # its last verified box when the refine missed it (the lit spot moved inside
    # the housing on a red->green change). The camera does not move, so the
    # predicted box IS the stored box; nothing is refreshed -- not the box, the
    # template, the anchor or the expiry counters.
    self._stale_box_ids = set()
    if not detect and self._standstill_s >= STANDSTILL_BOX_MIN_S and self.last_track_id >= 0:
      track = self.tracker.track_by_id(self.last_track_id)
      if (track is not None
          and track.track_id not in self._verified_ids
          and track.last_verified_s is not None
          and now - track.last_verified_s <= STANDSTILL_BOX_KEEP_S):
        self._verified_ids.add(track.track_id)
        self._stale_box_ids.add(track.track_id)
    return pending

  @staticmethod
  def geometry(view: str, horizon_y: float, width: int, height: int, focal_px: float,
               raised: bool = False) -> crops.ViewGeometry:
    if view == "far":
      return crops.far_geometry(horizon_y, width, height, focal_px)
    fraction = crops.STANDSTILL_HORIZON_CROP_FRACTION if raised else crops.HORIZON_CROP_FRACTION
    return crops.near_geometry(horizon_y, width, height, focal_px, horizon_fraction=fraction)

  def path_geometry(self, view: str, horizon_y: float, width: int, height: int, focal_px: float, *,
                    raised: bool, path_x, path_y, v_ego_kph: float) -> crops.ViewGeometry:
    """geometry() aimed at the model path at this view's look-ahead (WCV4).

    The relevant track's predicted box stays inside the crop; when there is no
    usable path, at standstill or on the raised standstill view, this is exactly
    geometry().
    """
    geom = self.geometry(view, horizon_y, width, height, focal_px, raised=raised)
    if raised or v_ego_kph is None or float(v_ego_kph) < STANDSTILL_V_KPH:
      return geom
    shift = path_shift_px(view, path_x, path_y, focal_px)
    keep = None
    if self.last_track_id >= 0:
      track = self.tracker.track_by_id(self.last_track_id)
      if track is not None:
        keep = self._predicted_box(track)
    return shift_geometry(geom, shift, width, keep)

  def next_view(self, v_ego_kph: float | None = None) -> str:
    """Speed-aware scheduler when vEgo is given; legacy alternation otherwise."""
    if v_ego_kph is None:
      return "far" if self.frame_idx % 2 == 0 else "near"
    return self.scheduler.next_view(v_ego_kph)

  def prepare(self, data, width: int, height: int, stride: int, uv_offset: int, geom: crops.ViewGeometry) -> np.ndarray:
    """Copy the ROI into the preallocated workspace.

    The returned array references only the workspace, never `data`, so the
    owner of `data` (e.g. a VisionIPC frame) can be released immediately.
    """
    return self.preprocess.model_input_from_frame(data, width, height, stride, uv_offset, geom)

  @property
  def has_tracks(self) -> bool:
    return bool(self.tracker.tracks)

  @property
  def single_class_detector(self) -> bool:
    return getattr(self.decoder, "num_classes", None) == 1

  @property
  def far_tracks_only(self) -> bool:
    """True when every live track is beyond the near gate (W121 L2)."""
    if not self.tracker.tracks:
      return False
    odo = self.ego.odo if self.ego is not None else None
    for track in self.tracker.tracks:
      d = tracker.track_distance_m(track, odo)
      if not (math.isfinite(d) and d > tracker.RELEVANT_MAX_DISTANCE_M):
        return False
    return True

  def _confirmed(self, now: float, onset_strict: bool = False) -> list[tuple[tracker.Track, int, float]]:
    """Per-track confirmation: classifier votes OR the detector M-of-N belt.

    onset_strict (W175) is passed to the classifier vote rules only.
    """
    if self.single_class_detector:
      # Single-class detector (class 0 for every lamp): the detector M-of-N belt
      # would publish RED for green lights (W115 A6), so only lamp-classifier
      # votes may confirm. No classifier/NullClassifier -> nothing confirms.
      out = []
      for track in self.tracker.tracks:
        result = track.classifier_confirmed(now, onset_strict=onset_strict)
        if result is not None:
          out.append((track, result[0], result[1]))
      self.tracker.note_red_confirmations(now, out)
      return out
    if self.classifier is None:
      out = self.tracker.confirmed(self.frame_idx)
    else:
      out: list[tuple[tracker.Track, int, float]] = []
      for track in self.tracker.tracks:
        result = self.tracker.confirm_track(track, self.frame_idx, now, use_classifier=True,
                                            onset_strict=onset_strict)
        if result is not None:
          out.append((track, result[0], result[1]))
    # Same-track green (W74D): remember red-family confirmations per track.
    self.tracker.note_red_confirmations(now, out)
    return out

  def _classify_order(self) -> list[tracker.Track]:
    """Relevant track first, then the most recently detected, max 4."""
    relevant: list[tracker.Track] = []
    rest: list[tracker.Track] = []
    for track in self.tracker.tracks:
      (relevant if track.track_id == self.last_track_id else rest).append(track)
    rest.sort(key=lambda t: t.last_frame, reverse=True)
    return (relevant + rest)[:MAX_CLASSIFY_TRACKS]

  def _predicted_box(self, track: tracker.Track) -> tuple[float, float, float, float]:
    """Ego-motion predicted full-frame box, or the stored box without ego state."""
    if self.ego is None:
      return track.box
    return tracker.predict_box(
      track, self.ego.odo, focal_px=self.ego.focal_px, foe_x=self.ego.foe_x, foe_y=self.ego.foe_y,
      image_w=self.ego.image_w, image_h=self.ego.image_h,
    )

  def classify_view(self, far_geom: crops.ViewGeometry) -> str:
    """View for a classify-only frame; NEVER advances the detect scheduler.

    "far" when the first (relevant-first) track's predicted box is fully inside
    the FAR geometry, else "near" (crops are built from this frame's geometry).
    """
    ordered = self._classify_order()
    if not ordered:
      return "near"
    x1, y1, x2, y2 = self._predicted_box(ordered[0])
    inside = (x1 >= far_geom.x0 and y1 >= far_geom.y0
              and x2 <= far_geom.x0 + far_geom.w and y2 <= far_geom.y0 + far_geom.h)
    return "far" if inside else "near"

  def _classify_tracks(self, now: float, geom: crops.ViewGeometry, pending=None) -> bool:
    """Re-classify up to 4 tracked lights from THIS frame, any view.

    Use detector matches, accepted refinements and the bounded standstill
    fallback. Return True only if a pending refinement was rejected.
    """
    self.red_vote_boxes.clear()
    self.stopped_match = None
    classifier = self.classifier
    if classifier is None or not self.tracker.tracks:
      return False
    ordered = [t for t in self._classify_order() if t.track_id in self._verified_ids]
    if not ordered:
      return False
    boxes = [self._predicted_box(t) for t in ordered]
    if pending is not None and ordered[0] is pending[0]:
      original = boxes[0]
      boxes[0] = pending[1]
      # Never displace a real track, borrow another lamp or schedule a second pass.
      if len(boxes) < MAX_CLASSIFY_TRACKS and all(self._isolated_crop(ordered[0], b, geom) for b in (original, boxes[0])):
        boxes.append(original)
    batch, count = self.lamp_crops.build(self.preprocess, geom, boxes)
    if count == 0:
      return False
    classify_active = getattr(classifier, "classify_active", None)
    logits = classify_active(batch, count) if classify_active is not None else classifier.classify(batch)
    if logits is None:
      return False
    _softmax_rows_into(self._classifier_probs[:count], logits[:count])
    votes: list[tuple[int, int, float]] = []
    reds: list[tuple[int, tuple]] = []
    filled = getattr(self.lamp_crops, "filled_indices", None)
    corrected = False
    for i in range(min(count, len(ordered))):
      track_idx = filled[i] if filled is not None and i < len(filled) else i
      if track_idx >= len(ordered):
        continue
      track = ordered[track_idx]
      row = self._classifier_probs[i]
      cls = vote_class(row)
      prob = float(row[cls])
      if self.probe is not None and track_idx == 0 and len(boxes) > len(ordered):
        # The optional comparison must never interrupt the release decision.
        try:
          if filled is not None and len(filled) and filled[-1] == len(ordered):
            other = self._classifier_probs[count - 1]
            other_cls = vote_class(other)
            self.probe.comparison = (track.track_id, boxes[0], cls, prob, boxes[-1], other_cls, float(other[other_cls]))
        except Exception:
          self.probe = None
      if (track_idx == 0 and cls == tracker.LampClass.OFF and len(boxes) > len(ordered)
          and filled and filled[-1] == len(ordered)):
        # OFF is the only replaceable result. Keep every red, yellow, arrow
        # and green from the matched box, even when its confidence is low.
        prior = self._classifier_probs[count - 1]
        alt = vote_class(prior)
        if alt in tracker.GREEN_FAMILY and prior[alt] >= STOPPED_MATCH_MIN_PROB:
          self.stopped_match = {"id": track.track_id, "t_mono": float(now), "match_box": boxes[0],
                                "off_prob": prob, "box": boxes[-1], "cls": int(alt), "prob": float(prior[alt])}
          cls, prob = alt, float(prior[alt])
          corrected = True
          self.stopped_match_votes += 1
      if self._look_for_lookalikes and cls in tracker.RED_FAMILY:
        seen = self._lookalike(track, cls, boxes[track_idx], geom, now)
        if seen is not None:
          if self.probe is not None:
            self.probe.lookalikes[track.track_id] = cls
          cls = seen
      if self.probe is not None:
        stale = track.track_id in self._stale_box_ids
        source = "stale" if stale else "refine" if track.track_id in self.probe.refinements else "detect"
        accepted = not stale or (cls in tracker.GREEN_RELEASE_CLASSES and prob >= STANDSTILL_BOX_VOTE_PROB)
        use_original = corrected and track_idx == 0
        used = boxes[-1] if use_original else boxes[track_idx]
        self.probe.votes.append((track, used, cls, prob, "original" if use_original else source, accepted))
      if track.track_id in self._stale_box_ids:
        # W153: a standstill stale-box vote is recorded ONLY when it is a
        # confident green. Red/yellow/OFF/low-p votes are dropped: a stale red
        # would count as "a red-family vote newer than run_start" and break the
        # W150b sticky release (delaying the start), and a passing vehicle can
        # only produce a non-green class.
        if cls not in tracker.GREEN_RELEASE_CLASSES or prob < STANDSTILL_BOX_VOTE_PROB:
          continue
        self.standstill_box_votes += 1
      if cls in tracker.RED_FAMILY:
        self.red_vote_boxes[track.track_id] = boxes[track_idx]
      if self._look_for_twins and cls in tracker.TWIN_CLASSES:
        twin = beacons.twin_lamps(self.luma, self.preprocess, boxes[track_idx], geom)
        board = not twin and self._look_for_boards and cls in tracker.BOARD_CLASSES and lookalikes.text_board(self.preprocess, boxes[track_idx], geom)
        if twin or board:
          (track.board_times if board else track.twin_times).append(float(now))
          if self.probe is not None:
            (self.probe.boards if board else self.probe.twins).add(track.track_id)
      if self._look_at_reds:
        elevation = (self.ego.foe_y - .5 * (boxes[track_idx][1] + boxes[track_idx][3])) / self.ego.focal_px
        if elevation > MIN_ELEVATION:
          track.climb.append((float(now), self.ego.odo.s, 1. / elevation))
        if cls in tracker.RED_FAMILY:
          reds.append((track.track_id, boxes[track_idx]))
      votes.append((track.track_id, cls, prob))
    self.tracker.record_votes(now, votes)
    if reds and self.board_net is not None:
      self._score_reds(reds, geom, now)
    return corrected

  def _score_reds(self, reds, geom: crops.ViewGeometry, now: float) -> None:
    """What the picture network says about each red vote, see tracker.OTHER_MIN_SCORE."""
    if not self._look_for_lookalikes:
      # While a red is on: the light we follow, those held back and, at speed, the first two looks at a new one.
      reds = [red for red in reds if red[0] == self.last_track_id or self.tracker.track_by_id(red[0]).held
              or self._fast and len(self.tracker.track_by_id(red[0]).looks) < tracker.OTHER_MIN_LOOKS]
    tracks = [self.tracker.track_by_id(tid) for tid, _ in reds]
    looked = [track.looks[-1][0] if track.looks else -math.inf for track in tracks]
    due = [i for i in sorted(range(len(reds)), key=lambda i: (reds[i][0] != self.last_track_id, looked[i]))
           if len(tracks[i].recent_scores(now)) < tracker.OTHER_MIN_LOOKS or now - looked[i] >= LOOK_S
           or self._fast and tracks[i].undecided(now)]
    started = time.perf_counter()
    try:
      scores = self.board_net.looks(self.preprocess, [reds[i][1] for i in due], geom) if due else []
    except Exception as exc:
      print(f"tlvd: picture check of red lights off: {exc!r}", flush=True)
      self.board_net = None
      return
    for i, score in zip(due, scores, strict=True):
      if score is not None:
        tracks[i].looks.append((float(now), score))
        if self.probe is not None:
          self.probe.board_scores[reds[i][0]] = score
    if self.probe is not None and due:
      self.probe.board_ms = (time.perf_counter() - started) * 1000.

  def _lookalike(self, track: tracker.Track, cls: int, box, geom: crops.ViewGeometry, now: float) -> int | None:
    """What a red vote really shows: OFF for a speed-limit sign, YELLOW for an amber light, None for red."""
    sign = lookalikes.sign_face(self.preprocess, box, geom)
    if sign:
      track.sign_times.append(float(now))
    if sign is not None:
      track.sign_s = float(now) if sign else None
    if sign or (sign is None and track.sign_s is not None and now - track.sign_s <= SIGN_MEMORY_S):
      return int(tracker.LampClass.OFF)
    # Red and yellow lit together, or red with an arrow, is a signal.
    if cls == tracker.LampClass.RED and lookalikes.amber_lamp(self.preprocess, box, geom):
      return int(tracker.LampClass.YELLOW)
    return None

  def _left_lane_heads(self, lights, view_args: dict) -> list:
    """(distance, metres to the right, track) of the heads over the own lane and those to the right.

    Not measured from the path: it swings to the left when the model wants to go.
    """
    heads = []
    for track, _, _ in lights:
      distance = tracker.track_distance_m(track, view_args["odo"])
      right = tracker.lateral_offset_m(track.cx, view_args["image_width"], track.focal_px, distance, view_args["ahead_x"])
      if 2.0 <= distance <= LEFT_TURN_MAX_M and -LEFT_TURN_AHEAD_M < right <= LEFT_TURN_LATERAL_M:
        heads.append((distance, right, track))
    return heads

  def _update_left_light(self, confirmed, near, now: float, v_ego_kph: float | None, view_args: dict) -> None:
    """Which head on the right a car waiting to turn left goes on with, see LEFT_TURN_LATERAL_M."""
    track = self.tracker.track_by_id(self._left_light_id)
    rolling = self._standstill_since is None
    if (self.last_released and self._left_cue_id == -1) or (rolling and self._left_stood):
      self._left_red = None  # The stop is over. Nothing is taken up again in the middle of the crossing.
      self._left_cue_id = -1
      self._left_first_red = None
    cue = self.tracker.track_by_id(self._left_cue_id)
    if cue is not None:
      cue_confirmed_red = any(c[0] is cue and c[1] in tracker.RED_FAMILY for c in confirmed)
      latest = next((vote for vote in reversed(cue.votes) if vote[1] != tracker.LampClass.OFF), None)
      fresh_arrow = (latest is not None and latest[1] in tracker.LEFT_RELEASE_CLASSES
                     and latest[2] >= tracker.GREEN_RELEASE_PROB and 0.0 <= now - latest[0] <= tracker.GREEN_CONFIRM_WINDOW_S)
      releasing = self.last_released and self.release_track_id == cue.track_id
      if (not any(c[0] is cue for c in near) or cue_confirmed_red or cue.classifier_red_likely(now)
          or not (releasing or fresh_arrow)):
        cue = None
    self._left_stood = not rolling
    self._left_under_way |= rolling
    if not view_args["left_intent"] or v_ego_kph is None or v_ego_kph >= LEFT_TURN_MAX_KPH:
      track = None
    elif track is not None and self._left_under_way:
      # Only for the arrow that started the car: a red must not stop a car that is already turning, slow or not.
      lit = [cls for _, cls, _ in track.votes if cls != tracker.LampClass.OFF]
      if not (lit and lit[-1] in tracker.LEFT_RELEASE_CLASSES
              and (self.last_released or self.machine.state in (tracker.SignalState.greenLeft, tracker.SignalState.left))):
        track = None
    elif track is None and cue is None and not rolling:
      track = self._pick_left_red(confirmed, near, now, view_args)
    self._left_light_id = track.track_id if track is not None else -1
    self._left_under_way &= track is not None

  def _pick_left_red(self, confirmed, near, now: float, view_args: dict):
    if (self._left_red is None or now - self._left_red[0] > LEFT_TURN_RED_S
        or tracker.select_relevant([*confirmed, *near], self.frame_idx, **view_args) is not None):
      return None
    reds = self._left_lane_heads([light for light in confirmed if light[1] == tracker.LampClass.RED], view_args)
    farthest = self._left_red[1] + LEFT_TURN_FARTHER_M
    if self._left_cue_id != -1:  # the car may have crept on, past that light and up to the next one
      moved = max(0.0, travelled(view_args) - self._left_red[3])
      if moved >= 2.0:
        farthest = self._left_red[1] + LEFT_CUE_FARTHER_M - moved
    reds = [head for head in reds if head[0] <= farthest]
    if not reds:
      return None
    nearest = min(head[0] for head in reds)
    return min((head for head in reds if head[0] <= nearest + LEFT_TURN_BAR_M), key=lambda head: head[1])[2]

  @staticmethod
  def _competing_light(track: tracker.Track, now: float) -> bool:
    """A single flicker must not hide another head's red. Only a subsequent left release clears it."""
    after = now - tracker.CLASSIFIER_RED_CONFIRM_WINDOW_S
    latest = None
    for t, cls, _ in reversed(track.votes):
      if t <= after:
        break
      if latest is None and cls != tracker.LampClass.OFF:
        latest = cls
        if cls in (tracker.LampClass.GREEN, tracker.LampClass.YELLOW):
          return True
      if cls in tracker.RED_FAMILY:
        start = track.release_run_start(tracker.LEFT_RELEASE_CLASSES)
        return start is None or start <= t
    return False

  def _left_beside_path(self, confirmed, near, now: float, v_ego_kph: float | None, view_args: dict):
    """When the path swings away at the stop, only the remembered red may start the turn.
    Once released, follow that same head until a path candidate takes precedence.
    """
    if v_ego_kph is None or not v_ego_kph < LEFT_TURN_MAX_KPH:
      return None
    if self.last_released:
      if not self.release_left_intent:
        return None
      track_id = self.release_track_id
    else:
      if (self._standstill_since is None or self._left_red is None or now - self._left_red[0] > LEFT_TURN_RED_S
          or self._left_red[1] > LEFT_TURN_MAX_M):
        return None
      track_id = self._left_red[2]
    light = next((c for c in near if c[0].track_id == track_id), None)
    if light is None and not self.last_released:
      light = next((c for c in near if track_id in c[0].inherited_from and self.tracker.go_after_red(c[0].track_id, now)), None)
    if light is None:
      return None
    track = light[0]
    distance = tracker.track_distance_m(track, view_args["odo"])
    right = tracker.lateral_offset_m(track.cx, view_args["image_width"], track.focal_px, distance, view_args["ahead_x"])
    if not (2.0 <= distance <= LEFT_TURN_MAX_M and -4.0 <= right <= LEFT_TURN_LATERAL_M):
      return None
    if track.sizes:
      high, wide = (median(side) for side in zip(*track.sizes, strict=True))
    else:
      high, wide = track.height, track.box[2] - track.box[0]
    if high > wide:
      return None
    if not self.last_released:
      if (self._left_first_red is not None
          and track.track_id != self._left_first_red[1] and self._left_first_red[1] not in track.inherited_from
          and tracker.estimate_distance_m(high, track.focal_px) > PAIR_MAX_SIZE * max(6.0, self._left_first_red[0] - travelled(view_args))):
        return None
      for other, _, _ in near:
        if other.track_id == track.track_id:
          continue
        if (any(c[0] is other and c[1] not in tracker.LEFT_RELEASE_CLASSES for c in confirmed)
            or self._competing_light(other, now)):
          return None
    self._update_release(track, now, True)
    return light if self.last_released else None

  def _select_relevant(self, lights, near_candidates, view_args: dict):
    if (self._left_light_id != -1 and any(head[2].track_id == self._left_light_id for head in self._left_lane_heads(near_candidates, view_args))
        and tracker.select_relevant([*lights, *near_candidates], self.frame_idx, **view_args) is None):
      return next((light for light in lights if light[0].track_id == self._left_light_id), None)
    return tracker.select_relevant_tiered(lights, self.frame_idx, near_candidates=near_candidates, right_side=self._slow, **view_args)

  @staticmethod
  def _own_transition(track: tracker.Track, now: float) -> int:
    """Count recent yellows only after this head itself showed a through green."""
    lamp = tracker.LampClass
    if not track.votes or track.votes[-1][1] != lamp.YELLOW or not 0.0 <= now - track.votes[-1][0] <= YELLOW_VOTE_MAX_AGE_S:
      return 0
    looks = [t for t, c, _ in track.votes if c == lamp.YELLOW and now - tracker.CLASSIFIER_SLOW_WINDOW_S < t <= now]
    if not looks:
      return 0
    start = looks[0]
    green = 0
    for t, c, p in track.votes:
      if not math.isfinite(t) or t < start - YELLOW_PRIOR_GREEN_S:
        continue
      if t >= start:
        if c not in (lamp.YELLOW, lamp.OFF):
          return 0
      elif c in tracker.RED_FAMILY or c == lamp.LEFT:
        green = 0
      elif c in (lamp.GREEN, lamp.GREEN_LEFT) and YELLOW_MIN_GREEN_PROB <= p <= 1.0:
        green += 1
    return len(looks) if green >= YELLOW_HEAD_LOOKS else 0

  def _remember_green_scale(self, survivors: list[tracker.Track], now: float) -> None:
    # Keep decreasing maxima. A very small head can still be at the next crossing
    # after the nearest green has left the frame and its peak has expired.
    green_h = max((b.height for b in survivors if b.height > 0 and b.votes and b.votes[-1][0] == now
                   and b.votes[-1][1] in (tracker.LampClass.GREEN, tracker.LampClass.GREEN_LEFT)
                   and b.votes[-1][2] >= YELLOW_MIN_GREEN_PROB), default=0.0)
    self._green_scale = [(t, h) for t, h in self._green_scale if 0.0 <= now - t <= YELLOW_GREEN_SCALE_S and h > green_h]
    if green_h > 0.0:
      self._green_scale.append((now, green_h))
    peak = self._green_scale[0][1] if self._green_scale else 0.0
    if self._behind_green:
      live_ids = {b.track_id for b in self.tracker.tracks}
      self._behind_green = {k: t for k, t in self._behind_green.items() if k in live_ids and 0.0 <= now - t <= YELLOW_BEHIND_GREEN_S}
    for b in survivors:
      if b.height > 0 and peak > 2.0 * b.height:
        self._behind_green[b.track_id] = now

  def _turned_yellow(self, confirmed: list, survivors: list[tracker.Track], now: float) -> list:
    """Share looks along one bar only to advance the light we were following."""
    if (self.machine.state not in (tracker.SignalState.green, tracker.SignalState.greenLeft)
        or any(c in tracker.RED_FAMILY for _, c, _ in confirmed)
        or len({t.track_id for t, _, _ in confirmed}) != len(confirmed)):
      return confirmed
    lamp = tracker.LampClass
    heads = []
    for track in survivors:
      if track.held or track.twin(now) or track.board(now) or track.sign(now) or not track.height > 0.0 or not track.votes:
        continue
      n = self._own_transition(track, now)
      if (not n or 0.0 <= now - self._behind_green.get(track.track_id, -math.inf) <= YELLOW_BEHIND_GREEN_S
          or any(h > PAIR_MAX_SIZE * track.height for _, h in self._green_scale)):
        continue
      heads.append((track, n))
    for a, n in heads:
      if a.track_id != self.last_track_id or n < YELLOW_HEAD_LOOKS or any(t is a and c == lamp.YELLOW for t, c, _ in confirmed):
        continue
      if any(b is not a and b.height >= YELLOW_PEER_MIN_RATIO * a.height and b.votes and b.votes[-1][1] in (lamp.GREEN, lamp.GREEN_LEFT)
             and 0.0 <= now - b.votes[-1][0] <= YELLOW_VOTE_MAX_AGE_S for b in survivors):
        continue
      if sum(m for b, m in heads if _same_bar(a, b)) >= tracker.CLASSIFIER_SLOW_VOTES:
        return [c for c in confirmed if c[0] is not a] + [(a, int(lamp.YELLOW), 1.0)]
    return confirmed

  def infer(self, view: str, geom: crops.ViewGeometry, *, image_width: int, path_x=(), path_y=(),
            left_intent: bool = False, now: float | None = None, detect: bool = True,
            horizon_y: float | None = None, gate_enabled: bool = False,
            v_ego_kph: float | None = None, stopped: bool = False, observe: bool = False) -> FrameOutput:
    started = time.perf_counter()
    infer_started = time.perf_counter()
    raw = self.backend.infer(self.preprocess.model_input) if detect else []
    infer_ms = (time.perf_counter() - infer_started) * 1000.0

    dets: list[tracker.Detection] = []
    if detect:
      decoded = self.decoder.decode(raw, view)
      for det in decoded:
        x1, y1, x2, y2 = crops.map_model_box_to_full((det.x1, det.y1, det.x2, det.y2), geom)
        dets.append(tracker.Detection(cls=det.cls, score=det.score, x1=x1, y1=y1, x2=x2, y2=y2))

      # Flat-road tail-light gate (calibrated only): a box whose TOP is below
      # the horizon + margin is lower than the camera on flat ground, so it
      # cannot be a >= 4.5 m traffic light; car tail lights are always below.
      if gate_enabled and horizon_y is not None:
        limit = float(horizon_y) + crops.focal_px_for_width(image_width) * math.tan(math.radians(TAIL_GATE_MARGIN_DEG))
        gated: list[tracker.Detection] = []
        kept: list[tracker.Detection] = []
        for det in dets:
          (gated if det.y1 > limit else kept).append(det)
        self.last_gated = gated
        self.tail_gated_total += len(gated)
        dets = kept
      else:
        self.last_gated = []

    if now is None:
      now = time.monotonic()
    self.probe = None
    if observe:
      try:
        self.probe = observations.Probe(now, self.frame_idx, detect, stopped, left_intent, self.last_track_id,
                                        epoch=self.observation_epoch)
      except Exception:
        # Diagnostics are optional even when the recorder is active.
        self.probe = None
    # W153: how long the ego has been continuously at standstill (unknown speed
    # is never standstill). Only the classify-only stale-box vote uses this.
    if v_ego_kph is not None and float(v_ego_kph) < STANDSTILL_V_KPH:
      if self._standstill_since is None:
        self._standstill_since = float(now)
      self._standstill_s = max(0.0, float(now) - self._standstill_since)
    else:
      self._standstill_since = None
      self._standstill_s = 0.0
    if detect:
      predict = None
      anchor = None
      frame_box = None
      if self.ego is not None:
        ego = self.ego
        predict = lambda t: tracker.predict_box(  # noqa: E731 - hot path closure
          t, ego.odo, focal_px=ego.focal_px, foe_x=ego.foe_x, foe_y=ego.foe_y,
          image_w=ego.image_w, image_h=ego.image_h,
        )
        anchor = (ego.odo.s, ego.odo.psi, now)
        frame_box = (0.0, 0.0, float(ego.image_w), float(ego.image_h))
      crop_box = (float(geom.x0), float(geom.y0), float(geom.x0 + geom.w), float(geom.y0 + geom.h))
      # dets are full-frame; the tracker needs the FULL-frame focal, not the
      # crop's model-space focal (geom.focal_px = focal / geom.scale).
      self.tracker.update(self.frame_idx, dets, view, geom.focal_px * geom.scale, now=now, predict=predict,
                          anchor=anchor, crop_box=crop_box, frame_box=frame_box)
    # This narrower check requires a current standstill indication in addition
    # to the speed bound. It never changes the existing W153 fallback.
    if stopped and v_ego_kph is not None and abs(float(v_ego_kph)) <= STOPPED_MATCH_MAX_KPH:
      if self._stopped_since is None:
        self._stopped_since = now
    else:
      self._stopped_since = None
    check_jump = (not detect and not left_intent and self._stopped_since is not None
                  and now - self._stopped_since >= STANDSTILL_BOX_MIN_S
                  and self.machine.state in (tracker.SignalState.red, tracker.SignalState.redLeft))
    pending = self._relocalize(now, detect, check_jump=check_jump)
    # Never while the state is red: these checks keep a red from starting. Only the picture network can end one.
    self._look_at_reds = self.ego is not None and self.ego.odo.straight_at(now, TWIN_MIN_V_MPS, math.inf)
    self._look_for_lookalikes = (self._look_at_reds
                                 and self.machine.state not in (tracker.SignalState.red, tracker.SignalState.redLeft))
    self._look_for_twins = (self.luma is not None and self.ego is not None
                            and self.machine.state not in (tracker.SignalState.red, tracker.SignalState.redLeft)
                            and self.ego.odo.straight_at(now, TWIN_MIN_V_MPS, TWIN_MAX_YAW_RPS))
    self._look_for_boards = self._look_for_twins and self.ego.odo.straight_at(now, tracker.BOARD_MIN_V_MPS, TWIN_MAX_YAW_RPS)
    for track in self.tracker.tracks:
      if not self._look_for_twins:
        track.twin_times.clear()
      if not self._look_for_boards:
        track.board_times.clear()
      if not self._look_for_lookalikes:
        track.sign_times.clear()
    judge = self.ego is not None and self.ego.odo.straight_at(now, JUDGE_MIN_V_MPS, math.inf)
    self._fast = judge and self.ego.odo.straight_at(now, JUDGE_FAST_MPS, math.inf)
    corrected = self._classify_tracks(now, geom, pending)
    for track in self.tracker.tracks:
      # During a red nothing new is held back, and what was stays so until the network finds a signal.
      if self._look_for_lookalikes or track.held and len(track.recent_scores(now)) >= tracker.OTHER_MIN_LOOKS:
        track.held = track.other(now, likely=self._fast)
      # The light that was yellow is a signal: its red counts unless the network is very sure.
      if not judge or (track.was_yellow and self.machine.state == tracker.SignalState.yellow
                       and not track.surely_other(now)):
        track.held = False
    if not judge or self.machine.state not in (tracker.SignalState.red, tracker.SignalState.redLeft):
      self._red_lights.clear()
    elif tracker.no_signal(self._red_lights.values(), now):
      # This red is none. A signal beside these lights is taken up in the same frame: `_last_red_pub_s` stays.
      for track in self._red_lights.values():
        track.held = track.other(now, likely=self._fast)
      self._red_lights.clear()
      self.machine = tracker.SignalStateMachine()
      self.last_early_yellow = False
      self._early_yellow_since = None
      self.last_red_likely, self._left_red, self._left_cue_id, self._left_first_red = False, None, -1, None
    if pending is not None:
      if corrected:
        self.refine_locks -= 1
      else:
        self._apply_refined(*pending, now)

    live = [(t, int(t.cls), float(t.score)) for t in self.tracker.tracks
            if int(t.cls) != int(tracker.LampClass.OFF)]
    # W175: tlvd republishes the last infer's state every loop, so a red-family
    # result counts as published right up to this infer.
    if self.last_red_likely or self.machine.state in (tracker.SignalState.red, tracker.SignalState.redLeft):
      self._last_red_pub_s = now
    # W175: onset-strict red only for a NEW red (machine not red, no red-family
    # publish in the last tracker.ONSET_GATE_S).
    onset_strict = tracker.onset_strict_active(self.machine.state, self._last_red_pub_s, now)
    self.red_vote_onset_strict = onset_strict
    confirmed = self._confirmed(now, onset_strict)
    veto_red = any(c in tracker.RED_FAMILY for _, c, _ in confirmed)
    view_args = {"image_width": image_width, "path_x": path_x, "path_y": path_y, "left_intent": left_intent,
                 "odo": self.ego.odo if self.ego is not None else None,
                 "ahead_x": self.ego.foe_x if self.ego is not None else None}
    # A warning lamp pair (two looks at least) or something else than a signal must not hide the signal behind it.
    near = [c for c in live if not (c[0].twin(now, 2) or c[0].held)]
    self._update_left_light(confirmed, near, now, v_ego_kph, view_args)
    cue_in_near = self._left_cue_id != -1 and any(c[0].track_id == self._left_cue_id for c in near)
    self._slow = v_ego_kph is not None and v_ego_kph < tracker.RIGHT_MAX_KPH
    confirmed, near, live = self._without_next_crossing(confirmed, near, live, now, view_args, v_ego_kph)
    if cue_in_near and not any(c[0].track_id == self._left_cue_id for c in near):
      self._left_cue_id = -1
      if self._left_light_id == -1 and view_args["left_intent"]:
        fallback = self._pick_left_red(confirmed, near, now, view_args)
        if fallback is not None:
          self._left_light_id = fallback.track_id
    survivors = [t for t, _, _ in near]
    self._remember_green_scale(survivors, now)
    before = confirmed
    if not veto_red:
      confirmed = self._turned_yellow(confirmed, survivors, now)
    early_yellow_id = confirmed[-1][0].track_id if confirmed is not before else -1
    confirmed_relevant = self._select_relevant(confirmed, near, view_args)
    relevant = confirmed_relevant
    lamp_state = tracker.lamp_state_for(confirmed_relevant[1]) if confirmed_relevant is not None else None
    machine_conf = confirmed_relevant[2] if confirmed_relevant is not None else 0.0
    red_likely = False
    if self.classifier is not None:
      if confirmed_relevant is not None:
        red_likely = (int(confirmed_relevant[1]) not in tracker.RED_FAMILY
                      and confirmed_relevant[0].classifier_red_likely(now, onset_strict=onset_strict))
      else:
        # Candidate-only frame: relevant selection for crop ordering and the
        # graded redLikely state; the state machine stays on confirmed input.
        candidate = self._select_relevant(near, near, view_args) or self._select_relevant(live, live, view_args)
        if candidate is not None:
          relevant = candidate
          red_likely = candidate[0].classifier_red_likely(now, onset_strict=onset_strict)

    if self.probe is not None:
      if confirmed_relevant is not None:
        self.probe.confirmed_id = confirmed_relevant[0].track_id
        if len(confirmed) > 1:
          self.probe.competitors = confirmed
      elif relevant is not None and confirmed:
        self.probe.selection = (relevant[0], confirmed, image_width, path_x, path_y, view_args["odo"], view_args["ahead_x"])

    # W139c red continuity: remember when the relevant track last confirmed red.
    if confirmed_relevant is not None and int(confirmed_relevant[1]) in tracker.RED_FAMILY:
      self._last_red_confirm_s = now
      self._red_lights[confirmed_relevant[0].track_id] = confirmed_relevant[0]
      self._left_red = (now, tracker.track_distance_m(confirmed_relevant[0], view_args["odo"]), confirmed_relevant[0].track_id,
                        travelled(view_args))
      if self._standstill_since is not None:
        reds = [light for light in confirmed if int(light[1]) in tracker.RED_FAMILY]
        for track in {confirmed_relevant[0].track_id: confirmed_relevant[0],
                      **{h[2].track_id: h[2] for h in self._left_lane_heads(reds, view_args)}}.values():
          high, wide = (median(side) for side in zip(*track.sizes, strict=True))
          first_m = travelled(view_args) + tracker.estimate_distance_m(high, track.focal_px)
          if high <= wide and (self._left_first_red is None or first_m < self._left_first_red[0]):
            self._left_first_red = (first_m, track.track_id)
      self._left_cue_id = -1
    # While the machine is red and the red was confirmed recently, a strong red
    # vote on the current relevant candidate refreshes the lamp so the 2 s off
    # timer does not expire during a relevance switch. This only refreshes an
    # already-red machine; it never creates red from none.
    if (lamp_state is None and self.machine.state in (tracker.SignalState.red, tracker.SignalState.redLeft)
        and self._last_red_confirm_s is not None and now - self._last_red_confirm_s <= RED_SUSTAIN_MAX_S
        and relevant is not None and relevant[0].classifier_red_likely(now, onset_strict=onset_strict)):
      lamp_state = self.machine.state
      machine_conf = self.last_conf  # refresh only
      self.red_sustain_total += 1
    # W150: report a release of a held red when the newest GREEN_RELEASE_VOTES
    # relevant-track votes are green at prob >= GREEN_RELEASE_PROB
    # (tracker.GREEN_RELEASE_*). This does NOT touch the state machine: the
    # published state stays red, so without a model cue the car keeps today's
    # off_timeout + 0.8 s hold exactly. carrotServ decides, per publish and only
    # while the model start cue is active, whether that red is lifted at once.
    #
    # W150b: the release is STICKY. A sub-threshold green vote or votes ageing
    # out of the deque breaks the GREEN_RELEASE_VOTES-vote run, which used to
    # drop the flag while the machine was still red -- carrotServ then unlatched
    # and the red came back (a start-then-brake jerk). Once a run has been
    # released it holds while the movement and red history remain valid.
    # The published goAfterRed bit only exists on confirmed green. Check the
    # track itself here, including pending/revoked re-identification credit.
    green_confirmed = lamp_state in (tracker.SignalState.green, tracker.SignalState.greenLeft,
                                     tracker.SignalState.left)
    if (green_confirmed and confirmed_relevant is not None and self.classifier is not None
        and not self._go_votes_since_resume(confirmed_relevant[0], lamp_state, now)):
      green_confirmed, lamp_state, machine_conf = False, None, 0.0
      if self.probe is not None:
        self.probe.vetoed_id, self.probe.confirmed_id = self.probe.confirmed_id, -1
    # The strict rules for a new red also skip red + yellow as a veto of a green. After a yellow it stays one.
    if (green_confirmed and confirmed_relevant is not None and self.machine.state == tracker.SignalState.yellow
        and any(c == tracker.LampClass.RED_YELLOW and t > now - tracker.GREEN_CONFIRM_WINDOW_S
                for t, c, _ in confirmed_relevant[0].votes)):
      green_confirmed, lamp_state, machine_conf = False, self.machine.state, self.last_conf
    machine_red = self.machine.state in (tracker.SignalState.red, tracker.SignalState.redLeft)
    beside = None
    if machine_red and left_intent and relevant is None:
      beside = self._left_beside_path(confirmed, near, now, v_ego_kph, view_args)
    if beside is not None:
      relevant, self._left_cue_id = beside, beside[0].track_id
    else:
      release_track = relevant[0] if relevant is not None and machine_red and not green_confirmed else None
      self._update_release(release_track, now, left_intent)
    self.last_relevant_det_support = relevant[0].det_support(now) if relevant is not None else 0
    state, conf = self.machine.update(now, lamp_state, machine_conf)
    if state != tracker.SignalState.yellow:
      self._early_yellow_since = None
    elif confirmed_relevant is not None and lamp_state == tracker.SignalState.yellow:
      if confirmed_relevant[0].track_id == early_yellow_id:
        self._early_yellow_since = now
      elif int(confirmed_relevant[1]) == int(tracker.LampClass.YELLOW):
        self._early_yellow_since = None
    self.last_early_yellow = (
      state == tracker.SignalState.yellow
      and self._early_yellow_since is not None
      and 0.0 <= now - self._early_yellow_since <= YELLOW_EARLY_MAX_S
    )
    if state == lamp_state == tracker.SignalState.yellow:
      confirmed_relevant[0].was_yellow = True
    if green_confirmed:
      self._left_red = None
      self._left_cue_id = -1
      self._left_first_red = None
    # A held machine colour can outlive the lamp that supplied it. A new
    # candidate with red history still has to confirm its own green.
    self.confirmed_go_track_id = (confirmed_relevant[0].track_id
                                  if green_confirmed and state == lamp_state and confirmed_relevant is not None else -1)

    if detect:
      self.last_dets = dets
    else:
      self.last_gated = []
    self.last_track_id = relevant[0].track_id if relevant is not None else -1
    # W136: the relevant track's ego-predicted full-frame box for this frame.
    self.last_relevant_box = self._predicted_box(relevant[0]) if relevant is not None else None
    self.last_state, self.last_conf = state, conf
    self.last_red_likely = red_likely
    self.frame_idx += 1
    self.infer_ms = infer_ms
    self.proc_ms = (time.perf_counter() - started) * 1000.0
    return FrameOutput(
      view=view, dets=dets, matches=self.tracker.last_matches, state=state, state_conf=conf,
      track_id=self.last_track_id, infer_ms=infer_ms, proc_ms=self.proc_ms, red_likely=red_likely,
      released=self.last_released,
      gated=self.last_gated,
      early_yellow=self.last_early_yellow,
    )

  def _without_next_crossing(self, confirmed: list, near: list, live: list, now: float, view_args: dict,
                             v_ego_kph: float | None) -> tuple[list, list, list]:
    """A car at its own red must not start at the green of the next crossing, whichever of the lights is followed. Every red of
    its own road holds its place, also while it changes (it takes 1.4 s to be confirmed as green; 12-30 10:43 the light 62 m
    ahead took over from the one at 28 m): a light more than PAIR_MAX_SIZE times smaller counts only while it is red itself.
    An upright light is one for people on foot, near and tall (12-14 15:10): it neither holds a place nor gives a start."""
    followed = self.tracker.track_by_id(self.last_track_id)
    gate = dict(view_args)
    standing = self._standstill_since is not None
    if standing:   # while the car rolls, a red that is not its own passes by there (12-24 17:54)
      gate["max_right_m"] = tracker.RIGHT_LATERAL_M
    left_lane = standing and view_args["left_intent"]
    if left_lane:  # the path swings to the left when the model wants to go, 18 m at 32 m on 12-29 20:10
      gate.update(path_x=(), path_y=(), max_right_m=LEFT_TURN_LATERAL_M)
    # A light whose number changed is the same light.
    self._own_reds.update(track.track_id for track in self.tracker.tracks if self._own_reds.intersection(track.inherited_from))

    for track in self.tracker.tracks:
      track.sizes.append((track.height, track.box[2] - track.box[0]))

    def size(track) -> tuple[float, float]:     # one look can be 8 % off, and two lights are compared
      return tuple(sorted(side)[len(track.sizes) // 2] for side in zip(*track.sizes, strict=True))

    def level(track) -> bool:
      high, wide = size(track)
      return high <= wide

    def holds(track) -> bool:
      red_s = track.red_confirmed_s
      # One look misread as green, and a red is not confirmed for 1.2 s.
      if track.track_id in self._own_reds or track.classifier_red_likely(now):
        red_s = max((t for t, cls, _ in track.votes if cls in tracker.RED_FAMILY), default=red_s)
      # Two heads of this crossing can differ as much in size (12-14 07:54): one that is surely green holds nothing back.
      return (level(track) and red_s is not None and now - red_s <= CHANGING_MAX_S
              and (track is followed or not track.released()))

    own = []
    if v_ego_kph is not None and v_ego_kph < OWN_RED_MAX_KPH:
      # Along the swung path a light of the other road can be the followed one for a moment.
      own = [c[0] for c in near if holds(c[0]) and (not left_lane and (c[0] is followed or c[0].track_id in self._own_reds) or tracker.select_relevant(
        [c], self.frame_idx, **(gate | OWN_RED_DRIFT_M if c[0].track_id in self._own_reds else gate)) is not None)]
    # The lights of this stop stay known at its next red too, and when the car creeps forward.
    ids = {track.track_id for track in own}
    self._own_reds = ids | self._own_reds if standing else ids & self._own_reds
    if not own:
      return confirmed, near, live
    height = max(size(track)[0] for track in own) / PAIR_MAX_SIZE
    reds = [c for c in confirmed if int(c[1]) in tracker.RED_FAMILY and c[0].votes and int(c[0].votes[-1][1]) in tracker.RED_FAMILY]
    # While the followed light is red itself, no farther red takes its place: the car would start at the green of that one.
    same = [c for c in reds if c[0] is followed and level(followed)]
    if self._select_relevant(same, same, view_args) is not None:
      reds = same

    def stays(light) -> bool:
      return (size(light[0])[0] > height and level(light[0])) or any(light[0] is red[0] for red in reds)
    return list(filter(stays, confirmed)), list(filter(stays, near)), list(filter(stays, live))

  def interrupt_release(self, now: float) -> None:
    """Keep the red history, but require a new run before either start path."""
    self._release_after = now
    self.confirmed_go_track_id = -1
    self._left_cue_id = -1
    self._update_release(None, now, False)

  def _go_votes_since_resume(self, track: tracker.Track, state: tracker.SignalState, now: float) -> bool:
    if self._release_after <= now - tracker.GREEN_CONFIRM_WINDOW_S:
      return True
    group = (tracker.LampClass.LEFT,) if state == tracker.SignalState.left else tracker.GREEN_FAMILY
    return self._has_go_votes(track, group, now)

  def _has_go_votes(self, track: tracker.Track, group: tuple, now: float) -> bool:
    after = max(self._release_after, now - tracker.GREEN_CONFIRM_WINDOW_S)
    times = [t for t, cls, p in track.votes if after < t <= now and cls in group and 0 < p <= 1.]
    return (len(times) >= tracker.GREEN_CONFIRM_VOTES and times[-1] - times[0] >= tracker.GREEN_CONFIRM_MIN_SPAN_S
            and all(a < b for a, b in zip(times, times[1:], strict=False)))

  def current_go_evidence(self, track: tracker.Track, now: float, left_intent: bool) -> bool:
    """A combined green may pool straight votes for colour, but a left turn needs arrows."""
    states = (tracker.SignalState.left, tracker.SignalState.greenLeft) if left_intent else (
      tracker.SignalState.green, tracker.SignalState.greenLeft)
    if self.last_state not in states or self.last_red_likely:
      return False
    if self.classifier is None:
      return True  # detector-only configuration
    if not track.votes:
      return False
    t, cls, p = track.votes[-1]
    allowed = tracker.LEFT_RELEASE_CLASSES if left_intent else tracker.GREEN_FAMILY
    return (0 <= now - t <= tracker.GREEN_VOTE_MAX_AGE_S and cls in allowed and 0 < p <= 1.
            and self._has_go_votes(track, allowed, now))

  def current_release_start(self, track: tracker.Track, now: float, left_intent: bool,
                            min_prob: float | None = None) -> float | None:
    """A new release needs a complete, recent run even when the flag is held."""
    allowed = tracker.LEFT_RELEASE_CLASSES if left_intent else tracker.GREEN_FAMILY
    start = track.release_run_start(allowed, min_prob)
    if (start is not None and max(now - tracker.GREEN_CONFIRM_WINDOW_S, self._release_after) < start
        and 0 <= now - track.votes[-1][0] <= tracker.GREEN_VOTE_MAX_AGE_S):
      return start
    return None

  def release_votes(self, track: tracker.Track, now: float, left_intent: bool) -> tuple[float, tuple[float, int, float]] | None:
    """(start of the green run, newest vote that carries it) if the red of this track may end now, else None.

    To the left the vote says GREEN_LEFT only if the whole run does, else LEFT.
    Straight on at a stop the vote can come from the other head of the pair. The followed track stays the same.
    """
    start = self.current_release_start(track, now, left_intent)
    if start is not None:
      t, cls, p = track.votes[-1]
      if left_intent and not self._all_green_left(track, start):
        cls = tracker.LampClass.LEFT
      return start, (t, cls, p)
    start = self.current_release_start(track, now, False, VOUCHED_GREEN_PROB)
    if left_intent or self._standstill_since is None or start is None or not self.tracker.go_after_red(track.track_id, now):
      return None
    for head in self.tracker.tracks:
      if (head is not track and head.votes and head.votes[-1][0] == track.votes[-1][0] and _same_bar(head, track)
          and self.tracker.go_after_red(head.track_id, now) and abs(head.red_confirmed_s - track.red_confirmed_s) <= PAIR_SYNC_S
          and self.current_release_start(head, now, False) is not None):
        return start, head.votes[-1]
    return None

  @staticmethod
  def _all_green_left(track: tracker.Track, start: float) -> bool:
    """Every vote of the run shows green and the arrow, and it follows the red: a plain green before it belongs to a
    head without an arrow that is misread (12-16 16:42: 23 looks green, then 4 with an arrow). One or two are noise."""
    greens = 0
    for t, cls, p in reversed(track.votes):
      if t >= start:
        if cls != tracker.LampClass.GREEN_LEFT:
          return False
      elif cls in tracker.ONSET_RED_CLASSES and p >= tracker.RED_LIKELY_MIN_PROB:
        break
      greens += cls == tracker.LampClass.GREEN
    return track.plain_green_after_red < 3 and greens < 3

  def green_arrow_ok(self, track: tracker.Track, now: float) -> bool:
    """A late blinker needs both lamps on the same head, even after colour confirmation."""
    if (self.classifier is None or self.last_state != tracker.SignalState.greenLeft or self.last_red_likely
        or self.confirmed_go_track_id != track.track_id or not self.tracker.go_after_red(track.track_id, now)
        or not track.votes):
      return False
    t, cls, p = track.votes[-1]
    if not (0.0 <= now - t <= tracker.GREEN_VOTE_MAX_AGE_S and cls == tracker.LampClass.GREEN_LEFT
            and tracker.GREEN_RELEASE_PROB <= p <= 1.0):
      return False
    after = max(self._release_after, now - tracker.GREEN_CONFIRM_WINDOW_S)
    times = []
    for t, cls, p in track.votes:
      if after < t <= now and cls != tracker.LampClass.OFF:
        if cls != tracker.LampClass.GREEN_LEFT:
          return False
        if tracker.GREEN_RELEASE_PROB <= p <= 1.0:
          times.append(t)
    return (len(times) >= tracker.GREEN_CONFIRM_VOTES and times[-1] - times[0] >= tracker.GREEN_CONFIRM_MIN_SPAN_S
            and all(a < b for a, b in zip(times, times[1:], strict=False)) and self._all_green_left(track, times[0]))

  def _update_release(self, track: tracker.Track | None, now: float, left_intent: bool) -> None:
    allowed = tracker.LEFT_RELEASE_CLASSES if left_intent else tracker.GREEN_FAMILY
    if track is not None and self.tracker.go_after_red(track.track_id, now):
      if (self.last_released and self.release_track_id == track.track_id and self.release_left_intent == left_intent
          and not track.release_conflict_since(self.release_run_start, allowed)):
        return
      release = self.release_votes(track, now, left_intent)
      if release is not None:
        self.last_released = True
        self.release_track_id = track.track_id
        self.release_run_start = release[0]
        self.release_left_intent = left_intent
        return
    self.last_released = False
    self.release_track_id = -1
    self.release_run_start = 0.0

  def process(self, data, width: int, height: int, stride: int, uv_offset: int, geom: crops.ViewGeometry, **infer_kwargs) -> FrameOutput:
    """prepare() + infer() convenience (tests/soak); tlvd splits them."""
    view = infer_kwargs.pop("view", None)
    if view is None:
      view = self.next_view()
    self.prepare(data, width, height, stride, uv_offset, geom)
    return self.infer(view, geom, **infer_kwargs)
