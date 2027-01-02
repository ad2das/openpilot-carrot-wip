"""Pure traffic-light tracking and signal-state logic for the carrot TLV detector.

No openpilot messaging imports, so everything here is unit-testable on a PC.
Coordinates are full-frame road-camera pixels (1928x1208 on a C3X); distances are
metres. Class ids follow CONTRACT.md:

  0 RED, 1 YELLOW, 2 GREEN, 3 RED_LEFT, 4 GREEN_LEFT, 5 RED_YELLOW, 6 LEFT, 7 OFF
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

HOUSING_HEIGHT_M = 0.35
# Drop a tracked light after this many consecutive detect frames in which its
# predicted box was inside the detector's crop but no detection matched it.
VIEW_MISS_LIMIT = 3


class LampClass(IntEnum):
  RED = 0
  YELLOW = 1
  GREEN = 2
  RED_LEFT = 3
  GREEN_LEFT = 4
  RED_YELLOW = 5
  LEFT = 6
  OFF = 7


class SignalState(IntEnum):
  none = 0
  red = 1
  yellow = 2
  green = 3
  left = 4
  redLeft = 5
  greenLeft = 6
  # Graded state (CONTRACT.md High-speed approach): one strong red detection on
  # the relevant track, not yet confirmed. Advisory only; never a lamp class.
  redLikely = 7


RED_FAMILY = (LampClass.RED, LampClass.RED_LEFT, LampClass.RED_YELLOW)
GREEN_FAMILY = (LampClass.GREEN, LampClass.GREEN_LEFT)
ARROW_CLASSES = (LampClass.RED_LEFT, LampClass.GREEN_LEFT, LampClass.LEFT)
SLOW_CLASSES = (LampClass.YELLOW, LampClass.GREEN, LampClass.GREEN_LEFT, LampClass.LEFT)

# Lamp-classifier confirmation counts VOTES BY TIME, not frames (CONTRACT.md).
# Red is confirmed fast but must not override a conflicting green vote in the
# same window; green/yellow/left keep the stricter 6-in-1.2 s rule.
CLASSIFIER_RED_WINDOW_S = 0.6
CLASSIFIER_RED_VOTES = 3
CLASSIFIER_SLOW_WINDOW_S = 1.2
CLASSIFIER_SLOW_VOTES = 6
# Red confirmation reads 3 red votes (and the green-family veto) in this
# longer window (W121 L1b): far lights get votes every 0.1-0.25 s and the
# 0.6 s window starved 100 km/h approaches (C3). red_likely keeps 0.6 s.
CLASSIFIER_RED_CONFIRM_WINDOW_S = 1.2
# Graded redLikely: one strong red vote (probability >= 0.6) is enough.
RED_LIKELY_MIN_PROB = 0.6
# W175 onset-strict red (W172/W174 replay): a NEW red needs straight/left red
# votes at p >= 0.6, and RED_YELLOW counts as neither red nor a green veto. The
# pipeline applies it only while the machine is not red and nothing red-family
# was published in the last ONSET_GATE_S, so a red already in progress keeps
# today's rules. RED_FAMILY itself is unchanged.
ONSET_RED_CLASSES = (LampClass.RED, LampClass.RED_LEFT)
ONSET_RED_MIN_PROB = 0.6
ONSET_GATE_S = 2.0
# Two equal red lamps side by side are a warning gantry, not a signal (beacons.py,
# route 58b 19:12). Such looks keep a new red or yellow from starting while they are
# a third of the red/yellow votes in this window: one wrong look costs one vote. The
# pipeline forgets them all while the state is red, so they never lift a red.
TWIN_CLASSES = RED_FAMILY + (LampClass.YELLOW,)
TWIN_VETO_SHARE = 3
TWIN_WINDOW_S = 0.6
TWIN_EGO_MAX_AGE_S = 0.5
# A message board with a red and a green word (lookalikes.py) keeps a new red from starting
# in the same window. Only votes that claim more than one lamp are looked at, one look
# alone does nothing, and the looks must be more than half of the red votes. All but a few
# boards were met above 50 km/h. A car that slows for a real light gets its red below that.
BOARD_CLASSES = (LampClass.RED_LEFT, LampClass.RED_YELLOW)
BOARD_MIN_LOOKS = 2
BOARD_MIN_V_MPS = 50. / 3.6
# Looks at a speed-limit sign are no red votes (pipeline.py). As long as they are 40 % of the looks
# in the red window they also keep a new red from starting: single photos, half a second apart,
# miss the sign. A light that turns red right after a sign is taken up after 0.8 s instead of 0.3 s.
SIGN_MIN_LOOKS = 2
# The picture network (board_net.py) scores each red vote: above 0 something else than a
# signal is more likely. Two scores above this, and the mean of the last seconds too, keep
# a new red from starting. One wrong picture does nothing. From 50 km/h a mean above 0 is enough, and as long as the first
# two do not clearly show a signal a third is taken at once: a picture 0.1 s later says as much as one half a second later.
LOOK_WINDOW_S = 2.
OTHER_MIN_LOOKS = 2
OTHER_MIN_SCORE = 1.
DECIDED_LOOKS = 3
DECIDED_SCORE = -2.
NEXT_LOOK_S = .3             # no third look by then (the light is too small or cut off): the first two decide
# With this mean and not one score below OTHER_MIN_SCORE, two looks count more than the yellow before the red, and four end
# a red. All lights the red came from count together: the lamps of a truck take turns, each is followed
# for half a second only. Less sure looks must not end it: in rain some signals scored above 0 (10-24 18:43:07).
SURE_SCORE = 2.5
SURE_AFTER_YELLOW_LOOKS = 2
SURE_IN_RED_LOOKS = 4
# A proven signal may be braked for early (tlv_stop_tiers.EARLY_A_START): its pictures look like a
# signal, and its elevation grows with the metres driven as that of a light standing 2.5-9 m above the camera
# does. The lamps of a truck ahead stay where they are.
PROVEN_MIN_LOOKS = 3
PROVEN_SCORE = -3.
STANDING_WINDOW_S = 3.5
STANDING_MIN_VOTES = 5
STANDING_MIN_M = 12.
STANDING_MAX_SCATTER = .2       # of the distance; 99 % of the real signals of 17 days stay below it
STANDING_HEIGHT_M = (2.5, 9.)
# W150: release a held red when the newest votes are all green-family/left at
# GREEN_RELEASE_PROB with no newer red vote. WREL4 (2026-10-23): N=4/P=0.75
# replaces CP1's N=3/P=0.80. Route 477 dusk green voted 0.756-0.776 and never
# released. N4@0.75 is modelled at 0.171x the 4-vote confirm (N3@0.80 0.682x,
# +1 wrong vote 0.212x), with 0 real-log false releases (W178 section 4).
# This lifts the red only (state -> none); green still needs the W143 confirm.
GREEN_RELEASE_VOTES = 4
GREEN_RELEASE_PROB = 0.75
GREEN_VOTE_MAX_AGE_S = 0.30  # Same window as the model start cue.
GREEN_RELEASE_CLASSES = (LampClass.GREEN, LampClass.GREEN_LEFT, LampClass.LEFT)
LEFT_RELEASE_CLASSES = (LampClass.GREEN_LEFT, LampClass.LEFT)
# W143: green/go confirmation is vote-based in a longer window. Field classify
# cadence on route 450 is clsHz 2.6-3.2 (budget-limited), so the old 6-in-1.2 s
# rule was nearly unreachable and the launch green arrived ~3.5 s late. 4 votes
# in 1.6 s with a >= 0.6 s span and no red-family vote in the window confirms.
# All 7 green-family votes seen while state was red in the tlvrec archive
# (10-15..10-18) were real greens; never one on a lit red lamp.
GREEN_CONFIRM_WINDOW_S = 1.6
GREEN_CONFIRM_VOTES = 4
GREEN_CONFIRM_MIN_SPAN_S = 0.6
# Groups whose votes may confirm together (a green+left lamp alternates between
# the plain and arrow class as the classifier sees it).
GO_GROUPS = ((LampClass.GREEN, LampClass.GREEN_LEFT), (LampClass.LEFT,))
# Classifier votes keep a track alive this long after the last detection, so a
# slow detector cadence cannot drop a light the fast classifier still sees.
VOTE_TRACK_KEEP_S = 0.75
# Same-track green (W74D): a TLV green/left start edge is only valid from the
# tracked light that was confirmed red/redLeft within this window.
GO_AFTER_RED_WINDOW_S = 120.0
# GAR1 (11-27 13:23 Palisade): the red light was re-identified 27 -> 28 -> 31 -> 33
# while red, so the same-track goAfterRed credit was lost and the car braked to the
# line on a green. A NEW track inherits red history (never votes) from one
# parent proven to be the same light: an unmatched alive track, or one dropped by
# miss expiry <= INHERIT_GRAVE_S ago (never a frame-exit drop), whose ego-predicted
# box passes the anisotropic position gate and both size-ratio gates, whose red is
# <= INHERIT_RED_MAX_AGE_S old and not green-confirmed since, and which is fewer than
# MAX_INHERIT_HOPS links from a self-confirmed red. A detector re-match of a live
# parent revokes the credit (two co-existing lights, not a re-ID).
INHERIT_GRAVE_S = 1.0
INHERIT_GRAVE_MAX = 16
INHERIT_RED_MAX_AGE_S = 5.0
MAX_INHERIT_HOPS = 3
INHERIT_DX_W = 1.2
INHERIT_DY_H = 3.0
INHERIT_W_RATIO = (0.70, 1.43)
INHERIT_H_RATIO = (0.67, 1.50)
INHERIT_MIN_RANGE_M = 5.0
GO_CLASSES = (LampClass.GREEN, LampClass.GREEN_LEFT, LampClass.LEFT)
# GAR1 R7 (11-27 Neon GAR3 5a): an inherited red counts only after the new track's own first
# deciding vote is red/redLeft at p >= 0.6. A green/left/yellow first vote drops it (a light born
# green is a misread or a neighbouring head, 000004c0 08:02:39 / 000004e3 07:51:30).
INHERIT_CONFIRM_MIN_PROB = RED_LIKELY_MIN_PROB
INHERIT_DROP_CLASSES = GO_CLASSES + (LampClass.YELLOW,)
INHERIT_PENDING_MAX_VOTES = 2   # undecided votes (OFF, RED_YELLOW, red/redLeft p < 0.6) a pending credit survives
INHERIT_PENDING_MAX_S = 0.5     # no deciding red vote within this after the re-ID -> the credit is dropped
# W139c fast-road phantom gate support: count the detector matches (and creation)
# of a track in this window. W139b showed >= 2 distinct detect cycles within
# 2.5 s separates most high-speed phantom lamps (roof markers, LED boards,
# isolated dots) from real lights, which keep the relevant track supported.
DET_SUPPORT_WINDOW_S = 2.5
# select_relevant default distance gate. W101 sweep (gates 120/160/200/240 m x
# r3b/r8s50/r8t100s x 60/80/100 km/h, seeds 0..99, measured R8A curves, after
# the full-frame-focal and odometry-decay fixes): 120 m is the smallest gate
# with s50 80 km/h P(d_confirm >= stop need) >= 0.9 x the 240 m value
# (0.88 vs 0.92; threshold 0.828), so no increase over the old default is
# warranted; 160 m is the smallest gate at full parity with 240 m (0.92).
RELEVANT_MAX_DISTANCE_M = 120.0
# In a left lane the lights of the own road hang up to 6 m to the right (12-26 11:23 and 15:21, 12-19 15:07). They count when
# no light is nearer to the path, and only below this speed: none of 12 such reds above it was for the car. Only a light
# that is or was red: the green of a light the car passed ended the red of the next one for 1 s (12-26 10:04).
RIGHT_LATERAL_M = 6.0
RIGHT_MAX_DISTANCE_M = 60.0
RIGHT_MAX_KPH = 40.0
# Tiered gate (W115 A5): nearest-path light within 120 m first; only when none
# qualifies, look at (120, 200] m. W115: s50a + classifier-only, 80 km/h
# P(confirm >= stop need) 0.94 -> 0.98, 100 km/h 0 -> 0.65, phantom red 0.
# Far tier is blocked while an unconfirmed track sits in the near tier (W117B).
RELEVANT_FAR_MAX_DISTANCE_M = 200.0

# (window frames, required hits). Asymmetric on purpose: red is confirmed fast
# (safety stop), green is confirmed slowly (never start on a flicker).
CONFIRM_WINDOWS: dict[LampClass, tuple[int, int]] = {
  LampClass.RED: (4, 3),
  LampClass.RED_LEFT: (4, 3),
  LampClass.RED_YELLOW: (4, 3),
  LampClass.YELLOW: (6, 4),
  LampClass.GREEN: (8, 6),
  LampClass.GREEN_LEFT: (8, 6),
  LampClass.LEFT: (8, 6),
  LampClass.OFF: (6, 4),
}

LAMP_TO_STATE = {
  LampClass.RED: SignalState.red,
  LampClass.RED_YELLOW: SignalState.red,
  LampClass.RED_LEFT: SignalState.redLeft,
  LampClass.YELLOW: SignalState.yellow,
  LampClass.GREEN: SignalState.green,
  LampClass.GREEN_LEFT: SignalState.greenLeft,
  LampClass.LEFT: SignalState.left,
}


def lamp_state_for(cls: int) -> SignalState | None:
  """Signal state for a confirmed lamp class; None means "no evidence"."""
  try:
    return LAMP_TO_STATE.get(LampClass(int(cls)))
  except ValueError:
    return None


@dataclass
class Detection:
  cls: int
  score: float
  x1: float
  y1: float
  x2: float
  y2: float

  @property
  def cx(self) -> float:
    return 0.5 * (self.x1 + self.x2)

  @property
  def cy(self) -> float:
    return 0.5 * (self.y1 + self.y2)

  @property
  def width(self) -> float:
    return max(0.0, self.x2 - self.x1)

  @property
  def height(self) -> float:
    return max(0.0, self.y2 - self.y1)

  @property
  def box(self) -> tuple[float, float, float, float]:
    return self.x1, self.y1, self.x2, self.y2


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
  ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
  ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
  iw, ih = ix2 - ix1, iy2 - iy1
  if iw <= 0.0 or ih <= 0.0:
    return 0.0
  inter = iw * ih
  area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
  area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
  union = area_a + area_b - inter
  return inter / union if union > 0.0 else 0.0


def _box_diag(box: tuple[float, float, float, float]) -> float:
  return float(np.hypot(box[2] - box[0], box[3] - box[1]))


def _centre_inside(box: tuple[float, float, float, float], rect: tuple[float, float, float, float]) -> bool:
  """True when the box centre is inside rect = (x0, y0, x1, y1)."""
  cx = 0.5 * (box[0] + box[2])
  cy = 0.5 * (box[1] + box[3])
  return rect[0] <= cx <= rect[2] and rect[1] <= cy <= rect[3]


def _center_distance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
  return float(np.hypot(0.5 * (a[0] + a[2]) - 0.5 * (b[0] + b[2]), 0.5 * (a[1] + a[3]) - 0.5 * (b[1] + b[3])))


def match_score(a: tuple[float, float, float, float], b: tuple[float, float, float, float],
                 center_factor: float = 0.35) -> float:
  """Association score in [0, 1]: IoU first, centre proximity as fallback."""
  overlap = iou(a, b)
  if overlap > 0.0:
    return overlap
  limit = center_factor * max(_box_diag(a), _box_diag(b), 1.0)
  dist = _center_distance(a, b)
  if dist < limit:
    return 0.1 * (1.0 - dist / limit)
  return 0.0


def inherit_cost(pred: tuple[float, float, float, float], box: tuple[float, float, float, float]) -> float | None:
  """GAR1 same-light gate: normalized cost (<= 1.0) or None when box is not the predicted light."""
  pw, ph = pred[2] - pred[0], pred[3] - pred[1]
  dw, dh = box[2] - box[0], box[3] - box[1]
  if min(pw, ph, dw, dh) <= 0.0:
    return None
  mw, mh = min(pw, dw), min(ph, dh)
  dx = abs(0.5 * (box[0] + box[2]) - 0.5 * (pred[0] + pred[2]))
  dy = abs(0.5 * (box[1] + box[3]) - 0.5 * (pred[1] + pred[3]))
  if dx > INHERIT_DX_W * mw or dy > INHERIT_DY_H * mh:
    return None
  if not (INHERIT_W_RATIO[0] <= dw / pw <= INHERIT_W_RATIO[1] and INHERIT_H_RATIO[0] <= dh / ph <= INHERIT_H_RATIO[1]):
    return None
  return max(dx / (INHERIT_DX_W * mw), dy / (INHERIT_DY_H * mh))


def _drop_inherited_red(track: Track) -> None:
  track.red_confirmed_s = None
  track.red_hops = 0
  track.inherited_from = ()
  track.inherit_pending_since = None
  track.inherit_pending_votes = 0


def _settle_inherited_red(track: Track, now: float, cls: int, prob: float) -> None:
  """GAR1 R7: this track's own first deciding vote keeps or drops an inherited red."""
  if now - track.inherit_pending_since > INHERIT_PENDING_MAX_S:
    _drop_inherited_red(track)
  elif cls in ONSET_RED_CLASSES and prob >= INHERIT_CONFIRM_MIN_PROB:
    track.inherit_pending_since = None
    track.inherit_pending_votes = 0
  elif cls in INHERIT_DROP_CLASSES:
    _drop_inherited_red(track)
  else:
    track.inherit_pending_votes += 1
    if track.inherit_pending_votes > INHERIT_PENDING_MAX_VOTES:
      _drop_inherited_red(track)


def surely_other(scores: list[float], min_looks: int) -> bool:
  return len(scores) >= min_looks and min(scores) > OTHER_MIN_SCORE and sum(scores) > SURE_SCORE * len(scores)


def likely_other(scores: list[float]) -> bool:
  """More speaks against a signal than for it. From three pictures on one alone does not decide."""
  return sum(scores) > 0. and (len(scores) < DECIDED_LOOKS or sum(score > 0. for score in scores) >= 2)


def no_signal(lights, now: float) -> bool:
  """The pictures of all lights a red came from surely show something else than a signal, none of them speaks for one."""
  lights = [light for light in lights if light.recent_scores(now)]
  last = max((light.looks[-1][0] for light in lights), default=-math.inf)
  if (now - last > NEXT_LOOK_S   # never because an old picture has just left the window
      or any(light.looks[-1][0] == last and len(light.recent_scores(now)) < OTHER_MIN_LOOKS for light in lights)):
    return False
  return surely_other([score for light in lights for score in light.recent_scores(now)], SURE_IN_RED_LOOKS)


@dataclass
class Track:
  track_id: int
  first_frame: int
  last_frame: int
  cls: int
  score: float
  box: tuple[float, float, float, float]
  view: str
  focal_px: float
  hits: int = 1
  misses: int = 0
  history: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=64))
  # Lamp-classifier votes: (monotonic time, class, probability), bounded deque.
  votes: deque[tuple[float, int, float]] = field(default_factory=lambda: deque(maxlen=32))
  # Last red-family confirmation time (monotonic); the W74D same-track green
  # window. None until this track was ever confirmed red/redLeft.
  red_confirmed_s: float | None = None
  plain_green_after_red: int = 0  # survives vote deque eviction and re-identification
  # GAR1: last green/greenLeft confirmation time (monotonic). A parent that
  # turned green since its red is not a light still showing red; a bare LEFT is
  # red for straight traffic (carrot_serv.py) and never counts here.
  green_confirmed_s: float | None = None
  # Ego-motion anchor: the detection box and odometry state it came from. All
  # four are rewritten whenever the detector matches/creates the track, so
  # predict_box() can propagate the light forward between detector frames.
  anchor_box: tuple[float, float, float, float] | None = None
  anchor_s: float = 0.0
  anchor_psi: float = 0.0
  anchor_t: float = 0.0
  # (height, width) of the box at the last looks, see FramePipeline._without_next_crossing.
  sizes: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=5))
  # Detect frames where the predicted box centre was inside the crop but the
  # detector did not match; VIEW_MISS_LIMIT consecutive drops the track.
  view_misses: int = 0
  # W139c: monotonic times of the detector matches (and creation) of this track,
  # used by the fast-road phantom gate (det_support). Bounded deque.
  det_times: deque[float] = field(default_factory=lambda: deque(maxlen=8))
  # W153: monotonic time this track's box was last verified (detector match or
  # accepted NCC refine). None until the first verification; the standstill
  # stale-box vote needs this to bound how old the box it votes on can be.
  last_verified_s: float | None = None
  # GAR1: links since the last self-confirmed red (0 = own red) and the live parent
  # whose detector re-match revokes an inherited red_confirmed_s.
  red_hops: int = 0
  inherited_from: tuple[int, ...] = ()
  # GAR1: a track donates its red credit at most once (never reset).
  red_donated: bool = False
  # GAR1 R7: creation time of an inherited red not yet confirmed by this track's own red vote
  # (None = no pending credit), and the undecided votes it has taken.
  inherit_pending_since: float | None = None
  inherit_pending_votes: int = 0
  # Times of the votes whose picture showed two equal red lamps (beacons.py).
  twin_times: deque[float] = field(default_factory=lambda: deque(maxlen=32))
  # Times of the votes whose picture showed a message board (lookalikes.py).
  board_times: deque[float] = field(default_factory=lambda: deque(maxlen=32))
  # Last look that showed a speed-limit sign, and the times of all such looks (lookalikes.py).
  sign_s: float | None = None
  sign_times: deque[float] = field(default_factory=lambda: deque(maxlen=32))
  # (time, score) of each look of the picture network (board_net.py). `held`: they keep the light from starting a red now.
  looks: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=32))
  held: bool = False
  was_yellow: bool = False   # it was followed as a yellow light
  # (time, metres driven, 1 / elevation) of the votes on a measured box, see standing().
  climb: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=64))

  @property
  def cx(self) -> float:
    return 0.5 * (self.box[0] + self.box[2])

  @property
  def cy(self) -> float:
    return 0.5 * (self.box[1] + self.box[3])

  @property
  def height(self) -> float:
    return max(0.0, self.box[3] - self.box[1])

  def evidence(self, frame_idx: int, cls: int, window: int) -> int:
    return sum(1 for f, c in self.history if c == cls and f > frame_idx - window)

  def confirmed(self, frame_idx: int) -> tuple[int, float] | None:
    """(cls, confidence) once the class meets its M-of-N window, else None."""
    best: tuple[int, float] | None = None
    for cls, (window, needed) in CONFIRM_WINDOWS.items():
      hits = self.evidence(frame_idx, cls, window)
      if hits >= needed:
        conf = hits / window
        if best is None or conf > best[1]:
          best = (int(cls), conf)
    return best

  def twin(self, now: float, min_looks: int = 1) -> bool:
    """The recent red votes of this track come from a pair of warning lamps."""
    start = now - TWIN_WINDOW_S
    looks = sum(1 for t in self.twin_times if t > start)
    return looks >= min_looks and TWIN_VETO_SHARE * looks >= sum(1 for t, c, _ in self.votes if t > start and c in TWIN_CLASSES)

  def board(self, now: float) -> bool:
    """The recent red votes of this track come from a message board."""
    start = now - TWIN_WINDOW_S
    looks = sum(1 for t in self.board_times if t > start)
    return looks >= BOARD_MIN_LOOKS and 2 * looks > sum(1 for t, c, _ in self.votes if t > start and c in RED_FAMILY)

  def sign(self, now: float) -> bool:
    """A speed-limit sign that some looks miss: a second sign hangs beside it, or the box slipped off."""
    start = now - CLASSIFIER_RED_CONFIRM_WINDOW_S
    looks = sum(1 for t in self.sign_times if t > start)
    return looks >= SIGN_MIN_LOOKS and 3 * looks >= 2 * sum(1 for t, c, _ in self.votes if t > start and c in RED_FAMILY)

  def recent_scores(self, now: float) -> list[float]:
    return [score for t, score in self.looks if t > now - LOOK_WINDOW_S]

  def undecided(self, now: float) -> bool:
    """The first pictures do not clearly show a signal, and the next one is on its way."""
    scores = self.recent_scores(now)
    if not scores or max(scores) <= 0.:
      return False
    return len(scores) < DECIDED_LOOKS and sum(scores) > DECIDED_SCORE * len(scores) and now - self.looks[-1][0] <= NEXT_LOOK_S

  def other(self, now: float, likely: bool = False) -> bool:
    """The recent pictures show something else than a signal: a truck, a board, a shop. `likely`: it need not be sure."""
    scores = self.recent_scores(now)
    if likely:
      return likely_other(scores) or self.undecided(now)
    return (sum(score > OTHER_MIN_SCORE for score in scores) >= OTHER_MIN_LOOKS
            and sum(scores) > OTHER_MIN_SCORE * len(scores))

  def surely_other(self, now: float) -> bool:
    return surely_other(self.recent_scores(now), SURE_AFTER_YELLOW_LOOKS)

  def standing(self, now: float) -> bool:
    """The light comes closer as fast as the car drives. 1 / elevation = distance / height falls by 1 / height per metre."""
    votes = [(s, inverse) for t, s, inverse in self.climb if t > now - STANDING_WINDOW_S]
    if len(votes) < STANDING_MIN_VOTES or votes[-1][0] - votes[0][0] < STANDING_MIN_M:
      return False
    driven, inverse = np.array(votes).T
    slope, start = np.polyfit(driven, inverse, 1)
    low, high = STANDING_HEIGHT_M
    return bool(-1. / low < slope < -1. / high
                and np.std(slope * driven + start - inverse) < STANDING_MAX_SCATTER * np.mean(inverse))

  def proven(self, now: float) -> bool:
    """A standing signal: neither its pictures nor its movement point to something else."""
    scores = self.recent_scores(now)
    return len(scores) >= PROVEN_MIN_LOOKS and sum(scores) < PROVEN_SCORE * len(scores) and self.standing(now)

  def classifier_confirmed(self, now: float, onset_strict: bool = False) -> tuple[int, float] | None:
    """(cls, confidence) from classifier votes counted by TIME, else None.

    Red family: >= 3 votes within the last 1.2 s (CLASSIFIER_RED_CONFIRM_WINDOW_S)
    and no green-family vote in that window. W143: green/left (GO_GROUPS) need
    4 votes in 1.6 s spanning >= 0.6 s with no red-family vote in the window;
    yellow keeps the strict >= 6 votes in 1.2 s. Red is evaluated first so a
    stale green cannot delay a safety stop. W175: with onset_strict, only
    ONSET_RED_CLASSES at p >= ONSET_RED_MIN_PROB count as red, and RED_YELLOW is
    not a green veto either. A pair of warning lamps (twin) is neither red nor yellow,
    a message board is nothing at all.
    """
    twin = self.twin(now)
    red_set = ONSET_RED_CLASSES if onset_strict else RED_FAMILY
    min_p = ONSET_RED_MIN_PROB if onset_strict else 0.0
    red_votes = [c for t, c, p in self.votes
                 if t > now - CLASSIFIER_RED_CONFIRM_WINDOW_S and c in red_set and p >= min_p]
    green_votes = [c for t, c, _ in self.votes if t > now - CLASSIFIER_RED_CONFIRM_WINDOW_S and c in GREEN_FAMILY]
    if len(red_votes) >= CLASSIFIER_RED_VOTES and not green_votes and not twin:
      if self.board(now) or self.sign(now) or self.held:
        return None    # older yellow votes must not take over
      return int(_most_common(red_votes)), min(1.0, len(red_votes) / CLASSIFIER_RED_VOTES)
    best: tuple[int, float] | None = None
    win = [(t, c) for (t, c, _p) in self.votes if t > now - GREEN_CONFIRM_WINDOW_S]
    no_red = not any(c in red_set for _t, c in win)
    for group in GO_GROUPS:
      gv = [(t, c) for (t, c) in win if c in group]
      if (no_red and len(gv) >= GREEN_CONFIRM_VOTES
          and gv[-1][0] - gv[0][0] >= GREEN_CONFIRM_MIN_SPAN_S):
        counts: dict[int, int] = {}
        for _t, c in gv:
          counts[c] = counts.get(c, 0) + 1
        top = max(counts.values())
        tied = [c for c, n in counts.items() if n == top]
        cls = gv[-1][1] if len(tied) > 1 else tied[0]
        conf = min(1.0, len(gv) / GREEN_CONFIRM_VOTES)
        if best is None or conf > best[1]:
          best = (int(cls), conf)
    hits = sum(1 for t, c, _ in self.votes if t > now - CLASSIFIER_SLOW_WINDOW_S and c == LampClass.YELLOW)
    if hits >= CLASSIFIER_SLOW_VOTES and not twin:
      conf = min(1.0, hits / CLASSIFIER_SLOW_VOTES)
      if best is None or conf > best[1]:
        best = (int(LampClass.YELLOW), conf)
    return best

  def classifier_red_likely(self, now: float, onset_strict: bool = False) -> bool:
    """True when the LATEST vote is a strong red vote inside the red window."""
    if not self.votes:
      return False
    t, cls, prob = self.votes[-1]
    if t <= now - CLASSIFIER_RED_WINDOW_S:
      return False
    red_set = ONSET_RED_CLASSES if onset_strict else RED_FAMILY
    return cls in red_set and prob >= RED_LIKELY_MIN_PROB and not (self.twin(now) or self.board(now) or self.sign(now) or self.held)

  def det_support(self, now: float, window_s: float = DET_SUPPORT_WINDOW_S) -> int:
    """W139c: detector matches (and creation) within (now - window_s, now]."""
    return sum(1 for t in self.det_times if now - window_s < t <= now)

  def released(self) -> bool:
    """W150: the newest GREEN_RELEASE_VOTES votes are all release-class at
    prob >= GREEN_RELEASE_PROB and no red-family vote is newer than them.

    A release lifts a held red; it is NOT a green confirmation. The state
    machine is left alone (FramePipeline only reports the flag), so the green
    still has to pass the W143 confirm before it can start anything, and
    without a model cue the red keeps its normal off_timeout.
    """
    return self.release_run_start(GREEN_RELEASE_CLASSES) is not None

  def release_run_start(self, allowed: tuple[LampClass, ...], min_prob: float | None = None) -> float | None:
    """First vote of a complete run for the requested movement, if present."""
    min_prob = GREEN_RELEASE_PROB if min_prob is None else min_prob
    votes = list(self.votes)
    if len(votes) < GREEN_RELEASE_VOTES:
      return None
    run = votes[-GREEN_RELEASE_VOTES:]
    if not all(math.isfinite(t) and cls in allowed and min_prob <= prob <= 1.0 for t, cls, prob in run):
      return None
    if any(a[0] >= b[0] for a, b in zip(run, run[1:], strict=False)):
      return None
    if any(cls in RED_FAMILY and t > run[0][0] for t, cls, _p in votes):
      return None
    return run[0][0]

  def release_conflict_since(self, t: float, allowed: tuple[LampClass, ...]) -> bool:
    """An unlit lamp or weak compatible vote may bridge a gap. A conflicting colour ends it."""
    return any(vt > t and cls != LampClass.OFF and cls not in allowed for vt, cls, _p in self.votes)


def _most_common(values: list[int]) -> int:
  counts: dict[int, int] = {}
  for value in values:
    counts[value] = counts.get(value, 0) + 1
  return max(counts, key=lambda value: (counts[value], value))


def onset_strict_active(machine_state, last_red_pub_s: float | None, now: float) -> bool:
  """W175: True when a NEW red must pass the onset-strict vote rules."""
  if machine_state in (SignalState.red, SignalState.redLeft):
    return False
  return last_red_pub_s is None or now - last_red_pub_s > ONSET_GATE_S


class EgoOdometry:
  """Integrated ego motion (s metres, psi radians) for track prediction.

  update() feeds one sample; None/NaN inputs keep the previous v/yaw, and dt is
  clamped to [0, 0.2] s so a scheduling hiccup cannot integrate a huge jump.
  """

  def __init__(self) -> None:
    self.s = 0.0
    self.psi = 0.0
    self._last_now: float | None = None
    self._v: float | None = None
    self._yaw: float | None = None
    self._v_s = self._yaw_s = -math.inf

  def straight_at(self, now: float, min_v_mps: float, max_yaw_rps: float) -> bool:
    """Moving at least this fast and not turning. False unless both samples are recent."""
    return (now - min(self._v_s, self._yaw_s) <= TWIN_EGO_MAX_AGE_S
            and self._v >= min_v_mps and abs(self._yaw) <= max_yaw_rps)

  def update(self, now: float, v_ego_mps: float | None, yaw_rate_rps: float | None) -> None:
    now = float(now)
    if self._last_now is not None:
      dt = min(max(now - self._last_now, 0.0), 0.2)
      if self._v is not None:
        self.s += self._v * dt
      if self._yaw is not None:
        self.psi += self._yaw * dt
    self._last_now = now
    if v_ego_mps is not None and math.isfinite(float(v_ego_mps)):
      self._v = float(v_ego_mps)
      self._v_s = now
    if yaw_rate_rps is not None and math.isfinite(float(yaw_rate_rps)):
      self._yaw = float(yaw_rate_rps)
      self._yaw_s = now


@dataclass(frozen=True)
class EgoFrame:
  """Per-frame camera geometry + odometry snapshot for ego-motion prediction."""
  odo: EgoOdometry
  focal_px: float
  foe_x: float
  foe_y: float
  image_w: int
  image_h: int


def predict_box(track: Track, odo: EgoOdometry, *, focal_px: float, foe_x: float, foe_y: float,
                image_w: int, image_h: int) -> tuple[float, float, float, float]:
  """Ego-motion predicted full-frame box for a track (flat-ground pinhole).

  The anchor box is scaled about the FOE by k = d0 / (d0 - ds) (clamped to 2x;
  k = 1 when the geometry is unusable or the light is nearly reached) and then
  shifted by the yaw change. Sign: openpilot convention has positive
  yawRate/psi = LEFT turn; a static object then moves to +x (right) in the
  image, hence x' += focal_px * tan(psi - psi_anchor). image_w/image_h are
  accepted for caller symmetry; the result is not clamped.
  """
  anchored = track.anchor_box is not None
  box = track.anchor_box if anchored else track.box
  anchor_s = track.anchor_s if anchored else odo.s
  anchor_psi = track.anchor_psi if anchored else odo.psi
  x1, y1, x2, y2 = (float(v) for v in box)
  d0 = estimate_distance_m(max(0.0, y2 - y1), focal_px)
  ds = odo.s - anchor_s
  dpsi = odo.psi - anchor_psi
  if not math.isfinite(d0) or ds < 0.0 or d0 - ds < 5.0:
    k = 1.0
  else:
    k = min(2.0, d0 / (d0 - ds))
  cx = 0.5 * (x1 + x2)
  cy = 0.5 * (y1 + y2)
  ncx = foe_x + (cx - foe_x) * k + focal_px * math.tan(dpsi)
  ncy = foe_y + (cy - foe_y) * k
  w = (x2 - x1) * k
  h = (y2 - y1) * k
  return (ncx - 0.5 * w, ncy - 0.5 * h, ncx + 0.5 * w, ncy + 0.5 * h)


class TrafficLightTracker:
  """IoU + centre tracker across views, in full-frame coordinates."""

  def __init__(self, center_factor: float = 0.35, max_misses: int = 15) -> None:
    self.center_factor = center_factor
    self.max_misses = max_misses
    self.tracks: list[Track] = []
    self.last_matches: list[tuple[Detection, int]] = []
    self._next_id = 1
    self.graveyard: list[tuple[float, Track]] = []

  def update(self, frame_idx: int, detections: list[Detection], view: str, focal_px: float,
             now: float | None = None, *, predict=None, anchor: tuple[float, float, float] | None = None,
             crop_box: tuple[float, float, float, float] | None = None,
             frame_box: tuple[float, float, float, float] | None = None) -> list[tuple[Detection, int]]:
    """Match detections to tracks; predict() supplies ego-motion predicted boxes.

    `predict(track) -> box` is used for association and the expiry checks;
    without it the stored track boxes are used (legacy behaviour). `anchor` is
    the odometry state (s, psi, t) the new detections belong to; matched and
    created tracks store it so later frames can predict from the anchor.
    `crop_box` is the detector's crop this frame and `frame_box` the full image,
    both full-frame pixels; with them, a track whose predicted centre left the
    frame is dropped, and one unmatched while its predicted centre is inside
    the crop accrues view_misses (VIEW_MISS_LIMIT drops it).
    """
    if now is not None and self.graveyard:
      self.graveyard = [(t, tr) for (t, tr) in self.graveyard if 0.0 <= now - t <= INHERIT_GRAVE_S]
    pred_boxes = [predict(t) if predict is not None else t.box for t in self.tracks]

    pairs: list[tuple[float, int, int]] = []
    for di, det in enumerate(detections):
      for ti, _track in enumerate(self.tracks):
        score = match_score(pred_boxes[ti], det.box, self.center_factor)
        if score > 0.0:
          pairs.append((score, di, ti))
    pairs.sort(key=lambda p: p[0], reverse=True)

    det_to_track: dict[int, int] = {}
    used_tracks: set[int] = set()
    for _, di, ti in pairs:
      if di in det_to_track or ti in used_tracks:
        continue
      det_to_track[di] = ti
      used_tracks.add(ti)

    rematched = {self.tracks[ti].track_id for ti in used_tracks}
    for track in self.tracks:
      if track.inherited_from and any(i in rematched for i in track.inherited_from):
        _drop_inherited_red(track)
    inherit = self._inherit_links(detections, det_to_track, used_tracks, pred_boxes, now, predict,
                                  anchor, focal_px, frame_box)

    def apply_anchor(track: Track) -> None:
      if anchor is not None:
        track.anchor_s, track.anchor_psi, track.anchor_t = float(anchor[0]), float(anchor[1]), float(anchor[2])
      elif now is not None:
        track.anchor_t = float(now)

    matched_track_ids: set[int] = set()
    self.last_matches = []
    for di, det in enumerate(detections):
      if di in det_to_track:
        track = self.tracks[det_to_track[di]]
        track.cls = int(det.cls)
        track.score = float(det.score)
        track.box = det.box
        track.anchor_box = det.box
        apply_anchor(track)
        track.view = view
        track.focal_px = focal_px
        track.last_frame = frame_idx
        track.hits += 1
        track.misses = 0
        track.view_misses = 0
        track.history.append((frame_idx, int(det.cls)))
        if now is not None:
          track.det_times.append(float(now))
          track.last_verified_s = float(now)
        matched_track_ids.add(track.track_id)
        self.last_matches.append((det, track.track_id))
      else:
        track = Track(
          track_id=self._next_id, first_frame=frame_idx, last_frame=frame_idx, cls=int(det.cls),
          score=float(det.score), box=det.box, view=view, focal_px=focal_px,
        )
        track.anchor_box = det.box
        apply_anchor(track)
        track.history.append((frame_idx, int(det.cls)))
        if now is not None:
          track.det_times.append(float(now))
          track.last_verified_s = float(now)
        link = inherit.get(di)
        if link is not None:
          parent, from_grave = link
          track.red_confirmed_s = parent.red_confirmed_s
          track.plain_green_after_red = parent.plain_green_after_red
          track.red_hops = parent.red_hops + 1
          track.inherited_from = parent.inherited_from if from_grave else parent.inherited_from + (parent.track_id,)
          track.inherit_pending_since = float(now)
          track.inherit_pending_votes = 0
        self._next_id += 1
        self.tracks.append(track)
        matched_track_ids.add(track.track_id)
        self.last_matches.append((det, track.track_id))

    for ti, track in enumerate(self.tracks):
      if track.track_id in matched_track_ids:
        continue
      track.misses += 1
      if crop_box is not None and _centre_inside(pred_boxes[ti], crop_box):
        track.view_misses += 1
    keep: list[Track] = []
    for ti, track in enumerate(self.tracks):
      pred = pred_boxes[ti] if ti < len(pred_boxes) else track.box
      if self._alive(track, frame_idx, now, pred=pred, frame_box=frame_box):
        keep.append(track)
      elif now is not None and (frame_box is None or _centre_inside(pred, frame_box)) and self._grave_ok(track, now):
        self.graveyard.append((float(now), track))  # miss expiry only, never a frame exit
    self.tracks = keep
    if len(self.graveyard) > INHERIT_GRAVE_MAX:
      del self.graveyard[:len(self.graveyard) - INHERIT_GRAVE_MAX]
    return self.last_matches

  def _alive(self, track: Track, frame_idx: int, now: float | None, *,
             pred: tuple[float, float, float, float] | None = None,
             frame_box: tuple[float, float, float, float] | None = None) -> bool:
    if pred is not None and frame_box is not None and not _centre_inside(pred, frame_box):
      return False
    if track.view_misses >= VIEW_MISS_LIMIT:
      return False
    if frame_idx - track.last_frame <= self.max_misses:
      return True
    return now is not None and bool(track.votes) and now - track.votes[-1][0] <= VOTE_TRACK_KEEP_S

  @staticmethod
  def _grave_ok(track: Track, now: float) -> bool:
    """GAR1: only a fresh, unspent red credit is worth keeping for a re-ID."""
    red_s = track.red_confirmed_s
    return (red_s is not None and 0.0 <= now - red_s <= INHERIT_RED_MAX_AGE_S
            and track.red_hops < MAX_INHERIT_HOPS and not track.red_donated
            and track.inherit_pending_since is None
            and (track.green_confirmed_s is None or track.green_confirmed_s < red_s))

  @staticmethod
  def _parent_ok(track: Track, pbox: tuple[float, float, float, float], now: float,
                 anchor: tuple[float, float, float],
                 frame_box: tuple[float, float, float, float] | None) -> bool:
    if track.inherit_pending_since is not None:
      return False  # GAR1 R7: an unconfirmed credit is no credit
    red_s = track.red_confirmed_s
    if red_s is None or not (0.0 <= now - red_s <= INHERIT_RED_MAX_AGE_S):
      return False
    if track.red_hops >= MAX_INHERIT_HOPS or track.anchor_box is None:
      return False
    if track.red_donated:
      return False
    if track.green_confirmed_s is not None and track.green_confirmed_s >= red_s:
      return False
    d0 = estimate_distance_m(max(0.0, track.anchor_box[3] - track.anchor_box[1]), track.focal_px)
    ds = float(anchor[0]) - track.anchor_s
    if not math.isfinite(d0) or ds < 0.0 or (ds > 0.0 and d0 - ds < INHERIT_MIN_RANGE_M):
      return False  # predict_box would snap back to k = 1 (tracker.py predict_box)
    return frame_box is None or _centre_inside(pbox, frame_box)

  def _inherit_links(self, detections: list[Detection], det_to_track: dict[int, int], used_tracks: set[int],
                     pred_boxes: list[tuple[float, float, float, float]], now: float | None, predict,
                     anchor: tuple[float, float, float] | None, focal_px: float,
                     frame_box: tuple[float, float, float, float] | None) -> dict[int, tuple[Track, bool]]:
    """GAR1: {det index: (parent, from_graveyard)} for the new tracks that inherit red_confirmed_s."""
    if now is None or predict is None or anchor is None or len(det_to_track) == len(detections):
      return {}
    pool: list[tuple[Track, tuple[float, float, float, float], bool]] = []
    for ti, track in enumerate(self.tracks):
      if ti not in used_tracks:
        pool.append((track, pred_boxes[ti], False))
    for _t_drop, track in self.graveyard:
      pool.append((track, predict(track), True))
    parents = [p for p in pool if self._parent_ok(p[0], p[1], now, anchor, frame_box)]
    if not parents:
      return {}
    cands: list[tuple[float, int, int]] = []
    for di, det in enumerate(detections):
      if di in det_to_track:
        continue
      for pi, (_track, pbox, _g) in enumerate(parents):
        cost = inherit_cost(pbox, det.box)
        if cost is not None:
          cands.append((cost, di, pi))
    cands.sort()
    out: dict[int, tuple[Track, bool]] = {}
    used_p: set[int] = set()
    for _cost, di, pi in cands:
      if di in out or pi in used_p:
        continue
      out[di] = (parents[pi][0], parents[pi][2])
      parents[pi][0].red_donated = True
      used_p.add(pi)
    consumed = {id(track) for track, from_grave in out.values() if from_grave}
    if consumed:
      self.graveyard = [(t, tr) for (t, tr) in self.graveyard if id(tr) not in consumed]
    return out

  def confirmed(self, frame_idx: int) -> list[tuple[Track, int, float]]:
    out: list[tuple[Track, int, float]] = []
    for track in self.tracks:
      result = track.confirmed(frame_idx)
      if result is not None:
        cls, conf = result
        out.append((track, cls, conf))
    return out

  def record_votes(self, now: float, votes: list[tuple[int, int, float]]) -> None:
    """Append lamp-classifier votes: (track_id, class, probability)."""
    by_id = {track.track_id: track for track in self.tracks}
    for track_id, cls, prob in votes:
      track = by_id.get(int(track_id))
      if track is not None:
        track.votes.append((float(now), int(cls), float(prob)))
        if track.red_confirmed_s is not None and int(cls) == LampClass.GREEN:
          track.plain_green_after_red += 1
        if track.inherit_pending_since is not None:
          _settle_inherited_red(track, float(now), int(cls), float(prob))

  def confirm_track(self, track: Track, frame_idx: int, now: float,
                    use_classifier: bool, onset_strict: bool = False) -> tuple[int, float] | None:
    """Best confirmation for one track: classifier votes OR the detector belt.

    Red-family results win over non-red ones (safety), otherwise the higher
    confidence wins. With no classifier this is exactly track.confirmed().
    onset_strict (W175) only narrows the classifier vote rules.
    """
    vote = track.classifier_confirmed(now, onset_strict=onset_strict) if use_classifier else None
    det = track.confirmed(frame_idx)
    candidates = [c for c in (vote, det) if c is not None]
    if not candidates:
      return None
    red = [c for c in candidates if int(c[0]) in RED_FAMILY]
    pool = red if red else candidates
    return max(pool, key=lambda c: float(c[1]))

  def track_by_id(self, track_id: int) -> Track | None:
    for track in self.tracks:
      if track.track_id == track_id:
        return track
    return None

  def note_red_confirmations(self, now: float, confirmed: list[tuple[Track, int, float]]) -> None:
    """Record red-family confirmations for the same-track goAfterRed window."""
    for track, cls, _conf in confirmed:
      if int(cls) in RED_FAMILY:
        track.red_confirmed_s = float(now)
        track.plain_green_after_red = 0
        track.red_hops = 0
        track.inherited_from = ()
        track.inherit_pending_since = None
        track.inherit_pending_votes = 0
      elif int(cls) in GREEN_FAMILY:
        # A bare LEFT is red for straight traffic (carrot_serv.py), not a green.
        track.green_confirmed_s = float(now)

  def go_after_red(self, track_id: int, now: float) -> bool:
    """True when this track was confirmed red/redLeft within 120 s."""
    track = self.track_by_id(track_id)
    if track is None or track.red_confirmed_s is None or track.inherit_pending_since is not None:
      return False
    return 0.0 <= now - track.red_confirmed_s <= GO_AFTER_RED_WINDOW_S


def estimate_distance_m(box_height_px: float, focal_px: float, housing_m: float = HOUSING_HEIGHT_M) -> float:
  """Distance from box height and the pinhole model; inf for unusable boxes."""
  if box_height_px <= 0.5 or focal_px <= 0.0:
    return float("inf")
  return focal_px * housing_m / box_height_px


def track_distance_m(track: Track, odo: EgoOdometry | None = None) -> float:
  """Distance to the light, advanced by the ego travel since its anchor.

  With odometry, the anchor-box distance d0 (the box from the LAST matched
  detection, tracker.update) is decayed by ds = max(0, odo.s - anchor_s), so a
  slow detector cannot keep reporting a light the car has already closed on.
  Without odometry, or before the first matched detection, this is the stale
  estimate from the stored box. d0 = inf (unusable box) stays inf.
  """
  if odo is not None and track.anchor_box is not None:
    d0 = estimate_distance_m(max(0.0, track.anchor_box[3] - track.anchor_box[1]), track.focal_px)
    ds = max(0.0, odo.s - track.anchor_s)
    return max(0.0, d0 - ds)
  return estimate_distance_m(track.height, track.focal_px)


def lateral_offset_m(center_x_px: float, image_width: int, focal_px: float, distance_m: float, ahead_x: float | None = None) -> float:
  """Metres to the right of the car's heading at distance_m. ahead_x: the column the car is heading for (EgoFrame.foe_x);
  without it the middle of the picture, 4.3 m off at 100 m on the K5, whose camera looks 2.5 degrees to the right."""
  return (center_x_px - (0.5 * image_width if ahead_x is None else ahead_x)) * distance_m / focal_px


def path_lateral_m(distance_m: float, path_x, path_y) -> float:
  """Model path lateral offset at distance_m; 0.0 when the path is unusable."""
  xs = np.asarray(path_x, dtype=np.float64)
  ys = np.asarray(path_y, dtype=np.float64)
  if xs.size < 2 or ys.size != xs.size or xs[-1] <= xs[0] or not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
    return 0.0
  return float(np.interp(distance_m, xs, ys))


def select_relevant(confirmed: list[tuple[Track, int, float]], frame_idx: int, *,
                    image_width: int, path_x, path_y, left_intent: bool,
                    odo: EgoOdometry | None = None, ahead_x: float | None = None,
                    max_lateral_m: float = 4.0, max_right_m: float = 4.0, max_distance_m: float = RELEVANT_MAX_DISTANCE_M,
                    min_distance_m: float = 2.0) -> tuple[Track, int, float] | None:
  """Track nearest to the projected model path at its estimated distance.

  With `odo` (tracker.EgoOdometry), both the distance gate and the lateral
  geometry use track_distance_m, i.e. the anchor distance decayed by the ego
  travel since the last matched detection; without it the stale box estimate is
  used (legacy behaviour).

  With left intent, arrow-bearing tracks are preferred over the plain ones when
  both are plausible (the turn arrow is the light that matters for the path).
  """
  candidates: list[tuple[float, float, Track, int, float]] = []
  arrows: list[tuple[float, float, Track, int, float]] = []
  for track, cls, conf in confirmed:
    if cls == LampClass.OFF:
      continue
    distance = track_distance_m(track, odo)
    if not (min_distance_m <= distance <= max_distance_m):
      continue
    lateral = lateral_offset_m(track.cx, image_width, track.focal_px, distance, ahead_x)
    right = lateral - path_lateral_m(distance, path_x, path_y)
    error = abs(right)
    if error > (max_right_m if right > 0.0 else max_lateral_m):
      continue
    key = (error, distance, track, cls, conf)
    candidates.append(key)
    if cls in ARROW_CLASSES:
      arrows.append(key)
  pool = arrows if (left_intent and arrows) else candidates
  if not pool:
    return None
  best = min(pool, key=lambda entry: (entry[0], entry[1]))
  return best[2], best[3], best[4]


def select_relevant_tiered(confirmed: list[tuple[Track, int, float]], frame_idx: int, *,
                           near_candidates=None, right_side: bool = False, **kwargs):
  """select_relevant within RELEVANT_MAX_DISTANCE_M, else in the far tier.

  right_side: RIGHT_LATERAL_M applies.
  The far tier is skipped while any live (possibly unconfirmed) track passes the
  near-tier gate: a confirmed light at the NEXT intersection must not override
  the unconfirmed light of the intersection we are approaching.
  """
  kwargs.pop("max_distance_m", None)
  kwargs.pop("min_distance_m", None)
  best = select_relevant(confirmed, frame_idx, **kwargs)
  if best is not None:
    return best
  if near_candidates and select_relevant(near_candidates, frame_idx, **kwargs) is not None:
    return None
  only_red = False
  if right_side and not kwargs["left_intent"]:
    reds = [c for c in confirmed
            if int(c[1]) in RED_FAMILY or (c[0].red_confirmed_s is not None and c[0].inherit_pending_since is None)]
    right = {**kwargs, "max_right_m": RIGHT_LATERAL_M, "max_distance_m": RIGHT_MAX_DISTANCE_M}
    best = select_relevant(reds, frame_idx, **right)
    if best is not None:
      return best
    unknown = [c for c in near_candidates or () if all(c[0] is not k[0] for k in confirmed)]
    only_red = select_relevant(unknown, frame_idx, **right) is not None
  best = select_relevant(confirmed, frame_idx, min_distance_m=RELEVANT_MAX_DISTANCE_M,
                         max_distance_m=RELEVANT_FAR_MAX_DISTANCE_M, **kwargs)
  # 12-24 16:12: the green 139 m ahead, and the own red at 40 m was not confirmed yet. A far red counts.
  return best if best is None or not only_red or int(best[1]) in RED_FAMILY else None


# No light goes from yellow to green, so a go that lasts this long after a yellow comes from
# the next light (or the yellow was a flashing amber). Without it the yellow, which the car
# stops for, stayed for as long as that green was followed: 18 s on 12-26. Just before a red the
# green light behind the crossing can take the place of the near yellow one (0.3 s on 12-25).
YELLOW_TO_GO_S = 1.0


class SignalStateMachine:
  """Korean signal order: green->yellow->red (green->red also accepted when yellow is
  missed), red->green/left/redLeft, timeout to off. A steady go ends a yellow (YELLOW_TO_GO_S)."""

  def __init__(self, off_timeout_s: float = 2.0) -> None:
    self.off_timeout_s = float(off_timeout_s)
    self.state = SignalState.none
    self.conf = 0.0
    self.last_lamp_time: float | None = None
    self.go_run: tuple[bool, float] | None = None   # go refused because the state is yellow: arrow only, and since when

  @staticmethod
  def _allowed(cur: SignalState, new: SignalState) -> bool:
    if cur == SignalState.none:
      return True
    if cur in (SignalState.red, SignalState.redLeft):
      return new in (SignalState.red, SignalState.redLeft, SignalState.green, SignalState.greenLeft, SignalState.left)
    if cur == SignalState.yellow:
      return new in (SignalState.red, SignalState.redLeft)
    if cur in (SignalState.green, SignalState.greenLeft):
      # W81: perception can miss the yellow phase (night/remote lights, high speed);
      # a confirmed red must never be vetoed by a stale green.
      return new in (SignalState.yellow, SignalState.green, SignalState.greenLeft,
                     SignalState.red, SignalState.redLeft)
    if cur == SignalState.left:
      return new in (SignalState.yellow, SignalState.red, SignalState.redLeft)
    return False

  def update(self, now_s: float, lamp_state: SignalState | None, conf: float = 0.0) -> tuple[SignalState, float]:
    arrow = lamp_state == SignalState.left
    if self.state != SignalState.yellow or not (arrow or lamp_state in (SignalState.green, SignalState.greenLeft)):
      self.go_run = None
    elif self.go_run is None or self.go_run[0] != arrow:   # green and green + left take turns on one light (GO_GROUPS)
      self.go_run = (arrow, now_s)
    other_light = self.go_run is not None and now_s - self.go_run[1] >= YELLOW_TO_GO_S

    if lamp_state is None or lamp_state == SignalState.none:
      if self.state != SignalState.none and self.last_lamp_time is not None:
        if now_s - self.last_lamp_time >= self.off_timeout_s:
          self.state = SignalState.none
          self.conf = 0.0
          self.last_lamp_time = None
      return self.state, self.conf

    if lamp_state == self.state or other_light or self._allowed(self.state, lamp_state):
      self.state = lamp_state
      self.conf = float(conf)
    # Rejected transitions (order violated) hold the current state; the lamp is
    # still present, so the off-timeout clock is refreshed.
    self.last_lamp_time = now_s
    return self.state, self.conf
