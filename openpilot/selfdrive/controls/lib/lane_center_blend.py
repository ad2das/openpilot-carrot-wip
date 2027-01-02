import json
import math
from collections import deque

import numpy as np

from openpilot.common.realtime import DT_MDL

# Learned aim offset (m, model path-y units) per road curvature knot (1/m, path-y units).
KNOTS = np.array([-0.010, -0.005, -0.002, 0.0, 0.002, 0.005, 0.010])
OFFSET_MAX = 0.30        # per-knot aim offset cap, m
MAP_VERSION = 2          # stored map format; maps saved before 2026-12-15 (plain JSON lists, learned with T_I 5/10 s)
                         # load as zeros once, so the slow straight knot does not inherit a wound-up offset
# Learning time constant per KNOTS entry, s. The straight knot (index 3) learns slowly so short straight-road
# swings do not wind it up and push the car across the centre (2026-12-15 SD1 R3/R4: T_I 10 s acted as an
# integrator with anti-damping K_v -0.11); curve knots keep 10 s, the sparse sharp-curve knots 5 s.
T_I_KNOTS = np.array([5.0, 5.0, 10.0, 60.0, 10.0, 5.0, 5.0])
DEADBAND = 0.05          # no learning below this car-to-centre error, m
WRONG_WAY_E_LO = 0.05    # m, start tapering learned offset that pushes further toward lane edge
WRONG_WAY_E_HI = 0.15    # m, zero wrong-way offset at/above this lateral error
LOOKAHEAD_S = 2.0        # pure-pursuit lookahead time for offset -> curvature
LOOKAHEAD_MIN = 20.0
LOOKAHEAD_MAX = 60.0
LAT_ACCEL_MAX = 0.25     # |dk| * v^2 cap, m/s^2
V_OFF = 30.0 / 3.6
V_ON = 40.0 / 3.6
PROB_MIN = 0.7
WIDTH_MIN = 2.6
WIDTH_MAX = 4.2
KAPPA_MAX = 0.02         # |road curvature| above this (R < 50 m): fade out
LANE_CHANGE_HOLD_S = 3.0
E_MAX = 0.6              # no learning when the car is further than this from centre
JUMP_M = 0.3             # lane-centre jump per model frame
JUMP_HOLD_S = 2.0
# Avoid thresholds calibrated on 89,061 usable route frames (v>=40 km/h mask for
# learning; exclusions: lane changes, desire != none, |e| jumps, lane probs < 0.7).
# Pooled p99.5: |r| 0.519 m, |r_rate| 0.237 m/s, |r_dev| 0.503 m. The r_dev cap of
# 0.35 m is the binding calibration limit, so |r_dev| above 0.35 m alone trips.
AVOID_R_MAX = 0.52       # max |model path - lane centre| within 3 s, m
AVOID_DEV_MAX = 0.35     # |(path - centre at 3 s) - its learned baseline|, m
AVOID_DEV_CURVE_MAX = 0.28  # r_dev limit at the 2 s curve horizon, m
T_BASE = 10.0            # baseline tracking time constant while not avoiding, s
T_BASE_HOLD = 60.0       # baseline tracking time constant while avoiding, s
AVOID_RATE_MAX = 0.237   # |d/dt (path - centre) at 1.5 s, m/s
AVOID_RATE_TAU = 0.5
AVOID_CLEAR_S = 2.0
# A driver's short wheel blips (median 0.2-0.25 s in the route logs) must not
# interrupt learning; only a sustained hold does.
STEER_BLOCK_MIN_S = 0.5  # steering_pressed must last this long to block learning
STEER_BLOCK_HOLD_S = 1.0 # once blocked, keep blocking this long after release
FIT_HORIZON_S = 2.0
FIT_MIN_M = 20.0
R_HORIZON_S = 3.0
# In curves the 3 s horizon (~75-110 m) squares a small path-vs-lane curvature mismatch into a false 0.4-0.6 m
# deviation, so AVOID blocked LCB in most 1-2 m/s^2 curves (2026-12-15 SD1 R5/R6). From |kappa_road| v^2 0.7 to
# 1.0 m/s^2 the avoid horizon and dev limit ramp to 2 s / 0.28 m with their own baseline; below 0.7 nothing changes.
R_HORIZON_CURVE_S = 2.0
AVOID_CURVE_AY_LO = 0.7
AVOID_CURVE_AY_HI = 1.0
R_RATE_T = 1.5
W_UP = 1.0               # output weight ramp, 1/s
W_DOWN = 2.0

# The driving model plans a lean INTO the bend itself. AVOID takes that for a swerve around something, so the correction
# was off just when the car ran closest to the inner line (on 96 % of the time at 15-30 cm inside, 20 % beyond 45 cm;
# Palisade, 2026-12-29 .. 2027-01-01), and in ramps PROB closes too, because the outer line is far away and faint.
# In a bend, and from a second or so before it, a push holds against it. All that follows comes from one fact: the wheel is
# held by friction. A push that is stiff or jumps makes it slip, the model steers back, and the car weaves (K5, 2026-12-26:
# 0.4 m/s^2 within 0.3 s let the wheel go). So it is weak per metre but starts 0.6 m from the line, moves slowly,
# and takes back a share of the steering the model itself adds to the bend of the lane (LEAN_CALM).
LEAN_KP = 0.22           # m/s^2 per m the car will be nearer to the inner line than LEAN_ROOM (in a narrow lane: the centre)
LEAN_ROOM = 0.6          # m. Not on to the centre: in a bend that takes all the torque the car then ran wide, and the wheel
                         # let go by 4.5 deg and came back (K5, 80 km/h, R 205 m)
LEAN_NEAR = 0.15         # m, inside the bend this near to the inner line there is more: LEAN_NEAR_KP per m on top. Not before
LEAN_NEAR_KP = 0.2       # the bend: more there takes the car past the centre, and the wheel swings back
LEAN_T = 1.0             # s the car's own motion across the lane is carried on, read off the path over LEAN_T_READ
LEAN_T_READ = 0.75
LEAN_CALM = 0.45         # share of the path's own side force relative to the lane, over LEAN_CALM_T, that is taken back
LEAN_CALM_T = np.arange(0.0, 2.1, 0.25)
LEAN_CALM_PAST = 0.2     # m, with more room than wanted it fades out over this
LEAN_CALM_AY = (0.7, 1.2)  # m/s^2, comes in with the bend: into an S-bend the model rightly steers against the lane
LEAN_CALM_ROOM = (0.0, 0.3)  # m to the inner line: its plan leads back to the middle there, but the car stays. That takes nothing away
LEAN_BEND = (0.5, 1.0)   # m/s^2, side force of the bend, now or 1-3 s ahead: from the first on there is a push, from the second all of it
LEAN_ACC = 0.25          # m/s^2, its limit
LEAN_JERK = 0.08         # m/s^3
LEAN_ARM = 0.20          # m, arm bend push only once predicted inner room dips below this
ENTRY_AY = 0.7           # m/s^2, before the bend has built up the wheel moves anyway: the push may come faster there
ENTRY_JERK = 0.2         # m/s^3, faster ramp before the bend builds up and when unwinding at bend exit or ramp onset
TIGHT_K = (1.0 / 260.0, 1.0 / 200.0)  # 1/m, ramps, and
TIGHT_V = (64.0 / 3.6, 71.0 / 3.6)    # slow bends take most of the torque, and the wheel slips back far there (K5: 5-7 deg at
                                      # 51-66 km/h after a push of 0.02-0.1; 19 -> 10 -> 15 deg at 80 km/h, R 200 m). The
                                      # push fades to nothing between the two values
TIGHT_FORGET = (TIGHT_K[1] - TIGHT_K[0]) / 5.0  # 1/m per s, a ramp that opens stays one for up to 5 s
LEAN_AY_MAX = 3.3        # m/s^2, the most the path turns within LEAN_AHEAD_S: in a bend that gets tighter
LEAN_AHEAD_S = 3.0       # than the motor can steer, a push before it takes the car wide
LEAN_MOTOR = 0.9         # share of the steering torque in use from which nothing is pushed
LEAN_JERK_OFF = 0.25     # m/s^3 when it has to go: the driver steers, a lane change, a line jumps, something is too near beyond
                         # the outer line, the motor is at its limit
LEAN_LC_HOLD_S = 1.0     # after a lane change or a blinker
LEAN_JUMP_M = 0.8        # a line that moves this far from one frame to the next is another line
LEAN_GAP = 0.35          # m, room that stays between the body and the outer line; fades out over LEAN_GAP_FADE
LEAN_GAP_FADE = 0.2
LEAN_FAINT = 0.3         # ... an outer line read with less than this probability counts LEAN_FAINT_M nearer than it is drawn:
LEAN_FAINT_M = 0.3       # 95 % of them turned out to be no nearer than that when they were read a second before or after
TAKEN_GAP = 0.6          # m, the same with a car in the lane beyond it, and from a car that comes near the line our body keeps
TAKEN_CLEAR = 0.85       # this much (covers a 2.5 m truck body with >= 0.5 m to spare)
CAR_HALF = 0.9           # m, half width of a neighbour car
HALF_WIDTH = 0.99        # m, half the body width (Palisade; K5 0.93)
RADAR_MISS_MAX = 3       # frames without radar in a row that count as something beside us
OUTER_HOLD_S = 2.0       # something beyond the outer line counts for this long: a slow car is out of sight beside us

# Radar objects around the outer line; "gap" is their distance beyond it, m
GAP_MIN, GAP_LINE, GAP_MAX = -1.2, -0.4, 2.5
STAND_ROOM = 0.2         # a standing thing counts if it leaves a centred car less than this, or reaches over the line by more
                         # than LEAN_GAP, which the body keeps
STAND_REACH_S = 1.5      # ... and only this close: farther away its place across the road is too uncertain
STAND_FRAMES = 3         # ... and in this many frames in a row: in a fast bend single points of the rail read up to 1 m inside
STAND_HOLD_S = 0.5       # of the line, and kept the push off for 21 of the 220 s the car ran within 15 cm of the inner line
AHEAD_M, BESIDE_M = 10.0, 25.0
BESIDE_V = 0.4           # a car beside us has at least this share of our speed; a rail reads up to 0.35
REACH_S = 3.0            # farther things count when we reach them in this time
MOVING_V = 3.0           # m/s, slower is standing
RADAR_TO_CAMERA = 1.52

# Lane recenter assist (LRA).  It only accelerates a return the model already
# plans: a monotone path-to-centre offset that shrinks over the 3 s horizon.
REC_HORIZON_S = 3.0
R_ON = 0.15              # activation threshold and hard output gate, m
R_OFF = 0.08             # release the latch below this offset, m
R_MAX = 0.8              # larger offsets are not a normal lane-centre return, m
R_NEAR = 0.05            # offsets below this may cross the sign without a flip, m
R_MONO_TOL = 0.03        # allowed |r| growth between samples while returning, m
RET_MIN = 0.05           # required |r0| - |r(3 s)| shrinkage, m
REC_T_L = 1.5            # lookahead used to read the model's planned offset, s
ENTER_HOLD_S = 0.2       # the full entry condition must hold this long first, s
R_REENTER_S = 0.5        # hold-off after any release before the latch may re-enter, s
EXIT_HOLD_S = 0.2        # soft conditions must fail this long before the latch drops, s
REC_FILT_TAU = 0.25      # EMA time constant for the soft-check offset profile, s
WIDTH_DELTA_MAX = 0.4    # lane-width change across the lookahead that blocks entry, m
BOOST_S = 0.5            # aim at this fraction of the planned offset
LRA_ACC_MAX = 0.3        # |k_lra| * v^2 cap, m/s^2
LRA_JERK = 0.6           # |dk_lra| * v^2 per second cap, m/s^3
LAT_ON = 1.5             # |kappa_road| * v^2 limit for assist, m/s^2 (LRA-only;
                         # the blend's own KAPPA_MAX/GATE_CURVE are independent)

GATE_OFF = 1
GATE_LANE_MODE = 2
GATE_SPEED = 4
GATE_PROB = 8
GATE_WIDTH = 16
GATE_LANE_CHANGE = 32
GATE_CURVE = 64
GATE_AVOID = 128
GATE_STEER = 256
GATE_E_LARGE = 512
GATE_JUMP = 1024
GATE_INVALID = 2048
LEAN_PUSH = 4096         # not a gate: the push against the model's lean into the bend is on

# laneRecenterChecks is a per-update observation, never an input to a gate.
# Multiple checks can fail while the latch stays on or a contribution slews down.
REC_DISABLED = 1
REC_NO_PROFILE = 2
REC_CURVE = 4
REC_GATE = 8
REC_DRIVER = 16
REC_SIGN = 32
REC_MONO = 64
REC_RETRACT = 128
REC_RATE_AWAY = 256
REC_BELOW_ON = 512
REC_ABOVE_MAX = 1024
REC_WIDTH = 2048
REC_HOLD = 4096
REC_ENTER = 8192
REC_BELOW_OFF = 16384

TRAJECTORY_SIZE = 33


def load_table(text) -> np.ndarray:
  try:
    if isinstance(text, bytes):
      text = text.decode("utf-8")
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("v") != MAP_VERSION:
      return np.zeros_like(KNOTS)
    table = np.array([float(v) for v in data["t"]], dtype=float)
    if table.shape != KNOTS.shape or not np.all(np.isfinite(table)):
      return np.zeros_like(KNOTS)
    return np.clip(table, -OFFSET_MAX, OFFSET_MAX)
  except Exception:
    return np.zeros_like(KNOTS)


def dump_table(table: np.ndarray) -> str:
  return json.dumps({"v": MAP_VERSION, "t": [round(float(v), 4) for v in table]})


def knot_weights(kappa: float) -> np.ndarray:
  k = float(np.clip(kappa, KNOTS[0], KNOTS[-1]))
  return np.array([np.interp(k, KNOTS, np.eye(len(KNOTS))[i]) for i in range(len(KNOTS))])


def recenter_profile(ll_x, centre, path_t, path_x, path_y, horizon=REC_HORIZON_S):
  """Model path offset from lane centre, r(t) = path_y(t) - centre(path_x(t)).

  Samples at the model's t_idxs up to `horizon`.  Positive r means the model
  path (and so the car, at t=0) is right of the lane centre in path-y units.
  Returns (t, r) or (None, None) when the horizon holds fewer than two samples.
  """
  near = path_t <= horizon
  if np.count_nonzero(near) < 2:
    return None, None
  r = path_y[near] - np.interp(path_x[near], ll_x, centre)
  return path_t[near], r


def recenter_return_checks(t, r, r0):
  """Monotone-return checks shared by the runtime assist and its tests.

  Returns (sign_ok, mono_ok, retract_ok):
    sign_ok    every sample keeps r0's sign, or is within R_NEAR of centre
    mono_ok    |r| never grows by more than R_MONO_TOL between samples
    retract_ok the horizon end is at least RET_MIN closer than r0
  """
  sign_ok = bool(np.all((np.sign(r) == np.sign(r0)) | (np.abs(r) < R_NEAR)))
  mono_ok = bool(np.all(np.abs(r[1:]) <= np.abs(r[:-1]) + R_MONO_TOL))
  retract_ok = abs(r0) - abs(float(r[-1])) >= RET_MIN
  return sign_ok, mono_ok, retract_ok


def recenter_width_delta(ll_x, lll_y, rll_y, v_ego):
  """Lane-width change from the bumper to the lane-recenter lookahead, m.

  Tapers and gores widen (or narrow) the lane ahead, which moves the estimated
  lane centre and makes a model return look real.  The width is interpolated at
  x_L = clip(v*REC_T_L, 15, 45) m and compared with the width at x=0.
  """
  x_l = float(np.clip(v_ego * REC_T_L, 15.0, 45.0))
  width0 = float(rll_y[0] - lll_y[0])
  width_l = float(np.interp(x_l, ll_x, rll_y - lll_y))
  return width_l - width0


def nearest_beyond(objects, v_ego, x, line, side, room):
  """How far beyond this line (side +1: the right one) are the nearest car and the nearest standing thing to stay away from,
  their sides, m; inf: none. That is a car in the next lane that is beside us or that we are catching up with, and a thing
  ahead that reaches over the line into the `room` a centred car has beside it or LEAN_GAP into the lane. A guard rail
  behind the line is neither.
  objects: radar points (dRel, yRel + left, vRel)."""
  if len(objects) == 0:
    return math.inf, math.inf
  d, y, dv = np.asarray(objects, dtype=float).T
  gap = side * (-y - np.interp(d + RADAR_TO_CAMERA, x, line))
  speed = np.abs(v_ego + dv)
  beside = (speed > max(BESIDE_V * v_ego, MOVING_V)) & (gap > GAP_LINE) & (d < BESIDE_M)
  ahead = (speed > MOVING_V) & (d > AHEAD_M) & (d < REACH_S * -dv)
  in_lane = (gap < max(-LEAN_GAP, STAND_ROOM - room)) & (d > 0.0) & (d < STAND_REACH_S * -dv)
  edge = gap - CAR_HALF
  there = (gap > GAP_MIN) & (gap < GAP_MAX) & (beside | ahead | in_lane)
  stands = speed <= MOVING_V
  return tuple(float(np.min(edge[there & kind], initial=math.inf)) for kind in (~stands, stands))


class LaneCenterBlend:
  def __init__(self, table=None):
    self.table = np.zeros_like(KNOTS) if table is None else np.clip(np.array(table, dtype=float), -OFFSET_MAX, OFFSET_MAX)
    self.w = 0.0
    self.offset = 0.0
    self.curvature = 0.0
    self.gates = GATE_OFF
    self.e = 0.0
    self.kappa_road = 0.0
    self.e_prev = None
    self.r_prev = None
    self.r_rate = 0.0
    self.r_base = np.zeros_like(KNOTS)
    self.r_base_curve = np.zeros_like(KNOTS)
    self.r_far = 0.0
    self.r_far_3 = 0.0
    self.r_far_2 = 0.0
    self.r_dev = 0.0
    self.lane_change_t = 0.0
    self.jump_t = 0.0
    self.avoid_clear_t = 0.0
    self._reset_lean()
    self.steer_held_s = 0.0
    self.steer_block = False
    self.steer_release_s = 0.0
    # Lane recenter assist (only used through update(..., recenter_enabled=True)).
    self.recenter_checks = REC_DISABLED
    self.recenter_curvature = 0.0
    self.recenter_active = False
    self.recenter_k = 0.0
    self.recenter_latched = False
    self.recenter_r0 = 0.0
    self.recenter_hold_s = 0.0
    self.recenter_enter_s = 0.0
    self.recenter_soft_s = 0.0
    self.recenter_r_filt = None
    self.recenter_curve_block = False
    self.recenter_releases = {}
    self.recenter_width_delta = 0.0

  def _reset_lean(self):
    self.lean_extra = 0.0    # m/s^2 on top of the learned correction, + right
    self.lean_off_t = 0.0    # s, a lane change, blinker or jumping line keeps it off
    self.lean_lines = None
    self.tight_k = 0.0
    self.outer_need = {-1: 0.0, 1: 0.0}
    self.outer_seen = {side: deque(maxlen=round(OUTER_HOLD_S / DT_MDL)) for side in (-1, 1)}
    self.stand_seen = {side: deque(maxlen=round(STAND_HOLD_S / DT_MDL)) for side in (-1, 1)}
    self.stand_frames = {-1: 0, 1: 0}
    self.armed = {-1: False, 1: False}
    self.blind_hold = {-1: 0, 1: 0}
    self.radar_miss = 0

  def reset(self):
    self.recenter_checks = REC_DISABLED
    self.table = np.zeros_like(KNOTS)
    self.r_base = np.zeros_like(KNOTS)
    self.r_base_curve = np.zeros_like(KNOTS)
    self.e_prev = None
    self.r_prev = None
    self.r_rate = 0.0
    self.lane_change_t = 0.0
    self.jump_t = 0.0
    self.avoid_clear_t = 0.0
    self._reset_lean()
    self.steer_held_s = 0.0
    self.steer_block = False
    self.steer_release_s = 0.0
    self.recenter_curvature = 0.0
    self.recenter_active = False
    self.recenter_k = 0.0
    self.recenter_latched = False
    self.recenter_r0 = 0.0
    self.recenter_hold_s = 0.0
    self.recenter_enter_s = 0.0
    self.recenter_soft_s = 0.0
    self.recenter_r_filt = None
    self.recenter_curve_block = False
    self.recenter_releases = {}
    self.recenter_width_delta = 0.0

  def _update_steer_block(self, steering_pressed):
    """Debounced driver-steering latch shared by both blend branches."""
    if steering_pressed:
      self.steer_held_s += DT_MDL
      if self.steer_held_s >= STEER_BLOCK_MIN_S:
        self.steer_block = True
      self.steer_release_s = 0.0
    else:
      self.steer_held_s = 0.0
      if self.steer_block:
        self.steer_release_s += DT_MDL
        if self.steer_release_s >= STEER_BLOCK_HOLD_S:
          self.steer_block = False

  def _watch_outer(self, v_ego, ll_x, lll_y, rll_y, blind, objects):
    """Room the body has to keep to each line because of what is beyond it; the most of the last OUTER_HOLD_S
    (a car) and STAND_HOLD_S (a standing thing)."""
    self.radar_miss = self.radar_miss + 1 if objects is None else 0
    half = float(rll_y[0] - lll_y[0]) / 2.0 - HALF_WIDTH
    for side, line in ((-1, lll_y), (1, rll_y)):
      car, thing = (math.inf, math.inf) if objects is None else nearest_beyond(objects, v_ego, ll_x, line, side, half)
      self.blind_hold[side] = round(OUTER_HOLD_S / DT_MDL) if blind[side > 0] else max(0, self.blind_hold[side] - 1)
      taken = self.radar_miss >= RADAR_MISS_MAX or blind[side > 0] or car < math.inf
      self.outer_seen[side].append(max(TAKEN_GAP, TAKEN_CLEAR - car) if taken else 0.0)
      if objects is not None:
        self.stand_frames[side] = min(STAND_FRAMES, self.stand_frames[side] + 1) if thing < math.inf else max(0, self.stand_frames[side] - 1)
      self.stand_seen[side].append(max(TAKEN_GAP, TAKEN_CLEAR - thing) if self.stand_frames[side] >= STAND_FRAMES else 0.0)
      self.outer_need[side] = max(*self.outer_seen[side], *self.stand_seen[side])

  def _lean_push(self, v_ego, l_prob, r_prob, centre, ll_x, lll_y, rll_y, path_t, path_x, path_y, blind, objects, motor):
    """Push wanted against the model's lean into the bend, m/s^2, + right, and how fast the push may change, m/s^3.
    0: no such lean, or there is a reason not to. objects None: no radar. motor: share of the steering torque in use."""
    self._watch_outer(v_ego, ll_x, lll_y, rll_y, blind, objects)
    self.tight_k = min(max(abs(self.kappa_road), self.tight_k - TIGHT_FORGET * DT_MDL), TIGHT_K[1])
    lines = {-1: lll_y, 1: rll_y}

    def room(side, t):
      """between the body and the line, where the path is in t seconds"""
      x = np.interp(t, path_t, path_x)
      return side * (np.interp(x, ll_x, lines[side]) - np.interp(t, path_t, path_y)) - HALF_WIDTH

    v2 = v_ego ** 2
    now = self.kappa_road * v2
    far = (ll_x >= v_ego) & (ll_x <= 3.0 * v_ego)
    ahead = 2.0 * float(np.polyfit(ll_x[far], centre[far], 2)[0]) * v2 if np.count_nonzero(far) >= 4 else now
    tp = np.arange(0.0, 1.01, 0.25)
    px = np.interp(tp, path_t, path_x)
    car = 2.0 * float(np.polyfit(px, np.interp(tp, path_t, path_y), 2)[0]) * v2 if np.all(np.diff(px) > 0.5) else now
    bend, rooms = {}, {}
    for side in (-1, 1):
      # the next bend counts once the car's own 0-1 s path no longer turns the other way
      if side * car < 0.0:
        bend[side] = min(side * now, side * car)
      else:
        bend[side] = max(side * now, side * ahead)
      here = side * float(lines[side][0]) - HALF_WIDTH
      rooms[side] = here + (float(room(side, LEAN_T_READ)) - here) * LEAN_T / LEAN_T_READ

    if self.lean_extra != 0.0:
      inner = -1 if self.lean_extra > 0.0 else 1          # the push of the last bend goes first
    else:
      inner = max((-1, 1), key=bend.get)
    outer = -inner
    if self.lean_extra != 0.0:
      bend[inner] = max(bend[inner], inner * car)
    for s in (-1, 1):
      if bend[s] < LEAN_BEND[0]:
        self.armed[s] = False
    gap = outer * float(lines[outer][0]) - HALF_WIDTH
    need = max(LEAN_GAP, self.outer_need[outer])
    if self.outer_need[outer] > 0.0:                      # then not past the middle of the lane
      need = max(need, float(rll_y[0] - lll_y[0]) / 2.0 - HALF_WIDTH)
    if not gap > need or not abs(motor) <= LEAN_MOTOR:
      return 0.0, LEAN_JERK_OFF
    gap -= float(np.interp(r_prob if outer > 0 else l_prob, [LEAN_FAINT, PROB_MIN], [LEAN_FAINT_M, 0.0]))
    if not bend[inner] >= LEAN_BEND[0]:
      return 0.0, ENTRY_JERK                              # the next bend may go the other way
    if self.blind_hold[outer] > 0 or objects is None or v_ego <= TIGHT_V[0] or not gap > need or not (r_prob if inner > 0 else l_prob) >= PROB_MIN:
      return 0.0, LEAN_JERK
    tight = max(float(np.interp(max(self.tight_k, bend[inner] / v2), TIGHT_K, [0.0, 1.0])),
                float(np.interp(v_ego, TIGHT_V, [1.0, 0.0])))
    if tight >= 1.0:
      return 0.0, ENTRY_JERK
    if self.outer_need[outer] == 0.0 and rooms[inner] < LEAN_ARM:
      self.armed[inner] = True
    if not self.armed[inner]:
      return 0.0, LEAN_JERK
    t = np.arange(0.0, LEAN_AHEAD_S + 0.6, 0.5)
    dx, dy = np.diff(np.interp(t, path_t, path_x)), np.diff(np.interp(t, path_t, path_y))
    turn = float(np.max(np.abs(np.diff(np.arctan2(dy, dx))))) / 0.5 * v_ego
    if not np.min(dx) > 0.0 or max(abs(now), abs(ahead), turn) > LEAN_AY_MAX:
      return 0.0, LEAN_JERK

    half = float(np.min(np.interp(np.interp(LEAN_CALM_T, path_t, path_x), ll_x, rll_y - lll_y))) / 2.0 - HALF_WIDTH
    short = min(half, LEAN_ROOM) - rooms[inner]
    offset = np.interp(LEAN_CALM_T, path_t, path_y) - np.interp(np.interp(LEAN_CALM_T, path_t, path_x), ll_x, centre)
    steer_in = inner * 2.0 * float(np.polyfit(LEAN_CALM_T, offset, 2)[0])
    bend_ay = max(inner * now, inner * car)
    calm = LEAN_CALM * float(np.interp(bend_ay, LEAN_CALM_AY, [0.0, 1.0]))
    if steer_in < 0.0:
      calm *= float(np.interp(rooms[inner], LEAN_CALM_ROOM, [0.0, 1.0]))
    else:
      calm *= float(np.interp(short, [-LEAN_CALM_PAST, 0.0], [0.0, 1.0]))
    push = LEAN_KP * short + calm * steer_in
    if inner * now >= ENTRY_AY:
      push += LEAN_NEAR_KP * max(min(half, LEAN_NEAR) - rooms[inner], 0.0)
    if rooms[inner] >= half:
      push = 0.0
    top = LEAN_ACC * min(1.0, (gap - need) / LEAN_GAP_FADE) * float(np.interp(bend[inner], LEAN_BEND, [0.0, 1.0]))
    if self.outer_need[outer] > 0.0:
      top = min(top, abs(self.lean_extra))
    return -inner * (1.0 - tight) * min(max(push, 0.0), top), ENTRY_JERK if bend_ay < ENTRY_AY else LEAN_JERK

  def update(self, enabled, lane_mode, v_ego, l_prob, r_prob, ll_x, lll_y, rll_y,
             path_t, path_x, path_y, lane_change_active, steering_pressed,
             recenter_enabled=False, lat_active=True, blind=(False, False), objects=None,
             motor=0.0, blinker=False) -> float:
    if not enabled:
      self._reset_lean()
    if not enabled and not recenter_enabled:
      self.w = 0.0
      self.offset = 0.0
      self.curvature = 0.0
      self.gates = GATE_OFF
      self.e_prev = None
      self.r_prev = None
      self.r_rate = 0.0
      self.lane_change_t = max(0.0, self.lane_change_t - DT_MDL)
      self.jump_t = max(0.0, self.jump_t - DT_MDL)
      self.avoid_clear_t = 0.0
      self._update_steer_block(steering_pressed)
      self._update_recenter(False, v_ego, 0, None, steering_pressed)
      return 0.0

    gates = 0
    self.lane_change_t = LANE_CHANGE_HOLD_S if lane_change_active else max(0.0, self.lane_change_t - DT_MDL)
    self.jump_t = max(0.0, self.jump_t - DT_MDL)

    ll_x = np.asarray(ll_x, dtype=float)
    lll_y = np.asarray(lll_y, dtype=float)
    rll_y = np.asarray(rll_y, dtype=float)
    path_t = np.asarray(path_t, dtype=float)
    path_x = np.asarray(path_x, dtype=float)
    path_y = np.asarray(path_y, dtype=float)
    valid = (all(len(a) == TRAJECTORY_SIZE for a in (ll_x, lll_y, rll_y, path_t, path_x, path_y)) and
             all(np.all(np.isfinite(a)) for a in (ll_x, lll_y, rll_y, path_t, path_x, path_y)) and
             math.isfinite(v_ego) and np.all(np.diff(ll_x) > 0))

    avoid_now = False
    if not enabled:
      # LaneCenterBlend=0. Every blend output keeps its OFF value, but the
      # optional lane recenter assist still needs the same model geometry.
      self.w = 0.0
      self.offset = 0.0
      self.curvature = 0.0
      self.gates = GATE_OFF
      geom = None
      curve_block = False
      self.recenter_width_delta = 0.0
      if valid:
        centre = (lll_y + rll_y) / 2.0
        self.e = float(centre[0])
        width = float(rll_y[0] - lll_y[0])
        fit = ll_x <= max(FIT_HORIZON_S * v_ego, FIT_MIN_M)
        self.kappa_road = float(2.0 * np.polyfit(ll_x[fit], centre[fit], 2)[0]) if np.count_nonzero(fit) >= 3 else 0.0
        if self.e_prev is not None and abs(self.e - self.e_prev) > JUMP_M:
          self.jump_t = JUMP_HOLD_S
        self.e_prev = self.e
        if lane_mode:
          gates |= GATE_LANE_MODE
        if v_ego < V_OFF:
          gates |= GATE_SPEED
        if l_prob < PROB_MIN or r_prob < PROB_MIN:
          gates |= GATE_PROB
        if not (WIDTH_MIN <= width <= WIDTH_MAX):
          gates |= GATE_WIDTH
        if self.lane_change_t > 0.0:
          gates |= GATE_LANE_CHANGE
        r_mid = float(np.interp(R_RATE_T, path_t, path_y) - np.interp(np.interp(R_RATE_T, path_t, path_x), ll_x, centre))
        if self.r_prev is not None:
          alpha = DT_MDL / (AVOID_RATE_TAU + DT_MDL)
          self.r_rate += alpha * ((r_mid - self.r_prev) / DT_MDL - self.r_rate)
        self.r_prev = r_mid
        self.recenter_width_delta = recenter_width_delta(ll_x, lll_y, rll_y, v_ego)
        geom = (centre, ll_x, path_t, path_x, path_y)
        curve_block = abs(self.kappa_road) * v_ego ** 2 >= LAT_ON
      else:
        gates |= GATE_INVALID
        self.e_prev = None
        self.r_prev = None
        self.r_rate = 0.0
      self._update_steer_block(steering_pressed)
      if self.steer_block or self.jump_t > 0.0:
        gates |= GATE_STEER
      self._update_recenter(recenter_enabled and bool(lat_active), v_ego, gates, geom, steering_pressed,
                            curve_block=curve_block)
      return 0.0

    if valid:
      centre = (lll_y + rll_y) / 2.0
      self.e = float(centre[0])
      width = float(rll_y[0] - lll_y[0])
      fit = ll_x <= max(FIT_HORIZON_S * v_ego, FIT_MIN_M)
      self.kappa_road = float(2.0 * np.polyfit(ll_x[fit], centre[fit], 2)[0]) if np.count_nonzero(fit) >= 3 else 0.0
      c_blend = float(np.interp(abs(self.kappa_road) * v_ego ** 2, [AVOID_CURVE_AY_LO, AVOID_CURVE_AY_HI], [0.0, 1.0]))
      r_h = R_HORIZON_S + c_blend * (R_HORIZON_CURVE_S - R_HORIZON_S)
      dev_max = AVOID_DEV_MAX + c_blend * (AVOID_DEV_CURVE_MAX - AVOID_DEV_MAX)
      near = path_t <= r_h
      r = path_y[near] - np.interp(path_x[near], ll_x, centre)
      r_mid = float(np.interp(R_RATE_T, path_t, path_y) - np.interp(np.interp(R_RATE_T, path_t, path_x), ll_x, centre))
      if self.r_prev is not None:
        alpha = DT_MDL / (AVOID_RATE_TAU + DT_MDL)
        self.r_rate += alpha * ((r_mid - self.r_prev) / DT_MDL - self.r_rate)
      self.r_prev = r_mid
      self.r_far_3 = float(np.interp(R_HORIZON_S, path_t, path_y) - np.interp(np.interp(R_HORIZON_S, path_t, path_x), ll_x, centre))
      self.r_far_2 = float(np.interp(R_HORIZON_CURVE_S, path_t, path_y) - np.interp(np.interp(R_HORIZON_CURVE_S, path_t, path_x), ll_x, centre))
      h_now = knot_weights(self.kappa_road)
      r_dev_3 = self.r_far_3 - float(h_now @ self.r_base)
      r_dev_2 = self.r_far_2 - float(h_now @ self.r_base_curve)
      self.r_far = self.r_far_3 + c_blend * (self.r_far_2 - self.r_far_3)
      self.r_dev = r_dev_3 + c_blend * (r_dev_2 - r_dev_3)
      self.recenter_width_delta = recenter_width_delta(ll_x, lll_y, rll_y, v_ego)
      avoid_now = (float(np.max(np.abs(r))) > AVOID_R_MAX or abs(self.r_rate) > AVOID_RATE_MAX or
                   abs(self.r_dev) > dev_max)
      if self.e_prev is not None and abs(self.e - self.e_prev) > JUMP_M:
        self.jump_t = JUMP_HOLD_S
      self.e_prev = self.e

      if lane_mode:
        gates |= GATE_LANE_MODE
      if v_ego < V_OFF:
        gates |= GATE_SPEED
      if l_prob < PROB_MIN or r_prob < PROB_MIN:
        gates |= GATE_PROB
      if not (WIDTH_MIN <= width <= WIDTH_MAX):
        gates |= GATE_WIDTH
      if self.lane_change_t > 0.0:
        gates |= GATE_LANE_CHANGE
      if abs(self.kappa_road) > KAPPA_MAX:
        gates |= GATE_CURVE
      if avoid_now:
        gates |= GATE_AVOID
    else:
      gates |= GATE_INVALID
      self.e_prev = None
      self.r_prev = None
      self.r_rate = 0.0
      geom = None
    if valid:
      geom = (centre, ll_x, path_t, path_x, path_y)

    self.avoid_clear_t = 0.0 if (avoid_now or not valid) else self.avoid_clear_t + DT_MDL
    output_ok = gates == 0
    w_target = float(np.interp(v_ego, [V_OFF, V_ON], [0.0, 1.0])) if (output_ok and lat_active) else 0.0
    if w_target > self.w:
      self.w = min(w_target, self.w + W_UP * DT_MDL)
    else:
      self.w = max(w_target, self.w - W_DOWN * DT_MDL)

    self._update_steer_block(steering_pressed)

    learn_block = 0
    if self.steer_block:
      learn_block |= GATE_STEER
    if valid and abs(self.e) > E_MAX:
      learn_block |= GATE_E_LARGE
    if self.jump_t > 0.0:
      learn_block |= GATE_JUMP
    learn = output_ok and bool(lat_active) and learn_block == 0 and v_ego >= V_ON and self.avoid_clear_t >= AVOID_CLEAR_S
    self.gates = gates | learn_block

    h = knot_weights(self.kappa_road)
    # The table is persistent knowledge: a blocked frame pauses learning but never
    # erodes what was learned, so gated stretches (avoids, lane changes, low
    # confidence) cannot shrink the map.
    if learn and abs(self.e) > DEADBAND:
      self.table = np.clip(self.table + h * self.e * DT_MDL / T_I_KNOTS, -OFFSET_MAX, OFFSET_MAX)

    if (gates & ~GATE_AVOID) == 0 and bool(lat_active) and not steering_pressed:
      t_base = T_BASE_HOLD if avoid_now else T_BASE
      self.r_base = self.r_base + h * (self.r_far_3 - float(h @ self.r_base)) * DT_MDL / t_base
      self.r_base_curve = self.r_base_curve + h * (self.r_far_2 - float(h @ self.r_base_curve)) * DT_MDL / t_base

    raw_offset = float(h @ self.table)
    # Never let a learned or persisted offset push the car further toward a lane edge it is
    # already hugging (offset * e < 0: e = centre[0] = -car_right). Keep full bias cancellation
    # near centre (|e| <= WRONG_WAY_E_LO) and taper smoothly to zero by WRONG_WAY_E_HI.
    if valid and raw_offset * self.e < 0.0:
      raw_offset *= float(np.interp(abs(self.e), [WRONG_WAY_E_LO, WRONG_WAY_E_HI], [1.0, 0.0]))
    self.offset = raw_offset
    v_safe = float(v_ego) if math.isfinite(v_ego) else 0.0
    lookahead = float(np.clip(LOOKAHEAD_S * v_safe, LOOKAHEAD_MIN, LOOKAHEAD_MAX))
    k_max = LAT_ACCEL_MAX / max(v_safe, 1.0) ** 2
    self.curvature = float(np.clip(2.0 * self.w * self.offset / lookahead ** 2, -k_max, k_max))
    want, jerk = 0.0, LEAN_JERK_OFF
    if valid:
      want, jerk = self._lean_push(v_ego, l_prob, r_prob, centre, ll_x, lll_y, rll_y, path_t, path_x, path_y, blind, objects, motor)
    self.lean_off_t = LEAN_LC_HOLD_S if lane_change_active or blinker else max(0.0, self.lean_off_t - DT_MDL)
    lines = np.array([lll_y[0], rll_y[0]]) if valid else None
    if valid and self.lean_lines is not None and np.max(np.abs(lines - self.lean_lines)) > LEAN_JUMP_M:
      self.lean_off_t = max(self.lean_off_t, JUMP_HOLD_S)
    self.lean_lines = lines
    if (gates & ~(GATE_AVOID | GATE_PROB | GATE_LANE_CHANGE) or self.lean_off_t > 0.0 or self.steer_block or steering_pressed or
        not lat_active):
      want, jerk = 0.0, LEAN_JERK_OFF
      self.armed = {-1: False, 1: False}                  # only a car this steers itself asks for the push
    recenter_gates = gates & ~(GATE_AVOID | GATE_CURVE)
    if self.steer_block or self.jump_t > 0.0:
      recenter_gates |= GATE_STEER
    recenter_curve_block = bool(valid and abs(self.kappa_road) * v_safe ** 2 >= LAT_ON)
    self._update_recenter(recenter_enabled and bool(lat_active), v_safe, recenter_gates,
                          geom if valid else None, steering_pressed,
                          curve_block=recenter_curve_block)
    self._add_lean(want, v_safe, jerk)
    return self.curvature

  def _add_lean(self, want, v_ego, jerk):
    """Adds what the learned correction lacks of `want`, m/s^2, changing by `jerk`."""
    v2 = max(v_ego, 1.0) ** 2
    now = self.curvature * v2
    step = jerk * DT_MDL
    rest = want if want * now <= 0.0 else math.copysign(max(0.0, abs(want) - abs(now)), want)
    extra = min(max(rest, self.lean_extra - step), self.lean_extra + step)
    if extra * self.recenter_curvature > 0.0:
      now += self.recenter_curvature * v2
    if extra * now > 0.0:                  # all of them together stay within the limit
      extra = math.copysign(min(abs(extra), max(0.0, LEAN_ACC - abs(now))), extra)
    self.lean_extra = extra
    if extra != 0.0:
      self.curvature += extra / v2
      self.gates |= LEAN_PUSH

  def _recenter_target_k(self, t, r, v_ego):
    """Curvature that makes the model's planned offset shrink twice as fast.

    The planned offset at REC_T_L is `y_m`; aiming at `BOOST_S * y_m` over the
    same distance needs k = 2 * dy / L^2.  Returns the speed-weighted, capped k.
    """
    y_m = float(np.interp(REC_T_L, t, r))
    dy = (BOOST_S - 1.0) * y_m
    length = float(np.clip(v_ego * REC_T_L, 15.0, 45.0))
    k = 2.0 * dy / length ** 2
    k_cap = LRA_ACC_MAX / max(v_ego, 1.0) ** 2
    weight = float(np.interp(v_ego, [V_OFF, V_ON], [0.0, 1.0]))
    return float(np.clip(k * weight, -k_cap, k_cap))

  def _release_recenter(self, reason):
    """Drop the latch and start the re-entry hold-off for *every* release kind."""
    if self.recenter_latched:
      self.recenter_releases[reason] = self.recenter_releases.get(reason, 0) + 1
    self.recenter_latched = False
    self.recenter_hold_s = R_REENTER_S
    self.recenter_enter_s = 0.0
    self.recenter_soft_s = 0.0
    self.recenter_r_filt = None

  def _soft_return_checks(self, t, r, r0):
    """mono/retract on the EMA-smoothed offset; sign stays on the raw profile.

    Per-frame model noise (vision jitter, knot re-fitting) makes a genuinely
    monotone return fail `|r|` non-increase and the retraction margin on raw
    samples.  The soft checks only decide whether the assist is *allowed*, so
    they run on a 0.25 s EMA.  The output target and the sign guard stay raw.

    The retraction margin is measured on the smoothed plan's own start, not on
    the raw `r0`: the EMA lags the raw offset, and comparing a lagged endpoint
    with an unlagged start would charge that lag as missing retraction.
    """
    if self.recenter_r_filt is None or len(self.recenter_r_filt) != len(r):
      self.recenter_r_filt = np.array(r, dtype=float)
    else:
      alpha = DT_MDL / (REC_FILT_TAU + DT_MDL)
      self.recenter_r_filt += alpha * (np.asarray(r, dtype=float) - self.recenter_r_filt)
    _, mono_ok, retract_ok = recenter_return_checks(
      t, self.recenter_r_filt, float(self.recenter_r_filt[0]))
    return mono_ok, retract_ok

  def _update_recenter(self, enabled, v_ego, gates, geom, steering_pressed, curve_block=False):
    """Lane recenter assist: extra curvature that doubles an already-planned return.

    Only ever runs when the caller asks for it, the laneless branch is used and
    the road is not turning harder than LAT_ON.  OFF leaves
    `recenter_curvature` exactly 0.0; when a gate closes the output is slewed
    back to zero rather than stepped.
    """
    if not enabled:
      self.recenter_checks = REC_DISABLED
      self.recenter_curvature = 0.0
      self.recenter_k = 0.0
      self.recenter_active = False
      self.recenter_latched = False
      self.recenter_hold_s = 0.0
      self.recenter_enter_s = 0.0
      self.recenter_soft_s = 0.0
      self.recenter_r_filt = None
      self.recenter_curve_block = False
      return

    self.recenter_curve_block = bool(curve_block)
    v_safe = float(v_ego) if math.isfinite(v_ego) else 0.0
    prev_k = self.recenter_k if math.isfinite(self.recenter_k) else 0.0
    target_k = 0.0
    active = False
    self.recenter_hold_s = max(0.0, self.recenter_hold_s - DT_MDL)
    self.recenter_checks = ((REC_GATE if gates else 0) | (REC_DRIVER if steering_pressed else 0) |
                            (REC_CURVE if curve_block else 0) | (REC_NO_PROFILE if geom is None else 0) |
                            (REC_HOLD if self.recenter_hold_s > 0.0 else 0))

    r0 = 0.0
    if geom is not None and not curve_block:
      t, r = recenter_profile(geom[1], geom[0], geom[2], geom[3], geom[4])
      if t is not None:
        r0 = float(r[0])
        # Sign and the r0 band are RAW: the |r0| < R_ON = 0 guarantee is on the
        # real, instantaneous offset.  Only mono/retract use the smoothed plan.
        sign_ok = bool(np.all((np.sign(r) == np.sign(r0)) | (np.abs(r) < R_NEAR)))
        mono_ok, retract_ok = self._soft_return_checks(t, r, r0)
        rate_away = bool(np.sign(self.r_rate) == np.sign(r0)) and abs(self.r_rate) >= 0.05
        self.recenter_checks |= ((0 if sign_ok else REC_SIGN) | (0 if mono_ok else REC_MONO) |
                                 (0 if retract_ok else REC_RETRACT) | (REC_RATE_AWAY if rate_away else 0) |
                                 (REC_BELOW_ON if abs(r0) < R_ON else 0) | (REC_BELOW_OFF if abs(r0) < R_OFF else 0) |
                                 (REC_ABOVE_MAX if abs(r0) > R_MAX else 0) |
                                 (REC_WIDTH if abs(self.recenter_width_delta) > WIDTH_DELTA_MAX else 0))
        base_ok = (sign_ok and mono_ok and retract_ok and not rate_away and
                   gates == 0 and not steering_pressed and v_ego >= V_OFF)
        if self.recenter_latched:
          # Hard conditions drop the latch at once; soft ones only stop this
          # frame's output and must fail EXIT_HOLD_S of consecutive frames
          # before the latch goes, so one noisy sample cannot end a real return.
          reason = None
          if not sign_ok:
            reason = 'sign'
          elif abs(r0) < R_OFF:
            reason = 'r_off'
          elif abs(r0) > R_MAX:
            reason = 'r_max'
          elif v_ego < V_OFF:
            reason = 'speed'
          elif abs(self.recenter_width_delta) > WIDTH_DELTA_MAX:
            reason = 'width'
          elif steering_pressed:
            reason = 'steer'
          elif gates != 0:
            reason = 'gate_steer' if (gates & GATE_STEER) else 'gate'

          soft_reason = None
          if not mono_ok:
            soft_reason = 'mono'
          elif not retract_ok:
            soft_reason = 'retract'
          elif rate_away:
            soft_reason = 'rate'

          if reason is not None:
            self._release_recenter(reason)
          elif soft_reason is not None:
            # Output stops immediately (slew down); the latch survives.
            target_k = 0.0
            active = False
            self.recenter_soft_s += DT_MDL
            if self.recenter_soft_s >= EXIT_HOLD_S - 1e-12:
              self._release_recenter(soft_reason)
          else:
            self.recenter_soft_s = 0.0
            # Same consecutive-frame rule for the intent as for entry: dropping
            # below R_ON (still latched) stops the assist, and it only comes
            # back after the full hold again, so the band cannot chatter.
            if abs(r0) >= R_ON:
              self.recenter_enter_s += DT_MDL
            else:
              self.recenter_enter_s = 0.0
            if abs(r0) >= R_ON and self.recenter_enter_s >= ENTER_HOLD_S - 1e-12:
              target_k = self._recenter_target_k(t, r, v_ego)
              active = target_k != 0.0
        if not self.recenter_latched:
          enter_ok = (base_ok and R_ON <= abs(r0) <= R_MAX and
                      abs(self.recenter_width_delta) <= WIDTH_DELTA_MAX)
          if enter_ok and self.recenter_hold_s <= 0.0:
            # Consecutive-frame debounce: one failing frame restarts the count.
            self.recenter_enter_s += DT_MDL
            if self.recenter_enter_s >= ENTER_HOLD_S - 1e-12:
              self.recenter_latched = True
              self.recenter_r0 = r0
              # The intent is already through the debounce; keep the counter
              # saturated so the latched branch does not drop it next frame.
              self.recenter_enter_s = ENTER_HOLD_S
              target_k = self._recenter_target_k(t, r, v_ego)
              active = target_k != 0.0
          else:
            self.recenter_enter_s = 0.0
      else:
        # No usable profile on this frame: seed the smoothed plan from scratch
        # rather than carrying a stale EMA across the gap.
        self.recenter_checks |= REC_NO_PROFILE
        self.recenter_enter_s = 0.0
        self.recenter_r_filt = None
    else:
      self.recenter_enter_s = 0.0
      self.recenter_r_filt = None
      if self.recenter_latched:
        # A curve-limit frame is its own hard reason; a missing profile is not.
        self._release_recenter('curve' if curve_block else 'no_geometry')

    if 0.0 < self.recenter_enter_s < ENTER_HOLD_S - 1e-12:
      self.recenter_checks |= REC_ENTER
    slew = LRA_JERK / max(v_safe, 1.0) ** 2 * DT_MDL
    self.recenter_k = float(np.clip(target_k, prev_k - slew, prev_k + slew))
    if not math.isfinite(self.recenter_k) or abs(self.recenter_k) < 1e-9:
      self.recenter_k = 0.0
    self.recenter_curvature = self.recenter_k
    # `active` is the intent (assist requested this frame); the curvature itself
    # can still be slewing down after the intent drops.
    self.recenter_active = bool(active)
