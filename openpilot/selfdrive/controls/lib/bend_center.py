"""Bend centring: when the driving model leaves the lane centre in a bend, ease the car back to it.

The model plans the lean itself, most of all toward the inside of right-hand ramps (919 bends of 112 drives, 2026-12-25): it
drove a K5 0.8 m inside the centre there, half a metre over the inner line. While the car is off the centre AND the model
means to stay there, this adds a small curvature toward the centre, up to 0.4 m/s^2. It ends at the centre, learns nothing
and is exactly 0 on straights and in gentle bends.

Lateral values are path-y units, + right.
"""
import math

import numpy as np

from openpilot.common.realtime import DT_MDL

HALF_WIDTH = 0.96        # m, half the body width (K5 0.93, Palisade 0.99)
KP = 2.0                 # m/s^2 per m off the lane centre
TAU = 1.0                # s, the place in the lane is judged this far ahead at the present drift
ACC_MAX = 0.4            # m/s^2; how the cars answer to more is not measured yet (0.8 would help the K5's ramps further)
JERK, JERK_OFF = 1.5, 4.0     # m/s^3; off: the driver takes over, a blinker, a lane change
AY_LO, AY_HI = 1.2, 1.6  # m/s^2, |road curvature| v^2: fades in between
PLAN_T = 2.0             # s, where the model's own plan is read
PLAN_LO, PLAN_HI = 0.1, 0.8    # m, how far off the centre the plan stays in 2 s: fades in between
CLEAR_LO, CLEAR_HI = 0.30, 0.50      # m, no push without this clearance to the line it pushes toward
TORQUE_LO, TORQUE_HI = 0.80, 0.95    # share of the steering limit: a push inward asks for more and fades out here
ROOM_LO, ROOM_HI = 0.60, 0.90        # ... and one outward would use up the room the car needs when it runs out of steering
TORQUE_PER_ACC = 0.3     # share of the limit per m/s^2 (K5 0.21, Palisade 0.29): takes the push itself out of the reading
V_MIN = 30.0 / 3.6
PROB_MIN, STD_MAX = 0.5, 0.45  # both lines: seen, and placed to 0.45 m (0.3 is normal in the K5's sharp ramps)
WIDTH_MIN, WIDTH_MAX = 2.8, 4.5
HALF_LANE_MAX = 1.8      # m, a push ends no further than this from the line behind it: the other may leave at a fork
FIT_S, FIT_MIN_M = 2.0, 20.0         # road curvature fit, same as LaneCenterBlend
JUMP_M, JUMP_HOLD_S = 0.3, 1.0       # a jump of either line in one frame
SIDE_SEEN_S, SIDE_HOLD_S = 0.2, 1.0  # something on one side: seen this long without a break, then no push there for this long
POS_TAU, RATE_TAU, ROAD_TAU, PLAN_TAU = 0.10, 0.25, 0.20, 0.15

# Radar objects around the line we push toward; "gap" is their distance beyond it, m
GAP_MIN, GAP_LINE, GAP_MAX = -1.2, -0.4, 2.5
STAND_ROOM = 0.2         # a standing thing counts if it leaves a centred car less than this: rails read up to 1 m inside the line
STAND_REACH_S = 1.5      # ... and only this close: farther away its place across the road is too uncertain
AHEAD_M, BESIDE_M = 10.0, 25.0
BESIDE_V = 0.4           # a car beside us has at least this share of our speed; a rail reads up to 0.35
REACH_S = 3.0            # farther things count when we reach them in this time
MOVING_V = 3.0           # m/s, slower is standing
RADAR_TO_CAMERA = 1.52

N = 33


def side_taken(objects, v_ego, x, line, side, room):
  """Is there something beyond this line (side +1: the right one) to stay away from? A car in the next lane that is beside
  us or that we are catching up with, or a thing that reaches over the line into the `room` a centred car has beside it.
  A guard rail behind the line is neither."""
  if len(objects) == 0:
    return False
  d, y, dv = np.asarray(objects, dtype=float).T     # dRel, yRel (+ left), vRel
  gap = side * (-y - np.interp(d + RADAR_TO_CAMERA, x, line))
  speed = np.abs(v_ego + dv)
  beside = (speed > max(BESIDE_V * v_ego, MOVING_V)) & (gap > GAP_LINE) & (d < BESIDE_M)
  ahead = (speed > MOVING_V) & (d > AHEAD_M) & (d < REACH_S * -dv)
  in_lane = (gap < STAND_ROOM - room) & (d < STAND_REACH_S * -dv)
  return bool(np.any((gap > GAP_MIN) & (gap < GAP_MAX) & (beside | ahead | in_lane)))


def _ema(old, new, tau):
  return new if old is None else old + (new - old) * DT_MDL / (tau + DT_MDL)


class BendCenter:
  def __init__(self):
    self.reset()

  def reset(self):
    self.acc = 0.0         # m/s^2, + right
    self.curvature = 0.0
    self.jump_t = 0.0
    self.seen_t, self.taken_t = {-1: 0.0, 1: 0.0}, {-1: 0.0, 1: 0.0}     # per side, -1 left
    self._clear()

  def _clear(self):
    self.left = self.right = self.rate_l = self.rate_r = self.road = self.plan_l = self.plan_r = self.lines = None

  def update(self, enabled, v_ego, ll_x, lll_y, rll_y, l_prob, r_prob, path_t, path_x, path_y,
             std=0.0, blocked=False, blind_left=False, blind_right=False, objects=(), torque=0.0):
    """enabled: False drops everything at once. blocked: driver's hand, blinker, lane change. objects: radar points
    (dRel, yRel, vRel). std: of the worse line, m. torque: steering command, -1..1. Returns curvature, + right."""
    if not enabled:
      self.reset()
      return 0.0

    arrays = [np.asarray(a, dtype=float) for a in (ll_x, lll_y, rll_y, path_t, path_x, path_y)]
    valid = (math.isfinite(v_ego) and all(len(a) == N and np.all(np.isfinite(a)) for a in arrays) and
             bool(np.all(np.diff(arrays[0]) > 0)))
    want = 0.0
    if not valid:
      self._clear()
    else:
      want = self._want(v_ego, *arrays, min(l_prob, r_prob), std, blind_left, blind_right, objects, abs(torque))
      if blocked:
        want = 0.0
    step = (JERK_OFF if blocked else JERK) * DT_MDL
    self.acc = min(max(want, self.acc - step), self.acc + step)
    v = max(v_ego, V_MIN) if math.isfinite(v_ego) else V_MIN
    self.curvature = self.acc / (v * v)
    return self.curvature

  def _want(self, v, x, left, right, path_t, path_x, path_y, prob, std, blind_left, blind_right, objects, torque):
    centre = (left + right) / 2.0
    l0, r0 = float(left[0]), float(right[0])
    self.jump_t = max(0.0, self.jump_t - DT_MDL)
    if self.lines is not None and max(abs(l0 - self.lines[0]), abs(r0 - self.lines[1])) > JUMP_M:
      self.jump_t = JUMP_HOLD_S
    self.lines = l0, r0
    room = (r0 - l0) / 2.0 - HALF_WIDTH
    for s, line, blind in ((-1, left, blind_left), (1, right, blind_right)):
      self.seen_t[s] = self.seen_t[s] + DT_MDL if side_taken(objects, v, x, line, s, room) else 0.0
      taken = blind or self.seen_t[s] > SIDE_SEEN_S - DT_MDL / 2
      self.taken_t[s] = SIDE_HOLD_S if taken else max(0.0, self.taken_t[s] - DT_MDL)

    old_l, old_r = self.left, self.right
    self.left, self.right = _ema(old_l, l0, POS_TAU), _ema(old_r, r0, POS_TAU)
    self.rate_l = 0.0 if old_l is None else _ema(self.rate_l, (self.left - old_l) / DT_MDL, RATE_TAU)
    self.rate_r = 0.0 if old_r is None else _ema(self.rate_r, (self.right - old_r) / DT_MDL, RATE_TAU)

    fit = x <= max(FIT_S * v, FIT_MIN_M)
    self.road = _ema(self.road, 2.0 * float(np.polyfit(x[fit], centre[fit], 2)[0]), ROAD_TAU)
    # Where a push to the left / to the right ends: the lane centre, but not beyond HALF_LANE_MAX from the line we leave.
    half = np.minimum((right - left) / 2.0, HALF_LANE_MAX)
    at = np.interp(PLAN_T, path_t, path_x)
    y_plan = float(np.interp(PLAN_T, path_t, path_y))
    self.plan_l = _ema(self.plan_l, y_plan - float(np.interp(at, x, right - half)), PLAN_TAU)
    self.plan_r = _ema(self.plan_r, y_plan - float(np.interp(at, x, left + half)), PLAN_TAU)
    ay = self.road * v * v
    width = r0 - l0
    if (v < V_MIN or abs(ay) < AY_LO or not prob >= PROB_MIN or not std <= STD_MAX or
        not WIDTH_MIN <= width <= WIDTH_MAX or self.jump_t > 0.0):
      return 0.0

    # car position from the end point of the push, + = the push is due; clearance to the line it pushes toward
    to_left = float(half[0]) - self.right - TAU * self.rate_r
    to_right = float(half[0]) + self.left + TAU * self.rate_l
    side, due, plan, clear = ((-1, to_left, self.plan_l, -self.left) if to_left > to_right else
                              (1, to_right, -self.plan_r, self.right))
    if due <= 0.0 or self.taken_t[side] > 0.0:
      return 0.0
    steer = torque - TORQUE_PER_ACC * self.acc * math.copysign(1.0, ay)     # what the bend itself takes
    want = KP * due
    want *= float(np.interp(abs(ay), [AY_LO, AY_HI], [0.0, 1.0]))
    want *= float(np.interp(plan, [PLAN_LO, PLAN_HI], [0.0, 1.0]))
    want *= float(np.interp(clear - HALF_WIDTH, [CLEAR_LO, CLEAR_HI], [0.0, 1.0]))
    limits = [TORQUE_LO, TORQUE_HI] if side * ay > 0.0 else [ROOM_LO, ROOM_HI]
    return side * min(want, ACC_MAX) * float(np.interp(steer, limits, [1.0, 0.0]))
