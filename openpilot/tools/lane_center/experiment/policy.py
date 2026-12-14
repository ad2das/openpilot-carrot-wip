"""Causal experimental targets for paired local replays. No actuator interface.

The proposal changes a single term before the existing 100 Hz smoothing. It
has no persistent table, route ID, future observations or scoring labels.
All signed values use the model coordinate system (positive to the right).
"""

import math
from typing import NamedTuple

import numpy as np

from openpilot.selfdrive.controls.lib import lane_center_blend as lcb
from openpilot.tools.lane_center.experiment import frame_time
from openpilot.tools.lane_center.observe import Observations, previous, recent, streak
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.replay import Replay
from openpilot.tools.lane_center.experiment.dynamics import njit, path_acceleration
from openpilot.tools.lane_center.experiment.samples import Samples


# Switches for isolating each component and each road class in the simulator.
RELIEF = 1
FOLLOW = 2
DEFICIT = 4
RESERVE = 8
TRACK = 16
HERMITE = 32
SMOOTH = 64
STRAIGHT = 1
CURVE = 2


class Policy(NamedTuple):
  parts: int = RELIEF | FOLLOW
  roads: int = STRAIGHT | CURVE
  damped: bool = True
  cruising: bool = False
  continuous: bool = False
  motion_check: bool = False
  check_request: bool = False
  curve_trim: bool = False
  require_return: bool = False


STOCK = Policy(0)
PILOT = Policy(damped=False)
DAMPED = Policy()
PREVIEW = Policy(DEFICIT)
GUARDED = Policy(RESERVE)
CONSTANT = Policy(TRACK)
CUBIC = Policy(HERMITE)
SMOOTHED = Policy(SMOOTH)
STEADY = Policy(SMOOTH, cruising=True)
AGREEMENT = Policy(SMOOTH, cruising=True, motion_check=True)
CANDIDATE = Policy(SMOOTH, cruising=True, motion_check=True, check_request=True)
SPLIT = CANDIDATE._replace(curve_trim=True)
PROPOSAL = SPLIT._replace(require_return=True)
CONTINUOUS = Policy(SMOOTH, cruising=True, continuous=True)


class State(NamedTuple):
  last_ns: int = 0
  side: int = 0
  since: int = 0
  value: float = 0.0


# Independent vetoes. The user-facing breakdown counts overlaps.
VETOES = ('unobserved', 'intervention', 'surroundings', 'lines', 'plan', 'load', 'forecast')
FRAME = np.dtype(
  [
    ('ns', 'i8'),
    ('eof', 'i8'),
    ('zone', 'i1'),
    ('veto', 'u2'),
    ('velocity', 'f8'),
    ('error', 'f8'),
    ('speed', 'f8'),
    ('future', 'f8', 6),
    ('trim', 'f8'),
    ('lra', '?'),
    ('soft_block', '?'),
    ('width', 'f8'),
    ('road', 'f8'),
    ('load', 'f8'),
    ('predicted', 'f8'),
    ('nominal', 'f8'),
    ('confirmed', '?'),
    ('active_return', '?'),
    ('wheel', 'f8'),
    ('cruising', '?'),
    ('motion_ok', '?'),
    ('mapped_ok', '?'),
  ]
)


def motion_consistent(r, obs, mapped=False):
  """Check agreement of the two observed motion proxies before each frame.

  Use a trailing quarter second. The perspective label, later IMU values
  and the simulated reference branch are deliberately unavailable here.
  """
  cmd = r['carControl']
  t = cmd.ns
  controls, have_control = previous(r['controlsState'], t)
  state, have_speed = previous(r['carState'], t)
  valid = cmd.valid & cmd.active & have_control & have_speed & np.isfinite(cmd.yaw)
  valid &= np.isfinite(controls.wheel) & np.isfinite(state.v) & (state.v >= 60 / 3.6)
  valid &= np.r_[False, np.diff(t) <= 35 * MS]
  wheel = controls.wheel * state.v**2
  if mapped:
    wheel = path_acceleration(wheel)
  inertial = cmd.yaw * state.v
  i = t.searchsorted(obs.ns - 250 * MS, 'right')
  j = t.searchsorted(obs.ns, 'right')
  count = j - i

  def mean(signal):
    sums = np.r_[0.0, np.cumsum(np.where(valid, signal, 0.0))]
    return (sums[j] - sums[i]) / np.maximum(1, count)

  gap = np.r_[0, (~valid).cumsum()]
  ok = (count >= 20) & (gap[j] == gap[i]) & (obs.ns - t[np.maximum(j - 1, 0)] <= 35 * MS)
  # Require agreement within one nominal control cycle's lateral
  # acceleration increment. Both estimates must support a return.
  a, b = mean(wheel), mean(inertial)
  ok &= abs(a - b) <= 0.05
  side = np.sign(obs.raw)
  return ok & (side * (a - obs.road) < 0) & (side * (b - obs.road) < 0)


def frames(samples: Samples, obs: Observations, replay: Replay) -> np.ndarray:
  """One decision per published model/plan pair, using its own and earlier data."""
  r = samples.recording
  ns, flags, p = obs.ns, obs.flags, obs.plan
  m, cs = r['modelV2'], r['carState']
  now = np.where(obs.paired, p.ns, ns)
  output, have_output = previous(r['carOutput'], now)
  left, right, left_sd, right_sd = samples.edges.T
  edge_known = np.isfinite(samples.edges).all(axis=1) & (left_sd >= 0) & (right_sd >= 0)
  room = edge_known & (left - left_sd > 1.45) & (right - right_sd > 1.45)
  width = m.geom[:, 2, 0] - m.geom[:, 1, 0]
  lines = (m.prob >= 0.8).all(axis=1) & (m['std'] <= 0.2).all(axis=1)
  # Do not propagate a gate across an unobserved model or skip the prior
  # recovery history after a driver touch, avoid or plan-mode change.
  fresh = np.r_[False, (np.diff(ns) >= 20 * MS) & (np.diff(ns) <= 85 * MS)]
  recent_fault = recent(cs.ns[cs.fault | ~cs.valid | ~np.isfinite(cs.torque)], now, NS)
  near_load = recent(r['carOutput'].ns[abs(r['carOutput'].torque) >= 0.80], now, 500 * MS)
  avoid = recent(ns[flags['avoid']], ns, int(lcb.AVOID_CLEAR_S * NS))
  pressed = flags['driver'] | flags['column'] | flags['blinker'] | flags['lane_change'] | flags['steer_fault'] | recent_fault
  # Only support a return signalled by the model. A fixed displacement, a
  # predicted centre crossing and a vehicle already recovering are all vetoes.
  fault = ~obs.paired | ~have_output | ~fresh | flags['missing_input'] | flags['discontinuity'] | ~replay.known
  plan = (p.gates != 0) | flags['plan_blocked'] | avoid | p.lanes | p.hybrid_on | (p.hybrid != 0) | flags['inactive']
  plan |= (p.frame > 0) & (~p.blend_on | ~p.assist_on)
  reject = (
    fault,
    pressed,
    ~room | flags['blind'] | flags['near_lead'],
    flags['uncertain_lines'] | ~lines | ~obs.eligible,
    plan | (obs.kph < 60) | (abs(obs.road) >= lcb.LAT_ON) | (obs.zone == 'transition'),
    near_load | flags['limit_unknown'] | flags['near_limit'] | ~np.isfinite(output.torque),
    (obs.intent != 'returning') | ~np.isfinite(obs.profile).all(axis=1),
  )
  z = np.zeros(len(ns), dtype=FRAME)
  for i, mask in enumerate(reject):
    z['veto'][mask] |= 1 << i
  z['ns'] = ns
  z['eof'] = m.eof
  frame_time.poses(z.view(np.recarray))
  z['zone'] = np.select([obs.zone == 'straight', obs.zone == 'mild'], [STRAIGHT, CURVE])
  z['speed'] = obs.kph / 3.6
  z['error'], z['future'] = obs.raw, obs.profile[:, 1:]
  prior = np.maximum(0, ns.searchsorted(ns - 450 * MS, 'right') - 1)
  z['velocity'] = (obs.raw - obs.raw[prior]) * NS / np.maximum(1, ns - ns[prior])
  z['trim'] = (p.total - p.extra - p.hybrid) * z['speed'] ** 2
  z['lra'] = p.active | (abs(p.extra) > 1e-10) | replay.latched
  block = (
    lcb.REC_DISABLED
    | lcb.REC_NO_PROFILE
    | lcb.REC_CURVE
    | lcb.REC_GATE
    | lcb.REC_DRIVER
    | lcb.REC_SIGN
    | lcb.REC_MONO
    | lcb.REC_RETRACT
    | lcb.REC_RATE_AWAY
    | lcb.REC_ABOVE_MAX
    | lcb.REC_WIDTH
    | lcb.REC_HOLD
    | lcb.REC_ENTER
  )
  z['soft_block'] = (replay.checks & block) != 0
  z['width'], z['road'], z['load'] = width, obs.road, output.torque
  # Test whether a return requested in an earlier frame has materialized.
  # The one-second projection comes from that earlier plan itself.
  past = np.maximum(0, ns.searchsorted(ns - NS, 'right') - 1)
  z['predicted'] = obs.profile[past, 2]
  z['nominal'] = (m.dc + p.total) * z['speed'] ** 2 - obs.road
  controls, have_wheel = previous(r['controlsState'], ns)
  z['wheel'] = np.where(have_wheel, controls.wheel * z['speed'] ** 2 - obs.road, np.nan)
  # The past second must pass every veto except the forecast shape.
  clear = (z['veto'] & ((1 << VETOES.index('forecast')) - 1)) == 0
  held = streak(ns, np.where(clear & (abs(obs.raw) >= 0.08), np.sign(obs.raw), 0.0))
  # Bound the net speed change over the previous second to 2.5%/s.
  # This does not guarantee constant speed inside or after the interval.
  z['cruising'] = abs(z['speed'] - z['speed'][past]) * NS <= 0.025 * z['speed'] * (ns - ns[past])
  z['motion_ok'] = motion_consistent(r, obs)
  z['mapped_ok'] = motion_consistent(r, obs, mapped=True)
  z['confirmed'] = (held >= 1.0) & (ns - ns[past] <= NS + 85 * MS) & (z['veto'][past] == 0)
  z['active_return'] = p.active & (replay.checks == 0) & (p.extra * obs.raw < 0.0)
  z['confirmed'] &= z['active_return']
  return z


@njit
def advance(policy, state, frame, offset, lateral_rate, torque, wheel_change=0.0):
  """Return a new state. value is the change in lateral acceleration in m/s².

  offset and lateral_rate are the simulated change from the base trajectory
  up to the camera timestamp. The original forecast is held on the road and
  transformed to the perturbed pose. It is never replaced by a future label.
  """
  ns = frame.ns
  clear = State(ns, 0, 0, 0.0)
  trim_only = policy.curve_trim and frame.zone == CURVE
  if trim_only and policy.require_return and not frame.active_return:
    return clear
  consistent = frame.mapped_ok if trim_only else frame.motion_ok
  if (policy.cruising and not frame.cruising) or (policy.motion_check and not consistent):
    return clear
  if not policy.parts or frame.zone not in (STRAIGHT, CURVE) or not (frame.zone & policy.roads) or frame.veto:
    return clear
  if not (math.isfinite(frame.road) and abs(frame.road) < 1.5):
    return clear
  if not (math.isfinite(frame.trim) and math.isfinite(frame.speed) and frame.speed >= 60 / 3.6 and 2.6 <= frame.width <= 4.2):
    return clear
  if not (math.isfinite(torque) and abs(torque) < 0.8 and math.isfinite(offset) and math.isfinite(lateral_rate)):
    return clear
  error = frame.error + offset
  side = 1 if error > 0 else -1
  distance = abs(error)
  if not (0.08 < distance < 0.35 and frame.error * side > 0 and frame.width / 2 - 0.99 - distance > 0.25):
    return clear
  for i in range(6):
    preview = side * (frame.future[i] + offset + (i + 1) * 0.5 * lateral_rate)
    if not (-0.05 <= preview <= distance + 0.03):
      return clear
  tail = side * (frame.future[2] + offset + 1.5 * lateral_rate)
  if not (0.02 < tail <= distance - 0.05):
    return clear
  closing = -side * (frame.velocity + lateral_rate)
  if not math.isfinite(closing) or closing > 0.10:
    return clear
  if policy.damped:
    # Stop requesting help when the model is already aiming across the
    # centre or the recent drift would bring us there within about 2 s.
    far = side * (frame.future[3] + offset + 2.0 * lateral_rate)
    predicted = min(tail, far, distance - 2.0 * max(0.0, closing))
    if predicted <= 0.02 or distance <= 0.10:
      return clear
  if state.side != side or not (20 * MS <= ns - state.last_ns <= 85 * MS):
    return State(ns, side, ns, 0.0)
  if ns - state.since < 150 * MS:
    return State(ns, side, state.since, 0.0)

  # Continuing to observe a valid return does not require issuing a
  # correction. Revoke the request when headroom or demand disappears.
  idle = State(ns, side, state.since, 0.0) if policy.continuous else clear

  # Competing arms are mutually exclusive. The preview arms use the
  # full existing request, including assistance, before assigning a budget.
  outward = side * frame.trim
  if trim_only:
    # On curves, only withdraw contrary trim. Do not change the sign of
    # the learned component or add anything to the return controller.
    if not (outward > 0.0 and side * frame.nominal < -0.01 and math.isfinite(frame.nominal)):
      return clear
    terminal = side * (frame.future[3] - frame.future[1] + lateral_rate)
    goal = 6.0 * (distance - tail) / 1.5**2 - 4.0 * max(0.0, closing) / 1.5 + 2.0 * terminal / 1.5
    capacity = min(outward, max(0.0, goal + side * frame.nominal))
  elif policy.parts in (DEFICIT, RESERVE, TRACK, HERMITE, SMOOTH):
    if not (frame.confirmed and not frame.soft_block and math.isfinite(frame.nominal) and math.isfinite(frame.predicted)):
      return idle
    # Replace only the missing part of the preview demand. The reference
    # is the full planned acceleration relative to the road, including
    # whatever the two existing mechanisms already requested.
    gap = distance - side * frame.predicted
    goal = 2.0 * (distance - tail - 1.5 * max(0.0, closing)) / 1.5**2
    if policy.parts in (HERMITE, SMOOTH):
      # Initial acceleration of a cubic fitted to the current error and
      # speed and to the model position and slope at t=1.5 s.
      wheel = frame.wheel + wheel_change
      if not (math.isfinite(wheel) and side * wheel < 0.0 and abs(wheel - frame.nominal) <= 0.05):
        return idle
      terminal = side * (frame.future[3] - frame.future[1] + lateral_rate)
      goal = 6.0 * (distance - tail) / 1.5**2 - 4.0 * max(0.0, closing) / 1.5 + 2.0 * terminal / 1.5
    budget = goal + side * frame.nominal
    if gap <= 0.03 or budget <= 0.0 or side * frame.predicted < 0.0:
      return idle
    if policy.parts in (RESERVE, TRACK, HERMITE, SMOOTH) and side * frame.nominal >= -0.01:
      return idle
    if policy.parts == TRACK:
      wheel = frame.wheel + wheel_change
      if not (math.isfinite(wheel) and side * wheel < 0.0):
        return idle
      budget = min(budget, goal + side * wheel)
      if budget <= 0:
        return idle
    capacity = min(budget, (gap - 0.03) * (2.0 / 1.5**2 if policy.parts == HERMITE else 0.5))
  elif outward > 0.0:
    if not (policy.parts & RELIEF):
      return idle
    capacity = outward
  elif (policy.parts & FOLLOW) and not frame.lra and not frame.soft_block:
    # Blend toward the model's own 1.5 s target. Avoid borrowing the full
    # displacement to the centre or adding a second fast return.
    capacity = max(0.0, 2 * (distance - tail) / 1.5**2 + min(0.0, outward))
  else:
    return idle

  # PD on the current offset with damping when moving toward the line.
  demand = max(0.0, 0.65 * (distance - 0.06) - 0.9 * max(0.0, closing))
  headroom = max(0.0, min(1.0, (0.80 - abs(torque)) / 0.20))
  slew = 0.35
  if policy.damped:
    # At most the acceleration needed to remove the predicted surplus
    # over two seconds, with slower engagement than the initial pilot.
    capacity = min(capacity, 0.5 * (predicted - 0.02), 0.5 * (distance - 0.10))
    slew = 0.25 if policy.parts == HERMITE else 0.10
  target = min(capacity, demand, 0.08) * headroom
  step = slew * (ns - state.last_ns) / NS
  value = min(target, abs(state.value) + step)
  return State(ns, side, state.since, -side * value)
