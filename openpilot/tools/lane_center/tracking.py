"""Join the 100 Hz path without treating a model ID as a plan ID."""

from dataclasses import dataclass
import math

import numpy as np

from openpilot.tools.lane_center.observe import TERMS, Observations, duration, intervals, match, previous
from openpilot.tools.lane_center.records import MS, NS, Recording


@dataclass
class Tracking:
  model_index: np.ndarray
  valid: np.ndarray
  dt: np.ndarray
  terms: dict[str, np.ndarray]
  ids: dict[str, np.ndarray]
  audit: dict


def _command_index(controls, commands):
  # Older controlsd published carControl immediately after controlsState. Require
  # exactly one command before the next tick. Never repair a broken explicit link.
  direct, linked = match(commands.control, controls.ns)
  end = np.minimum(np.r_[controls.ns[1:], controls.ns[-1] + 20 * MS], controls.ns + 20 * MS)
  first = commands.ns.searchsorted(controls.ns, 'right')
  one = commands.ns.searchsorted(end) == first + 1
  i = np.where(controls.traced, direct, first.clip(max=len(commands) - 1))
  cmd = commands[i]
  valid = cmd.valid & (cmd.ns > controls.ns) & (cmd.ns < end)
  return cmd, valid & np.where(controls.traced, linked, one & (cmd.control == 0))


def _received(stream, stamp, now, fallback, traced, age):
  """No timing fallback for a traced frame with a missing or contradictory ID."""
  if not len(stream):
    return previous(stream, now)
  i, found = match(stream.ns, stamp)
  j = stream.ns.searchsorted(fallback, 'right') - 1
  x = stream[np.where(traced, i, j.clip(min=0))]
  ok = np.where(traced, found, j >= 0) & x.valid & (x.ns <= now) & (now - x.ns < age)
  return x, ok


def _yaw_zero(ns, state, yaw, ok):
  """Sensitivity using only completed stationary samples. No physical calibration."""
  zero = np.full(len(ns), np.nan)
  samples = []
  for block in intervals(ns, ok & (abs(state.v) * 3.6 < 0.1) & np.isfinite(yaw)):
    t = ns[block]
    if t[-1] - t[0] < 3 * NS:
      continue
    samples.extend(yaw[block][(t > t[0] + NS) & (t < t[-1] - NS)])
    if samples:
      zero[block.stop :] = np.median(samples)
  return zero


def _filter(ns, valid, model, correction, speed, roll, recorded):
  """Independent reference for the stock laneless path in abaf27bdd.

  Keep the entire filtered history on each clock, without selecting the best
  input after seeing the error. A discontinuity starts a new block, seeded by
  one recorded target which is never counted as a prediction. This offline
  calculation is checked against drive_helpers.clip_curvature on Linux.
  """
  usable = valid & np.isfinite(roll) & np.isfinite(correction)
  start = usable & np.r_[True, ~usable[:-1] | (np.diff(ns) > 50 * MS)]
  seeds = start & np.isfinite(recorded)
  out = np.full(len(ns), np.nan)
  v = np.maximum(speed, 1.0)
  max_step = 0.01 * 5.0 / v**2
  limit = np.interp(v, [80 / 3.6, 120 / 3.6], [4.5, 3.0])
  high = (9.81 * roll + limit) / v**2
  low = (9.81 * roll - limit) / v**2
  alpha = 1.0 - math.exp(-0.01 / 0.1)
  data = alpha * (model + correction)
  for j in np.flatnonzero(usable):
    if seeds[j]:
      out[j] = recorded[j]
    elif not start[j]:
      prev = out[j - 1]
      raw = data[j] + (1.0 - alpha) * prev
      slew = min(max(raw, prev - max_step[j]), prev + max_step[j])
      out[j] = min(max(min(max(slew, low[j]), high[j]), -0.2), 0.2)
  out[start] = np.nan
  return out


def tracking(r: Recording, obs: Observations) -> Tracking:
  c, m, plans, commands = r['controlsState'], r['modelV2'], r['lateralPlan'], r['carControl']
  ns = c.ns
  cmd, command_ok = _command_index(c, commands)
  mi, model_ok = match(m.ns, c.model)
  model_ok &= m.valid[mi] & (c.model <= ns) & (ns - c.model < 150 * MS)
  poll, poll_ok = previous(r['selfdriveState'], ns)
  car, state_ok = _received(r['carState'], c.state, ns, poll.ns, c.traced, 50 * MS)
  plan, plan_ok = _received(plans, c.plan, ns, poll.ns, c.traced, 300 * MS)
  output, output_ok = _received(r['carOutput'], c.output, ns, poll.ns, c.traced, 50 * MS)
  params, params_ok = _received(r['liveParameters'], c.params, ns, poll.ns, c.traced, 200 * MS)
  pose, pose_ok = _received(r['livePose'], c.pose, ns, poll.ns, c.traced, 150 * MS)
  pose_ok &= pose.ok
  # The actuator output consumed by controlsd normally belongs to an earlier
  # command. It is NOT the response to the command published by this tick.
  oi, applied_ok = match(commands.ns, output.command)
  applied_ok &= output_ok & commands.valid[oi] & (output.command <= output.applied) & (output.applied <= output.ns)
  applied_ok &= np.isfinite(commands.torque[oi]) & np.isfinite(output.torque)
  pi, linked = match(m.ns, plan.model)
  plan_ok &= linked & m.valid[pi] & (plan.model <= plan.ns)
  timestamps_ok = (c.model_recv >= c.model) & (c.model_recv <= ns) & (c.plan_recv >= c.plan) & (c.plan_recv <= ns)
  trace_ok = timestamps_ok & output_ok & params_ok & np.isfinite(c.before) & np.isfinite(c.roll) & (plan.frame > 0)
  trace_ok &= np.isfinite(output.torque) & np.isfinite(cmd.torque) & applied_ok
  common = c.valid & command_ok & cmd.active & state_ok & model_ok & obs.geometry_ok[mi] & ~c.lanes
  common &= np.isfinite(car.v) & np.isfinite(c.desired) & np.isfinite(c.wheel) & (car.v > 0)
  common &= np.where(c.traced, trace_ok & c.used, poll_ok & ~np.any(c.traced))
  valid = common & plan_ok & ~plan.lanes & ~plan.hybrid_on & (plan.hybrid == 0) & np.isfinite(plan.total) & np.isfinite(plan.extra)
  speed2 = car.v**2
  dc, wheel = m.dc[mi] * speed2, c.wheel * speed2
  yaw = np.where(~c.traced | pose_ok, cmd.yaw, np.nan)
  desired, imu = c.desired * speed2, yaw * car.v
  zero = _yaw_zero(ns, car, yaw, state_ok & command_ok)
  combo, assist = plan.total * speed2, plan.extra * speed2
  mix = dc + combo
  road = obs.road[mi]
  # A second historical hypothesis uses publication time. Neither is selected
  # by minimizing residuals. New logs use the recorded plan under both clocks.
  late, late_ok = _received(plans, c.plan, ns, ns, c.traced, 300 * MS)
  late_ok &= ~late.lanes & ~late.hybrid_on & (late.hybrid == 0) & np.isfinite(late.total)
  li, linked = match(m.ns, late.model)
  late_ok &= linked & m.valid[li] & (late.model <= late.ns)
  alt = np.where(late_ok, late.total * speed2, np.nan)
  roll = np.where(c.traced, c.roll, params.roll)
  contiguous = np.r_[True, (c.traced[1:] == c.traced[:-1]) & (~c.traced[1:] | (np.diff(c.frame.astype(np.int64)) == 1))]
  testable = valid & params_ok & contiguous
  base = _filter(ns, testable, m.dc[mi], plan.total, car.v, roll, c.desired)
  other = _filter(ns, testable & late_ok, m.dc[mi], late.total, car.v, roll, c.desired)

  def opposed(a, b):
    return ((a > TERMS) & (b < -TERMS)) | ((a < -TERMS) & (b > TERMS))

  terms = {
    'road': road,
    'model': dc,
    'learned': combo - assist,
    'assist': assist,
    'mix': mix,
    'final': desired,
    'wheel': wheel,
    'imu': imu,
    'model_minus_road': dc - road,
    'smoothing_and_limits': desired - mix,
    'smoothing': np.where(c.traced, c.before * speed2 - mix, np.nan),
    'limits': np.where(c.traced, desired - c.before * speed2, np.nan),
    'replay_error': abs(base - c.desired) * speed2,
    'replay_late_error': abs(other - c.desired) * speed2,
    'replay_spread': abs(base - other) * speed2,
    'wheel_minus_final': wheel - desired,
    'imu_minus_wheel': imu - wheel,
    'imu_minus_wheel_zero_adjusted': imu - zero * car.v - wheel,
    'opposed': opposed(dc, combo),
    'relative_opposed': opposed(dc - road, combo),
    'opposed_late': np.where(late_ok, opposed(dc, alt).astype(float), np.nan),
    'timing_changes_direction': late_ok & (np.sign(mix - road) != np.sign(dc + alt - road)),
    'plan_varies': late_ok & (late.ns != plan.ns),
    'previous_output': np.where(output_ok, output.torque, np.nan),
    'previous_request': np.where(applied_ok, commands.torque[oi], np.nan),
    'applied_minus_request': np.where(applied_ok, output.torque - commands.torque[oi], np.nan),
    'integral': c.integral.copy(),
    'saturated': np.where(c.limit_known, c.saturated.astype(float), np.nan),
    'request': cmd.torque.copy(),
  }
  for value in terms.values():
    value[~valid] = False if value.dtype == bool else np.nan
  dt = duration(ns, 50 * MS)
  ids = {
    'tick_ns': ns,
    'model_ns': c.model,
    'plan_ns': np.where(plan_ok, plan.ns, 0),
    'plan_model_ns': np.where(plan_ok, plan.model, 0),
    'state_ns': np.where(state_ok, car.ns, 0),
    'output_ns': np.where(output_ok, output.ns, 0),
    'previous_command_ns': np.where(applied_ok, output.command, 0),
    'apply_ns': np.where(applied_ok, output.applied, 0),
    'params_ns': np.where(params_ok, params.ns, 0),
    'pose_ns': np.where(c.traced & pose_ok, pose.ns, 0),
    'frame': c.frame,
    'model_received_ns': c.model_recv,
    'plan_received_ns': c.plan_recv,
    'used': c.used,
    'steer_limited': c.limited,
    'steer_limited_next': c.limited_next,
    'command_ns': np.where(command_ok, cmd.ns, 0),
    'traced': c.traced,
  }
  mismatched = np.flatnonzero(abs(base - c.desired) > 1e-6)
  audit = {
    'ticks': len(c),
    'recorded': int(c.traced.sum()),
    'active': int((cmd.active & command_ok).sum()),
    'usable': int(valid.sum()),
    'inferred': int((valid & ~c.traced).sum()),
    'plan_for_other_model': int((valid & (plan.model != c.model)).sum()),
    'traced_missing_input': int((c.traced & ~(model_ok & plan_ok & state_ok & command_ok & trace_ok)).sum()),
    'replayed': int(np.isfinite(base).sum()),
    'replayed_late': int(np.isfinite(other).sum()),
    'replay_mismatch': len(mismatched),
    'replay_mismatch_late': int((abs(other - c.desired) > 1e-6).sum()),
    'first_mismatch_ns': int(ns[mismatched[0]]) if len(mismatched) else None,
    'channel_discontinuities': int((~contiguous).sum()),
    'previous_application_linked': int(applied_ok.sum()),
    'missing_yaw': int((valid & ~np.isfinite(imu)).sum()),
    'alternate_plan': int((valid & terms['plan_varies']).sum()),
    'alternate_direction': int((valid & terms['timing_changes_direction']).sum()),
  }
  return Tracking(mi, valid, dt, terms, ids, audit)
