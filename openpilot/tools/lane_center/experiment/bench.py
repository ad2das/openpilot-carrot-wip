"""Paired off-car evaluation. Selection is frozen before any proposal runs."""

from dataclasses import dataclass

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time
from openpilot.tools.lane_center.experiment.policy import (
  AGREEMENT,
  CANDIDATE,
  CONSTANT,
  CONTINUOUS,
  CUBIC,
  DAMPED,
  FOLLOW,
  GUARDED,
  PILOT,
  PREVIEW,
  PROPOSAL,
  CURVE,
  RELIEF,
  SMOOTHED,
  SPLIT,
  STEADY,
  STOCK,
  Policy,
)
from openpilot.tools.lane_center.experiment.timeline import Timeline
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, STEP, Trial, trial
from openpilot.tools.lane_center.observe import Observations, intervals
from openpilot.tools.lane_center.records import NS

CLOCKS = ('poll', 'publish')
POLICIES = {
  'initial': PILOT,
  'relief': Policy(RELIEF),
  'follow': Policy(FOLLOW),
  'damped': DAMPED,
  'preview': PREVIEW,
  'reserve': GUARDED,
  'constant': CONSTANT,
  'cubic': CUBIC,
  'smooth': SMOOTHED,
  'continuous': CONTINUOUS,
  'steady': STEADY,
  'motion': AGREEMENT,
  'cruise': CANDIDATE,
  'split': SPLIT,
  'proposal': PROPOSAL,
}
STEPS = 200
TORQUE_BOUND = 0.95


def starts(clocks, stride=100, steps=STEPS):
  """Count control ticks for the stride, elapsed time for the duration.

  Two valid events precede each fork for initialization. Both clocks and
  their complete output histories must be available over the full window.
  """
  if stride < 1 or steps < 1:
    raise ValueError('Positive stride and duration required')
  ok = np.logical_and.reduce([c.ticks.ok for c in clocks])
  for block in intervals(clocks[0].ticks.time, ok):
    for i in range(block.start + 2, block.stop - 1, stride):
      if any(c.ticks.time[i] + steps * STEP >= c.ticks.time[block.stop - 1] for c in clocks):
        break
      yield i


def rms(x):
  return np.sqrt(np.mean(np.square(x)))


def stock_checks(a: Trial):
  """An unmodified A/A pair must be identical, including the hidden state."""
  for field in (a.offset, a.actual, a.target, a.requests, a.integral, a.limited, a.freeze_next, a.outputs, a.clipped):
    if not np.array_equal(field[:, 0], field[:, 1]):
      raise ValueError('Stock twin divergence')
  if a.delta.any() or a.lateral.any() or a.heading.any():
    raise ValueError('Unexpected stock displacement')


def output_log(clock, a):
  return clock.outputs.torque[a.first_output : a.first_output + len(a.outputs)]


@dataclass
class Cohort:
  # Shape [fork, clock, friction/driver combination].
  index: np.ndarray
  peak: np.ndarray
  recorded: np.ndarray
  output_rms: np.ndarray
  motion_rms: np.ndarray
  position_rms: np.ndarray
  driver_rms: np.ndarray
  controller_rms: np.ndarray
  restricted: np.ndarray


def baseline(clocks: list[Timeline], index) -> Cohort:
  """Run the unchanged plant on the entire population before testing any arm."""
  shape = (len(index), len(clocks))
  peak, out, motion, position = np.empty((4, *shape, len(CONDITIONS)))
  recorded, controller = np.empty((2, *shape))
  driver = np.empty((*shape, 2))
  for h, clock in enumerate(clocks):
    t = clock.ticks
    times = np.ascontiguousarray(t.time)
    for k, i in enumerate(index):
      probe = trial(clock, i, STEPS, CONDITIONS[0], STOCK, True, True, -1)
      stock_checks(probe)
      log = output_log(clock, probe)
      controller[k, h] = rms(probe.outputs[:, 0] - log)
      recorded[k, h] = abs(log).max()
      rows = times.searchsorted(t.time[i] + STEP * np.arange(STEPS + 1), 'right') - 1
      with_driver = None
      for j, condition in enumerate(CONDITIONS):
        a = trial(clock, i, STEPS, condition, STOCK, False, False, -1)
        stock_checks(a)
        u = a.outputs[:, 0]
        peak[k, h, j] = abs(u).max()
        out[k, h, j] = rms(u - log)
        motion[k, h, j] = rms(a.actual[:, 0] - t.actual[rows])
        position[k, h, j] = rms(a.offset[:, 0])
        if condition.zero_driver:
          driver[k, h, j // 2] = rms(u - with_driver)
        else:
          with_driver = u
  restricted = (recorded.max(axis=1) < TORQUE_BOUND) & (peak.max(axis=(1, 2)) < TORQUE_BOUND)
  return Cohort(index, peak, recorded, out, motion, position, driver, controller, restricted)


# One row per fork and condition. A zero is a valid unchanged result, not
# an absent label. The validity of the endpoint is carried separately.
RESULT = np.dtype(
  [
    ('delta_m', 'f8'),
    ('action_ticks', 'i4'),
    ('withheld', 'i4'),
    ('output_changed', '?'),
    ('extra_peak', 'f8'),
    ('output_delta', 'f8'),
    ('position_peak_m', 'f8'),
    ('heading_rad', 'f8'),
    ('limit_steps', 'i4'),
    ('new_limit_window', '?'),
    ('new_freeze', '?'),
    ('curvature_steps', 'i4'),
    ('new_saturation', '?'),
    ('new_negative_margin', '?'),
    ('worse_negative_margin', '?'),
    ('unscored_margin', '?'),
    ('pre_contact', '?'),
    ('contact_residual', '?'),
    ('new_rate_peak', 'f8'),
    ('new_jerk_peak', 'f8'),
  ]
)


def measure(row, clock, start, a, obs, labels, endpoint):
  """Compute same-event deltas. Score the camera frame, not a later pose."""
  row['withheld'] = np.count_nonzero(a.withheld)
  if np.any(a.delta[a.blocked | a.withheld]):
    raise ValueError('Nonzero correction during veto')
  if not a.delta.any():
    stock_checks(a)
    return
  t = clock.ticks[start : start + len(a.delta)]
  opening = t.time[0]
  snap = max(0, (frame_time.stamp(clock.plans[endpoint]) - opening) // STEP)
  if not 0 <= snap < len(a.lateral):
    raise ValueError('Missing common endpoint')
  row['delta_m'] = a.lateral[snap]
  row['action_ticks'] = np.count_nonzero(a.delta)
  row['extra_peak'] = np.max(abs(a.delta * t.speed**2))
  row['output_changed'] = np.any(a.outputs[:, 1] != a.outputs[:, 0])
  row['output_delta'] = np.max(abs(a.outputs[:, 1] - a.outputs[:, 0]))
  row['position_peak_m'] = np.max(abs(a.lateral))
  row['heading_rad'] = a.heading[-1]
  row['limit_steps'] = np.count_nonzero(a.clipped[:, 1] & ~a.clipped[:, 0])
  row['new_limit_window'] = a.clipped[:, 1].any() and not a.clipped[:, 0].any()
  row['new_freeze'] = np.any(a.freeze_next[:, 1] & ~a.freeze_next[:, 0])
  row['curvature_steps'] = np.count_nonzero(a.limited[:, 1] & ~a.limited[:, 0])
  row['new_saturation'] = np.any((abs(a.outputs[:, 1]) >= TORQUE_BOUND) & (abs(a.outputs[:, 0]) < TORQUE_BOUND))
  rate = abs(np.diff(a.outputs, axis=0)).max(axis=0)
  jerk = abs(np.diff(a.actual, axis=0)).max(axis=0) * 100
  row['new_rate_peak'] = rate[1] - rate[0]
  row['new_jerk_peak'] = jerk[1] - jerk[0]
  contact = np.flatnonzero(t.contact)
  if len(contact):
    row['pre_contact'] = a.delta[: contact[-1]].any()
    row['contact_residual'] = np.any(abs(a.target[t.contact, 1] - a.target[t.contact, 0]) > 1e-10)

  section = slice(int(obs.ns.searchsorted(opening)), endpoint + 1)
  frames = clock.plans[section]
  stamp = np.where(frames.eof, frames.eof, frames.ns)
  idx = np.maximum(0, (stamp - opening) // STEP)
  y = labels[section]
  width = frames.width
  valid = np.isfinite(y) & np.isfinite(width) & ~obs.flags['uncertain_lines'][section]
  row['unscored_margin'] = not valid.all()
  nominal = width / 2 - 0.99 - abs(y)
  changed = width / 2 - 0.99 - abs(y + a.lateral[idx])
  row['new_negative_margin'] = np.any(valid & (nominal >= 0) & (changed < 0))
  row['worse_negative_margin'] = np.any(valid & (nominal < 0) & (changed < nominal))


def possible_actions(clock, index, policy):
  # This is a simulation shortcut only. Impossible windows are retained
  # with an exact zero paired change. They still undergo every stock test.
  t = clock.ticks
  ts = np.ascontiguousarray(t.time)
  if np.any(np.diff(ts) < 0):
    raise ValueError('Control times went backwards')
  ends = ts.searchsorted(ts[index] + STEPS * STEP)
  available = ~t.inhibit & ~t.waiting
  required = clock.plans.veto == 0
  if policy.cruising:
    required &= clock.plans.cruising
  f = clock.plans
  curve = policy.curve_trim & (f.zone == CURVE)
  if policy.motion_check:
    required &= np.where(curve, f.mapped_ok, f.motion_ok)
  if policy in (AGREEMENT, CANDIDATE, CONTINUOUS, STEADY, SPLIT, PROPOSAL):
    # Necessary conditions on immutable inputs. Excluding impossible
    # starts changes computation time but never removes trials from totals.
    required &= np.where(curve, f.error * f.trim > 0, f.confirmed & ~f.soft_block)
    required &= np.sign(f.error) * f.nominal < -0.01
    if policy.require_return:
      required &= f.active_return
  available &= required[t.frame]
  cumulative = np.r_[0, available.cumsum()]
  return cumulative[ends] > cumulative[index]


def compare(clocks, cohort, obs: Observations, labels, policy, endpoints):
  result = np.zeros_like(cohort.peak, dtype=RESULT)
  for h, clock in enumerate(clocks):
    possible = possible_actions(clock, cohort.index, policy)
    for k in np.flatnonzero(possible):
      i = cohort.index[k]
      for j, condition in enumerate(CONDITIONS):
        a = trial(clock, i, STEPS, condition, policy, False, False, -1)
        if np.max(abs(a.outputs[:, 0])) != cohort.peak[k, h, j]:
          raise ValueError('Reference branch changed')
        measure(result[k, h, j], clock, i, a, obs, labels, endpoints[k])
  return result


def stress(clocks, policies, stride=25):
  """Vary the fork phase. Follow each 2 s proposal with 3 s of unforced motion.

  A window with no eligible frame cannot produce any additional command.
  Skip that simulation only, retaining its count. Never splice the windows.
  """
  dense = np.array(list(starts(clocks, stride)), dtype=int)
  extended = set(starts(clocks, stride, 500))
  reached = np.zeros((len(policies), len(clocks), len(clocks[0].plans)), dtype=bool)
  rows = []
  for h, clock in enumerate(clocks):
    t = clock.ticks
    ts = np.ascontiguousarray(t.time)
    for n, (name, policy) in enumerate(policies.items()):
      test = dense[possible_actions(clock, dense, policy)]
      for j, condition in enumerate(CONDITIONS):
        for i in test:
          extra = i in extended
          steps = 500 if extra else STEPS
          a = trial(clock, i, steps, condition, policy, False, False, STEPS)
          idx = np.flatnonzero(a.delta)
          if not len(idx) and not a.withheld.any():
            continue
          if len(idx) and (np.any(a.blocked[idx] | a.withheld[idx]) or t.time[i + idx[-1]] - ts[i] >= 2 * NS):
            raise ValueError('Unexpected correction during veto or tail')
          frames = t.frame[i + idx]
          # Verify the effective correction at every covered control tick.
          if len(idx):
            f = clock.plans[frames]
            if np.any(f.veto) or np.any(f.error * a.delta[idx] >= 0) or np.any(abs(a.delta[idx] * f.speed**2) > 0.0800001):
              raise ValueError('Correction violates direction, eligibility or amplitude')
          reached[n, h, frames] = True
          pubs = clock.outputs.ns[a.first_output : a.first_output + len(a.outputs)]
          after = pubs >= ts[i] + 2 * NS
          new_clip = a.clipped[:, 1] & ~a.clipped[:, 0]
          new_bound = (abs(a.outputs[:, 1]) >= TORQUE_BOUND) & (abs(a.outputs[:, 0]) < TORQUE_BOUND)
          applied = a.outputs[:, 1] - a.outputs[:, 0]
          ticks = t[i : i + len(a.delta)]
          pressed = ticks.contact
          changed = abs(a.target[:, 1] - a.target[:, 0]) > 1e-10
          first_clip = np.flatnonzero(new_clip)
          row = {
            'policy': name,
            'clock': CLOCKS[h],
            'condition': j,
            'tick': int(i),
            'start_ns': int(ts[i]),
            'first_frame': int(frames[0]) if len(idx) else None,
            'last_frame': int(frames[-1]) if len(idx) else None,
            'action_ticks': len(idx),
            'withheld': int(a.withheld.sum()),
            'proposal_peak': float(abs(a.delta * ticks.speed**2).max()),
            'changed': bool(applied[~after].any()),
            'clip_steps': int(new_clip[~after].sum()),
            'first_clip': bool(new_clip[~after].any() and not a.clipped[~after, 0].any()),
            'clip_offset_s': float((pubs[first_clip[0]] - ts[i]) / NS) if len(first_clip) else None,
            'clip_output_changed': bool(applied[new_clip].any()),
            'peak_m': float(abs(a.lateral[: STEPS + 1]).max()),
            'new_freeze': bool((a.freeze_next[:, 1] & ~a.freeze_next[:, 0]).any()),
            'new_curvature_limit': bool((a.limited[:, 1] & ~a.limited[:, 0]).any()),
            'new_saturation': bool(new_bound.any()),
            'contact_residual': bool((changed & pressed).any()),
            'pre_contact': bool(len(idx) and pressed[idx[0] :].any()),
            'two_seconds_m': float(a.lateral[STEPS]),
            'extended': extra,
            'tail_clip_steps': int(new_clip[after].sum()) if extra else None,
            'tail_peak_m': float(abs(a.lateral[STEPS:]).max()) if extra else None,
            'end_m': float(a.lateral[-1]) if extra else None,
            'end_heading_rad': float(a.heading[-1]) if extra else None,
            'end_request_delta': float(a.requests[-1, 1] - a.requests[-1, 0]) if extra else None,
            'end_integral_delta': float(a.integral[-1, 1] - a.integral[-1, 0]) if extra else None,
            'end_output_delta': float(applied[-1]) if extra else None,
          }
          rows.append(row)
  return rows, reached, len(dense), len(extended)
