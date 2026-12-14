"""Audit the preview experiment at every possible phase of the local clocks.

Only the paired simulator is called before the per-window scoring section.
Early exits have to be necessary conditions on immutable controller inputs.
"""

import json
from itertools import product
from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time, preview
from openpilot.tools.lane_center.experiment.bench import STEPS, TORQUE_BOUND, baseline, starts
from openpilot.tools.lane_center.experiment.dynamics import njit
from openpilot.tools.lane_center.experiment.evaluate import CLOCKS, endpoints, episodes, groups, write_table
from openpilot.tools.lane_center.experiment.preview import BOTH, agenda, lookahead
from openpilot.tools.lane_center.experiment.timeline import prepare
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, STEP, Condition, Plant, preview_trial
from openpilot.tools.lane_center.observe import observe
from openpilot.tools.lane_center.records import NS
from openpilot.tools.lane_center.replay import replay
from openpilot.tools.lane_center.scoring import center_labels
from openpilot.tools.lane_center.tracking import tracking


# Per-fork results. Durations and per-condition counts are not independent drives.
FIELDS = np.dtype(
  [
    ('effective_hold', 'i4'),
    ('cancelled', 'i4'),
    ('proposals', 'i4'),
    ('issued', 'i4'),
    ('constrained', 'i4'),
    ('holds', 'i4'),
    ('delta', 'f8'),
    ('peak_m', 'f8'),
    ('peak_heading', 'f8'),
    ('late_m', 'f8'),
    ('applied_change', 'f8'),
    ('late_output', 'f8'),
    ('rate_increase', 'f8'),
    ('jerk_increase', 'f8'),
    ('extra_clip', 'i4'),
    ('recovered_clip', 'i4'),
    ('freeze', 'i4'),
    ('curvature', 'i4'),
    ('saturation', 'i4'),
    ('command_peak', 'i4'),
    ('changed', '?'),
    ('prohibited', 'i4'),
    ('driver', 'i4'),
    ('driver_output', 'i4'),
    ('critical', 'i4'),
    ('withdrawal_growth', 'i4'),
    ('opposed_residual', 'i4'),
    ('withdrawing_units', 'f8'),
    ('extra_15', 'i4'),
    ('extra_30', 'i4'),
    ('restored_15', 'i4'),
    ('restored_30', 'i4'),
    ('path_loss_m', 'f8'),
    ('critical_request', 'i4'),
    ('critical_delivery', 'i4'),
    ('pending', 'i4'),
    ('opposite', 'i4'),
    ('opposite_units', 'f8'),
    ('delivery_opposes', 'i4'),
    ('driver_difference', 'i4'),
    ('release_increase', 'f8'),
    ('inhibited', 'i4'),
    ('avoid', 'i4'),
    ('blind', 'i4'),
    ('turn', 'i4'),
    ('release_ticks', 'i4'),
    ('final_second', 'i4'),
    ('before_contact', '?'),
    ('shadow_hold', 'i4'),
    ('release_growth', 'i4'),
    ('negative', '?'),
    ('worse_margin', '?'),
    ('unknown_margin', '?'),
    ('reference_peak', 'f8'),
  ]
)
WINDOWS = (STEPS, 500, 1000)


def phases(clocks):
  """Keep short windows even if the subsequent five or ten seconds are absent."""
  index = np.array(list(starts(clocks, 1, STEPS)), dtype=np.int64)
  length = np.full(len(index), STEPS, dtype=np.int64)
  for count in WINDOWS[1:]:
    longer = np.array(list(starts(clocks, 1, count)), dtype=np.int64)
    length[np.isin(index, longer)] = count
  return index, length


def possible(clock, schedule, index):
  t = clock.ticks
  now = np.ascontiguousarray(t.time)
  if np.any(np.diff(now) < 0):
    raise ValueError('Non-monotone control clock')
  count = np.r_[0, np.cumsum(schedule.allowed & ~t.waiting)]
  return count[now.searchsorted(now[index] + STEPS * STEP)] > count[index]


@njit
def recorded_requests(clock, schedule):
  """Evaluate the causal proposal on recorded observations, before allocation.

  The measured wheel and issued output history are left as recorded. This
  pass does not feed a changed output back into the recording. Fits are a
  separate observability diagnostic on the control clock, with a reset every
  two seconds. They cannot establish a physical response to an untried input.
  """
  ticks, outputs, plans = clock
  design = schedule.design
  state = preview.Memory(0.0, 0.0)
  amounts = np.zeros(len(ticks))
  fits = np.zeros(len(ticks), np.bool_)
  dynamics = preview.observer()
  fixed_pose = np.zeros(1)
  calm, last = 0, -1
  anchors = preview.recorded_anchors(clock)
  recovery = 0
  for i in range(len(ticks)):
    tick = ticks[i]
    if i % STEPS == 0:
      dynamics = preview.observer()
    if not tick.ok or not (0 <= tick.frame < len(plans) and 0 <= tick.output < len(outputs)):
      state = preview.Memory(0.0, 0.0)
      calm, last = 0, -1
      recovery = tick.time + preview.RECOVERY
      dynamics = preview.observer()
      continue
    # Periodic fit resets are diagnostic only. Carry the load guard
    # across those boundaries on this continuous recording.
    if i and ticks[i - 1].ok:
      old = ticks[i - 1]
      if 0 <= old.output < len(outputs):
        delivered = outputs[old.output].torque
        if i % STEPS:
          dynamics = preview.measure(dynamics, design, old.actual, tick.actual, delivered, old.factor, old.roll, old.offset)
    fits[i] = dynamics.response.identified
    recovery = preview.recovery_deadline(recovery, tick.time, tick.actual, tick.roll)
    calm = calm + 1 if abs(tick.actual - tick.roll) <= design.reserve else 0
    plan = plans[tick.frame]
    if plan.ns > tick.time:
      raise ValueError('A recorded proposal refers to a later observation')
    ready = np.isnan(anchors[i]) and tick.time >= recovery and calm >= design.settle_ticks
    allowed = ready and schedule.allowed[i] and not schedule.urgent[tick.frame]
    error, velocity = plan.error, plan.velocity
    if allowed:
      error, velocity, allowed = preview.observation(plans, tick.frame, tick.time, fixed_pose, STEP)
    state, _ = preview.propose(
      design, state, tick, plan, tick.frame != last, allowed, error, velocity, tick.actual, outputs[tick.output].torque, schedule.credit[tick.frame]
    )
    amounts[i] = state.amount
    last = tick.frame
  return amounts, fits


def recorded(clock, schedule, *, compare_forecast=False):
  """Count proposal opportunities independently of paired displacements."""
  proposal, fit = recorded_requests(clock, schedule)
  t, _, f = clock
  active = proposal != 0
  light = t.ok & (t.speed >= 60 / 3.6) & (abs(t.actual - t.roll) <= schedule.design.reserve)
  result = {
    'low_load': int(light.sum()),
    'fitted': int(np.count_nonzero(fit & light)),
    'allowed': int(schedule.allowed.sum()),
    'offered': int(active.sum()),
    'without_fit': int(np.count_nonzero(active & ~fit)),
    'blocked_while_offered': int(np.count_nonzero(active & (t.inhibit | t.contact | t.waiting | ~schedule.allowed))),
    'peak': float(np.max(abs(proposal), initial=0.0)),
  }
  if compare_forecast:
    original = schedule._replace(credit=np.zeros_like(schedule.credit))
    base, _ = recorded_requests(clock, original)
    changed = np.abs(proposal - base) > 1e-12
    result['forecast_difference'] = {
      'ticks': int(changed.sum()),
      'frames': int(len(np.unique(t.frame[changed]))),
      'peak': float(np.max(np.abs(proposal - base), initial=0.0)),
    }
  frames = np.bincount(t.frame[active], minlength=len(f))
  return result, frames


@njit
def inspect_trial(clock, start, run, trace, labels, urgent, endpoint_ns, row):
  """Compare at matched event timestamps, retaining all adverse outcomes."""
  t, outputs, plans = clock
  opening = t[start].time
  end = opening + STEPS * STEP
  endpoint = np.searchsorted(labels.ns, endpoint_ns)
  if endpoint >= len(plans) or plans[endpoint].ns != endpoint_ns or not opening <= endpoint_ns <= end:
    raise ValueError('Missing endpoint')
  sample = max(0, (frame_time.stamp(plans[endpoint]) - opening) // STEP)
  row.delta = run.lateral[sample]
  row.peak_m = np.max(np.abs(run.lateral[: STEPS + 1]))
  row.peak_heading = np.max(np.abs(run.heading[: STEPS + 1]))
  row.late_m = np.max(np.abs(run.lateral))
  row.constrained = np.sum(trace.constrained)
  row.holds = np.sum(trace.held)
  last, release = -1, -1
  for k in range(len(run.delta)):
    ct = t[start + k]
    plan = plans[ct.frame]
    signal = run.delta[k] != 0.0
    active = abs(trace.addition[k]) * 409 > 0.5
    if urgent[ct.frame] or ct.contact:
      if abs(trace.addition[k]) > 1.0e-10:
        row.critical += 1
        previous = trace.addition[k - 1] if k else 0.0
        if abs(previous) <= abs(trace.addition[k]) or previous * trace.addition[k] < 0.0:
          row.withdrawal_growth += 1
        if ct.contact and trace.addition[k] * ct.driver < 0.0:
          row.opposed_residual += 1
        row.withdrawing_units = max(row.withdrawing_units, abs(trace.addition[k]) * 409)
      if abs(run.requests[k, 0] - run.requests[k, 1]) * 409 > 0.5:
        row.critical_request += 1
    if signal:
      last = k
      row.proposals += 1
      if urgent[ct.frame] or run.blocked[k] or ct.inhibit or ct.waiting or ct.contact or plan.veto:
        row.prohibited += 1
    if active:
      row.issued += 1
      release = k
      if not signal:
        row.pending += 1
        if k and (abs(trace.addition[k]) - abs(trace.addition[k - 1])) * 409 > 1.0:
          row.release_growth += 1
          row.release_increase = max(row.release_increase, (abs(trace.addition[k]) - abs(trace.addition[k - 1])) * 409)
      if ct.inhibit:
        row.inhibited += 1
      if labels.avoid[ct.frame]:
        row.avoid += 1
      if labels.blind[ct.frame]:
        row.blind += 1
      if labels.turn[ct.frame]:
        row.turn += 1
      if signal and trace.addition[k] * run.delta[k] > 0:
        row.opposite += 1
        row.opposite_units = max(row.opposite_units, abs(trace.addition[k]) * 409)
    if ct.contact:
      if last >= 0:
        row.before_contact = True
      if abs(trace.addition[k]) > 1.0e-10:
        row.driver += 1
      if abs(run.requests[k, 0] - run.requests[k, 1]) * 409 > 0.5:
        row.driver_output += 1
    if run.freeze_next[k, 1] and not run.freeze_next[k, 0]:
      row.freeze += 1
    if k and trace.held[k]:
      if run.freeze_next[k - 1, 0]:
        row.shadow_hold += 1
      else:
        row.effective_hold += 1
    if k and run.freeze_next[k - 1, 0] and not (trace.held[k] or run.freeze_next[k - 1, 1]):
      row.cancelled += 1
    if run.limited[k, 1] and not run.limited[k, 0]:
      row.curvature += 1
    if abs(run.requests[k, 1]) >= 1.0 and abs(run.requests[k, 0]) < 1.0:
      row.command_peak += 1
  row.release_ticks = max(0, release - last)
  rate0 = rate1 = 0.0
  ct_index = 0
  for k in range(len(run.outputs)):
    a, b = run.outputs[k, 0], run.outputs[k, 1]
    diff = abs(a - b)
    pub = outputs[run.first_output + k].ns
    while ct_index + 1 < len(run.delta) and t[start + ct_index + 1].time <= pub:
      ct_index += 1
    observed = t[start + ct_index]
    if diff and (urgent[observed.frame] or observed.contact):
      row.critical_delivery += 1
      if observed.contact:
        row.driver_difference += 1
        if (b - a) * observed.driver < 0.0:
          row.delivery_opposes += 1
    if outputs[run.first_output + k].ns < end:
      row.reference_peak = max(row.reference_peak, abs(a))
      row.applied_change = max(row.applied_change, diff)
      if diff:
        row.changed = True
    row.late_output = max(row.late_output, diff)
    if run.clipped[k, 1] and not run.clipped[k, 0]:
      row.extra_clip += 1
    if run.clipped[k, 0] and not run.clipped[k, 1]:
      row.recovered_clip += 1
    if abs(b) >= TORQUE_BOUND and abs(a) < TORQUE_BOUND:
      row.saturation += 1
    if k > 0:
      rate0 = max(rate0, abs(a - run.outputs[k - 1, 0]))
      rate1 = max(rate1, abs(b - run.outputs[k - 1, 1]))
    if diff and outputs[run.first_output + k].ns >= opening + (len(run.lateral) - 101) * STEP:
      row.final_second += 1
  row.rate_increase = rate1 - rate0
  jerk0 = np.max(np.abs(run.actual[1:, 0] - run.actual[:-1, 0]))
  jerk1 = np.max(np.abs(run.actual[1:, 1] - run.actual[:-1, 1]))
  row.jerk_increase = (jerk1 - jerk0) * 100

  for fid in range(np.searchsorted(labels.ns, opening), endpoint + 1):
    y = labels.error[fid]
    half = plans[fid].width / 2 - 0.99
    if not np.isfinite(y) or not np.isfinite(half) or labels.uncertain[fid]:
      row.unknown_margin = True
      continue
    i = max(0, (frame_time.stamp(plans[fid]) - opening) // STEP)
    candidate = abs(y + run.lateral[i])
    row.path_loss_m = max(row.path_loss_m, candidate - abs(y))
    if abs(y) <= 0.15 < candidate:
      row.extra_15 += 1
    if abs(y) <= 0.30 < candidate:
      row.extra_30 += 1
    if candidate <= 0.15 < abs(y):
      row.restored_15 += 1
    if candidate <= 0.30 < abs(y):
      row.restored_30 += 1
    if abs(y) <= half and candidate > half:
      row.negative = True
    if abs(y) > half and candidate > abs(y):
      row.worse_margin = True


class Labels(NamedTuple):
  ns: np.ndarray
  error: np.ndarray
  uncertain: np.ndarray
  avoid: np.ndarray
  blind: np.ndarray
  turn: np.ndarray


@njit
def simulate(clock, index, duration, condition, schedule, labels, ns, result):
  for k in range(len(index)):
    i = index[k]
    trace, detail = preview_trial(clock, i, duration[k], condition, schedule, STEPS)
    inspect_trial(clock, i, trace, detail, labels, schedule.urgent, ns[k], result[k])


def diagnostics(measures):
  names = (
    'effective_hold',
    'shadow_hold',
    'cancelled',
    'critical',
    'withdrawal_growth',
    'opposed_residual',
    'extra_15',
    'extra_30',
    'restored_15',
    'restored_30',
    'critical_request',
    'critical_delivery',
    'release_growth',
    'proposals',
    'issued',
    'changed',
    'constrained',
    'extra_clip',
    'recovered_clip',
    'freeze',
    'curvature',
    'saturation',
    'command_peak',
    'prohibited',
    'driver',
    'driver_output',
    'holds',
    'negative',
    'worse_margin',
    'unknown_margin',
    'opposite',
    'delivery_opposes',
    'driver_difference',
    'pending',
    'inhibited',
    'avoid',
    'blind',
    'turn',
    'before_contact',
    'final_second',
  )
  totals = {key: int(np.any(measures[key] != 0, axis=(1, 2)).sum()) for key in names}
  for key in (
    'withdrawing_units',
    'opposite_units',
    'release_increase',
    'path_loss_m',
    'peak_m',
    'peak_heading',
    'late_m',
    'applied_change',
    'late_output',
    'rate_increase',
    'jerk_increase',
    'release_ticks',
  ):
    totals['max_' + key] = float(measures[key].max(initial=0.0))
  return totals


def gains(current, delta):
  """All-clock intersection for wins, any-clock union for losses."""
  if not len(current) or delta.ndim != 3 or len(delta) != len(current):
    raise ValueError('Expected one non-empty sample per condition group')
  if not np.isfinite(current).all() or not np.isfinite(delta).all():
    raise ValueError('Non-finite scoring inputs')
  base = abs(current)
  value = abs(current[:, None, None] + delta)
  difference = base[:, None, None] - value
  low = difference.min(axis=(1, 2))
  high = difference.max(axis=(1, 2))
  means = difference.mean(axis=0)
  p90 = np.percentile(value, 90, axis=0)
  result = {
    'n': len(base),
    'mean_abs_m': float(base.mean()),
    'gain_min_m': float(means.min()),
    'gain_max_m': float(means.max()),
    'p90_m': float(np.percentile(base, 90)),
    'p90_best_m': float(p90.min()),
    'p90_worst_m': float(p90.max()),
    'better_1cm': int((low >= 0.01).sum()),
    'worse_1cm': int((low <= -0.01).sum()),
    'worst_m': float(low.min()),
    'best_m': float(high.max()),
  }
  for cm in (10, 15, 20, 30):
    old = base > cm / 100
    new = value > cm / 100
    result[f'outside_{cm}'] = int(old.sum())
    result[f'recovered_{cm}'] = int((old & ~new.any(axis=(1, 2))).sum())
    result[f'lost_{cm}'] = int((~old & new.any(axis=(1, 2))).sum())
    result[f'opposite_{cm}'] = int(np.any((current[:, None, None] * (current[:, None, None] + delta) < 0) & new, axis=(1, 2)).sum())
  return result


# Count the response after the two-second proposal separately. Intervals
# overlap at the end by design. The last bin only covers complete 10 s runs.
PERIODS = ((2, 5), (5, 10), (9, 10))
TAIL_COUNTS = ('clip', 'hold', 'output', 'request', 'contact', 'driver_difference', 'delivery_opposes', 'stronger', 'direct_overlap')
TAILS = np.dtype([(name, 'i4', (3,)) for name in TAIL_COUNTS] + [('last_units', 'f8'), ('opposed_units', 'f8', (3,))])


@njit
def residuals(clock, start, run, trace, row):
  """Audit the actual commands and deliveries, not just the support state."""
  t0 = clock.ticks[start].time
  for k in range(len(run.delta)):
    position = clock.ticks[start + k].time - t0
    units = preview.UNIT * abs(run.requests[k, 1] - run.requests[k, 0])
    for p, (lo, hi) in enumerate(PERIODS):
      if lo * NS <= position < hi * NS:
        row.hold[p] += int(run.freeze_next[k, 1] and not run.freeze_next[k, 0])
        row.request[p] += int(units > 0.5)
        if p == 2:
          row.last_units = max(row.last_units, units)
  at = 0
  for k in range(len(run.outputs)):
    published = clock.outputs[run.first_output + k].ns
    position = published - t0
    # Match the same control clock as inspect_trial. Never use a later
    # hand sample or assume the request and its delivery were simultaneous.
    while at + 1 < len(run.delta) and clock.ticks[start + at + 1].time <= published:
      at += 1
    tick = clock.ticks[start + at]
    a, b = run.outputs[k, 0], run.outputs[k, 1]
    for p, (lo, hi) in enumerate(PERIODS):
      if lo * NS <= position < hi * NS:
        row['clip'][p] += int(run.clipped[k, 1] and not run.clipped[k, 0])
        row.output[p] += int(a != b)
        if tick.contact:
          row.contact[p] += 1
          row.driver_difference[p] += int(a != b)
          row.direct_overlap[p] += int(abs(trace.addition[at]) > 1e-10)
          if (b - a) * tick.driver < 0.0:
            row.delivery_opposes[p] += 1
            row.opposed_units[p] = max(row.opposed_units[p], preview.UNIT * abs(b - a))
            # Reducing an existing output in the driver's direction is
            # distinct from applying a larger output against the hand.
            row.stronger[p] += int(b * tick.driver < 0.0 and abs(b) > abs(a))


@njit
def challenge(clock, index, duration, condition, schedule, labels, ns, plant, table, tails):
  for j in range(len(index)):
    i = index[j]
    run, trace = preview_trial(clock, i, STEPS, condition, schedule, STEPS, plant)
    inspect_trial(clock, i, run, trace, labels, schedule.urgent, ns[j], table[j])
    if duration[j] > STEPS and table[j].proposals:
      follow, detail = preview_trial(clock, i, duration[j], condition, schedule, STEPS, plant)
      if not np.array_equal(follow.outputs[: len(run.outputs)], run.outputs) or not np.array_equal(follow.requests[: len(run.requests)], run.requests):
        raise ValueError('Trial changed during follow-up')
      residuals(clock, i, follow, detail, tails[j])


def tail_counts(table, tail, length):
  active = (table.proposals > 0).any(axis=(1, 2))
  out = {'complete_active': int((active & (length == 1000)).sum()), 'short_active': int((active & (length < 1000)).sum())}
  for name in TAIL_COUNTS:
    for k, tag in enumerate(('middle', 'late', 'final')):
      out[f'{name}_{tag}'] = int((tail[name][:, :, :, k] > 0).any(axis=(1, 2)).sum())
    # A unique start can have events in both periods. The final second
    # is already included in the second period.
    out[f'{name}_after'] = int((tail[name][..., :2] > 0).any(axis=(1, 2, 3)).sum())
  out['max_opposed_units'] = float(tail.opposed_units.max(initial=0.0))
  out['max_final_request_units'] = float(tail.last_units.max(initial=0.0))
  return out


def stress_check(clocks, options, labels, index, duration, pos, denominator, mode, dest):
  """Perturb the two simulated plants identically. Keep the controller blind to their gains."""
  if mode not in ('response_dense', 'recorded', 'fixed', 'recorded_dense'):
    raise ValueError('Unknown response challenge')
  if len(index) != len(duration) or len(pos) != len(index) or denominator < len(index):
    raise ValueError('Invalid response windows')
  # One nominal control plus eight perturbed cases per clock. The driver
  # torque remains measured throughout. No measured-noise signal is used
  # to choose whether an observation belongs to the test population.
  grid = [(1.0, 1.0, 1.0), *product((0.9, 1.1), (0.75, 1.25), (1.0, 0.65))]
  with_signal = mode in ('recorded', 'recorded_dense')
  cases = [(Condition(mu, False), Plant(gain, lag, with_signal, mode == 'fixed')) for gain, lag, mu in grid]
  table = np.zeros((len(index), len(clocks), len(cases)), dtype=FIELDS).view(np.recarray)
  tail = np.zeros(table.shape, dtype=TAILS).view(np.recarray)
  for h, (clock, schedule) in enumerate(zip(clocks, options, strict=True)):
    select = possible(clock, schedule, index)
    times = labels.ns[pos[select]]
    sub = np.zeros((int(select.sum()), len(cases)), dtype=FIELDS).view(np.recarray)
    traces = np.zeros(sub.shape, dtype=TAILS).view(np.recarray)
    starts_at, spans = index[select], duration[select]
    for j, (condition, plant) in enumerate(cases):
      challenge(clock, starts_at, spans, condition, schedule, labels, times, plant, sub[:, j], traces[:, j])
    table[select, h, :] = sub
    tail[select, h, :] = traces

  report = {
    'denominator': denominator,
    'conditions': [condition._asdict() | plant._asdict() for condition, plant in cases],
    'nominal': diagnostics(table[:, :, :1]),
    'varied': diagnostics(table[:, :, 1:]),
  }
  save = {
    'index': index,
    'pos': pos,
    'denominator': denominator,
    'reference_ns': labels.ns[pos],
    'pose_ns': frame_time.poses(clocks[0].plans)[pos],
    'metrics': np.asarray(table),
  }
  if with_signal:
    report['followup'] = {
      'nominal': tail_counts(table[:, :, :1], tail[:, :, :1], duration),
      'varied': tail_counts(table[:, :, 1:], tail[:, :, 1:], duration),
    }
    save.update(steps=duration, tails=np.asarray(tail))
  np.savez_compressed(dest / f'stress_{mode}.npz', **save)
  return report


def analyze(
  samples, dest, *, stress=False, stress_all=False, design=BOTH, forecast_return=False, exposure=False, anchor_history=False, bend_exit=False, passages=False
):
  if passages and forecast_return:
    raise ValueError('Delayed training observations are not available on the perturbed path')
  r = samples.recording
  obs = observe(r)
  plan = replay(r, obs)
  trace = tracking(r, obs)
  model = r['modelV2']
  clean = obs.geometry_ok & ~obs.flags['discontinuity'] & model.valid
  raw = np.where(clean, obs.raw, np.nan)
  labels = center_labels(obs.ns, model.segment, raw)
  target = Labels(obs.ns, labels, obs.flags['uncertain_lines'], obs.flags['avoid'], obs.flags['blind'], obs.flags['lane_change'] | obs.flags['blinker'])
  clocks = [prepare(samples, obs, plan, trace, late) for late in (False, True)]
  common = np.array(list(starts(clocks)), dtype=np.int64)
  if not len(common):
    raise ValueError('No paired reference windows')
  ref = baseline(clocks, common)
  ahead = lookahead(model.geom, clocks[0].plans)
  keys = ('avoid', 'blind', 'lane_change', 'blinker', 'near_lead', 'steer_fault', 'inactive', 'missing_input', 'driver', 'column')
  urgent = np.logical_or.reduce([obs.flags[key] for key in keys])
  source = {'revisions': sorted(r.revisions), 'segments': r.segments, 'complete': r.ended, 'planner': plan.audit, 'control': trace.audit}
  source['bend_exit'] = bend_exit
  if forecast_return:
    from openpilot.tools.lane_center.experiment import return_forecast as rf

    options = []
    audit = {}
    for name, clock in zip(CLOCKS, clocks, strict=True):
      prediction = rf.estimate(clock)
      credit = rf.return_credit(clock.plans, prediction)
      options.append(agenda(clock, ahead, design, urgent, credit=credit, anchor_history=anchor_history, bend_exit=bend_exit))
      audit[name] = {'adjusted_frames': int(prediction.adjusted.sum()), 'credit_frames': int((credit > 0).sum()), 'max_m': float(credit.max())}
    source['forecast_return'] = {'fraction': rf.CREDIT, 'threshold_m': rf.PERSISTENT, 'embargo_ns': rf.EMBARGO, 'clocks': audit}
  else:
    options = [agenda(c, ahead, design, urgent, anchor_history=anchor_history, bend_exit=bend_exit) for c in clocks]
  return compare(
    clocks,
    options,
    obs,
    target,
    ref,
    dest,
    source,
    stress=stress,
    stress_all=stress_all,
    exposure=exposure,
    passage_data=(model.segment, raw) if passages else None,
  )


def compare(clocks, options, obs, labels, ref, dest, source, *, stress=False, stress_all=False, exposure=False, passage_data=None):
  """Score both clocks and all friction/driver assumptions at every viable start."""
  if not options or any(s.design != options[0].design for s in options):
    raise ValueError('All clocks must exercise the same preview design')
  history = bool(len(options[0].anchors))
  if any(bool(len(s.anchors)) != history or (history and len(s.anchors) != len(c.ticks)) for c, s in zip(clocks, options, strict=True)):
    raise ValueError('All clocks must use matching anchor histories')
  pose_ns = frame_time.poses(clocks[0].plans)
  if any(not np.array_equal(c.plans.ns, labels.ns) or not np.array_equal(frame_time.poses(c.plans), pose_ns) for c in clocks):
    raise ValueError('All clocks must use the same camera observations')
  index, duration = phases(clocks)
  common = ref.index
  pos = endpoints(obs, clocks[0], common)
  possible_masks = [possible(c, s, index) for c, s in zip(clocks, options, strict=True)]
  union = np.logical_or.reduce(possible_masks)
  tested = index[union]
  selected = duration[union]
  probe = endpoints(obs, clocks[0], tested)
  measures = np.zeros((len(tested), 2, len(CONDITIONS)), dtype=FIELDS).view(np.recarray)
  print(f'{len(common)} reference starts, {len(tested)} of {len(index)} phases admit a proposal', flush=True)
  for h, clock in enumerate(clocks):
    for j, condition in enumerate(CONDITIONS):
      simulate(clock, tested, selected, condition, options[h], labels, obs.ns[probe], measures[:, h, j])
    print(f'Completed {CLOCKS[h]}', flush=True)

  # A window skipped at both clocks has strictly zero differential response.
  # Keep it in the denominator, restore the original reference peak, and
  # verify every computed peak against the independent short reference run.
  scored = np.zeros((len(common), 2, len(CONDITIONS)), dtype=FIELDS).view(np.recarray)
  matched, i, j = np.intersect1d(common, tested, assume_unique=True, return_indices=True)
  if not np.array_equal(matched, common[i]) or not np.array_equal(probe[j], pos[i]):
    raise ValueError('Mismatched comparison endpoints')
  if not np.array_equal(ref.peak[i], measures.reference_peak[j]):
    raise ValueError('Primary controller changed during extension')
  scored.reference_peak = ref.peak
  scored[i] = measures[j]
  observed = [recorded(c, s, compare_forecast='forecast_return' in source) for c, s in zip(clocks, options, strict=True)]
  events = list(episodes(obs, labels.error, clocks[0].plans, None, policies=()))
  selection = np.zeros(len(pos), bool)
  for item in events:
    lo = item['first_frame']
    for clock_name, (_, counts) in zip(CLOCKS, observed, strict=True):
      item['recorded_proposal_ticks_' + clock_name] = int(counts[lo : lo + item['frames']].sum())
    sample = (pos >= lo) & (pos < lo + item['frames']) & ref.restricted
    item['common'] = int(sample.sum())
    if sample.any():
      item.update(gains(labels.error[pos[sample]], scored.delta[sample]))
    if item['band'] == '100+':
      selection |= sample

  summary = []
  for subset, band, zone, mask in groups(obs, ref, pos, labels.error):
    if subset == 'all':
      continue
    for name, take in [('all', mask), ('persistent', mask & selection)]:
      if name == 'persistent' and band != '100+':
        continue
      if take.any():
        y = labels.error[pos[take]]
        summary.append(
          dict(subset=subset, band=band, road=zone, part=name, changed=int(scored.changed[take].any(axis=(1, 2)).sum()), **gains(y, scored.delta[take]))
        )
  phase_valid = obs.eligible[probe] & np.isfinite(labels.error[probe]) & (obs.dt[probe] > 0)
  report = {
    'source': source,
    'camera_time': frame_time.audit(clocks[0].plans),
    'scope': 'Development only. Conditional paired displacements, not road outcomes.',
    'design': options[0].design._asdict(),
    'clocks': list(CLOCKS),
    'assumptions': [c._asdict() for c in CONDITIONS],
    'proposals_on_recorded_inputs': {name: row[0] for name, row in zip(CLOCKS, observed, strict=True)},
    'common': len(common),
    'restricted': int(ref.restricted.sum()),
    'possible': len(tested),
    'all_starts': len(index),
    'windows': {str(k): int((duration >= k).sum()) for k in WINDOWS},
    'dense': diagnostics(measures),
    'fixed': diagnostics(scored),
    'unavailable_10s': int(((selected < 1000) & (measures.proposals > 0).any(axis=(1, 2))).sum()),
  }
  if history:
    report['anchor_history'] = {
      'scope': 'Additional control-clock veto from the initial observation, with candidate feedback thereafter.',
      'anchors_at_start': {name: int(np.isfinite(s.anchors[index]).sum()) for name, s in zip(CLOCKS, options, strict=True)},
    }
  dest.mkdir(parents=True, exist_ok=False)
  write_table(dest / 'summary.csv', summary)
  write_table(dest / 'episodes.csv', events)
  if passage_data is not None:
    from openpilot.tools.lane_center.experiment import passages

    report['passages'] = passages.evaluate(clocks, options, events, obs, labels.error, *passage_data, dest)
  np.savez_compressed(
    dest / 'common.npz',
    index=common,
    model_index=pos,
    observed_m=labels.error[pos],
    model_ns=obs.ns[pos],
    pose_ns=pose_ns[pos],
    zone=obs.zone[pos],
    valid=obs.eligible[pos] & np.isfinite(labels.error[pos]) & (obs.dt[pos] > 0),
    kph=obs.kph[pos],
    restricted=ref.restricted,
    position_rms=ref.position_rms,
    peak=ref.peak,
    recorded=ref.recorded,
    persistent=selection,
    metrics=np.asarray(scored),
  )
  # Save all denominators, including skipped starts. Preserve the compact
  # per-condition table only where either timing could admit an action.
  all_pos = endpoints(obs, clocks[0], index)
  np.savez_compressed(
    dest / 'phases.npz',
    index=tested,
    steps=selected,
    model_index=probe,
    metrics=np.asarray(measures),
    observed_m=labels.error[probe],
    valid=phase_valid,
    kph=obs.kph[probe],
    zone=obs.zone[probe],
    all_indices=index,
    all_model_index=all_pos,
    all_steps=duration,
    frame_ns=obs.ns,
    frame_pose_ns=pose_ns,
    frame_labels=labels.error,
    frame_valid=obs.eligible & (obs.dt > 0) & np.isfinite(labels.error),
    frame_kph=obs.kph,
    frame_zone=obs.zone,
  )
  if exposure:
    from openpilot.tools.lane_center.experiment.exposure import evaluate

    print('Measuring overlap with observed episodes at every start phase', flush=True)
    report['exposure'] = evaluate(clocks, options, events, labels, index, possible_masks, dest)
  if stress or stress_all:
    report['stress'] = {}
    for name in ('recorded', 'fixed', 'response_dense'):
      print(f'Checking {name} with the recorded driver input', flush=True)
      dense = name == 'response_dense'
      trials, ends = (tested, probe) if dense else (common, pos)
      spans = duration[np.searchsorted(index, common)] if name == 'recorded' else np.full(len(trials), STEPS)
      report['stress'][name] = stress_check(clocks, options, labels, trials, spans, ends, len(index) if dense else len(common), name, dest)
    if stress_all:
      print('Checking recorded disturbance at every start phase', flush=True)
      report['stress']['recorded_dense'] = stress_check(clocks, options, labels, tested, selected, probe, len(index), 'recorded_dense', dest)
      check_shared_starts(dest, common, tested)
  (dest / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return report


def check_shared_starts(dest, common, tested):
  """Require the all-phase replay to agree with the original sparse experiment."""
  with np.load(dest / 'stress_recorded.npz', allow_pickle=False) as fixed, np.load(dest / 'stress_recorded_dense.npz', allow_pickle=False) as dense:
    if not np.array_equal(common, fixed['index']) or not np.array_equal(tested, dense['index']):
      raise ValueError('The recorded response check changed the requested start indices')
    overlap, i, j = np.intersect1d(common, tested, assume_unique=True, return_indices=True)
    for key in ('reference_ns', 'pose_ns', 'pos', 'steps', 'metrics', 'tails'):
      if not np.array_equal(fixed[key][i], dense[key][j]):
        raise ValueError(f'Inconsistent recorded replay at shared starts: {key}')
    skipped = fixed['metrics'][~np.isin(common, overlap)]
    if any(np.any(skipped[name]) for name in ('proposals', 'changed', 'extra_clip', 'freeze', 'delivery_opposes', 'delta')):
      raise ValueError('The all-phase replay skipped an active start')
