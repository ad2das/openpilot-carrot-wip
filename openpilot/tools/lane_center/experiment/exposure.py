"""Retrospective, equally weighted episodes for independent 2 s forks.

An output change can be late enough to improve the endpoint but leave the
original excursion untouched. Score only its actual overlap. Neither the
episode boundary nor the future camera labels enter the controller.
"""

import math
from itertools import product

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time
from openpilot.tools.lane_center.experiment.bench import CLOCKS, STEPS
from openpilot.tools.lane_center.experiment.dynamics import njit
from openpilot.tools.lane_center.experiment.evaluate import write_table
from openpilot.tools.lane_center.experiment.trial import STEP, Condition, Plant, preview_trial
from openpilot.tools.lane_center.observe import OFFSET
from openpilot.tools.lane_center.records import MS, NS

MAX_HOLD = 85 * MS
DURATION = STEPS * STEP
# Positive gains indicate less error. The last two columns are additional
# exposure, hence nonnegative. Keep the most adverse value of each measure.
GAINS = ('excess_15_mm_s', 'peak_mm', 'mean_mm', 'outside_15_ms')
COSTS = ('added_30_ms', 'opposite_15_ms')
FIELDS = GAINS + COSTS
CASES = tuple((Condition(mu, False), Plant(gain, lag, True, False)) for gain, lag, mu in product((0.9, 1.1), (0.75, 1.25), (1.0, 0.65)))


@njit
def integrate(ns, error, start, stop, at, displacement, pose_ns=None):
  """Hold an observation only until its next frame. Clip both interval ends.

  A frame captured before the fork cannot have a simulated displacement.
  An unobserved or stale interval contributes neither numerator nor time.
  """
  if stop <= start or at < 0 or len(ns) != len(error) or len(displacement) != STEPS + 1:
    raise ValueError('Invalid overlap inputs')
  if pose_ns is not None and len(pose_ns) != len(ns):
    raise ValueError('Mismatched camera timestamps')
  lo = max(start, at)
  hi = min(stop, at + DURATION)
  values = np.zeros(len(FIELDS))
  if hi <= lo:
    return 0, values
  left = max(0, np.searchsorted(ns, lo, 'right') - 1)
  right = min(len(ns) - 1, np.searchsorted(ns, hi))
  peak_before = peak_after = 0.0
  duration = 0
  for j in range(left, right):
    elapsed = ns[j + 1] - ns[j]
    if elapsed <= 0:
      raise ValueError('Camera frames must be strictly ordered')
    y = error[j]
    if elapsed > MAX_HOLD or not math.isfinite(y):
      continue
    dt = min(hi, ns[j + 1]) - max(lo, ns[j])
    if dt <= 0:
      continue
    # Keep the observation's original hold duration. Movement between the
    # end of a camera frame and publication cannot appear in its pixels.
    stamp = ns[j] if pose_ns is None else pose_ns[j]
    if stamp > ns[j] or stamp < 0:
      raise ValueError('Invalid camera timestamp')
    shift = displacement[max(0, (stamp - at) // STEP)]
    if not math.isfinite(shift):
      raise ValueError('Nonfinite displacement')
    a, b = abs(y), abs(y + shift)
    peak_before, peak_after = max(a, peak_before), max(b, peak_after)
    duration += dt
    values[0] += dt * (max(a - OFFSET, 0.0) - max(b - OFFSET, 0.0))
    values[2] += dt * (a - b)
    values[3] += dt * ((1 if a > OFFSET else 0) - (1 if b > OFFSET else 0))
    if a <= 0.30 < b:
      values[4] += dt
    if y * (y + shift) < 0.0 and b > OFFSET:
      values[5] += dt
  if duration:
    values[0] *= 1000.0 / NS
    values[1] = 1000.0 * (peak_before - peak_after)
    values[2] *= 1000.0 / duration
    values[3:] /= MS
  return duration, values


def score_clock(clock, schedule, index, active, ns, error, start, stop):
  """Only simulate active forks. Every other *observed* fork still counts."""
  frames = clock.plans
  if not np.array_equal(frames.ns[: len(ns)], ns):
    raise ValueError('Mismatched observation and plan publications')
  pose_ns = frame_time.poses(frames)[: len(ns)]
  return _score_clock(clock, schedule, index, active, ns, error, start, stop, pose_ns)


@njit
def _score_clock(clock, schedule, index, active, ns, error, start, stop, pose_ns):
  duration = np.zeros(len(index), np.int64)
  scores = np.zeros((len(index), len(FIELDS)))
  zero = np.zeros(STEPS + 1)
  for j in range(len(index)):
    i = index[j]
    at = clock.ticks[i].time
    duration[j], _ = integrate(ns, error, start, stop, at, zero)
    if not duration[j] or not active[j]:
      continue
    for k in range(len(CASES)):
      condition, plant = CASES[k]
      run, _ = preview_trial(clock, i, STEPS, condition, schedule, STEPS, plant)
      _, values = integrate(ns, error, start, stop, at, run.lateral, pose_ns)
      for m in range(len(FIELDS)):
        if k == 0 or (values[m] < scores[j, m] if m < len(GAINS) else values[m] > scores[j, m]):
          scores[j, m] = values[m]
  return duration, scores


def worst(left, right):
  """Reduce the two timing assumptions without averaging away a regression."""
  if left.shape != right.shape or left.ndim != 2 or left.shape[1] != len(FIELDS):
    raise ValueError('Mismatched exposure tables')
  n = len(GAINS)
  return np.column_stack((np.minimum(left[:, :n], right[:, :n]), np.maximum(left[:, n:], right[:, n:])))


def summarize(event, period, duration, scores, unmatched):
  # If neither clock can score the interval, retain the event with blank
  # measures. In contrast, a valid interval without support scores zero.
  row = {k: event[k] for k in ('band', 'zone', 'side', 'first_frame', 'start_ns', 'end_ns')}
  keep = duration >= (NS if period == '1s' else 1)
  used = scores[keep]
  row.update(period=period, clock_mismatch=unmatched, paired=len(duration), scored=len(used))
  for j, key in enumerate(FIELDS):
    values = used[:, j]
    row[key + '_median'] = float(np.median(values)) if len(values) else None
    row[key + '_worst'] = float((np.min if j < len(GAINS) else np.max)(values)) if len(values) else None
  return row


def evaluate(clocks, options, events, labels, index, possible_masks, dest):
  """Store one summary per observed event and the underlying paired starts."""
  if len(clocks) != 2 or len(options) != 2 or len(possible_masks) != 2:
    raise ValueError('Expected both timing assumptions')
  if index.ndim != 1 or np.any(np.diff(index) <= 0) or any(mask.shape != index.shape for mask in possible_masks):
    raise ValueError('Mismatched or unordered replay starts')
  if labels.ns.shape != labels.error.shape or labels.ns.ndim != 1 or np.any(np.diff(labels.ns) <= 0):
    raise ValueError('Mismatched or unordered observations')
  if len(index) and (index[0] < 1 or any(index[-1] >= len(c.ticks) for c in clocks)):
    raise ValueError('Invalid replay start')
  times = [c.ticks.time[index] for c in clocks]
  if any(np.any(np.diff(t) < 0) for t in times):
    raise ValueError('Non-monotone control clock')
  rows, starts, frames, overlaps, metrics = [], [], [], [], []
  for event in events:
    start, stop = event['start_ns'], event['end_ns']
    if stop <= start or start < labels.ns[0] or stop > labels.ns[-1]:
      raise ValueError('Invalid episode bounds')
    # Intersection is by physical time only, regardless of eligibility for
    # assistance. No partial overlap is rescaled into a whole-event result.
    lo = [int(t.searchsorted(start - DURATION, 'right')) for t in times]
    hi = [int(t.searchsorted(stop)) for t in times]
    window = slice(max(lo), min(hi))
    trials = index[window]
    unmatched = sum(hi) - sum(lo) - 2 * len(trials)
    results = [
      score_clock(c, s, trials, mask[window], labels.ns, labels.error, start, stop) for c, s, mask in zip(clocks, options, possible_masks, strict=True)
    ]
    overlap = np.column_stack([item[0] for item in results])
    paired = np.min(overlap, axis=1)
    measured = worst(results[0][1], results[1][1])
    measured[paired == 0] = np.nan
    for period in ('any', '1s'):
      rows.append(summarize(event, period, paired, measured, unmatched))
    starts.append(trials)
    frames.append(np.full(len(trials), event['first_frame'], np.int64))
    overlaps.append(overlap)
    metrics.append(measured)

  write_table(dest / 'exposure.csv', rows)
  np.savez_compressed(
    dest / 'exposure.npz',
    fields=np.asarray(FIELDS),
    clocks=np.asarray(CLOCKS),
    first_frame=np.concatenate(frames) if frames else np.empty(0, np.int64),
    index=np.concatenate(starts) if starts else np.empty(0, np.int64),
    overlap_ns=np.vstack(overlaps) if overlaps else np.empty((0, 2), np.int64),
    scores=np.vstack(metrics) if metrics else np.empty((0, len(FIELDS))),
  )
  report = {
    'max_hold_ns': MAX_HOLD,
    'conditions_per_clock': [condition._asdict() | plant._asdict() for condition, plant in CASES],
    'gain_fields': list(GAINS),
    'cost_fields': list(COSTS),
  }
  for period in ('any', '1s'):
    included = [r for r in rows if r['period'] == period and r['scored']]
    report[period] = {
      'observed_events': len(events),
      'scored_events': len(included),
      'start_event_pairs': sum(r['scored'] for r in included),
      'smaller_excess': sum(r['excess_15_mm_s_median'] > 1e-6 for r in included),
      'larger_excess': sum(r['excess_15_mm_s_median'] < -1e-6 for r in included),
      'any_added_30': sum(r['added_30_ms_worst'] > 0.0 for r in included),
      'any_opposite_15': sum(r['opposite_15_ms_worst'] > 0.0 for r in included),
    }
  return report
