"""PC-only paired trials across entire previously observed lane offsets.

A recorded event chooses the scoring interval. It cannot trigger a request.
The comparison is conditional on replayed road, model and driver information,
including after the paths diverge. It cannot predict new events or new images.
"""

from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time
from openpilot.tools.lane_center.experiment.evaluate import CLOCKS, write_table
from openpilot.tools.lane_center.experiment.exposure import CASES, COSTS, GAINS, MAX_HOLD
from openpilot.tools.lane_center.experiment.trial import STEP, preview_trial
from openpilot.tools.lane_center.observe import OFFSET, intervals
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.scoring import center_spans

LEADS = (1000, 500, 2000, 4000)  # ms before the observed onset
TAIL_FLAGS = ('driver', 'avoid', 'blinker', 'lane_change', 'discontinuity', 'steer_fault', 'uncertain_lines', 'column')
ORDERS = ('point', 'median')
BENEFITS = GAINS + ('worst_frame_mm',)
COUNTS = ('pre', 'offers', 'changed', 'direct', 'opposed', 'stronger', 'critical', 'extra_clip', 'freeze', 'max_units')
PAIRED = ('base_clip', 'base_freeze', 'clip_delta', 'freeze_delta')


class Images(NamedTuple):
  ns: np.ndarray
  stamp: np.ndarray
  labels: np.ndarray
  raw: np.ndarray
  lo: np.ndarray
  hi: np.ndarray
  valid: np.ndarray
  clear: np.ndarray


class Window(NamedTuple):
  error: np.ndarray
  dt: np.ndarray
  samples: np.ndarray
  captured: np.ndarray
  point: np.ndarray


def images(obs, labels, segment, raw, clocks):
  stamps = frame_time.poses(clocks[0].plans)
  for clock in clocks:
    if not np.array_equal(clock.plans.ns, obs.ns) or not np.array_equal(frame_time.poses(clock.plans), stamps):
      raise ValueError('Passage clocks must share camera frames')
  lo, hi = center_spans(obs.ns, segment, raw)
  valid = obs.eligible & (obs.dt > 0) & np.isfinite(labels) & (lo >= 0)
  clear = np.isin(obs.zone, ('straight', 'mild')) & ~np.logical_or.reduce([obs.flags[k] for k in TAIL_FLAGS])
  return Images(obs.ns, stamps, labels, raw, lo, hi, valid, clear)


def window(frames, start, end, after=False):
  """Collect complete median supports. Never extend a stale frame or cross a label gap."""
  ns = frames.ns
  left = max(0, ns.searchsorted(start, 'right') - 1)
  right = min(len(ns) - 1, ns.searchsorted(end))
  i = np.arange(left, right)
  elapsed = ns[i + 1] - ns[i]
  dt = np.minimum(end, ns[i + 1]) - np.maximum(start, ns[i])
  take = frames.valid[i] & (elapsed > 0) & (elapsed <= MAX_HOLD) & (dt > 0)
  if after:
    take &= frames.clear[i]
  i, dt = i[take], dt[take]
  if not len(i):
    return None

  # A row can be shorter near a file boundary. Padding has zero influence.
  positions = frames.lo[i, None] + np.arange(np.max(frames.hi[i] - frames.lo[i]))
  present = positions < frames.hi[i, None]
  positions = np.where(present, positions, 0)
  values = np.where(present, frames.raw[positions], np.nan)
  if not np.array_equal(np.nanmedian(values, axis=1), frames.labels[i]):
    raise ValueError('Median support does not reproduce the observed labels')
  return Window(frames.labels[i], dt, values, frames.stamp[positions], frames.stamp[i])


def measure(data, origin, path):
  """Compare two scoring orders. A change after capture cannot alter an earlier image."""

  def displacement(stamps):
    i = np.maximum(0, (stamps - origin) // STEP)
    if np.any(i >= len(path)) or not np.isfinite(path[i]).all():
      raise ValueError('Missing simulated displacement in a median window')
    return path[i]

  moved = (data.error + displacement(data.point), np.nanmedian(data.samples + displacement(data.captured), axis=1))
  y, dt = np.abs(data.error), data.dt
  duration = dt.sum()
  results = []
  for z in moved:
    v = np.abs(z)
    change = np.maximum(0.0, y - OFFSET) - np.maximum(0.0, v - OFFSET)
    results.append(
      {
        'excess_15_mm_s': float(1000.0 * (change @ dt) / NS),
        'peak_mm': float(1000.0 * (y.max() - v.max())),
        'mean_mm': float(1000.0 * ((y - v) @ dt) / duration),
        'worst_frame_mm': float(1000.0 * (y - v).min()),
        'outside_15_ms': float(dt @ (np.int64(y > OFFSET) - np.int64(v > OFFSET)) / MS),
        'added_30_ms': float(dt @ ((y <= 0.30) & (v > 0.30)) / MS),
        'opposite_15_ms': float(dt @ ((data.error * z < 0.0) & (v > OFFSET)) / MS),
      }
    )
  return results


def history(clocks):
  """Return paired tick times and the last available tick for each possible origin."""
  if len(clocks) != 2 or not len(clocks[0].ticks) or len(clocks[0].ticks) != len(clocks[1].ticks):
    raise ValueError('Require two complete control timelines')
  a, b = (c.ticks.time for c in clocks)
  times = a + (b - a) // 2
  ok = np.logical_and.reduce([c.ticks.ok for c in clocks])
  # The inferred receive time can repeat next to an invalid tick. Such a
  # tick already splits the history, so the duplicate cannot be replayed.
  # Keep the search key strictly increasing and reject reversals anywhere.
  admitted = ok[1:] & ok[:-1]
  if np.any(np.diff(times) <= 0) or any(np.any((d < 0) | ((d == 0) & admitted)) for d in (np.diff(a), np.diff(b))):
    raise ValueError('Nonmonotone paired control time')
  through = np.full(len(times), -1, dtype=np.int64)
  # A gap in either receive timeline breaks the usable input history.
  horizon = np.r_[0, np.cumsum(np.maximum(np.diff(a), np.diff(b)))]
  for block in intervals(horizon, ok):
    through[block.start + 2 : block.stop] = block.stop - 1
  return times, through


def choose(clocks, available, target, end):
  """Use the nearest paired tick. Missing history is never a zero effect."""
  ns, through = available
  j = ns.searchsorted(target)
  i = min(max(j - 1, 0), len(ns) - 1)
  if j < len(ns) and abs(ns[j] - target) < abs(ns[i] - target):
    i = j
  times = [c.ticks.time[i] for c in clocks]
  # The extra quarter second is for the last centred median only.
  steps = (end + NS + NS // 4 - min(times) + STEP - 1) // STEP
  last = through[i]
  reason = ''
  if max(abs(at - target) for at in times) >= 25 * MS:
    reason = 'time'
  elif last < i or any(c.ticks.time[last] <= at + steps * STEP for c, at in zip(clocks, times, strict=True)):
    reason = 'continuity'
  return int(i), int(steps), reason


def transitions(clock, schedule, origin, run, detail, start, stop):
  """Count actual deliveries separately from effort at request time."""
  t = clock.ticks[origin : origin + len(run.delta)]
  sent = clock.outputs.ns[run.first_output : run.first_output + len(run.outputs)]
  if np.any(t.frame < 0) or np.any(clock.plans.ns[t.frame] > t.time):
    raise ValueError('Unpublished plan in trial')
  offers = run.delta != 0.0
  block = t.inhibit | t.contact | t.waiting | schedule.urgent[t.frame] | (clock.plans.veto[t.frame] != 0)
  if (offers & (block | ~schedule.allowed[origin : origin + len(t)])).any():
    raise ValueError('Unexpected correction on a blocked tick')
  frame = np.maximum(0, t.time.searchsorted(sent, 'right') - 1)
  gap = run.outputs[:, 1] - run.outputs[:, 0]
  control, issued = t.time < stop, sent < stop
  changed = (gap != 0.0) & issued
  oppose = changed & t.contact[frame] & (gap * t.driver[frame] < 0)
  stronger = oppose & (run.outputs[:, 1] * t.driver[frame] < 0) & (abs(run.outputs[:, 1]) > abs(run.outputs[:, 0]))
  clip0, clip1 = run.clipped[issued].sum(axis=0)
  hold0, hold1 = run.freeze_next[control].sum(axis=0)
  return {
    'pre': int(np.any(changed & (sent < start))),
    'offers': int(np.sum(offers & control)),
    'changed': int(changed.sum()),
    'direct': int(np.sum(t.contact & control & (abs(detail.addition) > 1e-10))),
    'opposed': int(oppose.sum()),
    'stronger': int(stronger.sum()),
    'critical': int(np.sum(changed & (schedule.urgent[t.frame] | t.contact)[frame])),
    'extra_clip': int(np.sum(issued & run.clipped[:, 1] & ~run.clipped[:, 0])),
    'freeze': int(np.sum(control & run.freeze_next[:, 1] & ~run.freeze_next[:, 0])),
    'max_units': int(np.round(abs(gap[issued]).max(initial=0.0) * 409)),
    'base_clip': int(clip0),
    'base_freeze': int(hold0),
    'clip_delta': int(clip1 - clip0),
    'freeze_delta': int(hold1 - hold0),
  }


def trials(clocks, options, origin, steps, start, end, episode, follow):
  for name, clock, schedule in zip(CLOCKS, clocks, options, strict=True):
    at = clock.ticks.time[origin]
    for case, (condition, plant) in enumerate(CASES):
      run, detail = preview_trial(clock, origin, steps, condition, schedule, -1, plant)
      counts = transitions(clock, schedule, origin, run, detail, start, end + NS)
      scores = measure(episode, at, run.lateral)
      tail = measure(follow, at, run.lateral) if follow is not None else ({}, {})
      for order, row, extra in zip(ORDERS, scores, tail, strict=True):
        yield {
          'clock': name,
          'case': case,
          'order': order,
          'origin_ns': int(at),
          **counts,
          **row,
          **{'after_' + k: v for k, v in extra.items()},
        }


def adverse(rows, after):
  """Retain the least improvement and largest cost independently in each column."""
  answer = {k: max(row[k] for row in rows) for k in COUNTS + PAIRED}
  for prefix in ('', 'after_'):
    for key in BENEFITS + COSTS:
      name = prefix + key
      reducer = min if key in BENEFITS else max
      answer[name] = reducer(row[name] for row in rows) if not prefix or after else None
  return answer


def evaluate(clocks, options, events, obs, labels, segment, raw, dest):
  """Run continuously through the drift. Never reset between the two periods."""
  if len(options) != 2 or any(s.credit.any() for s in options):
    raise ValueError('Passages require two schedules without future training updates')
  available = history(clocks)
  frames = images(obs, labels, segment, raw, clocks)
  records, summary = [], []
  complete = clear = 0
  for event in events:
    start, end = event['start_ns'], event['end_ns']
    on = window(frames, start, end)
    follow = window(frames, end, end + NS, after=True)
    coverage = 0 if on is None else int(on.dt.sum())
    after = 0 if follow is None else int(follow.dt.sum())
    meta = {k: event[k] for k in ('band', 'zone', 'side', 'first_frame', 'start_ns', 'end_ns')}
    meta.update(coverage=coverage / (end - start), after_coverage=after / NS)
    # Require one full episode. Score the next second separately if at
    # least 90% of it was observed under the clear-road criteria.
    clear_tail = after >= 900 * MS
    all_starts = []
    for lead in LEADS:
      origin, steps, reason = choose(clocks, available, start - lead * MS, end)
      if coverage != end - start:
        reason = 'observation'
      row = dict(meta, lead_ms=lead, origin=origin, steps=steps, missing=reason)
      if not reason:
        rows = list(trials(clocks, options, origin, steps, start, end, on, follow if clear_tail else None))
        records.extend({**row, **r} for r in rows)
        row.update(adverse(rows, clear_tail))
        all_starts.append(row)
      else:
        # Keep the same schema even if this drive has no usable origins.
        row.update(dict.fromkeys(COUNTS + PAIRED + BENEFITS + COSTS))
        row.update(dict.fromkeys('after_' + k for k in BENEFITS + COSTS))
      summary.append(row)
    joint = dict(meta, lead_ms='all', missing='incomplete')
    if len(all_starts) == len(LEADS):
      complete += 1
      clear += int(clear_tail)
      joint.update(missing='', **adverse(all_starts, clear_tail))
    summary.append(joint)

  write_table(dest / 'passages.csv', summary)
  write_table(dest / 'passage_trials.csv', records)
  return {
    'observed': len(events),
    'complete': complete,
    'with_after': clear,
    'lead_ms': list(LEADS),
    'orders': list(ORDERS),
    'cases': [{'condition': c._asdict(), 'plant': p._asdict()} for c, p in CASES],
    'rows': len(records),
    'scope': 'Paired displacement through recorded episodes. The future road, driver and base model are replayed.',
  }
