"""Longer post-pulse sensitivity for the final offline proposal.

The original scoring horizon stays at two seconds. Only differences in
control state and applied output are interpreted after the five-second
stress pass. The recorded model cannot predict a different camera view.
"""

import numpy as np

from openpilot.tools.lane_center.experiment.bench import CLOCKS, STEPS, starts
from openpilot.tools.lane_center.experiment.policy import PROPOSAL
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, trial
from openpilot.tools.lane_center.records import NS


def inspect_tail(clock, sample, a):
  """Check the common prefix and retain individual delayed limit events."""
  start = sample['tick']
  ticks = clock.ticks[start : start + len(a.delta)]
  origin = ticks.time[0]
  dt = ticks.time - origin
  applied = clock.outputs.ns[a.first_output : a.first_output + len(a.outputs)]
  before = applied < origin + 5 * NS
  pulses = np.flatnonzero(a.delta)
  if not len(pulses) or dt[pulses[-1]] >= 2 * NS or np.any((a.blocked | a.withheld)[pulses]):
    raise ValueError('Invalid follow-up intervention')

  clipped = a.clipped[:, 1] & ~a.clipped[:, 0]
  freeze = a.freeze_next[:, 1] & ~a.freeze_next[:, 0]
  if (
    origin != sample['start_ns']
    or len(pulses) != sample['action_ticks']
    or ticks.frame[pulses[0]] != sample['first_frame']
    or ticks.frame[pulses[-1]] != sample['last_frame']
    or a.lateral[STEPS] != sample['two_seconds_m']
    or a.lateral[500] != sample['end_m']
    or int(clipped[before].sum()) != sample['clip_steps'] + sample['tail_clip_steps']
    or np.any(freeze & (dt < 5 * NS)) != sample['new_freeze']
  ):
    raise ValueError('Follow-up diverged from common five-second replay')

  # A changed limit flag can coincide with an identical quantized output.
  # Keep both comparisons and any removed flags instead of netting them.
  extra = ~before & clipped
  removed = ~before & a.clipped[:, 0] & ~a.clipped[:, 1]
  changed = a.outputs[:, 1] != a.outputs[:, 0]
  first = int(np.argmax(extra)) if extra.any() else None
  return {
    'first_extra_ns': int(applied[first]) if first is not None else None,
    'first_extra_s': float((applied[first] - origin) / NS) if first is not None else None,
    'extra_steps': int(extra.sum()),
    'extra_changed': int((extra & changed).sum()),
    'removed_steps': int(removed.sum()),
    'baseline_clip': int((~before & a.clipped[:, 0]).sum()),
    'extra_freeze': int((freeze & (dt >= 5 * NS)).sum()),
    'extra_curvature': int(((dt >= 5 * NS) & a.limited[:, 1] & ~a.limited[:, 0]).sum()),
    'extra_high': int((~before & (abs(a.outputs[:, 1]) >= 0.95) & (abs(a.outputs[:, 0]) < 0.95)).sum()),
    'extra_contact': bool(np.any((dt >= 5 * NS) & ticks.contact & (abs(a.target[:, 1] - a.target[:, 0]) > 1e-10))),
    'changed_last_second': bool(np.any(changed & (applied >= origin + 9 * NS))),
    'output_difference': float(a.outputs[-1, 1] - a.outputs[-1, 0]),
    'integral_difference': float(a.integral[-1, 1] - a.integral[-1, 0]),
  }


def followup(clocks, phases):
  """Continue only actual proposal pulses. Count every missing follow-up."""
  selected = [r for r in phases if r['policy'] == 'proposal' and r['action_ticks']]
  # Window availability is independent of the candidate and condition.
  wanted = {r['tick'] for r in selected}
  eligible = wanted.intersection(starts(clocks, 1, 1000)) if wanted else set()
  rows = []
  times = set()
  for sample in selected:
    row = {key: sample[key] for key in ('tick', 'start_ns', 'clock', 'condition', 'first_frame', 'last_frame')}
    row['complete'] = row['tick'] in eligible
    if row['complete']:
      clock = clocks[CLOCKS.index(row['clock'])]
      a = trial(clock, row['tick'], 1000, CONDITIONS[row['condition']], PROPOSAL, False, False, STEPS)
      row.update(inspect_tail(clock, sample, a))
      pubs = clock.outputs.ns[a.first_output : a.first_output + len(a.outputs)]
      new = (pubs >= row['start_ns'] + 5 * NS) & a.clipped[:, 1] & ~a.clipped[:, 0]
      times.update(map(int, pubs[new]))
    rows.append(row)

  def count(key):
    return len({row['tick'] for row in rows if row.get(key)})

  summary = {
    'active': len(wanted),
    'observed': len(eligible),
    'missing': len(wanted - eligible),
    'clip': count('extra_steps'),
    'clip_with_changed_output': count('extra_changed'),
    'removed_clip': count('removed_steps'),
    'freeze': count('extra_freeze'),
    'curvature': count('extra_curvature'),
    'high': count('extra_high'),
    'contact': count('extra_contact'),
    'changed_last_second': count('changed_last_second'),
    'output_at_end': count('output_difference'),
    'new_clip_publication_ns': sorted(times),
  }
  return rows, summary
