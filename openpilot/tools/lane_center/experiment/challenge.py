"""Compare handover with ordinary preview and no support under the same synthetic disturbances."""

import json
from itertools import product

import numpy as np

from openpilot.tools.lane_center.experiment import preview, scenarios
from openpilot.tools.lane_center.experiment.evaluate import write_table


# Each setting is repeated on a geometrically mirrored road and with four
# interventions. These matched comparisons are not independent road samples.
EVENTS = (('none', 0, -1), ('avoid', scenarios.AVOID, -1), ('against', scenarios.HAND, -1), ('with', scenarios.HAND, 1))
TICKS = 500
METRICS = (
  'after_outside_15_s',
  'after_integral_m_s',
  'after_opposite_peak_m',
  'after_peak_m',
  'after_peak_jerk',
  'new_clip',
  'new_freeze',
  'new_cap',
  'new_high_load',
  'opposed_residual',
  'opposed_output',
  'stronger',
  'opposed_peak',
  'peak_output_difference',
)


def cases(blocks, seed):
  """Generate reproducible groups without choosing the event time from either controller's outputs."""
  if blocks < 1 or seed < 0:
    raise ValueError('Use a positive block count and a nonnegative seed')
  rng = np.random.default_rng(seed)
  draw = rng.uniform
  for index, curve in product(range(blocks), (False, True)):
    bend = draw(0.31, 0.90) * rng.choice((-1.0, 1.0)) if curve else draw(-0.21, 0.21)
    bank = bend * draw(0.05, 0.85) + draw(-0.055, 0.055) if curve else draw(-0.48, 0.48)
    initial, drift = draw(0.10, 0.27), draw(-0.07, 0.25)
    disturbance, bias, sensor = draw(-0.01, 0.12), draw(-0.03, 0.03), draw(-0.016, 0.016)
    quantum, phase = draw(0.01, 0.02), draw(-0.5, 0.5)
    base = scenarios.Scene(
      speed=draw(65, 135) / 3.6,
      response=draw(0.9, 1.1),
      delay=int(rng.integers(1, 5)),
      friction=draw(0.65, 1.0),
      feedback=draw(0.20, 0.60),
      takeover=int(rng.integers(98, 215)),
      quantum=quantum,
      ripple=True,
    )
    for side, (event, block, polarity) in product((-1, 1), EVENTS):
      scene = base._replace(
        bend=side * bend,
        initial=side * initial,
        drift=side * drift,
        bank=side * bank,
        disturbance=side * disturbance,
        sensor=side * sensor,
        bias=side * bias,
        phase=side * phase,
        block=block,
        polarity=polarity,
      )
      yield index, event, scene


def compare(scene):
  """Compute independent feedback histories. A late event may not affect an earlier request."""
  stock = scenarios.drive(scene, preview.BOTH._replace(roads=0), TICKS)
  before = scenarios.drive(scene, preview.BOTH, TICKS)
  after = scenarios.drive(scene, preview.HANDOVER, TICKS)
  start = scene.takeover if scene.block == scenarios.HAND else TICKS
  if not np.array_equal(before[:start], after[:start]):
    raise ValueError('Handover changed a trajectory before contact')
  a = scenarios.score_pair(scene, stock, before)
  b = scenarios.score_pair(scene, stock, after)
  if any(result[key] for result in (a, b) for key in ('new_pressure', 'residual_grew')):
    raise ValueError('Unexpected support under veto or growing residual during withdrawal')
  return {
    'changed': bool(np.any(before[:, scenarios.OUTPUT] != after[:, scenarios.OUTPUT])),
    'unassisted_outside_15_s': a['before_outside_15_s'],
    'unassisted_integral_m_s': a['before_integral_m_s'],
    **{prefix + key: result[key] for prefix, result in (('preview_', a), ('handover_', b)) for key in METRICS},
  }


def changes(before, after):
  a, b = np.asarray(before), np.asarray(after)
  return {
    'lower': int(np.sum(b < a - 1e-9)),
    'higher': int(np.sum(b > a + 1e-9)),
    'before_total': float(a.sum()),
    'after_total': float(b.sum()),
    'min_delta': float((b - a).min()),
    'max_delta': float((b - a).max()),
    'before_peak': float(a.max()),
    'after_peak': float(b.max()),
  }


def summarize(rows):
  result = {'scenes': len(rows), 'changed_output': sum(r['changed'] for r in rows)}
  for key in METRICS:
    a = [r['preview_' + key] for r in rows]
    b = [r['handover_' + key] for r in rows]
    result[key] = changes(a, b)
    if key in ('after_outside_15_s', 'after_integral_m_s'):
      unassisted = 'unassisted_' + key.removeprefix('after_')
      result[unassisted + '_vs_handover'] = changes([r[unassisted] for r in rows], b)
  return result


def evaluate(destination, blocks, seed):
  if destination.exists():
    raise FileExistsError('Choose a new directory')
  rows = []
  for group, event, scene in cases(blocks, seed):
    rows.append({'group': group, 'event': event, 'road': scenarios.road_class(scene), **scene._asdict(), **compare(scene)})
  parts = {'all': summarize(rows)}
  for road in ('straight', 'curve'):
    subset = [r for r in rows if r['road'] == road]
    parts[road] = summarize(subset)
    for side in (-1, 1):
      parts[road + ('_left' if side < 0 else '_right')] = summarize([r for r in subset if r['initial'] * side > 0.0])
    for label, _, _ in EVENTS:
      parts[road + '_' + label] = summarize([r for r in subset if r['event'] == label])
  result = {
    'scope': 'Generated mirrored groups only. Changes compare ordinary preview with handover unless marked unassisted.',
    'blocks': blocks,
    'seed': seed,
    'ticks': TICKS,
    'preview': preview.BOTH._asdict(),
    'handover': preview.HANDOVER._asdict(),
    'results': parts,
  }
  destination.mkdir(parents=True, exist_ok=False)
  write_table(destination / 'comparisons.csv', rows)
  (destination / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return result
