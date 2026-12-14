"""Generated bend checks for a fixed plan and five possible later disturbances.

The three vehicles read their own changing pose. The group identifiers and
the disturbance schedule are only available to the simulator and the scorer.
"""

import json
from itertools import product

import numpy as np

from openpilot.tools.lane_center.experiment import preview, scenarios
from openpilot.tools.lane_center.experiment.evaluate import write_table

TICKS = 1000
ARMS = ('off', 'original', 'exit')
METRICS = ('outside_15_s', 'integral_m_s', 'opposite_peak_m')


def groups():
  """Fixed full factorial. Bend sign and forecast error are independent of displacement."""
  roads = [(shape, bend) for shape in (-1, 0, 1) for bend in (-0.36, 0.36)] + [(0, 0.0)]
  settings = product(roads, (-1, 1), (0.18, 0.22, 0.28), (1, 3), (80, 110), (0.24, 0.38, 0.60), (-0.12, 0.0, 0.12), (2.75, 3.25))
  for (shape, bend), side, distance, delay, kph, feedback, forecast, timing in settings:
    scene = scenarios.Scene(speed=kph / 3.6, bend=bend, initial=side * distance, disturbance=side * 0.02, feedback=feedback, delay=delay)
    change = scenarios.RoadChange(shape=shape, forecast=forecast, timing=timing)
    yield scene, change


def disturbances(change):
  # None of these five choices modifies the initial forecast.
  yield 'none', change
  for tag, side in (('left', -1), ('right', 1)):
    yield 'wind_' + tag, change._replace(wind=side * 0.20)
    yield 'near_' + tag, change._replace(near=side * 0.10)


def run(scene, change):
  histories = {}
  for name in ARMS:
    design = preview.BOTH._replace(roads=0) if name == 'off' else preview.BOTH
    histories[name] = scenarios.drive(scene, design, TICKS, change=change, bend_exit=name == 'exit')
  if change.shape >= 0 and not np.array_equal(histories['original'], histories['exit']):
    raise ValueError('Exit veto changed motion without a fading bend')
  return histories


def score(scene, histories):
  """Use simulated true position, before camera bias. Keep both adverse and favourable cases."""
  scores = {}
  for name, history in histories.items():
    error = history[:, scenarios.OFFSET]
    if not np.isfinite(history).all():
      raise ValueError('Non-finite simulated history')
    scores[name + '_outside_15_s'] = 0.01 * int(np.count_nonzero(abs(error) > 0.15))
    scores[name + '_integral_m_s'] = 0.01 * float(np.sum(abs(error)))
    scores[name + '_opposite_peak_m'] = float(np.max(-np.sign(scene.initial) * error, initial=0.0))
    if name != 'off':
      base = histories['off']
      scores[name + '_new_clips'] = int(np.count_nonzero((history[:, scenarios.CLIPPED] != 0) & (base[:, scenarios.CLIPPED] == 0)))
      scores[name + '_new_freezes'] = int(np.count_nonzero((history[:, scenarios.FROZEN] != 0) & (base[:, scenarios.FROZEN] == 0)))
  for key in METRICS:
    scores['gain_' + key] = scores['original_' + key] - scores['exit_' + key]
  return scores


def compare(index, scene, change):
  """Keep each vehicle's history identical across futures up to the first external change."""
  if change.wind or change.near:
    raise ValueError('A group must start with no later disturbance')
  header = {
    'group': index,
    'speed_kph': round(scene.speed * 3.6, 3),
    'initial_m': scene.initial,
    'bend': scene.bend,
    'delay_ticks': scene.delay,
    'feedback': scene.feedback,
    'shape': change.shape,
    'forecast_m': change.forecast,
    'onset_s': change.timing,
  }
  rows = []
  for case, cfg in disturbances(change):
    histories = run(scene, cfg)
    if not rows:
      first = histories
      # Use road position to determine onset. The vehicles no longer
      # necessarily reach the disturbance at the same tick.
      onset = {arm: int(np.searchsorted(y[:, scenarios.DISTANCE] / scene.speed, change.timing, side='right')) for arm, y in first.items()}
    else:
      for arm, y in histories.items():
        if not np.array_equal(y[: onset[arm]], first[arm][: onset[arm]]):
          raise ValueError('Later disturbance affected earlier driving')
    rows.append({**header, 'case': case, 'wind': cfg.wind, 'near_m': cfg.near, **score(scene, histories)})

  boundary = min(onset.values())
  earlier = first['original'][:boundary, scenarios.SUPPORT] != first['exit'][:boundary, scenarios.SUPPORT]
  group = {**header, 'shared_ticks': boundary, 'different_goal_before': bool(earlier.any())}
  for key in METRICS:
    gains = [r['gain_' + key] for r in rows]
    group['min_gain_' + key] = min(gains)
    group['max_gain_' + key] = max(gains)
    group['mixed_' + key] = min(gains) < -1.0e-10 and max(gains) > 1.0e-10
  return group, rows


def evaluate(destination):
  if destination.exists():
    raise FileExistsError('Choose a new output directory')
  families, rows = [], []
  for i, (scene, change) in enumerate(groups()):
    group, cases = compare(i, scene, change)
    families.append(group)
    rows.extend(cases)
  shared = [g for g in families if g['different_goal_before']]
  result = {
    'scope': 'Generated PC scenarios only. Identical early observations do not identify later disturbances.',
    'design': preview.BOTH._asdict(),
    'ticks': TICKS,
    'scenes': len(rows),
    'groups': len(families),
    'different_goal_before': len(shared),
    'metrics': {},
  }
  for key in METRICS:
    result['metrics'][key] = {
      'totals': {name: sum(row[name + '_' + key] for row in rows) for name in ARMS},
      'lower_with_exit': sum(row['gain_' + key] > 1.0e-10 for row in rows),
      'higher_with_exit': sum(row['gain_' + key] < -1.0e-10 for row in rows),
      'mixed_groups_with_early_change': sum(g['mixed_' + key] for g in shared),
    }
  destination.mkdir(parents=True, exist_ok=False)
  write_table(destination / 'curves.csv', rows)
  write_table(destination / 'groups.csv', families)
  (destination / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return result
