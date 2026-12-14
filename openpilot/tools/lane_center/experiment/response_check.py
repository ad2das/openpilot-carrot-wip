"""Open-loop response check. Only logged deliveries drive the simulated rack.

This measures observed-motion fidelity. It cannot identify the response to a
different command, including differences that cancel between simulated arms.
"""

import json
from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment.bench import CLOCKS, STEPS, starts
from openpilot.tools.lane_center.experiment.dynamics import njit, path_acceleration, rack
from openpilot.tools.lane_center.experiment.evaluate import write_table
from openpilot.tools.lane_center.experiment.preview import BOTH
from openpilot.tools.lane_center.experiment.timeline import prepare
from openpilot.tools.lane_center.experiment.trial import STEP
from openpilot.tools.lane_center.observe import observe
from openpilot.tools.lane_center.records import MS
from openpilot.tools.lane_center.replay import replay
from openpilot.tools.lane_center.tracking import tracking

RATIOS = (1.0, 0.65)
CHECKS = (20, 50, 100, STEPS, 400, 800)
TOLERANCES = (BOTH.peak / 2, BOTH.peak)
MEASURES = ('wheel_mps2', 'inertial_mps2', 'lateral_m')


class Residuals(NamedTuple):
  index: np.ndarray
  # Completed grid steps per start and clock. May be shorter than requested.
  through: np.ndarray
  # First wheel error strictly over each tolerance. Zero means unobserved.
  first: np.ndarray
  # Signed errors [start, clock, friction, checkpoint, measure].
  delta: np.ndarray


@njit
def _rollout(t, u, index, length, through, first, delta):
  for row, i in enumerate(index):
    t0 = t[i].time
    k0 = t[i].output
    if not t[i].ok or k0 < 0 or k0 >= len(u) or u[k0].ns > t0 or not u[k0].ok:
      raise ValueError('Missing initial state or delivery')
    for arm, ratio in enumerate(RATIOS):
      k, j, cursor = k0, i, 0
      accel, velocity, heading, lateral = t[i].actual, 0.0, 0.0, 0.0
      for g in range(1, length[row] + 1):
        edge = t0 + g * STEP
        # Same ordering as trial(): delivery, then grid, then control on ties.
        while k + 1 < len(u) and u[k + 1].ns <= edge:
          if not u[k + 1].ok or not 0 < u[k + 1].ns - u[k].ns <= 35 * MS:
            break
          k += 1
        if (k + 1 < len(u) and u[k + 1].ns <= edge) or not 0 <= edge - u[k].ns <= 35 * MS:
          break
        while j + 1 < len(t) and t[j + 1].time < edge:
          if not t[j + 1].ok or not 0 < t[j + 1].time - t[j].time <= 35 * MS:
            break
          j += 1
        if j + 1 >= len(t) or t[j + 1].time < edge or edge - t[j].time > 35 * MS:
          break
        # A measurement exactly on the grid is eligible for scoring only.
        sample = j + 1 if t[j + 1].time == edge else j
        if not t[sample].ok:
          break
        a = t[j]
        accel, velocity = rack(accel, velocity, u[k].torque, a.roll, a.factor, a.offset, ratio)
        wheel = accel - t[sample].actual
        imu = path_acceleration(accel) - t[sample].imu
        heading += 0.01 * imu / a.speed
        lateral += 0.01 * a.speed * heading
        if not (np.isfinite(wheel) and np.isfinite(imu) and np.isfinite(lateral)):
          raise ValueError('Nonfinite motion or reference')
        for level, limit in enumerate(TOLERANCES):
          if first[row, arm, level] == 0 and abs(wheel) > limit:
            first[row, arm, level] = g
        if g == CHECKS[cursor]:
          delta[row, arm, cursor, 0] = wheel
          delta[row, arm, cursor, 1] = imu
          delta[row, arm, cursor, 2] = lateral
          cursor += 1
        through[row] = g


def measure(clocks):
  if len(clocks) != len(CLOCKS) or any(len(c.ticks) < 2 for c in clocks):
    raise ValueError('Two populated timelines required')
  index = np.array(list(starts(clocks, 1, STEPS)), dtype=np.int64)
  if not index.size:
    raise ValueError('No shared two-second starts')
  length = np.full(index.size, STEPS, dtype=np.int64)
  for steps in CHECKS:
    if steps > STEPS:
      longer = np.array(list(starts(clocks, 1, steps)), dtype=np.int64)
      length[np.isin(index, longer)] = steps
  shape = (index.size, len(CLOCKS))
  through = np.zeros(shape, dtype=np.int16)
  first = np.zeros((*shape, len(RATIOS), len(TOLERANCES)), dtype=np.int16)
  delta = np.full((*shape, len(RATIOS), len(CHECKS), len(MEASURES)), np.nan)
  for h, clock in enumerate(clocks):
    _rollout(clock.ticks, clock.outputs, index, length, through[:, h], first[:, h], delta[:, h])
  return Residuals(index, through, first, delta)


def crossing(first, steps):
  """Last grid with at least 90% still within the tolerance, on one fixed cohort."""
  if not len(first):
    return None
  hits = np.bincount(first, minlength=steps + 1)[1 : steps + 1]
  over = np.flatnonzero(10 * hits.cumsum() > len(first))
  return int(over[0]) if len(over) else steps


def summarize(data, groups):
  through = np.min(data.through, axis=1)
  first = np.min(np.where(data.first > 0, data.first, CHECKS[-1] + 1), axis=(1, 2))
  rows, horizons = [], []
  for name, mask in groups.items():
    for duration in (STEPS, CHECKS[-1]):
      take = mask & (through >= duration)
      for j, limit in enumerate(TOLERANCES):
        end = crossing(first[take, j], duration)
        horizons.append(
          {
            'group': name,
            'observed_ms': duration * STEP // MS,
            'starts': int(take.sum()),
            'limit_mps2': limit,
            'within_ms': None if end is None else end * STEP // MS,
            'crossed': None if end is None else end < duration,
          }
        )
    for fixed in (False, True):
      for p, steps in enumerate(CHECKS):
        take = mask & (through >= (CHECKS[-1] if fixed else steps))
        row = {'group': name, 'fixed_8s': fixed, 'at_ms': steps * STEP // MS, 'starts': int(take.sum())}
        rows.append(row)
        if not row['starts']:
          continue
        # Absolute residuals are maximized per start, then summarized across starts.
        errors = np.abs(data.delta[take, :, :, p])
        worst = errors.max(axis=(1, 2))
        if not np.isfinite(worst).all():
          raise ValueError('Incomplete scored checkpoint')
        for axis, signal in enumerate(MEASURES):
          for q, value in zip((50, 90, 95), np.percentile(worst[:, axis], [50, 90, 95]), strict=True):
            row[f'{signal}_p{q}'] = float(value)
        for j in range(len(TOLERANCES)):
          row[f'over_{j}'] = int(np.count_nonzero(worst[:, 0] > TOLERANCES[j]))
          row[f'ever_over_{j}'] = int(np.count_nonzero(first[take, j] <= steps))
  return rows, horizons


def analyze(samples, dest):
  r = samples.recording
  obs = observe(r)
  plan = replay(r, obs)
  trace = tracking(r, obs)
  clocks = [prepare(samples, obs, plan, trace, late) for late in (False, True)]
  data = measure(clocks)
  frames = clocks[0].ticks.frame[data.index]
  kph = obs.kph[frames]
  zone = obs.zone[frames]
  valid = obs.eligible[frames] & (obs.dt[frames] > 0)
  fast = valid & (kph >= 100)
  groups = {
    'all': np.ones(len(frames), dtype=bool),
    '60_to_100': valid & (kph >= 60) & (kph < 100),
    '100_plus': fast,
    'fast_straight': fast & (zone == 'straight'),
    'fast_bend': fast & np.isin(zone, ['mild', 'sharp']),
  }
  rows, horizons = summarize(data, groups)
  report = {
    'scope': 'Recorded deliveries only. Absolute errors do not measure paired improvements or safety.',
    'segments': r.segments,
    'complete': r.ended,
    'revisions': sorted(r.revisions),
    'starts': int(data.index.size),
    'clocks': CLOCKS,
    'ratios': RATIOS,
    'checks': CHECKS,
    'step_ms': STEP // MS,
    'limits_mps2': TOLERANCES,
    'measures': MEASURES,
    'horizons': horizons,
  }
  dest.mkdir(parents=True, exist_ok=False)
  write_table(dest / 'errors.csv', rows)
  write_table(dest / 'horizons.csv', horizons)
  np.savez_compressed(dest / 'residuals.npz', **data._asdict(), frames=frames, kph=kph, zone=zone, valid=valid)
  (dest / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return report
