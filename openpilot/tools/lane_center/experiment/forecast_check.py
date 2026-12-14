"""Score a PC forecast only after it has been computed without access to the labels."""

import json

import numpy as np

from openpilot.tools.lane_center.experiment.evaluate import write_table
from openpilot.tools.lane_center.experiment.policy import CURVE, STRAIGHT
from openpilot.tools.lane_center.experiment.return_forecast import EMBARGO, HORIZON, estimate
from openpilot.tools.lane_center.experiment.timeline import prepare
from openpilot.tools.lane_center.observe import observe
from openpilot.tools.lane_center.records import MS
from openpilot.tools.lane_center.replay import replay
from openpilot.tools.lane_center.scoring import center_labels
from openpilot.tools.lane_center.tracking import tracking


def match_outcomes(ns, frame, valid, observed, eligible):
  """Pair by time, rejecting missing camera numbers, no interpolation by outcome."""
  target = ns + HORIZON
  future = np.minimum(ns.searchsorted(target), len(ns) - 1)
  prev = (future - 1).clip(0)
  future -= abs(ns[future] - target) > abs(ns[prev] - target)
  gaps = np.r_[0, np.cumsum(np.diff(frame.astype(np.int64)) != 1)]
  ok = valid & eligible[future] & np.isfinite(observed[future])
  ok &= (future > np.arange(len(ns))) & (abs(ns[future] - target) <= 35 * MS) & (gaps[future] == gaps)
  return np.flatnonzero(ok), future[ok]


def summarize(prediction, observed, direction):
  error = abs(prediction - observed)
  remains = direction * observed > 0.15
  predicted = direction * prediction > 0.15
  return {
    'mae_m': float(error.mean()),
    'p90_m': float(np.quantile(error, 0.9)),
    'rmse_m': float(np.sqrt(np.mean(error**2))),
    'actual_over_15': int(remains.sum()),
    'hits': int((predicted & remains).sum()),
    'misses': int((~predicted & remains).sum()),
    'false_alarms': int((predicted & ~remains).sum()),
    'opposite_over_5': int((predicted & (direction * observed < -0.05)).sum()),
  }


def score(frames, forecast, numbers, eligible, labels, dest):
  """Maintain common scoring support, including every cold start and fallback."""
  start, end = match_outcomes(frames.ns, numbers, forecast.valid, labels, eligible)
  if not len(start):
    raise ValueError('No matched 1.5 second outcomes')
  if np.any(forecast.trained_until[forecast.adjusted] > frames.ns[forecast.adjusted] - EMBARGO):
    raise ValueError('The predictor used a sample from its own comparison window')
  y = frames.error[start]
  actual = labels[end]
  intended = frames.future[start, 2]
  predicted = forecast.value[start]
  fast = frames.speed[start] >= 100 / 3.6
  outside = abs(y) > 0.15
  zone = frames.zone[start]
  used = forecast.adjusted[start]
  if not (np.isfinite(y).all() and np.isfinite(predicted).all() and np.isfinite(intended).all()):
    raise ValueError('Non-finite value in matched forecasts')
  rows = []
  for sample, selection in (('all', np.ones(len(start), dtype=bool)), ('outside_15', outside), ('fast_outside_15', fast & outside)):
    for road, mask in (('both', selection), ('straight', selection & (zone == STRAIGHT)), ('mild', selection & (zone == CURVE))):
      if not mask.any():
        continue
      for source, signal in (('model', intended), ('calibrated', predicted)):
        rows.append(
          {
            'sample': sample,
            'road': road,
            'source': source,
            'frames': int(mask.sum()),
            'calibration_available': int((mask & used).sum()),
            **summarize(signal[mask], actual[mask], np.sign(y[mask])),
          }
        )
  dest.mkdir(parents=True, exist_ok=False)
  write_table(dest / 'forecast.csv', rows)
  np.savez_compressed(
    dest / 'matches.npz',
    index=start,
    target_index=end,
    ns=frames.ns[start],
    target_ns=frames.ns[end],
    trained_until=forecast.trained_until[start],
    adjusted=used,
    road=zone,
    kph=frames.speed[start] * 3.6,
    current_m=y,
    model_m=intended,
    calibrated_m=predicted,
    observation_m=actual,
  )
  return rows


def analyze(samples, dest):
  recording = samples.recording
  obs = observe(recording)
  plan = replay(recording, obs)
  trace = tracking(recording, obs)
  clock = prepare(samples, obs, plan, trace, False)
  forecast = estimate(clock)
  # The centred smoother below has access to later frames. Keep it out
  # of the estimation interface and use only its outcome values.
  model = recording['modelV2']
  clean = obs.geometry_ok & ~obs.flags['discontinuity'] & model.valid
  labels = center_labels(obs.ns, model.segment, np.where(clean, obs.raw, np.nan))
  rows = score(clock.plans, forecast, model.frame, obs.eligible, labels, dest)
  report = {
    'scope': 'Offline prediction of camera-relative offset. No steering performance or road-safety claim.',
    'segments': recording.segments,
    'complete': recording.ended,
    'revisions': sorted(recording.revisions),
    'horizon_ms': HORIZON // MS,
    'embargo_ms': EMBARGO // MS,
    'updates': int(forecast.updates[-1]),
    'eligible': int(forecast.valid.sum()),
    'matched': rows[0]['frames'],
    'results': rows,
  }
  (dest / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return report
