"""Cross-drive check of how soon a simulated lane correction makes a difference."""

import hashlib
import json
from pathlib import Path

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time, motion, preview, return_forecast
from openpilot.tools.lane_center.experiment.bench import CLOCKS, starts
from openpilot.tools.lane_center.experiment.dynamics import njit
from openpilot.tools.lane_center.experiment.evaluate import write_table
from openpilot.tools.lane_center.experiment.preview_eval import possible
from openpilot.tools.lane_center.experiment.response_check import TOLERANCES, crossing
from openpilot.tools.lane_center.experiment.samples import read_route
from openpilot.tools.lane_center.experiment.timeline import prepare
from openpilot.tools.lane_center.experiment.trial import STEP, motion_trial
from openpilot.tools.lane_center.observe import observe
from openpilot.tools.lane_center.records import MS, route_files
from openpilot.tools.lane_center.replay import replay
from openpilot.tools.lane_center.tracking import tracking

CHECKS = (7, 17, 20, 23, 26, 28, 50, 100, 200)
EVENTS = ('proposal', 'request', 'delivery', 'response', 'displacement')
DETAILS = np.dtype(
  [
    ('first_ns', 'i8', (len(EVENTS),)),
    ('position', 'f8', (len(CHECKS),)),
    ('peak', 'f8', (len(CHECKS),)),
    ('clip', '?'),
    ('freeze', '?'),
    ('direct_contact', '?'),
    ('critical_delivery', '?'),
    ('opposing', '?'),
  ]
)


def clocks_for(samples):
  r = samples.recording
  obs = observe(r)
  plan = replay(r, obs)
  trace = tracking(r, obs)
  return obs, [prepare(samples, obs, plan, trace, late) for late in (False, True)]


def usable(clocks, index):
  # Match BOTH clocks before assigning any training or test outcome.
  return np.logical_and.reduce([motion.context(c, index).valid for c in clocks])


def road_at(obs, clock, index):
  frame = clock.ticks.frame[index]
  valid = obs.eligible[frame] & (obs.dt[frame] > 0)
  return valid, obs.kph[frame], obs.zone[frame]


def reference(obs, clocks):
  index = np.array(list(starts(clocks, 1)))[::20]
  if not len(index):
    raise ValueError('No reference windows')
  valid, kph, _ = road_at(obs, clocks[0], index)
  index = index[valid & (kph >= 60) & usable(clocks, index)]
  if not len(index):
    raise ValueError('No eligible reference starts')
  return [motion.observed(c, index, motion.context(c, index)) for c in clocks]


def calibrate(references):
  return [motion.fit(motion.Training(*(np.concatenate(cols) for cols in zip(*samples, strict=True)))) for samples in zip(*references, strict=True)]


def fidelity(obs, clocks, models, index):
  sample = index[::20]
  keep = usable(clocks, sample)
  sample = sample[keep]
  if not len(sample):
    raise ValueError('No evaluation windows with history')
  valid, kph, zone = road_at(obs, clocks[0], sample)
  fast = valid & (kph >= 100)
  groups = {
    'all': np.ones(len(sample), dtype=bool),
    '60_to_100': valid & (kph >= 60) & (kph < 100),
    '100_plus': fast,
    'fast_straight': fast & (zone == 'straight'),
    'fast_bend': fast & np.isin(zone, ['mild', 'sharp']),
  }
  errors = np.zeros((len(sample), motion.STEPS))
  for c, model in zip(clocks, models, strict=True):
    recorded = motion.observed(c, sample, motion.context(c, sample))
    predicted = motion.predict(model, recorded.history, recorded.effort)
    errors = np.maximum(errors, abs(predicted - recorded.observed))
  if not np.isfinite(errors).all():
    raise ValueError('Nonfinite calibration score')
  limits = np.array(TOLERANCES)
  first = np.zeros((len(sample), len(limits)), dtype=np.int16)
  for j, limit in enumerate(limits):
    hits = errors > limit
    first[:, j] = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, 0)
  rows = []
  for name, mask in groups.items():
    for step in CHECKS:
      row = {'group': name, 'samples': int(mask.sum()), 'ms': step * STEP // MS}
      if mask.any():
        y = errors[mask, step - 1]
        row.update(p50_mps2=float(np.median(y)), p90_mps2=float(np.percentile(y, 90)))
        for j in range(len(limits)):
          times = first[mask, j]
          row[f'within_{j}_ms'] = crossing(times, motion.STEPS) * STEP // MS
          row[f'ever_over_{j}'] = int(np.count_nonzero((times > 0) & (times <= step)))
      rows.append(row)
  return rows, {'index': sample, 'valid': valid, 'kph': kph, 'zone': zone, 'first': first, 'absolute': errors[:, np.array(CHECKS) - 1]}


@njit
def trace_response(clock, start, run, trace, urgent, row):
  """Time five different events; do not count a requested correction as motion."""
  ticks, outputs, _ = clock
  origin = ticks[start].time
  times = row.first_ns
  times[:] = -1
  for i in range(len(run.delta)):
    tick = ticks[start + i]
    if times[0] < 0 and run.delta[i] != 0.0:
      times[0] = tick.time - origin
    if times[1] < 0 and abs(run.requests[i, 1] - run.requests[i, 0]) > 1e-12:
      times[1] = tick.time - origin
    if run.freeze_next[i, 1] and not run.freeze_next[i, 0]:
      row.freeze = True
    if tick.contact and abs(trace.addition[i]) > 1e-10:
      row.direct_contact = True
  at = 0
  for k in range(1, len(run.outputs)):
    sent = outputs[run.first_output + k].ns
    if run.clipped[k, 1] and not run.clipped[k, 0]:
      row.clip = True
    diff = run.outputs[k, 1] - run.outputs[k, 0]
    if diff == 0.0:
      continue
    if times[2] < 0:
      times[2] = sent - origin
    while at + 1 < len(run.delta) and ticks[start + at + 1].time <= sent:
      at += 1
    tick = ticks[start + at]
    if tick.contact or urgent[tick.frame]:
      row.critical_delivery = True
    if tick.contact and diff * tick.driver < 0:
      row.opposing = True
  peak = 0.0
  cursor = 0
  for g in range(1, motion.STEPS + 1):
    if times[3] < 0 and abs(run.actual[g, 0] - run.actual[g, 1]) > 1e-12:
      times[3] = g * STEP
    if times[4] < 0 and abs(run.lateral[g]) > 1e-12:
      times[4] = g * STEP
    peak = max(peak, abs(run.lateral[g]))
    if g == CHECKS[cursor]:
      row.peak[cursor] = peak
      row.position[cursor] = run.lateral[g]
      cursor += 1
  for k in range(1, len(times)):
    if times[k] >= 0 and (times[k - 1] < 0 or times[k - 1] > times[k]):
      raise ValueError('Response without a prior cause')


@njit
def run_pairs(clock, starts_, schedule, carry, weights, result):
  for j in range(len(starts_)):
    response = motion.Motion(carry[j], weights)
    for arm in range(2):
      run, trace = motion_trial(clock, starts_[j], schedule, response, arm == 1)
      trace_response(clock, starts_[j], run, trace, schedule.urgent, result[j, arm])


def paired(clocks, options, models, index):
  # The original readiness mask is necessary but not sufficient for action.
  # Unreachable starts have zero changes; missing history is a separate count.
  candidates = index[np.logical_or.reduce([possible(c, s, index) for c, s in zip(clocks, options, strict=True)])]
  keep = usable(clocks, candidates)
  selected = candidates[keep]
  result = np.zeros((len(selected), len(clocks), 2), dtype=DETAILS).view(np.recarray)
  for h, (clock, schedule, model) in enumerate(zip(clocks, options, models, strict=True)):
    past = motion.context(clock, selected)
    carry = (past.history @ model.memory) @ motion.DECAY.T
    run_pairs(clock, selected, schedule, carry, model.weights, result[:, h])
  return selected, result, candidates[~keep]


def summarize(result):
  rows = []
  for p, step in enumerate(CHECKS):
    row = {'ms': step * STEP // MS}
    for i, name in enumerate(EVENTS):
      when = result.first_ns[..., i]
      happened = (when >= 0) & (when <= step * STEP)
      row[name] = int(np.count_nonzero(happened.any(axis=(1, 2))))
      row[name + '_all'] = int(np.count_nonzero(happened.all(axis=(1, 2))))
    row['peak_mm'] = float(result.peak[..., p].max(initial=0)) * 1000
    rows.append(row)
  return rows


def recording_id(root, route, last):
  files = route_files(root, route, last)
  if files[0][0] != 0:
    raise ValueError('Motion comparison requires the start of each recording')
  # Short names, full prefixes and byte-for-byte copies are the same drive.
  with files[0][1].open('rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def analyze(root: Path, route, last, references, dest, *, anchor_history=False, forecast_return=False, bend_exit=False):
  """Fit on other complete prefixes, then report the evaluation drive separately."""
  if len(references) < 2:
    raise ValueError('Supply at least two independent reference drives')
  sources = [(name, int(stop)) for name, stop in references]
  initial = [recording_id(root, name, n) for name, n in [(route, last), *sources]]
  if len(initial) != len(set(initial)):
    raise ValueError('Duplicate recording in reference or evaluation data')
  training = []
  for name, n in sources:
    training.append(reference(*clocks_for(read_route(root, name, n))))
  models = calibrate(training)
  counts = [len(r[0].history) for r in training]
  del training
  samples = read_route(root, route, last)
  obs, clocks = clocks_for(samples)
  index = np.array(list(starts(clocks, 1)), dtype=np.int64)
  if not len(index):
    raise ValueError('No evaluation starts')
  scores, residuals = fidelity(obs, clocks, models, index)
  ahead = preview.lookahead(samples.recording['modelV2'].geom, clocks[0].plans)
  keys = ('avoid', 'blind', 'lane_change', 'blinker', 'near_lead', 'steer_fault', 'inactive', 'missing_input', 'driver', 'column')
  urgent = np.logical_or.reduce([obs.flags[key] for key in keys])
  options = []
  for c in clocks:
    credit = return_forecast.return_credit(c.plans, return_forecast.estimate(c)) if forecast_return else None
    options.append(preview.agenda(c, ahead, urgent=urgent, credit=credit, anchor_history=anchor_history, bend_exit=bend_exit))
  selected, result, missing = paired(clocks, options, models, index)
  rows = summarize(result)
  report = {
    'scope': 'PC sensitivity on a separate recording. Simulated movement is not measured lane improvement.',
    'reference_starts': counts,
    'reference_last_segments': [stop for _, stop in sources],
    'first_segment_sha256': {'evaluation': initial[0], 'reference': initial[1:]},
    'segments': samples.recording.segments,
    'revisions': sorted(samples.recording.revisions),
    'complete': samples.recording.ended,
    'anchor_history': anchor_history,
    'bend_exit': bend_exit,
    'camera_time': frame_time.audit(clocks[0].plans),
    'forecast_return': forecast_return,
    'total': len(index),
    'unreachable': len(index) - len(selected) - len(missing),
    'missing_history': len(missing),
    'compared': len(selected),
    'fit_check_stride': 20,
    'fit_check_missing': len(index[::20]) - len(residuals['index']),
    'limits_mps2': TOLERANCES,
    'clocks': CLOCKS,
    'recorded_disturbance': [False, True],
    'events': EVENTS,
    'steps': CHECKS,
    'step_ms': STEP // MS,
    'timing': rows,
    'flags': {k: int(result[k].any(axis=(1, 2)).sum()) for k in ('clip', 'freeze', 'direct_contact', 'critical_delivery', 'opposing')},
  }
  dest.mkdir(parents=True, exist_ok=False)
  write_table(dest / 'fidelity.csv', scores)
  write_table(dest / 'timing.csv', rows)
  np.savez_compressed(dest / 'fidelity.npz', **residuals)
  np.savez_compressed(dest / 'timing.npz', index=selected, missing=missing, results=np.asarray(result))
  (dest / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return report
