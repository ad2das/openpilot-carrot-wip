"""Retrospective scores and local artifacts. These labels never enter policy.py."""

import csv
import json
from pathlib import Path

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time
from openpilot.tools.lane_center.experiment.bench import CLOCKS, POLICIES, STEPS, baseline, compare, starts, stress
from openpilot.tools.lane_center.experiment.followup import followup
from openpilot.tools.lane_center.experiment.policy import CURVE, VETOES
from openpilot.tools.lane_center.experiment.timeline import prepare
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, STEP
from openpilot.tools.lane_center.observe import LONG, OFFSET, intervals, observe
from openpilot.tools.lane_center.records import NS
from openpilot.tools.lane_center.replay import replay
from openpilot.tools.lane_center.scoring import center_labels
from openpilot.tools.lane_center.tracking import tracking


def write_table(path, rows):
  with path.open('x', newline='', encoding='utf-8') as f:
    if rows:
      writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
      writer.writeheader()
      writer.writerows(rows)


def episodes(obs, labels, frame, reached, policies=POLICIES):
  """Count opportunity on previously observed long drifts, never new duration."""
  for band, lo, hi in (('60-100', 60, 100), ('100+', 100, np.inf)):
    for name, mask in (('straight', obs.zone == 'straight'), ('curve', np.isin(obs.zone, ['mild', 'sharp']))):
      valid = obs.eligible & (obs.kph >= lo) & (obs.kph < hi) & mask & (obs.dt > 0)
      state = np.where(valid & (abs(labels) > OFFSET), np.sign(labels), 0)
      for run in intervals(obs.ns, state):
        elapsed = int(obs.ns[run.stop] - obs.ns[run.start])
        if elapsed < LONG * NS:
          continue
        event = {
          'band': band,
          'zone': name,
          'side': 'R' if state[run.start] > 0 else 'L',
          'first_frame': run.start,
          'start_ns': int(obs.ns[run.start]),
          'end_ns': int(obs.ns[run.stop]),
          'seconds': elapsed / NS,
          'recorded_peak_cm': float(100 * abs(labels[run]).max()),
        }
        f = frame[run]
        event['frames'] = len(f)
        for j, why in enumerate(VETOES):
          event[f'blocked_{why}'] = int(np.count_nonzero(f.veto & (1 << j)))
        ok = f.veto == 0
        event['eligible'] = int(ok.sum())
        ok &= f.confirmed & ~f.soft_block
        event['confirmed'] = int(ok.sum())
        ok &= f.cruising
        event['steady'] = int(ok.sum())
        ok &= f.motion_ok
        event['consistent_motion'] = int(ok.sum())
        event['opposing_curve_trim'] = int(np.count_nonzero((f.veto == 0) & f.cruising & f.mapped_ok & (f.zone == CURVE) & (f.trim * f.error > 0)))
        for i, key in enumerate(policies):
          for j, clock in enumerate(CLOCKS):
            event[key + '_' + clock] = int(reached[i, j, run].sum())
        yield event


def endpoints(obs, clock, indices):
  # Use a common model observation for both clock choices. Its timestamp
  # precedes or equals the 2 s mark of the earlier fork.
  end = clock.ticks.time[indices] + STEPS * STEP
  position = obs.ns.searchsorted(end, 'right') - 1
  if np.any(position < 0) or np.any(end - obs.ns[position] >= 150_000_000):
    raise ValueError('No fresh common endpoint')
  return position


def groups(obs, cohort, pos, labels):
  known = obs.eligible[pos] & (obs.dt[pos] > 0) & np.isfinite(labels[pos])
  speed, zone = obs.kph[pos], obs.zone[pos]
  yield 'all', 'all', 'all', np.ones(len(pos), bool)
  for band, take in (('60+', speed >= 60), ('60-100', (speed >= 60) & (speed < 100)), ('100+', speed >= 100), ('under60', speed < 60)):
    for name in ('straight', 'mild', 'sharp', 'transition', 'curve'):
      road = np.isin(zone, ['mild', 'sharp']) if name == 'curve' else zone == name
      mask = known & take & road
      yield 'eligible', band, name, mask
      yield 'restricted', band, name, mask & cohort.restricted


def drift_scores(events, model_ns, observed, restricted, scores):
  """Pair on the last common observation in the unchanged event, never the action.

  One count per start across both clocks and all four response assumptions.
  Report the full range, including unchanged forks. Empty coverage has no
  score. A changed output in a window need not precede its camera endpoint.
  """
  for event in events:
    first, last = model_ns.searchsorted([event['start_ns'], event['end_ns']])
    span = slice(first, last)
    y = observed[span]
    if not np.all(np.isfinite(y) & (abs(y) > OFFSET) & ((y > 0) == (event['side'] == 'R'))):
      raise ValueError('Inconsistent observation in drift window')
    for sample, keep in (('eligible', np.ones(len(y), dtype=bool)), ('restricted', restricted[span])):
      base = abs(y[keep, None, None])
      for key, result in scores.items():
        row = {k: event[k] for k in ('band', 'zone', 'side', 'start_ns', 'end_ns')}
        m = result[span][keep]
        row.update(sample=sample, policy=key, n=len(m), changed=int(m['output_changed'].any(axis=(1, 2)).sum()))
        if len(m):
          candidate = abs(y[keep, None, None] + m['delta_m'])
          change = (candidate - base) * 1000
          by_condition = change.mean(axis=0)
          row.update(
            base_cm=float(base.mean() * 100),
            min_change_mm=float(change.min()),
            max_change_mm=float(change.max()),
            smallest_mean_mm=float(by_condition.min()),
            largest_mean_mm=float(by_condition.max()),
            cleared_any=int((candidate <= OFFSET).any(axis=(1, 2)).sum()),
            cleared_all=int((candidate <= OFFSET).all(axis=(1, 2)).sum()),
            worse_any=int((change > 0).any(axis=(1, 2)).sum()),
            new_clip=int((m['limit_steps'] > 0).any(axis=(1, 2)).sum()),
          )
        yield row


def describe(y, m):
  base = abs(y)
  new = abs(y + m['delta_m'])
  diff = (new - base) * 1000
  changed = m['output_changed']
  return {
    'base_cm': float(base.mean() * 100),
    'candidate_cm': float(new.mean() * 100),
    'change_mm': float(diff.mean()),
    'changed_mm': float(diff[changed].mean()) if changed.any() else None,
    'base_p90_cm': float(np.percentile(base, 90) * 100),
    'candidate_p90_cm': float(np.percentile(new, 90) * 100),
    'base_10cm': int((base <= 0.1).sum()),
    'candidate_10cm': int((new <= 0.1).sum()),
    'base_over_15cm': int((base > OFFSET).sum()),
    'candidate_over_15cm': int((new > OFFSET).sum()),
    'base_over_20cm': int((base > 0.2).sum()),
    'candidate_over_20cm': int((new > 0.2).sum()),
    'base_over_30cm': int((base > 0.3).sum()),
    'candidate_over_30cm': int((new > 0.3).sum()),
    'best_mm': float(diff.min()),
    'worst_mm': float(diff.max()),
    'better_1mm': int((diff <= -1.0).sum()),
    'worse_1mm': int((diff >= 1.0).sum()),
    'opposite_10cm': int(((y * (y + m['delta_m']) < 0) & (new > 0.10)).sum()),
  }


def summarize(groups_, scores, y):
  for sample, speed, road, mask in groups_:
    if not mask.any():
      continue
    for key, a in scores.items():
      for h, clock in enumerate(CLOCKS):
        for j, cond in enumerate(CONDITIONS):
          m = a[mask, h, j]
          stats = {} if sample == 'all' else describe(y[mask], m)
          yield dict(
            sample=sample,
            speed=speed,
            zone=road,
            policy=key,
            clock=clock,
            condition=j,
            ratio=cond.friction_ratio,
            zero_driver=cond.zero_driver,
            n=len(m),
            requested=int(np.count_nonzero(m['action_ticks'])),
            changed=int(m['output_changed'].sum()),
            freeze=int(m['new_freeze'].sum()),
            clip_windows=int(np.count_nonzero(m['limit_steps'])),
            clip_steps=int(m['limit_steps'].sum()),
            first_clip=int(m['new_limit_window'].sum()),
            curvature_limit=int(np.count_nonzero(m['curvature_steps'])),
            saturation=int(m['new_saturation'].sum()),
            missing_margin=int(m['unscored_margin'].sum()),
            negative_margin=int(m['new_negative_margin'].sum()),
            worse_margin=int(m['worse_negative_margin'].sum()),
            contact_residual=int(m['contact_residual'].sum()),
            pre_contact=int(m['pre_contact'].sum()),
            max_rate_increase=float(m['new_rate_peak'].max()),
            max_jerk_increase=float(m['new_jerk_peak'].max()),
            max_output_change=float(m['output_delta'].max()),
            **stats,
          )


def fidelity(groups_, cohort):
  for sample, speed, road, mask in groups_:
    if not mask.any():
      continue
    for h, clock in enumerate(CLOCKS):
      for j, cond in enumerate(CONDITIONS):
        driver = cohort.driver_rms[mask, h, j // 2]
        yield {
          'sample': sample,
          'speed': speed,
          'zone': road,
          'clock': clock,
          'condition': j,
          'n': int(mask.sum()),
          'ratio': cond.friction_ratio,
          'zero_driver': cond.zero_driver,
          'controller_rms': float(cohort.controller_rms[mask, h].mean()),
          'output_rms': float(cohort.output_rms[mask, h, j].mean()),
          'motion_rms': float(cohort.motion_rms[mask, h, j].mean()),
          'position_rms_m': float(cohort.position_rms[mask, h, j].mean()),
          'driver_rms': float(driver.mean()),
          'driver_p95': float(np.percentile(driver, 95)),
        }


def union_status(m, dense):
  """A start counts once if any of the eight conditions found an issue."""

  def selected(mask):
    return int(np.any(mask, axis=(1, 2)).sum())

  def forks(key):
    return len({r['tick'] for r in dense if r[key]})

  return {
    'requested': selected(m['action_ticks']),
    'withheld': selected(m['withheld']),
    'changed': selected(m['output_changed']),
    'changed_by_clock': int((m['output_changed'][:, 0] != m['output_changed'][:, 1]).any(axis=1).sum()),
    'clip_starts': selected(m['limit_steps']),
    'first_clip': selected(m['new_limit_window']),
    'new_freeze': selected(m['new_freeze']),
    'dense_freeze': forks('new_freeze'),
    'curvature': selected(m['curvature_steps']),
    'saturation': selected(m['new_saturation']),
    'negative': selected(m['new_negative_margin']),
    'worse': selected(m['worse_negative_margin']),
    'unscored': selected(m['unscored_margin']),
    'residual': selected(m['contact_residual']),
    'dense_requested': forks('action_ticks'),
    'dense_withheld': forks('withheld'),
    'dense_changed': forks('changed'),
    'dense_clip': forks('clip_steps'),
    'dense_first_clip': forks('first_clip'),
    'dense_saturation': forks('new_saturation'),
    'dense_curvature': forks('new_curvature_limit'),
    'tail_missing': len({r['tick'] for r in dense if not r['extended']}),
    'tail_clip': forks('tail_clip_steps'),
    'tail_peak_m': max((r['tail_peak_m'] for r in dense if r['extended']), default=None),
    'tail_contact': forks('contact_residual'),
    'pre_contact': forks('pre_contact'),
  }


def assess(samples, obs, planner, trace, labels, dest: Path):
  clocks = [prepare(samples, obs, planner, trace, late) for late in (False, True)]
  index = np.array(list(starts(clocks)), dtype=np.int64)
  if not len(index):
    raise ValueError('No continuously observed two-second control windows')
  pos = endpoints(obs, clocks[0], index)
  ref = baseline(clocks, index)
  print(f'{len(index)} reference pairs per condition, {int(ref.restricted.sum())} below the torque bound', flush=True)
  scores = {key: compare(clocks, ref, obs, labels, p, pos) for key, p in POLICIES.items()}
  cases, reached, dense_n, extended_n = stress(clocks, POLICIES)
  print(f'{dense_n} phase checks per condition, {extended_n} with 3 s of follow-up', flush=True)
  challenge = {key: POLICIES[key] for key in ('steady', 'motion', 'cruise', 'split', 'proposal')}
  phases, exposure, phase_n, phase_long = stress(clocks, challenge, stride=1)
  print(f'Expanded check of {phase_n} individual starts, {phase_long} with follow-up', flush=True)
  long_rows, follow = followup(clocks, phases)
  print(f"Proposal 5-10 s follow-up: {follow['observed']} active starts, {follow['missing']} missing, {follow['clip']} new clip starts", flush=True)
  groups_ = list(groups(obs, ref, pos, labels))
  report = {}
  for key, value in scores.items():
    report[key] = union_status(value, [r for r in cases if r['policy'] == key])
  recording = samples.recording
  frame = clocks[0].plans
  signals = {
    'segments': recording.segments,
    'revisions': sorted(recording.revisions),
    'complete': recording.ended,
    'models': len(frame),
    'camera_time': frame_time.audit(frame),
    'control_ticks': len(clocks[0].ticks),
    'available_ticks': {name: int(c.ticks.ok.sum()) for name, c in zip(CLOCKS, clocks, strict=True)},
    'waiting_ticks': {name: int((c.ticks.ok & c.ticks.waiting).sum()) for name, c in zip(CLOCKS, clocks, strict=True)},
    'vetoes': {k: int(np.count_nonzero(frame.veto & (1 << j))) for j, k in enumerate(VETOES)},
    'planner': planner.audit,
    'control': trace.audit,
    'starts': len(index),
    'restricted': int(ref.restricted.sum()),
    'dense': dense_n,
    'extended': extended_n,
    'endpoints_known': int((obs.eligible[pos] & np.isfinite(labels[pos]) & (obs.dt[pos] > 0)).sum()),
    'every_start': phase_n,
    'every_extended': phase_long,
    'phase_check': {k: union_status(scores[k], [r for r in phases if r['policy'] == k]) for k in challenge},
    'variants': report,
    'scope': 'Development replay only. No road-use decision or claim of real-world improvement.',
  }
  dest.mkdir(parents=True, exist_ok=False)
  write_table(dest / 'summary.csv', list(summarize(groups_, scores, labels[pos])))
  write_table(dest / 'reference.csv', list(fidelity(groups_, ref)))
  events = list(episodes(obs, labels, frame, reached))
  write_table(dest / 'drifts.csv', events)
  write_table(dest / 'drift_scores.csv', list(drift_scores(events, obs.ns[pos], labels[pos], ref.restricted, scores)))
  write_table(dest / 'stress.csv', cases)
  write_table(dest / 'phases.csv', phases)
  write_table(dest / 'followup.csv', long_rows)
  (dest / 'followup.json').write_text(json.dumps(follow, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  write_table(dest / 'phase_drifts.csv', list(episodes(obs, labels, frame, exposure, challenge)))
  np.savez_compressed(
    dest / 'windows.npz',
    **vars(ref),
    **scores,
    model_index=pos,
    start_ns=clocks[0].ticks.time[index],
    model_ns=obs.ns[pos],
    pose_ns=frame_time.poses(frame)[pos],
    kph=obs.kph[pos],
    zone=obs.zone[pos],
    road=obs.road[pos],
    valid=obs.eligible[pos] & np.isfinite(labels[pos]) & (obs.dt[pos] > 0),
    observed_m=labels[pos],
  )
  (dest / 'audit.json').write_text(json.dumps(signals, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return signals


def analyze(samples, dest):
  r = samples.recording
  obs = observe(r)
  planner = replay(r, obs)
  trace = tracking(r, obs)
  m = r['modelV2']
  valid = obs.geometry_ok & ~obs.flags['discontinuity'] & m.valid
  labels = center_labels(obs.ns, m.segment, np.where(valid, obs.raw, np.nan))
  return assess(samples, obs, planner, trace, labels, dest)
