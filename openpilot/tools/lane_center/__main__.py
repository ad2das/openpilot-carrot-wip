"""Run with python -m openpilot.tools.lane_center ROOT ROUTE --out NEW_DIR."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from openpilot.tools.lane_center.observe import GAP, observe
from openpilot.tools.lane_center.records import events_from_file, read_segments, route_files
from openpilot.tools.lane_center.replay import replay
from openpilot.tools.lane_center.report import render
from openpilot.tools.lane_center.scoring import score
from openpilot.tools.lane_center.tracking import tracking


def _csv(path, rows):
  with path.open('x', encoding='utf-8', newline='') as f:
    if rows:
      writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
      writer.writeheader()
      writer.writerows(rows)


def analyze(rec, dest, details=False):
  obs = observe(rec)
  planner = replay(rec, obs)
  trace = tracking(rec, obs)
  result = score(rec, obs, planner, trace)
  model = rec['modelV2']
  audit = {
    'segments': rec.segments,
    'revisions': sorted(rec.revisions),
    'end_of_route': rec.ended,
    'services': {k: len(v) for k, v in rec.streams.items()},
    'out_of_order': rec.reversed_count,
    'model_gaps': int((np.diff(obs.ns) > GAP).sum()),
    'invalid_geometry': int((~obs.geometry_ok).sum()),
    'model_id_discontinuities': int((np.diff(model.frame.astype(np.int64)) != 1).sum()),
    'active_s': float(obs.dt[obs.active].sum()),
    'eligible_s': float(obs.dt[obs.eligible].sum()),
    'planner': planner.audit,
    'control': trace.audit,
    'residual_frames': int(obs.flags['residual'].sum()),
    'avoid_and_assist': int((obs.flags['avoid'] & obs.flags['assist']).sum()),
    'scope': 'Recorded inputs only. No steering output or closed-loop effect estimate.',
  }
  page = render(rec, obs, result, audit)
  dest.mkdir(parents=True, exist_ok=False)
  for name in ('summary', 'episodes', 'markers', 'turns', 'drops', 'exclusions', 'driver_windows'):
    _csv(dest / (name + '.csv'), getattr(result, name))
  if details:
    np.savez_compressed(
      dest / 'model.npz',
      model_ns=obs.ns,
      frame=model.frame,
      profile=obs.profile,
      road=obs.road,
      kph=obs.kph,
      raw=obs.raw,
      retrospective=result.center,
      eligible=obs.eligible,
      zone=obs.zone,
      intent=obs.intent,
      plan_ns=np.where(obs.paired, obs.plan.ns, 0),
      plan_frame=obs.plan.frame,
      plan_received_model_ns=obs.plan.received,
      state_ns=obs.plan.state,
      command_ns=obs.plan.command,
      gates=obs.plan.gates,
      paired=obs.paired,
      checks=planner.checks,
      source=planner.source,
      latched=planner.latched,
      dropped=planner.dropped,
      **obs.flags,
      **planner.modes,
      **planner.conflicts,
    )
    np.savez_compressed(dest / 'control.npz', valid=trace.valid, **trace.ids, **trace.terms)
  (dest / 'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  (dest / 'report.html').write_text(page, encoding='utf-8')
  return audit


def main():
  parser = argparse.ArgumentParser(description='Passively analyze an existing route. No vehicle or network access required.')
  parser.add_argument('root', type=Path, help='directory containing ROUTE--segment folders')
  parser.add_argument('route', help='route number or full route prefix without the segment number')
  parser.add_argument('--last', type=int, help='end with this segment, inclusive')
  parser.add_argument('--out', type=Path, required=True, help='new local results directory')
  parser.add_argument('--details', action='store_true', help='also export time series in two NumPy .npz files')
  args = parser.parse_args()
  if args.out.exists():
    parser.error('Output directory already exists. Choose a new path.')
  try:
    files = route_files(args.root, args.route, args.last)
    print(f'Reading {len(files)} rlog segments', flush=True)
    rec = read_segments((number, events_from_file(path)) for number, path in files)
    print(f"Analyzing {len(rec['modelV2'])} models and {len(rec['controlsState'])} control ticks", flush=True)
    audit = analyze(rec, args.out, args.details)
  except (ValueError, OSError) as e:
    parser.error(str(e))
  print(f"Recorded plan inputs: {audit['planner']['recorded']} of {audit['planner']['paired']} paired models")
  print(f"Recorded control inputs: {audit['control']['recorded']} of {audit['control']['ticks']} ticks")
  print(args.out / 'report.html')


if __name__ == '__main__':
  main()
