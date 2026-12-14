"""Exercise native serialization, decompression and report output end to end."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import zstandard

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.lane_center_blend import LaneCenterBlend
from openpilot.tools.lane_center.__main__ import main
from openpilot.tools.lane_center.records import MS, NS, read_segments, route_files


def event(name, ns):
  e = log.Event.new_message(valid=True, logMonoTime=ns)
  e.init(name)
  return e


def route(traced):
  model_t = np.linspace(0.0, 4.0, 33)
  x = model_t * 30.0
  left, right = np.full(33, -1.95, dtype='f4').astype(float), np.full(33, 1.55, dtype='f4').astype(float)
  y = np.asarray(-0.2 * np.clip(model_t / 3, 0, 1), dtype='f4').astype(float)
  seed = np.linspace(0.01, 0.07, 7)
  planner = LaneCenterBlend(seed.copy())
  prev = 0
  for i in range(70):
    ns = 2 * NS + i * 50 * MS
    state = event('carState', ns - 2 * MS)
    state.carState.vEgo = 30.0
    yield state
    output = event('carOutput', ns - MS)
    if traced and prev:
      output.carOutput.carControlMonoTime = prev
      output.carOutput.applyMonoTime = prev + MS
    yield output
    model = event('modelV2', ns)
    m = model.modelV2
    m.frameId = i + 1
    lines = m.init('laneLines', 4)
    for line, data in zip([lines[1], lines[2]], [left, right], strict=True):
      line.x, line.y, line.t = x.tolist(), data.tolist(), model_t.tolist()
    m.laneLineProbs, m.laneLineStds = [0.0, 1.0, 1.0, 0.0], [0.0, 0.1, 0.1, 0.0]
    m.position.x, m.position.y, m.position.t = x.tolist(), y.tolist(), model_t.tolist()
    yield model
    for name in ['liveParameters', 'carrotMan', 'radarState']:
      yield event(name, ns)
    pose = event('livePose', ns)
    pose.livePose.inputsOK = pose.livePose.posenetOK = True
    yield pose
    plan = event('lateralPlan', ns + 2 * MS)
    p = plan.lateralPlan
    planner.update(True, False, 30.0, 1.0, 1.0, x, left, right, model_t, x, y, False, False, recenter_enabled=True, lat_active=bool(prev))
    p.modelMonoTime = ns
    p.laneCenterBlendCurvature = planner.curvature + planner.recenter_curvature
    p.laneCenterBlendGates = planner.gates
    p.laneCenterBlendWeight = planner.w
    p.laneCenterBlendOffset = planner.offset
    p.laneRecenterCurvature = planner.recenter_curvature
    p.laneRecenterActive = planner.recenter_active
    if traced:
      p.laneCenterFrame = i + 1
      p.carStateMonoTime, p.carControlMonoTime = state.logMonoTime, prev
      p.modelReceivedMonoTime = ns + MS
      p.laneCenterBlendEnabled = p.laneRecenterEnabled = True
      p.laneRecenterChecks = planner.recenter_checks
      p.laneRecenterLatched = planner.recenter_latched
      if not i:
        p.laneCenterStartTable = seed.tolist()
    yield plan
    yield event('selfdriveState', ns + 3 * MS)
    control = event('controlsState', ns + 5 * MS)
    control.controlsState.lateralPlanMonoTime = ns
    cmd = event('carControl', ns + 6 * MS)
    cmd.carControl.latActive = True
    cmd.carControl.angularVelocity = [0.0, 0.0, 0.0]
    if traced:
      a = control.controlsState.init('lateralInputs')
      a.planMonoTime, a.carStateMonoTime = plan.logMonoTime, state.logMonoTime
      a.carOutputMonoTime = output.logMonoTime
      a.liveParametersMonoTime = a.livePoseMonoTime = ns
      a.planReceivedMonoTime, a.modelReceivedMonoTime = ns + 3 * MS, ns + MS
      a.blendUsed = True
      a.steerLimited = i == 36
      a.steerLimitedNext = i == 35
      a.frame = i + 1
      cmd.carControl.controlsStateMonoTime = control.logMonoTime
    yield control
    yield cmd
    prev = cmd.logMonoTime
  end = event('sentinel', prev + MS)
  end.sentinel.type = 'endOfRoute'
  yield end


@pytest.mark.parametrize('traced', [False, True])
def test_local_cli_old_and_new_format(tmp_path, monkeypatch, traced):
  parts = [bytearray(), bytearray()]
  for msg in route(traced):
    parts[int(msg.logMonoTime >= 2 * NS + 35 * 50 * MS - 2 * MS)].extend(msg.to_bytes())
  for n, data in enumerate(parts):
    directory = tmp_path / f'0012--abcd--{n}'
    directory.mkdir()
    (directory / 'rlog.zst').write_bytes(zstandard.ZstdCompressor().compress(bytes(data)))
  dest = tmp_path / 'result'
  monkeypatch.setattr(sys, 'argv', ['lane_center', str(tmp_path), '0012', '--out', str(dest), '--details'])
  main()
  audit = json.loads((dest / 'audit.json').read_text())
  assert audit['segments'] == [0, 1] and audit['end_of_route']
  assert audit['planner']['paired'] == 70
  assert audit['planner']['recorded'] == (70 if traced else 0)
  # The first explicit row has not yet applied a command. A legacy row
  # cannot establish that link and can only describe the inferred terms.
  assert audit['control']['usable'] == (69 if traced else 70)
  assert audit['control']['previous_application_linked'] == (69 if traced else 0)
  assert audit['control']['inferred'] == (0 if traced else 70)
  assert audit['planner']['replayed'] == (70 if traced else 0)
  assert not any(audit['planner']['mismatches'].values())
  report = (dest / 'report.html').read_text(encoding='utf-8')
  assert '차선 중앙 유지' in report and '<svg' in report and '<script' not in report and 'https:' not in report
  assert '</summary>\n<div id="episode-' in report
  for name in ['model', 'control']:
    with np.load(dest / f'{name}.npz', allow_pickle=False) as arrays:
      assert all(a.shape[0] == 70 for a in arrays.values())
      if name == 'control':
        assert np.flatnonzero(arrays['steer_limited']).tolist() == ([36] if traced else [])
        assert np.flatnonzero(arrays['steer_limited_next']).tolist() == ([35] if traced else [])
  with (dest / 'episodes.csv').open(encoding='utf-8') as f:
    (row,) = [r for r in csv.DictReader(f) if r['band'] == '100+']
  assert row['side'] == 'R' and row['zone'] == 'straight'
  with pytest.raises(SystemExit, match='2'):
    main()
  assert report == (dest / 'report.html').read_text(encoding='utf-8')


def test_ambiguous_or_missing_segments_refused(tmp_path):
  def touch(directory):
    folder = tmp_path / directory
    folder.mkdir()
    (folder / 'rlog.zst').touch()

  touch('12--abcd--0')
  touch('00000557--local--0')
  assert route_files(tmp_path, '0557') == route_files(tmp_path, '00000557')
  touch('12--abcd--2')
  with pytest.raises(ValueError, match='Missing'):
    route_files(tmp_path, '12')
  assert route_files(tmp_path, '12', last=0)[0][1] == Path(tmp_path / '12--abcd--0' / 'rlog.zst')
  touch('12--other--0')
  with pytest.raises(ValueError, match='matched 2'):
    route_files(tmp_path, '12')
  with pytest.raises(ValueError, match='unavailable'):
    route_files(tmp_path, '12--other', last=1)


def test_reordered_duplicate_and_mixed_input():
  r = read_segments([(0, [event('carState', 20), event('carState', 10)])])
  assert r.reversed_count['carState'] == 1 and list(r['carState'].ns) == [10, 20]
  with pytest.raises(ValueError, match='duplicate'):
    read_segments([(0, [event('carState', 10), event('carState', 10)])])
  with pytest.raises(ValueError, match='contiguous'):
    read_segments([(0, []), (2, [])])
  a, b = event('initData', 1), event('initData', 2)
  a.initData.gitCommit = 'rev1'
  b.initData.gitCommit = 'rev2'
  with pytest.raises(ValueError, match='Mixed'):
    read_segments([(0, [a]), (1, [b])])
  with pytest.raises(ValueError, match='contiguous'):
    read_segments([(0, [list(route(False))[-1]]), (1, [])])


@pytest.mark.skipif(sys.platform == 'win32', reason='The native drive_helpers imports Linux vehicle libraries')
def test_reference_filter_matches_stock_with_turns_stops_roll_and_limits():
  from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
  from openpilot.tools.lane_center.tracking import _filter

  count = 1000
  rng = np.random.default_rng(1401)
  model = rng.uniform(-0.3, 0.3, count)
  combo = rng.uniform(-0.005, 0.005, count)
  ns = np.arange(count) * 10 * MS
  ns[800:] += 100 * MS
  valid = np.ones(count, bool)
  valid[200:230] = False
  v = rng.uniform(0.0, 40.0, count)
  roll = rng.uniform(-0.05, 0.05, count)
  seed = rng.uniform(-0.05, 0.05, count)
  got = _filter(ns, valid, model, combo, v, roll, seed)
  alpha = 1.0 - np.exp(-0.1)
  prev = 0.0
  for i in range(count):
    if not valid[i] or i == 0 or not valid[i - 1] or ns[i] - ns[i - 1] > 50 * MS:
      assert np.isnan(got[i])
      prev = seed[i]
    else:
      value = alpha * (model[i] + combo[i]) + (1.0 - alpha) * prev
      prev, _ = clip_curvature(v[i], prev, value, roll[i])
      assert got[i] == pytest.approx(prev, abs=1e-14, rel=0.0)
