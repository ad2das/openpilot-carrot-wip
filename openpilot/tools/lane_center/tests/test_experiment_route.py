"""Read a small compressed native route from disk, through both clocks."""

import csv
import json
import sys

import numpy as np
import pytest
import zstandard

from openpilot.tools.lane_center.experiment.__main__ import main
from openpilot.tools.lane_center.experiment.samples import CONFIG, capture
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.tests.test_rlog import event, route


def stream(traced):
  initial = event('initData', NS)
  values = {**CONFIG, 'LaneCenterBlendMap': json.dumps(np.linspace(0.01, 0.07, 7).tolist())}
  for (k, v), entry in zip(values.items(), initial.initData.params.init('entries', len(values)), strict=True):
    entry.key, entry.value = k, v.encode()
  yield initial
  car = event('carParams', NS)
  car.carParams.carFingerprint = 'HYUNDAI_PALISADE'
  tt = car.carParams.lateralTuning.init('torque')
  tt.kp, tt.ki, tt.kf, tt.useSteeringAngle = 1.0, 0.10, 1.0, True
  yield car

  # Reuse only camera and planner messages. Interleave native 100 Hz
  # controls, previous requests and outputs and update all trace IDs.
  prev = 0
  count = 0
  for src in route(traced):
    if src.which() == 'modelV2':
      model = src
      for edge, y in zip(model.modelV2.init('roadEdges', 2), (-4.0, 4.0), strict=True):
        edge.y = [y]
      model.modelV2.roadEdgeStds = [0.1, 0.1]
    elif src.which() == 'lateralPlan':
      stamp = model.logMonoTime
      for j in range(5):
        ns = stamp + j * 10 * MS
        count += 1
        output = event('carOutput', ns - 3 * MS)
        if traced and prev:
          output.carOutput.carControlMonoTime = prev
          output.carOutput.applyMonoTime = prev + MS
        yield output
        state = event('carState', ns - 2 * MS)
        state.carState.vEgo = 30.0
        yield state
        if not j:
          yield model
          lt = event('liveTorqueParameters', ns)
          lt.liveTorqueParameters.useParams = True
          lt.liveTorqueParameters.latAccelFactorFiltered = 2.6
          lt.liveTorqueParameters.frictionCoefficientFiltered = 0.1
          yield lt
          yield event('liveParameters', ns)
          yield event('carrotMan', ns)
          yield event('radarState', ns)
          pose = event('livePose', ns)
          pose.livePose.inputsOK = pose.livePose.posenetOK = True
          yield pose
          if traced:
            src.lateralPlan.carControlMonoTime = prev
          yield src
        yield event('selfdriveState', ns + 3 * MS)
        control = event('controlsState', ns + 5 * MS)
        c = control.controlsState
        c.lateralPlanMonoTime = stamp
        c.lateralControlState.init('torqueState').active = True
        cmd = event('carControl', ns + 6 * MS)
        cmd.carControl.latActive = True
        cmd.carControl.angularVelocity = [0.0, 0.0, 0.0]
        if traced:
          x = c.init('lateralInputs')
          x.frame, x.blendUsed = count, True
          x.planMonoTime, x.carStateMonoTime = src.logMonoTime, state.logMonoTime
          x.carOutputMonoTime, x.liveParametersMonoTime, x.livePoseMonoTime = output.logMonoTime, stamp, stamp
          x.modelReceivedMonoTime, x.planReceivedMonoTime = stamp + MS, stamp + 3 * MS
          cmd.carControl.controlsStateMonoTime = control.logMonoTime
        yield control
        yield cmd
        prev = cmd.logMonoTime
  end = event('sentinel', prev + MS)
  end.sentinel.type = 'endOfRoute'
  yield end


@pytest.mark.parametrize('traced', [False, True])
def test_local_experiment(tmp_path, monkeypatch, traced):
  folder = tmp_path / '00000557--example--0'
  folder.mkdir()
  content = b''.join(e.to_bytes() for e in stream(traced))
  (folder / 'rlog.zst').write_bytes(zstandard.ZstdCompressor().compress(content))
  out = tmp_path / 'bench'
  monkeypatch.setattr(sys, 'argv', ['experiment', str(tmp_path), '0557', '--out', str(out)])
  main()
  audit = json.loads((out / 'audit.json').read_text())
  assert audit['complete'] and audit['segments'] == [0]
  assert audit['control_ticks'] == 350 and audit['models'] == 70
  assert audit['control']['recorded'] == (350 if traced else 0)
  assert audit['starts'] == 2 and audit['extended'] == 0
  follow = json.loads((out / 'followup.json').read_text())
  assert follow['active'] == follow['observed'] == 0
  assert (out / 'followup.csv').exists() and (out / 'drift_scores.csv').exists()
  with np.load(out / 'windows.npz', allow_pickle=False) as w:
    assert w['peak'].shape == (2, 2, 4)
    assert w['cruise'].shape == w['peak'].shape
    assert w['restricted'].all()
  with (out / 'summary.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['policy'] == 'cruise' and r['sample'] == 'all']
  assert len(rows) == 8
  with pytest.raises(SystemExit, match='2'):
    main()


def test_unsupported_car_and_mixed_settings_rejected():
  events = list(stream(True))
  events[1].carParams.carFingerprint = 'different'
  with pytest.raises(ValueError, match='Palisade'):
    capture([(0, events)])
  extra = event('initData', NS)
  entry = extra.initData.params.init('entries', 1)[0]
  entry.key, entry.value = 'CustomSteerDeltaUp', b'8'
  with pytest.raises(ValueError, match='Different steering'):
    capture([(0, [events[0], extra])])
