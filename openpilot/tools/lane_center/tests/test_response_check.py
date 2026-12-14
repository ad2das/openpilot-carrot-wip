"""Tests for the recorded-output check, independent of any new controller."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import preview_check, response_check as rc, samples
from openpilot.tools.lane_center.experiment.dynamics import path_acceleration, rack
from openpilot.tools.lane_center.tests.test_preview import case


@pytest.fixture
def boundary_starts(monkeypatch):
  """Keep the starts on both sides of each cut even on machines without Numba."""
  starts = rc.starts

  def edges(*args):
    index = np.array(list(starts(*args)))
    if not len(index):
      return []
    return index[np.r_[True, np.diff(index) > 1] | np.r_[np.diff(index) > 1, True]]

  monkeypatch.setattr(rc, 'starts', edges)


def test_forks_are_shared_and_censored_by_both_clocks(boundary_starts):
  a, b = case(count=810), case(count=810)
  b.ticks.ok[500] = False
  z = rc.measure([a, b])
  assert z.index[0] == 2 and z.index[-1] == 608
  assert not np.any((z.index >= 299) & (z.index <= 502))
  assert z.through[0].tolist() == [400, 400]
  assert z.through[-1].tolist() == [200, 200]
  assert np.all(np.isnan(z.delta[..., -1, :]))
  assert not z.first.any()
  np.testing.assert_array_equal(z.delta[..., :4, 0], 0)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('late', [False, True])
def test_delivery_on_grid_precedes_update_and_observation_only_scores(side, late):
  c = case(count=205)
  c.outputs.ns[22] = c.ticks.time[22] + int(late)
  c.outputs.torque[22] = side * 0.4
  c.ticks.actual[22] = 0.07
  c.ticks.roll[22] = 0.32
  z = rc.measure([c, c])
  expected, _ = rack(0.0, 0.0, 0.0 if late else side * 0.4, 0.0, 2.6, 0.0, 1.0)
  assert z.index.tolist() == [2, 3]
  np.testing.assert_allclose(z.delta[0, :, :, 0, 0], expected - 0.07, rtol=0, atol=1e-12)
  assert np.all(z.first[0, :, :, 0] == 20)


def test_no_future_measurement_or_requested_control_changes_motion():
  a, b = case(count=205), case(count=205)
  a.outputs.torque[4:90] = b.outputs.torque[4:90] = -0.24
  b.ticks.nominal[:] = np.nan
  b.ticks.integral[:] = 80.0
  b.ticks.desired[:] = -2.0
  b.ticks.actual[4:19] = -2.0
  b.plans.error[:] = 5.0
  z = rc.measure([a, b])
  np.testing.assert_array_equal(z.delta[:, 0], z.delta[:, 1])
  assert np.all(z.first[0, 1] == 2)
  assert np.all(z.first[0, 0] > 2)


def test_inertial_label_does_not_change_steering_and_integrates_at_initial_speed(boundary_starts):
  a, b = case(count=805), case(count=805)
  a.ticks.imu[:] = path_acceleration(0.0)
  b.ticks.imu[:] = path_acceleration(0.0) - 0.3
  z = rc.measure([a, b])
  assert z.through[0, 1] == 800
  np.testing.assert_allclose(z.delta[0, 0], 0.0, atol=1e-13)
  np.testing.assert_allclose(z.delta[0, 1, :, :, 0], 0.0)
  np.testing.assert_allclose(z.delta[0, 1, :, :, 1], 0.3)
  steps = np.array(rc.CHECKS)
  np.testing.assert_allclose(z.delta[0, 1, 1, :, 2], 0.3 * 0.01**2 * steps * (steps + 1) / 2)


@pytest.mark.parametrize('issue', ['missing', 'repeat', 'stale'])
def test_output_discontinuity_censors_a_single_clock(issue):
  a, b = case(count=205), case(count=205)
  if issue == 'missing':
    b.outputs.ok[67] = False
  elif issue == 'repeat':
    b.outputs.ns[67] = b.outputs.ns[66]
  else:
    b.outputs.ns[67:] += 40_000_000
  z = rc.measure([a, b])
  assert z.through[0, 0] == 200
  assert 50 <= z.through[0, 1] < 100
  rows, windows = rc.summarize(z, {'all': np.ones(z.index.size, bool)})
  assert [v['starts'] for v in rows[:4]] == [2, 2, 0, 0]
  assert all(v['within_ms'] is None and v['crossed'] is None for v in windows)
  assert 'wheel_mps2_p50' not in rows[2]


def test_first_crossing_retained_after_recovery_and_maximised_before_aggregation(boundary_starts):
  a, b = case(count=810), case(count=810)
  a.ticks.actual[4] = 0.06
  b.ticks.actual[9] = -0.060001
  z = rc.measure([a, b])
  assert z.first[0, 0, 0].tolist() == [2, 0]
  assert z.first[0, 1, 0].tolist() == [7, 7]
  rows, windows = rc.summarize(z, {'only': z.index == 2})
  assert rows[0]['wheel_mps2_p90'] == rows[0]['over_1'] == 0
  assert rows[0]['ever_over_0'] == rows[0]['ever_over_1'] == 1
  assert [v['within_ms'] for v in windows] == [10, 60, 10, 60]
  assert rc.crossing(np.array([1, 17] + [0] * 18), 20) == 20
  assert rc.crossing(np.array([1, 1, 17] + [0] * 17), 20) == 16
  assert rc.crossing(np.array([1]), 20) == 0
  assert rc.crossing(np.array([20]), 20) == 19


def test_bad_inputs_are_not_silently_zeroed():
  c = case(count=205)
  with pytest.raises(ValueError, match='Two populated'):
    rc.measure([c])
  c.outputs.ns[2] += 3_000_000
  with pytest.raises(ValueError, match='Missing initial'):
    rc.measure([c, c])
  c = case(count=205)
  c.ticks.imu[57] = np.nan
  with pytest.raises(ValueError, match='Nonfinite'):
    rc.measure([c, c])
  c.ticks.ok[:] = False
  with pytest.raises(ValueError, match='No shared'):
    rc.measure([c, c])


def test_response_command_writes_traceable_outputs_and_keeps_empty_groups(tmp_path, monkeypatch):
  c = case(count=207)
  o = SimpleNamespace(kph=np.full(len(c.plans), 110.0), zone=np.full(len(c.plans), 'straight'), dt=np.full(len(c.plans), 0.05), eligible=c.plans.zone > 0)
  r = SimpleNamespace(segments=[0], revisions=['test'], ended=False)
  monkeypatch.setattr(samples, 'read_route', lambda *args: SimpleNamespace(recording=r))
  monkeypatch.setattr(rc, 'observe', lambda *args: o)
  monkeypatch.setattr(rc, 'replay', lambda *args: None)
  monkeypatch.setattr(rc, 'tracking', lambda *args: None)
  monkeypatch.setattr(rc, 'prepare', lambda *args: c)
  dest = tmp_path / 'fixture'
  args = ['response', str(tmp_path), 'example', '--out', str(dest)]
  preview_check.main(args)
  report = json.loads((dest / 'audit.json').read_text())
  assert report['starts'] == 4
  assert report['limits_mps2'] == [0.03, 0.06]
  with (dest / 'errors.csv').open(newline='', encoding='utf8') as f:
    rows = list(csv.DictReader(f))
  assert next(x for x in rows if x['group'] == 'fast_bend')['wheel_mps2_p95'] == ''
  assert next(x for x in rows if x['group'] == 'fast_straight')['starts'] == '4'
  with np.load(dest / 'residuals.npz', allow_pickle=False) as z:
    assert z['delta'].shape == (4, 2, 2, 6, 3)
    assert (z['valid'] & (z['kph'] >= 100)).all()
  assert (dest / 'horizons.csv').exists()
  with pytest.raises(SystemExit):
    preview_check.main(args)
