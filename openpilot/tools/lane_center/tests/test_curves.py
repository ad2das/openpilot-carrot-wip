"""A wrong far preview, a later gust and a later perception error are distinct interventions."""

import csv
import json

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import curves, dynamics, preview, preview_check, scenarios
from openpilot.tools.lane_center.experiment.policy import CURVE, FRAME, STRAIGHT


def test_only_curvature_changes_with_road_shape():
  for turn in (-0.36, 0.36):
    scene = scenarios.Scene(bend=turn)
    for shape in (-1, 0, 1):
      cfg = scenarios.RoadChange(shape=shape)
      start = scenarios.curvature(scene, scene.speed, cfg)
      middle = scenarios.curvature(scene, scene.speed * 5.5, cfg)
      end = scenarios.curvature(scene, scene.speed * 10, cfg)
      assert start == turn / scene.speed**2
      assert middle == pytest.approx(start * (1 + 0.5 * shape))
      assert end == start * (1 + shape)


@pytest.mark.parametrize(
  'change',
  [
    scenarios.RoadChange(shape=2),
    scenarios.RoadChange(timing=-0.1),
    scenarios.RoadChange(near=np.nan),
    scenarios.RoadChange(forecast=np.inf),
    scenarios.RoadChange(wind=-np.inf),
    scenarios.RoadChange(duration=0.0),
  ],
)
def test_invalid_disturbance(change):
  with pytest.raises(ValueError, match='road change'):
    scenarios.drive(scenarios.Scene(), change=change)


def test_generated_and_logged_bend_decisions_match_array_definition():
  rng = np.random.default_rng(25)
  f = np.zeros(256, dtype=FRAME).view(np.recarray)
  f.error = rng.choice([-0.02, 0.0, 0.02], len(f))
  f.zone = rng.choice([STRAIGHT, CURVE], len(f))
  f.future[:] = rng.choice([-0.11, -0.10, 0.0, 0.10, 0.11, np.nan], f.future.shape)
  a = rng.choice([-0.3, 0.4, 0.5, np.nan], (len(f), 3))
  side = np.sign(f.error)[:, None] * f.future[:, 2:]
  expected = (f.zone == CURVE) & (np.abs(a[:, 2]) < np.abs(a[:, 0])) & ((side[:, :-1] <= 0.10) & (side[:, 1:] > 0.10)).any(axis=1)
  assert expected.any() and not expected.all()
  np.testing.assert_array_equal(preview.bend_exit_mask(f, a, 0.10), expected)


def test_zero_centered_fit_preserves_the_calibrated_path():
  for a in np.linspace(-2.0, 2.0, 201):
    expected = 0.89354696875033 * a + 0.0011616830679356145 * a * np.abs(a) + 0.0074382796609604685
    assert dynamics.path_acceleration(a) == expected
    assert dynamics.centered_acceleration(a) == -dynamics.centered_acceleration(-a)


def test_numerical_mirror_with_quantization_and_driver_exclusion():
  # A generated regression case where subtracting a fitted intercept after
  # rounding used to break symmetry at the actuator's allocation boundary.
  def mirror(sign):
    scene = scenarios.Scene(
      speed=27.796828918555697,
      bend=sign * 0.39062655964908527,
      initial=sign * 0.17485909916870934,
      drift=sign * 0.03745538979676784,
      bank=sign * 0.019585153979849283,
      disturbance=sign * 0.029187394214295177,
      response=0.9266352936551867,
      delay=3,
      friction=0.8886483249352408,
      sensor=sign * 0.0061730561911886245,
      block=scenarios.AVOID,
      feedback=0.23698195900404562,
      bias=-sign * 0.0012508145721002173,
      takeover=205,
      quantum=0.01,
      phase=-sign * 0.12832825653447316,
      ripple=True,
    )
    change = scenarios.RoadChange(shape=-1, forecast=-sign * 0.046607544398210646, timing=2.9380557637209836, duration=7.613646864307022)
    return scenarios.drive(scene, n=1000, change=change, bend_exit=True)

  a, b = mirror(1), mirror(-1)
  assert np.any(a[:, scenarios.SUPPORT]) and not np.any(a[205:355, scenarios.SUPPORT])
  same = (scenarios.DISTANCE, scenarios.CLIPPED, scenarios.LIMITED, scenarios.FROZEN, scenarios.BLOCKED, scenarios.WITHDRAW)
  b[:, same] *= -1
  np.testing.assert_array_equal(a, -b)


def test_future_wind_and_near_error_do_not_affect_the_past():
  scene = scenarios.Scene(speed=80 / 3.6, initial=-0.18, bend=-0.36, delay=1, disturbance=-0.02, feedback=0.24)
  cfg = scenarios.RoadChange(shape=-1, forecast=-0.12)
  stats, samples = curves.compare(1, scene, cfg)
  assert stats['different_goal_before'] and stats['shared_ticks'] >= 274
  assert stats['mixed_outside_15_s']
  assert len(samples) == 5
  assert len({round(row['off_integral_m_s'], 6) for row in samples}) > 1
  assert stats['min_gain_outside_15_s'] < 0.0 < stats['max_gain_outside_15_s']
  assert min(row['gain_integral_m_s'] for row in samples) < 0.0


def test_no_changed_motion_in_tightening_curve():
  scene = scenarios.Scene(bend=0.36)
  y = curves.run(scene, scenarios.RoadChange(shape=1, forecast=0.12, wind=0.20))
  np.testing.assert_array_equal(y['original'], y['exit'])


def test_generated_command_is_reproducible_without_log_inputs(tmp_path, monkeypatch):
  scene, change = next(curves.groups())
  monkeypatch.setattr(curves, 'groups', lambda: [(scene, change)])
  for name in ('a', 'b'):
    preview_check.main(['curves', '--out', str(tmp_path / name)])
  for f in ('curves.csv', 'groups.csv', 'audit.json'):
    assert (tmp_path / 'a' / f).read_bytes() == (tmp_path / 'b' / f).read_bytes()
  report = json.loads((tmp_path / 'a' / 'audit.json').read_text())
  assert (report['groups'], report['scenes']) == (1, 5)
  with (tmp_path / 'a' / 'curves.csv').open(newline='') as stream:
    rows = list(csv.DictReader(stream))
  assert len(rows) == 5
  for metric in curves.METRICS:
    for arm in curves.ARMS:
      expected = sum(float(r[arm + '_' + metric]) for r in rows)
      assert report['metrics'][metric]['totals'][arm] == expected
  with pytest.raises(SystemExit):
    preview_check.main(['curves', '--out', str(tmp_path / 'a')])
