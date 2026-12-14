"""Causal carry-in of a possible stationary position for the PC replay."""

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import preview
from openpilot.tools.lane_center.experiment.bench import stock_checks
from openpilot.tools.lane_center.experiment.preview_eval import compare, recorded, recorded_requests
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, preview_trial
from openpilot.tools.lane_center.tests.test_preview import case, schedule


def continued(clock, credit=None):
  return preview.agenda(clock, np.zeros((len(clock.plans), 3)), anchor_history=True, credit=credit)


def run(clock, options):
  return preview_trial(clock, 200, 200, CONDITIONS[0], options)[0]


@pytest.mark.parametrize('side', [-1, 1])
def test_carry_in_only_withholds_and_preserves_the_other_arm(side):
  clock = case(side, count=500)
  clock.ticks.actual[:35] = side * 0.64
  fresh, past = schedule(clock), continued(clock)
  assert not len(fresh.anchors)
  assert np.isnan(past.anchors[0])
  np.testing.assert_array_equal(past.anchors[1:], side * 0.64)
  np.testing.assert_array_equal(past.allowed, fresh.allowed)
  assert past.allowed[200:400].all()
  assert preview.prior_recovery(clock.ticks, 200) == 0
  a, b = run(clock, fresh), run(clock, past)
  assert np.any(a.delta * side < 0)
  stock_checks(b)
  for key in ('target', 'actual', 'outputs', 'requests', 'limited', 'clipped'):
    np.testing.assert_array_equal(getattr(a, key)[:, 0], getattr(b, key)[:, 0])
  for options in fresh, past:
    assert not recorded_requests(clock, options)[0].any()


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('delivery', [200, 201, 202])
def test_live_observations_can_release_the_veto_but_later_logged_outputs_cannot(side, delivery):
  clock = case(side, count=500)
  clock.ticks.actual[:35] = side * 0.64
  # A delivery from before the fork can still arrive at 201. From 202
  # onward the simulator replaces deliveries using its own commands.
  clock.outputs.torque[delivery] = side * 0.10
  options = continued(clock)
  assert options.anchors[delivery] == side * 0.64
  assert np.isnan(options.anchors[delivery + 1 :]).all()
  result = run(clock, options)
  assert bool(np.any(result.delta)) == (delivery < 202)
  # Keep the carry-in sample and destroy every other precomputed value.
  fake = np.full_like(options.anchors, side * 0.64 if delivery < 202 else np.nan)
  fake[200] = options.anchors[200]
  other = run(clock, options._replace(anchors=fake))
  for key in ('delta', 'target', 'lateral', 'requests', 'actual', 'outputs'):
    np.testing.assert_array_equal(getattr(result, key), getattr(other, key))


@pytest.mark.parametrize('field,bad', [('ok', False), ('frame', -1), ('output', -1)])
def test_gap_starts_a_fresh_observation_pair(field, bad):
  clock = case(count=500)
  clock.ticks.actual[:35] = 0.64
  clock.ticks[field][100] = bad
  clock.ticks.actual[101] = -0.65
  observed = preview.recorded_anchors(clock)
  assert observed[99] == 0.64
  assert np.isnan(observed[100:102]).all()
  np.testing.assert_array_equal(observed[102:], -0.65)


@pytest.mark.parametrize('side', [-1, 1])
def test_recorded_comparison_counts_changed_ticks_and_frames_only(side):
  clock = case(side, count=500)
  clock.plans.predicted = side * 0.196
  options = continued(clock, np.full(len(clock.plans), 0.004))
  before, _ = recorded_requests(clock, schedule(clock))
  after, _ = recorded_requests(clock, options)
  difference = abs(after - before)
  changed = difference > 1e-12
  assert changed.any()
  report, frames = recorded(clock, options, compare_forecast=True)
  assert report['forecast_difference'] == {
    'ticks': int(changed.sum()),
    'frames': len(np.unique(clock.ticks.frame[changed])),
    'peak': float(difference.max()),
  }
  old, counts = recorded(clock, options)
  del report['forecast_difference']
  assert old == report
  np.testing.assert_array_equal(counts, frames)
  clock.ticks.actual[:35] = side * 0.64
  report, _ = recorded(clock, continued(clock, options.credit), compare_forecast=True)
  assert report['forecast_difference'] == {'ticks': 0, 'frames': 0, 'peak': 0.0}


def test_all_clocks_need_matching_histories():
  clock = case(count=500)
  options = continued(clock)
  broken = options._replace(anchors=options.anchors[:-1])
  with pytest.raises(ValueError, match='Mismatched anchor history'):
    run(clock, broken)
  for other in schedule(clock), broken:
    with pytest.raises(ValueError, match='matching anchor histories'):
      compare([clock, clock], [options, other], None, None, None, None, {})
