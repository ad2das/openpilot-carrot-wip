"""Earlier image poses must not move decisions or labels earlier in the replay."""

from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import bench, exposure, frame_time, preview, preview_eval
from openpilot.tools.lane_center.experiment.samples import capture
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, STEP
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.tests.test_experiment_route import stream
from openpilot.tools.lane_center.tests.test_preview import case, run, schedule


def test_native_timestamps_survive_reordering_and_bad_geometry():
  messages = list(stream(False))
  indexes = [i for i, e in enumerate(messages) if e.which() == 'modelV2']
  for i in indexes:
    m = messages[i]
    m.modelV2.timestampEof = m.logMonoTime - 33 * MS - 1
  a, b = indexes[10:12]
  messages[a].modelV2.position.y = []
  messages[b], messages[a] = messages[a], messages[b]
  model = capture([(0, messages)]).recording['modelV2']
  assert np.isnan(model.geom[10]).all()
  np.testing.assert_array_equal(model.eof, model.ns - 33 * MS - 1)
  assert frame_time.audit(model)['median_ms'] == pytest.approx(33.000001)


@pytest.mark.parametrize('kind', ('missing', 'future', 'repeated', 'backwards', 'negative'))
def test_partial_or_invalid_eof_is_never_silently_substituted(kind):
  f = case().plans
  np.testing.assert_array_equal(frame_time.poses(f), f.ns)
  assert 'no EOF' in frame_time.audit(f)['pose_source']
  f.eof = f.ns - 30 * MS
  f.eof[7] = {'missing': 0, 'future': f.ns[7] + 1, 'repeated': f.eof[6], 'backwards': f.eof[6] - 1, 'negative': -1}[kind]
  with pytest.raises(ValueError, match='camera timestamps'):
    frame_time.poses(f)


def test_no_late_motion_in_current_or_previous_observation():
  f = case().plans
  f.eof = f.ns - 32 * MS
  # The previous of the two samples was exposed just before the fork.
  t0 = f.ns[10] - 30 * MS
  assert f.eof[10] < t0 < f.ns[10]
  displacement = np.zeros(81)
  displacement[3] = 0.40
  displacement[44] = -0.02
  displacement[45:] = 1.2
  error, velocity, _ = preview.observation(f, 19, t0, displacement, STEP)
  assert error == pytest.approx(f.error[19] - 0.02)
  assert velocity == pytest.approx(f.velocity[19] - 0.02 / 0.45)
  err, rate, _ = preview.observation(f, 10, t0, displacement, STEP)
  assert (err, rate) == (f.error[10], f.velocity[10])


def test_comparison_rejects_two_camera_histories():
  a, b = case(), case()
  a.plans.eof = a.plans.ns - 31 * MS
  b.plans.eof = b.plans.ns - 32 * MS
  labels = SimpleNamespace(ns=a.plans.ns)
  with pytest.raises(ValueError, match='same camera'):
    preview_eval.compare([a, b], [schedule(a), schedule(b)], None, labels, None, None, {})


def test_camera_time_keeps_visibility_and_synthetic_parity():
  c = case()
  before, _ = run(c)
  allowed = schedule(c).allowed
  c.plans.eof = c.plans.ns
  same, _ = run(c)
  for key in ('delta', 'requests', 'outputs', 'integral', 'lateral'):
    np.testing.assert_array_equal(getattr(before, key), getattr(same, key))
  c.plans.eof -= 40 * MS
  np.testing.assert_array_equal(schedule(c).allowed, allowed)
  # Early exposure cannot authorize reading the still-unpublished image.
  c.ticks.frame[115] += 1
  c.plans.eof[c.ticks.frame[115]] -= 10 * MS
  assert c.plans.eof[c.ticks.frame[115]] < c.ticks.time[115] < c.plans.ns[c.ticks.frame[115]]
  with pytest.raises(ValueError, match='Camera sample after decision'):
    run(c)


def test_both_endpoint_scorers_use_pose_at_eof():
  c = case()
  f = c.plans
  f.eof = f.ns - 32 * MS
  start, last = 115, 62
  delta, _ = run(c, start=start)
  opening = c.ticks.time[start]
  earlier = delta.lateral[(f.eof[last] - opening) // STEP]
  assert abs(earlier - delta.lateral[(f.ns[last] - opening) // STEP]) > 1e-6
  mask = np.zeros(len(f), bool)
  labels = preview_eval.Labels(f.ns, np.full(len(f), 0.2), mask, mask, mask, mask)
  rows = np.zeros(1, dtype=preview_eval.FIELDS).view(np.recarray)
  preview_eval.simulate(c, np.array([start]), np.array([200]), CONDITIONS[0], schedule(c), labels, f.ns[[last]], rows)
  assert rows.delta[0] == earlier
  score = np.zeros(1, dtype=bench.RESULT)
  obs = SimpleNamespace(ns=f.ns, flags={'uncertain_lines': mask})
  bench.measure(score[0], c, start, delta, obs, labels.error, last)
  assert score['delta_m'][0] == earlier


def test_preserve_published_hold_durations_sample_earlier_pose():
  ns = NS + np.arange(5) * 50 * MS
  opening = NS + 35 * MS
  eof = ns - 30 * MS
  # First covered publication is after the fork but its exposure was before.
  y = np.full(len(ns), 0.17)
  displacement = np.zeros(exposure.STEPS + 1)
  displacement[1] = 0.5
  displacement[3] = -0.04
  span, score = exposure.integrate(ns, y, ns[1], ns[3], opening, displacement, eof)
  assert span == 100 * MS
  np.testing.assert_allclose(score, [1.0, 0.0, 20.0, 50.0, 0.0, 0.0], atol=1e-10)
  with pytest.raises(ValueError, match='timestamp'):
    exposure.integrate(ns, y, ns[1], ns[3], opening, displacement, eof[:-1])
  with pytest.raises(ValueError, match='timestamp'):
    exposure.integrate(ns, y, ns[1], ns[3], opening, displacement, ns + 1)
