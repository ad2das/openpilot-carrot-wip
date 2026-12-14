"""Offline cross-drive steering-response identification and timing checks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import motion as m
from openpilot.tools.lane_center.experiment import motion_check as mc
from openpilot.tools.lane_center.experiment import preview_check, trial
from openpilot.tools.lane_center.experiment.bench import stock_checks
from openpilot.tools.lane_center.tests.test_preview import case, schedule


def response(weights=None):
  if weights is None:
    weights = [0.0, 0.0, 0.15, 0.16, 0.1, 0.1, 0.12, 0.2, 0.17]
  return m.Motion(np.zeros(m.STEPS), np.array(weights))


def observations(clock):
  n = len(clock.plans)
  return SimpleNamespace(eligible=np.ones(n, dtype=bool), kph=np.full(n, 108.0), zone=np.full(n, 'straight'), dt=np.full(n, 0.05))


@pytest.mark.parametrize('count', [1, 4, 9])
def test_gain_fit_satisfies_optimality_conditions(count):
  rng = np.random.default_rng(250)
  for scale in (0.0, 0.01, 10.0):
    x = rng.normal(size=(count, count))
    gram = x.T @ x + 0.003 * np.eye(count)
    rhs = scale * rng.normal(size=count)
    weights = m._simplex(gram, rhs)
    assert np.all(weights >= 0) and weights.sum() <= m.MAX_GAIN + 1e-10
    gradient = gram @ weights - rhs
    # Every feasible direction, including one towards the zero vector,
    # has nonnegative first derivative at a convex minimum.
    assert gradient @ (-weights) >= -1e-9
    assert np.all((m.MAX_GAIN * np.eye(count) - weights) @ gradient >= -1e-9)


def test_constrained_fit_recovers_known_delayed_sign_and_caps_gain():
  rng = np.random.default_rng(42)
  design = rng.normal(size=(180, 5))
  effort = rng.normal(size=(len(design), m.STEPS))
  coeff = rng.normal(scale=0.03, size=(5, 3))
  known = m.Fit(coeff, response().weights)
  data = m.Training(design, effort, np.zeros_like(effort))
  target = m.predict(known, data.history, data.effort)
  fitted = m.fit(data._replace(observed=target))
  np.testing.assert_allclose(fitted.weights, known.weights, atol=0.003)
  np.testing.assert_allclose(m.predict(fitted, data.history, data.effort), target, atol=0.01)
  assert abs(m.fit(data._replace(observed=target * 4)).weights.sum() - m.MAX_GAIN) < 1e-9
  target[:, 3] = np.nan
  with pytest.raises(ValueError, match='Invalid reference'):
    m.fit(data._replace(observed=target))
  with pytest.raises(ValueError, match='nonempty'):
    m.fit(data._replace(effort=effort[:, :-1]))


@pytest.mark.parametrize('at', [0, 9, 49, 199])
def test_batched_prediction_matches_single_arm_and_has_no_instant_response(at):
  impulse = np.zeros(m.STEPS)
  impulse[at] = 1.0
  model = m.Fit(np.zeros((1, 3)), response().weights)
  data = m.Training(np.zeros((1, 1)), impulse[None, :], np.full((1, m.STEPS), np.nan))
  y = m.predict(model, data.history, data.effort)[0]
  prefix = np.zeros(m.STEPS + 1)
  carry = np.zeros(m.STEPS)
  stepwise = [m.update(carry, model.weights, prefix, k + 1, u) for k, u in enumerate(impulse)]
  np.testing.assert_allclose(stepwise, y, atol=1e-14)
  np.testing.assert_array_equal(y[: at + 1], 0)
  expected = np.repeat(model.weights / m.WIDTHS, m.WIDTHS)
  np.testing.assert_allclose(y[at + 1 :], expected[: m.STEPS - at - 1], atol=1e-14)
  np.testing.assert_allclose(m.predict(model, data.history, -data.effort), -y[None, :], atol=1e-14)


def test_context_uses_the_last_delivered_output_and_never_crosses_cuts():
  c = case(count=340)
  index = np.array([48, 50, 60, 115])
  c.outputs.torque[115] = 0.2
  prior = m.context(c, index)
  assert prior.valid.tolist() == [False, True, True, True]
  assert prior.initial[-1] == pytest.approx(-0.52)
  c.outputs.torque[116:] = np.nan
  c.ticks.actual[116:] = np.nan
  c.ticks.driver[116:] = 1000
  later = m.context(c, index)
  for a, b in zip(later, prior, strict=True):
    np.testing.assert_array_equal(a, b)
  c.outputs.ok[99] = False
  assert m.context(c, index).valid.tolist() == [False, True, True, False]
  c.outputs.ok[99] = True
  c.ticks.ok[80] = False
  assert not m.context(c, index).valid[-1]
  with pytest.raises(ValueError, match='Invalid motion history'):
    m.observed(c, index, prior)


def test_reference_labels_are_separate_from_input_and_broken_windows_are_rejected():
  c = case(count=340)
  ix = np.array([115])
  p = m.context(c, ix)
  c.ticks.actual[120] = 0.08
  c.outputs.torque[121] = -0.2
  a = m.observed(c, ix, p)
  assert a.observed[0, 4] == pytest.approx(0.08)
  assert a.effort[0, 5] == pytest.approx(0.52)
  c.ticks.actual[120] = -0.08
  b = m.observed(c, ix, p)
  np.testing.assert_array_equal(a.effort, b.effort)
  np.testing.assert_array_equal(a.history, b.history)
  assert b.observed[0, 4] == pytest.approx(-0.08)
  c.outputs.ok[120] = False
  with pytest.raises(ValueError, match='Discontinuity'):
    m.observed(c, ix, p)
  ix = np.array([199])
  with pytest.raises(ValueError, match='Truncated'):
    m.observed(c, ix, m.context(c, ix))
  c.outputs.ns[120] = c.outputs.ns[119]
  with pytest.raises(ValueError, match='Unordered'):
    m.context(c, ix)
  with pytest.raises(ValueError, match='Missing'):
    m.context(c, np.array([-1]))


@pytest.mark.parametrize('disturbance', [True, False])
def test_paired_timing_uses_independent_arms_and_delayed_outputs(disturbance):
  c = case(count=350)
  s = schedule(c)
  a, trace = trial.motion_trial(c, 115, s, response(), disturbance)
  record = np.zeros(1, dtype=mc.DETAILS).view(np.recarray)
  mc.trace_response(c, 115, a, trace, s.urgent, record[0])
  first = record.first_ns[0]
  assert 0 < first[0] <= first[1] < first[2] < first[3] <= first[4]
  assert first[3] - first[2] >= 10 * m.GRID
  assert record.peak[0, 0] == 0 and record.peak[0, -1] > 0
  assert a.lateral[-1] < 0
  assert np.all(a.actual[:, 0] == 0)
  off, _ = trial.motion_trial(c, 115, s._replace(allowed=np.zeros_like(s.allowed)), response(), disturbance)
  stock_checks(off)
  np.testing.assert_array_equal(a.outputs[:, 0], off.outputs[:, 0])
  stalled, _ = trial.motion_trial(c, 115, s, response(np.zeros(9)), disturbance)
  assert np.any(stalled.outputs[:, 0] != stalled.outputs[:, 1])
  assert not np.any(stalled.lateral)


@pytest.mark.parametrize('weights', [np.ones(9), -np.ones(9), np.full(9, np.nan), np.zeros(8)])
def test_invalid_sensitivity_is_rejected(weights):
  c = case(count=340)
  with pytest.raises(ValueError):
    trial.motion_trial(c, 115, schedule(c), response(weights), False)


def test_no_candidates_or_missing_history_are_reported_distinctly():
  c = case(count=360)
  s = schedule(c)
  models = [m.Fit(np.zeros((52, 3)), response().weights)] * 2
  idx, results, missing = mc.paired([c, c], [s, s], models, np.array([10, 120]))
  assert idx.tolist() == [120] and missing.tolist() == [10]
  assert mc.summarize(results)[-1]['delivery_all'] == 1
  disabled = s._replace(allowed=np.zeros_like(s.allowed))
  idx, results, missing = mc.paired([c, c], [disabled, disabled], models, np.array([10, 120]))
  assert len(idx) == len(missing) == 0
  assert mc.summarize(results)[-1]['peak_mm'] == 0


def route_file(root, name):
  part = root / (name + '--0')
  part.mkdir()
  (part / 'rlog.zst').write_text(name)


def test_reject_duplicate_drives_even_when_referenced_by_short_name(tmp_path):
  for name in ('00000010--a', '00000011--b', '00000012--c'):
    route_file(tmp_path, name)
  with pytest.raises(ValueError, match='independent reference'):
    mc.analyze(tmp_path, '10', 0, [('11', '0')], tmp_path / 'one')
  for name in ('00000010--a', '11'):
    with pytest.raises(ValueError, match='Duplicate'):
      mc.analyze(tmp_path, '10', 0, [('00000011--b', '0'), (name, '0')], tmp_path / 'two')
  (tmp_path / '00000012--c--0' / 'rlog.zst').write_text('00000010--a')
  with pytest.raises(ValueError, match='Duplicate'):
    mc.analyze(tmp_path, '10', 0, [('11', '0'), ('12', '0')], tmp_path / 'copy')


def test_motion_cli_separates_the_two_training_drives(tmp_path, monkeypatch):
  calls = []
  c = case(count=280)
  s = schedule(c)
  obs = observations(c)
  obs.flags = dict.fromkeys(('avoid', 'blind', 'lane_change', 'blinker', 'near_lead', 'steer_fault', 'inactive', 'missing_input', 'driver', 'column'), s.urgent)

  def read(root, name, stop):
    calls.append(name)
    assert root == tmp_path and stop == 0
    return SimpleNamespace(recording=Recording())

  class Recording:
    segments = [0]
    revisions = ['test']
    ended = False

    def __getitem__(self, key):
      assert key == 'modelV2'
      return SimpleNamespace(geom=None)

  monkeypatch.setattr(mc, 'read_route', read)
  monkeypatch.setattr(mc, 'clocks_for', lambda x: (obs, [c, c]))
  monkeypatch.setattr(mc.preview, 'lookahead', lambda *_: np.zeros((len(c.plans), 3)))
  for name in ('00000010--a', '00000011--b', '00000012--c'):
    route_file(tmp_path, name)
  dest = tmp_path / 'out'
  preview_check.main(['motion', str(tmp_path), '10', '--last', '0', '--reference', '11', '0', '--reference', '12', '0', '--anchor-history', '--out', str(dest)])
  assert calls == ['11', '12', '10']
  meta = json.loads((dest / 'audit.json').read_text())
  assert meta['reference_starts'] == [1, 1]
  assert meta['anchor_history'] and not meta['forecast_return']
  assert meta['total'] == meta['compared'] + meta['unreachable'] + meta['missing_history']
  assert meta['flags']['direct_contact'] == 0
  with np.load(dest / 'timing.npz', allow_pickle=False) as z:
    assert z['results'].shape == (meta['compared'], 2, 2)
    assert not z['results']['peak'].any()
  with np.load(dest / 'fidelity.npz', allow_pickle=False) as z:
    assert z['index'].tolist() == [62]
    assert np.all(z['first'] == 0)
