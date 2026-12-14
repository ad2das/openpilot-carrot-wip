"""Delayed prediction, input provenance, and independent camera scoring."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import forecast_check as audit, preview, preview_check, return_forecast as forecast
from openpilot.tools.lane_center.experiment.policy import VETOES
from openpilot.tools.lane_center.experiment.preview_eval import recorded_requests
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, preview_trial
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.tests.test_preview import case


@pytest.mark.parametrize('side', [-1, 1])
def test_forecast_credit_needs_three_consistent_images(side):
  c = case(side=side)
  f = c.plans
  value = side * np.full(len(f), 0.18)
  fitted = forecast.estimate(c)._replace(value=value, adjusted=np.ones(len(f), bool))

  def eligible():
    return np.flatnonzero(forecast.return_credit(f, fitted) > 0.0)

  np.testing.assert_array_equal(eligible(), np.arange(2, len(f)))
  fitted.adjusted[:20] = False
  f.veto[30] = 1
  f.zone[40] = 0
  f.cruising[50] = False
  f.error[60] *= -1
  f.predicted[70] = f.error[70]
  f.future[80, 2] = side * 0.19
  value[90] = side * forecast.PERSISTENT
  value[100] *= -1.0
  f.ns[110:] += forecast.MAX_GAP
  credit = forecast.return_credit(f, fitted)
  assert np.all(credit[:22] == 0.0)
  for index in range(30, 110, 10):
    np.testing.assert_array_equal(credit[index : index + 3], 0.0)
    assert credit[index + 3] > 0.0
  np.testing.assert_array_equal(credit[110:112], 0.0)
  assert credit[112] > 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_credit_cannot_create_reverse_or_double_a_request_past_the_peak(side):
  c = case(side=side)
  f = c.plans
  design = preview.BOTH
  f.predicted = side * 0.198
  for gap in np.linspace(-0.02, 0.06, 12):
    for rate in np.linspace(-0.12, 0.15, 10):
      error = side * (0.198 + gap)
      original = preview.demand(design, f[1], error, side * rate)
      for credit in (0.0, 0.001, 0.02, 10.0):
        proposed = preview.demand(design, f[1], error, side * rate, credit)
        assert 0.0 <= -side * original <= -side * proposed <= min(design.peak, 2.0 * abs(original)) + 1e-12
  for bit in range(len(VETOES)):
    f.veto[1] = 1 << bit
    assert preview.demand(design, f[1], side * 0.2, 0.0, 1.0) == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_late_fit_changes_controller_output_but_preserves_the_reference(side):
  c = case(side=side)
  f = c.plans
  f.predicted = side * 0.196
  credit = forecast.return_credit(f, forecast.estimate(c))
  assert np.any(credit > 0.0)
  params = np.zeros((len(f), 3))
  original = preview.agenda(c, params)
  revised = preview.agenda(c, params, credit=credit)
  np.testing.assert_array_equal(original.allowed, revised.allowed)
  np.testing.assert_array_equal(original.urgent, revised.urgent)
  first = np.flatnonzero(credit)[0]
  assert not np.any(credit[:first])
  before, _ = recorded_requests(c, original)
  after, _ = recorded_requests(c, revised)
  np.testing.assert_array_equal(before[c.ticks.frame < first], after[c.ticks.frame < first])
  assert np.any(abs(after) > abs(before))
  a, _ = preview_trial(c, 750, 200, CONDITIONS[0], original)
  b, _ = preview_trial(c, 750, 200, CONDITIONS[0], revised)
  for name in ('target', 'actual', 'outputs', 'requests', 'limited', 'clipped'):
    np.testing.assert_array_equal(getattr(a, name)[:, 0], getattr(b, name)[:, 0])
  assert np.any(a.outputs[:, 1] != b.outputs[:, 1])
  assert np.all(b.delta[b.blocked] == 0)
  assert np.max(abs(b.delta * c.ticks.speed[750:950] ** 2)) <= preview.BOTH.peak + 1e-10


def test_credit_alignment_and_range_are_checked_before_compiled_code():
  c = case()
  n = len(c.plans)
  params = np.zeros((n, 3))
  for value in (np.full(n, np.nan), np.full(n, -0.1), np.zeros(n - 1), np.zeros((n, 1))):
    with pytest.raises(ValueError, match='forecast credit'):
      preview.agenda(c, params, credit=value)
  schedule = preview.agenda(c, params)._replace(credit=np.zeros(n - 1))
  with pytest.raises(ValueError, match='Mismatched'):
    preview_trial(c, 250, 200, CONDITIONS[0], schedule)


def test_delayed_fit_is_local_and_prefix_invariant():
  clock = case()
  f = clock.plans
  original = f.copy()
  full = forecast.estimate(clock)
  starts = np.flatnonzero(full.adjusted)
  assert len(starts) > 20
  first = starts[0]
  assert not full.valid[0]  # No control publication before the first observation.
  assert full.updates[first] == 11
  assert f.ns[first] - full.trained_until[first] == forecast.EMBARGO
  assert np.all((f.ns - full.trained_until)[starts] >= forecast.EMBARGO)
  assert full.value[-1] > f.future[-1, 2]
  np.testing.assert_array_equal(full.value[:first], f.future[:first, 2])
  np.testing.assert_array_equal(f, original)
  for cut in (first, first + 1, len(f) - 18):
    ticks = clock.ticks[clock.ticks.ns <= f.ns[cut - 1]].view(np.recarray)
    chunk = forecast.estimate(clock._replace(ticks=ticks, plans=f[:cut]))
    for shorter, longer in zip(chunk, full, strict=True):
      np.testing.assert_array_equal(shorter, longer[:cut])


def test_each_fit_has_a_two_second_embargo():
  clock = case()
  f = clock.plans
  i = 170
  first = forecast.estimate(clock)
  assert first.adjusted[i]
  # Outcome changes in the last two seconds must not alter this forecast.
  modified = (f.ns > f.ns[i] - forecast.EMBARGO) & (f.ns < f.ns[i])
  f.error[modified] = -0.30
  f.future[modified] = -0.21
  second = forecast.estimate(clock)
  assert first.value[i] == second.value[i]
  assert first.trained_until[i] == second.trained_until[i]
  assert np.any(first.value[i + 50 :] != second.value[i + 50 :])


def test_reflection_and_bounded_outliers():
  c = case()
  f = c.plans
  f.error[:] = 0.34
  f.future[:, 2] = -0.20
  c.ticks.roll = -0.1
  a = forecast.estimate(c)
  assert np.max(abs(a.value - f.future[:, 2])) == pytest.approx(forecast.MAX_CORRECTION)
  for name in ('error', 'nominal', 'trim', 'future'):
    f[name] *= -1
  c.ticks.roll *= -1
  b = forecast.estimate(c)
  np.testing.assert_array_equal(a.value, -b.value)
  np.testing.assert_array_equal(a.adjusted, b.adjusted)


def test_late_publication_and_missing_history():
  c = case()
  f = c.plans
  ns = f.ns[119]
  # A poll can precede this model while the control is still unpublished.
  j = c.ticks.ns.searchsorted(ns)
  c.ticks.time[j] = ns - MS
  a, x = forecast.predictors(c)
  assert a[119] and c.ticks.ns[j] > ns
  c.ticks.roll[j] = np.nan
  np.testing.assert_array_equal(forecast.predictors(c)[1][119], x[119])
  c.ticks.roll[j - 1] = np.nan
  assert not forecast.predictors(c)[0][119]
  c.ticks.ok[j - 1] = False
  c.ticks.roll[j - 1] = 0.0
  assert not forecast.predictors(c)[0][119]
  f.ns[120] = f.ns[119]
  with pytest.raises(ValueError, match='increasing'):
    forecast.estimate(c)


@pytest.mark.parametrize('bit', range(len(VETOES)))
def test_training_window_excludes_interventions(bit):
  c = case()
  c.plans.veto[51] = 1 << bit
  result = forecast.estimate(c)
  crossing = [(i, j) for i, j in forecast.pairs(c.plans.ns, result.valid) if i <= 51 <= j]
  assert bool(crossing) == (VETOES[bit] == 'forecast')
  assert bool(result.valid[51]) == bool(crossing)
  # Eligibility for learning never changes the original veto.
  assert c.plans.veto[51] == 1 << bit


def test_gap_invalidity_and_expired_calibration():
  c = case(count=4000)
  f = c.plans
  f.veto[200:740] = 1
  report = forecast.estimate(c)
  assert report.adjusted[175]
  assert report.valid[740] and not report.adjusted[740]
  assert report.value[740] == f.future[740, 2]
  t = f.ns.copy()
  t[63:] += NS
  pairs = list(forecast.pairs(t, np.ones(len(f), bool)))
  assert pairs and not any(start < 63 <= end for start, end in pairs)
  assert all(forecast.HORIZON <= t[end] - t[start] <= forecast.HORIZON + forecast.MAX_GAP for start, end in pairs)
  assert np.all(np.diff([t[end] for _, end in pairs]) >= forecast.UPDATE)


def test_score_uses_matching_endpoints_and_fallback(tmp_path):
  c = case()
  f = c.plans
  result = forecast.estimate(c)
  ids = np.arange(len(f), dtype=np.uint32)
  ids[70:] += 1
  eligible = np.ones(len(f), bool)
  eligible[120] = False
  labels = f.error.copy()
  labels[140] = np.nan
  dest = tmp_path / 'test'
  rows = audit.score(f, result, ids, eligible, labels, dest)
  assert rows[0]['frames'] == rows[1]['frames'] > rows[0]['calibration_available'] > 0
  assert rows[0]['mae_m'] > rows[1]['mae_m']
  assert rows[1]['hits'] > rows[0]['hits']
  with np.load(dest / 'matches.npz') as d:
    u, v = d['index'], d['target_index']
    np.testing.assert_array_equal(v, u + 30)
    assert not ((u < 70) & (v >= 70)).any()
    assert 120 not in v and 140 not in v
    np.testing.assert_array_equal(d['observation_m'], labels[v])
    np.testing.assert_array_equal(d['calibrated_m'], result.value[u])
  with pytest.raises(FileExistsError):
    audit.score(f, result, ids, eligible, labels, dest)
  with pytest.raises(ValueError, match='No matched'):
    audit.score(f, result, ids, ~np.ones(len(f), bool), labels, tmp_path / 'empty')
  result.trained_until[result.adjusted] = f.ns[-1]
  with pytest.raises(ValueError, match='comparison window'):
    audit.score(f, result, ids, eligible, labels, tmp_path / 'invalid')


def test_score_does_not_mistake_a_reversal_for_recovery():
  m = audit.summarize(np.array([0.18, -0.20, -0.19, -0.09]), np.array([0.18, 0.17, -0.11, -0.21]), np.array([1.0, -1.0, -1.0, -1.0]))
  assert (m['actual_over_15'], m['hits'], m['misses'], m['false_alarms'], m['opposite_over_5']) == (2, 1, 1, 2, 1)


def test_command_uses_original_source_and_never_replaces_results(tmp_path, monkeypatch):
  from openpilot.tools.lane_center.experiment import samples

  c = case()
  f = c.plans
  model = SimpleNamespace(frame=np.arange(len(f)), valid=np.ones(len(f), bool), segment=np.zeros(len(f), dtype=int))
  recording = SimpleNamespace(segments=1, revisions=['abc'], ended=True)
  kind = type('Recording', (dict,), vars(recording))
  local = SimpleNamespace(recording=kind(modelV2=model))
  ob = SimpleNamespace(ns=f.ns, raw=f.error, geometry_ok=model.valid, eligible=model.valid, flags={'discontinuity': ~model.valid})

  def read(root, route, last):
    assert root == tmp_path and route == 'drive' and last == 0
    return local

  monkeypatch.setattr(samples, 'read_route', read)
  monkeypatch.setattr(audit, 'observe', lambda r: ob)
  monkeypatch.setattr(audit, 'replay', lambda r, o: None)
  monkeypatch.setattr(audit, 'tracking', lambda r, o: None)
  monkeypatch.setattr(audit, 'prepare', lambda *args: c)
  dest = tmp_path / 'forecast'
  args = ['forecast', str(tmp_path), 'drive', '--last', '0', '--out', str(dest)]
  preview_check.main(args)
  report = json.loads((dest / 'audit.json').read_text(encoding='utf-8'))
  assert report['complete'] and report['updates'] > 10
  assert report['matched'] > 0 and report['embargo_ms'] == 2050
  with pytest.raises(SystemExit):
    preview_check.main(args)
