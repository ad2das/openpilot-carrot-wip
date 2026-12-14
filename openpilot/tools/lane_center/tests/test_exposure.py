"""Test overlap duration, event denominators and the independent paired simulator."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import exposure as ex
from openpilot.tools.lane_center.experiment.preview_eval import possible
from openpilot.tools.lane_center.experiment.trial import preview_trial
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.tests.test_preview import case, schedule


def inputs():
  c = case()
  s = schedule(c)
  times = np.arange(10 * NS, 17 * NS, 50 * MS, dtype=np.int64)
  labels = SimpleNamespace(ns=times, error=np.full(len(times), 0.185))
  event = {'start_ns': 11 * NS, 'end_ns': 14 * NS, 'first_frame': 20, 'band': '100+', 'zone': 'straight', 'side': 'R'}
  index = np.array([105, 115, 290, 355, 400, 450], dtype=np.int64)
  return c, s, labels, event, index, possible(c, s, index)


@pytest.mark.parametrize('sign', (-1, 1))
def test_edge_frames_and_direction(sign):
  # Three 50 ms holds. The score contains the last 10 ms of the first
  # and the first 30 ms of the last. A delivery after 130 ms is irrelevant.
  ns = np.arange(4, dtype=np.int64) * 50 * MS
  observed = np.array([0.2, 0.21, 0.16, 0.26]) * sign
  motion = np.zeros(ex.STEPS + 1)
  motion[5:10] = -0.02 * sign
  motion[10:14] = -0.04 * sign
  motion[14:] = 1.0
  span, x = ex.integrate(ns, observed, 40 * MS, 130 * MS, 0, motion)
  assert span == 90 * MS
  # At 100 ms only the first cm of the 4 cm motion is beyond 15 cm.
  np.testing.assert_allclose(x, [1.3, 10, 2200 / 90, 30, 0, 0], atol=1e-10)


def test_no_shift_before_fork_and_no_weight_for_gaps():
  ns = np.array([0, 50, 150, 200, 250, 300]) * MS
  y = np.array([0.20, 0.22, np.nan, 0.16, 0.23, 0.24])
  motion = np.full(ex.STEPS + 1, -0.05)
  motion[0] = 0.0
  dt, result = ex.integrate(ns, y, 5 * MS, 240 * MS, 20 * MS, motion)
  assert dt == 70 * MS
  np.testing.assert_allclose(result, [0.4, 0, 2000 / 70, 40, 0, 0], atol=1e-10)


def test_overshoot_is_not_recovery():
  ns = np.arange(4) * 50 * MS
  shift = np.zeros(ex.STEPS + 1)
  shift[5:10] = -0.55
  shift[10:] = 0.12
  _, v = ex.integrate(ns, np.full(4, 0.2), 0, ns[-1], 0, shift)
  assert v[0] < 0 and v[1] < 0 and v[2] < 0
  np.testing.assert_allclose(v[3:], [0.0, 100.0, 50.0])


def test_valid_exposure_stops_at_two_seconds_even_if_event_continues():
  ns = np.arange(80) * 50 * MS
  duration, score = ex.integrate(ns, np.full(80, 0.2), 1950 * MS, 3010 * MS, 0, np.zeros(ex.STEPS + 1))
  assert duration == 50 * MS
  assert not score.any()
  assert ex.integrate(ns, np.zeros(80), 2 * NS, 3 * NS, 0, np.zeros(ex.STEPS + 1))[0] == 0


def test_bad_inputs_fail():
  ns = np.arange(4) * 50 * MS
  with pytest.raises(ValueError):
    ex.integrate(ns, np.zeros(3), 0, NS, 0, np.zeros(ex.STEPS + 1))
  with pytest.raises(ValueError):
    ex.integrate(ns, np.zeros(4), 0, NS, 0, np.zeros(3))
  with pytest.raises(ValueError, match='Nonfinite'):
    ex.integrate(ns, np.zeros(4), 0, NS, 0, np.full(ex.STEPS + 1, np.nan))


def test_worst_per_measure_and_valid_zero():
  a = np.array([[1, 2, 3, 4, 0, 1]], dtype=float)
  b = np.array([[2, 0, 4, -5, 1, 0]], dtype=float)
  np.testing.assert_array_equal(ex.worst(a, b), [[1, 0, 3, -5, 1, 1]])
  with pytest.raises(ValueError):
    ex.worst(a[:, :4], b)
  _, _, _, event, _, _ = inputs()
  durations = np.array([NS - 1, NS, 0])
  scores = np.vstack([a, np.zeros(6), np.full(6, np.nan)])
  summary = ex.summarize(event, '1s', durations, scores, 0)
  assert summary['scored'] == 1 and summary['peak_mm_median'] == 0.0
  assert ex.summarize(event, 'any', durations, scores, 0)['peak_mm_median'] == 1.0


def test_variants_are_scored_individually_and_untouched_signals_remain_identical():
  c, s, labs, event, ix, mask = inputs()
  saved = [a.copy() for a in c]
  span, values = ex.score_clock(c, s, ix, mask, labs.ns, labs.error, event['start_ns'], event['end_ns'])
  assert span[1] == 2 * NS and span[-1] == 0
  assert len(ex.CASES) == 8
  expected = []
  for condition, plant in ex.CASES:
    pair, _ = preview_trial(c, ix[1], ex.STEPS, condition, s, ex.STEPS, plant)
    _, score = ex.integrate(labs.ns, labs.error, event['start_ns'], event['end_ns'], c.ticks.time[ix[1]], pair.lateral)
    expected.append(score)
  np.testing.assert_allclose(values[1], np.r_[np.min(expected, axis=0)[:4], np.max(expected, axis=0)[4:]])
  assert values[1, 0] > 0
  assert not values[-1].any()
  for source, snapshot in zip(c, saved, strict=True):
    assert source.tobytes() == snapshot.tobytes()


@pytest.mark.parametrize('observed', (False, True))
def test_unavailable_does_not_count_as_unchanged(tmp_path, observed):
  c, s, labs, event, ix, mask = inputs()
  if not observed:
    labs.error[:] = np.nan
  # One branch has no admitted start. This must count as zero improvement
  # even if the other branch improves under all plant assumptions.
  closed = s._replace(allowed=np.zeros_like(s.allowed))
  report = ex.evaluate((c, c), (s, closed), [event], labs, ix, [mask, possible(c, closed, ix)], tmp_path)
  assert report['any']['scored_events'] == int(observed)
  assert report['1s']['start_event_pairs'] == (3 if observed else 0)
  with (tmp_path / 'exposure.csv').open(encoding='utf-8') as stream:
    records = list(csv.DictReader(stream))
    assert len(records) == 2
    assert records[1]['excess_15_mm_s_median'] == ('0.0' if observed else '')
  with np.load(tmp_path / 'exposure.npz') as data:
    np.testing.assert_array_equal(data['index'], ix[:4])
    assert data['scores'].shape == (4, 6)
    if observed:
      assert np.all(data['scores'][:, 0] == 0)
    else:
      assert np.isnan(data['scores']).all()


def test_no_episodes_and_inconsistent_inputs(tmp_path):
  c, s, labels, event, ix, mask = inputs()
  report = ex.evaluate([c] * 2, [s] * 2, [], labels, ix, [mask] * 2, tmp_path)
  assert report['1s']['observed_events'] == 0
  with np.load(tmp_path / 'exposure.npz') as records:
    assert records['scores'].shape == (0, len(ex.FIELDS))
  with pytest.raises(ValueError, match='timing'):
    ex.evaluate([c], [s], [event], labels, ix, [mask], tmp_path)
  with pytest.raises(ValueError, match='starts'):
    ex.evaluate([c] * 2, [s] * 2, [event], labels, ix[::-1], [mask] * 2, tmp_path)
  with pytest.raises(ValueError, match='bounds'):
    ex.evaluate([c] * 2, [s] * 2, [dict(event, end_ns=18 * NS)], labels, ix, [mask] * 2, tmp_path)


def test_event_intersection_respects_both_control_clocks(tmp_path):
  c, s, labels, event, _, _ = inputs()
  closed = s._replace(allowed=np.zeros_like(s.allowed))
  later = c._replace(ticks=c.ticks.copy())
  later.ticks.time += 8 * MS
  # The last start precedes the end by 7 ms on only one clock.
  ix = np.array([115, 299, 399])
  masks = [possible(t, closed, ix) for t in (c, later)]
  report = ex.evaluate([c, later], [closed, closed], [event], labels, ix, masks, tmp_path)
  with np.load(tmp_path / 'exposure.npz') as d:
    np.testing.assert_array_equal(d['index'], ix[:-1])
    np.testing.assert_array_equal(d['overlap_ns'][1], [1007 * MS, 999 * MS])
    assert not d['scores'].any()
  with (tmp_path / 'exposure.csv').open(encoding='utf-8') as stream:
    assert next(csv.DictReader(stream))['clock_mismatch'] == '1'
  assert report['any']['start_event_pairs'] == 2
  assert report['1s']['start_event_pairs'] == 1


def test_exact_hold_boundary_and_mid_frame_motion():
  ns = np.array([0, 85, 171, 216]) * MS
  error = np.full(4, -0.27)
  displacement = np.zeros(ex.STEPS + 1)
  # No interpolation from a later frame or simulation step.
  displacement[17:] = 0.02
  displacement[18:] = 0.25
  duration, measure = ex.integrate(ns, error, 0, ns[-1], 0, displacement)
  assert duration == 130 * MS
  np.testing.assert_allclose(measure, [0.9, 0.0, 900 / 130, 0.0, 0.0, 0.0])


def test_no_valid_start_in_an_observed_event(tmp_path):
  c, s, labels, event, _, _ = inputs()
  index = np.array([455])
  report = ex.evaluate([c, c], [s, s], [event], labels, index, [possible(c, s, index)] * 2, tmp_path)
  assert report['any']['observed_events'] == 1
  assert report['any']['scored_events'] == 0
  with (tmp_path / 'exposure.csv').open(encoding='utf-8') as stream:
    item = next(csv.DictReader(stream))
    assert item['paired'] == '0' and item['added_30_ms_worst'] == ''


def test_cli_exposure_is_opt_in(tmp_path, monkeypatch, capsys):
  from openpilot.tools.lane_center.experiment import preview_check, preview_eval, samples

  def analyze(data, dest, *, exposure, anchor_history, forecast_return, **kwargs):
    assert data.recording.segments == [0]
    flags.append((exposure, anchor_history, forecast_return))
    return {
      'scope': 'test',
      'common': 0,
      'proposals_on_recorded_inputs': {'poll': {'forecast_difference': {'ticks': 7}}} if forecast_return else {},
      'dense': dict.fromkeys(('extra_clip', 'freeze', 'saturation', 'critical', 'negative'), 0),
      'exposure': {'1s': {'scored_events': 0, 'observed_events': 1}},
    }

  flags = []
  monkeypatch.setattr(samples, 'read_route', lambda *a: SimpleNamespace(recording=SimpleNamespace(segments=[0])))
  monkeypatch.setattr(preview_eval, 'analyze', analyze)
  args = ['replay', str(tmp_path), '0557', '--out', str(tmp_path / 'new')]
  preview_check.main(args)
  assert 'Changed proposal ticks' not in capsys.readouterr().out
  preview_check.main([*args, '--forecast-return', '--exposure'])
  assert 'Changed proposal ticks on recorded inputs poll 7' in capsys.readouterr().out
  preview_check.main([*args, '--anchor-history'])
  assert flags == [(False, False, False), (True, False, True), (False, True, False)]
