"""Guard against hindsight in the bend veto and the whole-passage scorer."""

from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import passages, preview, preview_check
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.scoring import center_labels, center_spans
from openpilot.tools.lane_center.tests.test_preview import case, schedule


def road(c):
  n = len(c.plans)
  return SimpleNamespace(
    ns=c.plans.ns,
    dt=np.full(n, 0.05),
    eligible=np.ones(n, bool),
    zone=np.full(n, 'straight'),
    flags={name: np.zeros(n, bool) for name in passages.TAIL_FLAGS},
  )


def event(c):
  return {'start_ns': int(c.plans.ns[100]), 'end_ns': int(c.plans.ns[150]), 'band': '100+', 'side': 'R', 'zone': 'straight', 'first_frame': 100}


def evaluate(c, obs, dest):
  raw = c.plans.error.copy()
  segment = np.zeros(len(raw), np.int64)
  labels = center_labels(obs.ns, segment, raw)
  return passages.evaluate([c, c], [schedule(c)] * 2, [event(c)], obs, labels, segment, raw, dest)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('bend', [-0.24, 0.24])
def test_bend_eases_reentry(side, bend):
  c = case(side, bend)
  f = c.plans
  ahead = np.tile([bend, bend, 0.9 * bend], (len(f), 1))
  f.future[:, 2:] = side * np.array([0.11, 0.10, 0.13, 0.12])
  a = preview.agenda(c, ahead)
  b = preview.agenda(c, ahead, bend_exit=True)
  assert a.allowed.any() and not b.allowed.any()
  assert np.all(preview.bend_exit_mask(f, ahead, 0.10))
  ahead[:, 2] = bend
  np.testing.assert_array_equal(preview.agenda(c, ahead, bend_exit=True).allowed, a.allowed)
  ahead[:, 2] = 0.9 * bend
  f.future[:, 3:] = side * np.array([0.10, 0.10, -0.12])
  assert not preview.bend_exit_mask(f, ahead, 0.10).any()


def test_bend_veto_is_local_and_cannot_enable():
  c = case(1, 0.24)
  ahead = np.tile([0.24, 0.23, 0.22], (len(c.plans), 1))
  a = preview.agenda(c, ahead, bend_exit=True)
  c.plans.future[63, 5] = 0.16
  b = preview.agenda(c, ahead, bend_exit=True)
  at = c.ticks.frame == 63
  assert a.allowed[at].any() and not b.allowed[at].any()
  np.testing.assert_array_equal(a.allowed[~at], b.allowed[~at])
  c = case()
  c.plans.future[:, 5] = 0.16
  assert not preview.bend_exit_mask(c.plans, ahead, 0.10).any()
  with pytest.raises(ValueError):
    preview.bend_exit_mask(c.plans, ahead, -0.2)


def test_median_support_respects_file_and_bad_image():
  ns = np.array([0, 50, 100, 150, 200, 250, 300, 600, 650]) * MS
  seg = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
  raw = np.array([0.1, 0.2, np.nan, 0.6, 0.3, 0.6, 0.8, 0.9, 0.8])
  lo, hi = center_spans(ns, seg, raw)
  np.testing.assert_array_equal(lo, [0, 0, -1, 3, 3, 5, 5, 7, 7])
  np.testing.assert_array_equal(hi, [2, 2, -1, 5, 5, 7, 7, 9, 9])
  np.testing.assert_allclose(center_labels(ns, seg, raw), [0.15, 0.15, np.nan, 0.45, 0.45, 0.7, 0.7, 0.85, 0.85])


def test_orders_timestamps_and_clipping():
  # Only the centre pixel row was exposed after the displacement.
  t = 20 * NS
  data = passages.Window(
    np.array([0.20]), np.array([50 * MS]), np.array([[0.2, 0.2, 0.2]]), np.array([[t - 60 * MS, t + 10 * MS, t + 60 * MS]]), np.array([t + 10 * MS])
  )
  point, median = passages.measure(data, t, np.array([0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0]))
  assert point['outside_15_ms'] == 50 and point['excess_15_mm_s'] == pytest.approx(2.5)
  assert point['peak_mm'] == pytest.approx(100)
  assert not any(median.values())
  later, _ = passages.measure(data, t + 80 * MS, np.array([0.0, -0.1]))
  assert not any(later.values())
  reverse, _ = passages.measure(data, t, np.array([0.0, -0.55, 0.0, 0.0, 0.0, 0.0, 0.0]))
  assert reverse['added_30_ms'] == reverse['opposite_15_ms'] == 50
  assert reverse['mean_mm'] == pytest.approx(-150)
  with pytest.raises(ValueError, match='Missing simulated displacement'):
    passages.measure(data, t, np.zeros(3))


def test_nearby_inputs_only():
  c = case()
  obs = road(c)
  x = c.plans.error.copy()
  seg = np.zeros(len(x), np.int64)
  labels = center_labels(obs.ns, seg, x)
  frames = passages.images(obs, labels, seg, x, [c, c])
  start = obs.ns[40] + 12 * MS
  w = passages.window(frames, start, start + 93 * MS)
  np.testing.assert_array_equal(w.dt, np.array([38, 50, 5]) * MS)
  assert w.dt.sum() == 93 * MS
  c.plans.eof = c.plans.ns - 40 * MS
  stamped = passages.images(obs, labels, seg, x, [c, c])
  shifted = passages.window(stamped, start, start + 93 * MS)
  np.testing.assert_array_equal(shifted.point, w.point - 40 * MS)
  labels[40] = 0.123
  with pytest.raises(ValueError, match='Median support'):
    passages.window(stamped, start, start + 93 * MS)
  c.plans.eof[100] = 0
  with pytest.raises(ValueError, match='camera timestamps'):
    passages.images(obs, labels, seg, x, [c, c])


def test_four_origins_and_missing_followup(tmp_path):
  import csv

  c = case()
  obs = road(c)
  obs.flags['driver'][150:154] = True
  report = evaluate(c, obs, tmp_path)
  assert report['complete'] == report['observed'] == 1 and not report['with_after']
  assert report['rows'] == 4 * 2 * 8 * 2
  with (tmp_path / 'passages.csv').open() as f:
    rows = list(csv.DictReader(f))
  assert [r['lead_ms'] for r in rows] == ['1000', '500', '2000', '4000', 'all']
  assert all(r['after_mean_mm'] == '' and float(r['after_coverage']) == 0.8 for r in rows)
  assert all(int(r['direct']) == 0 and int(r['offers']) > 0 for r in rows)
  for k in passages.BENEFITS:
    assert float(rows[-1][k]) == min(float(r[k]) for r in rows[:-1])
  assert float(rows[-1]['mean_mm']) > 0
  for k in passages.COSTS + passages.COUNTS + passages.PAIRED:
    assert float(rows[-1][k]) == max(float(r[k]) for r in rows[:-1])


def test_missing_history_is_never_zero(tmp_path):
  import csv

  c = case()
  c.ticks.ok[200] = False
  report = evaluate(c, road(c), tmp_path)
  assert report['observed'] == 1 and report['complete'] == 0
  assert report['rows'] == 3 * 2 * 8 * 2
  with (tmp_path / 'passages.csv').open() as f:
    rows = list(csv.DictReader(f))
  assert rows[3]['missing'] == 'continuity' and rows[3]['outside_15_ms'] == ''
  assert rows[-1]['missing'] == 'incomplete' and rows[-1]['mean_mm'] == ''
  assert rows[0]['after_mean_mm'] != ''


def test_incomplete_observation_and_invalid_combinations(tmp_path):
  import csv

  c = case()
  obs = road(c)
  obs.eligible[122] = False
  report = evaluate(c, obs, tmp_path)
  assert report['complete'] == report['rows'] == 0
  with (tmp_path / 'passages.csv').open() as f:
    assert all(r['mean_mm'] == r['base_clip'] == r['after_mean_mm'] == '' for r in csv.DictReader(f))
  s = schedule(c)
  with pytest.raises(ValueError, match='without future training'):
    passages.evaluate([c, c], [s, s._replace(credit=np.ones(len(c.plans)))], [], obs, None, None, None, tmp_path)
  with pytest.raises(SystemExit) as exc:
    preview_check.main(['replay', 'unused', 'test', '--out', str(tmp_path / 'run'), '--passages', '--forecast-return'])
  assert exc.value.code == 2


def test_second_timeline_can_break_history():
  first, second = case(), case()
  second.ticks.time[150:] += 200 * MS
  times, last = passages.history([first, second])
  assert last[140] == 149 and last[151] == -1 and last[152] == len(times) - 1
  second.ticks.time[149] = second.ticks.time[148]
  with pytest.raises(ValueError, match='Nonmonotone'):
    passages.history([first, second])


def test_tie_next_to_an_invalid_tick_still_breaks_history():
  first, second = case(), case()
  first.ticks.time[150] = first.ticks.time[149]
  first.ticks.ok[150] = False
  times, last = passages.history([first, second])
  assert last[140] == 149 and np.all(last[150:153] == -1)
  assert last[153] == len(times) - 1 and np.all(np.diff(times) > 0)
  first.ticks.time[150] -= 1
  with pytest.raises(ValueError, match='Nonmonotone'):
    passages.history([first, second])
  first.ticks.time[150] += 1
  second.ticks.time[150] = second.ticks.time[149]
  with pytest.raises(ValueError, match='Nonmonotone'):
    passages.history([first, second])


def test_limits_count_new_times_separately_from_net_change():
  c = case()
  s = schedule(c)
  condition, plant = passages.CASES[0]
  at = c.ticks.time[100]
  run, detail = passages.preview_trial(c, 100, 200, condition, s, -1, plant)
  run.clipped[:] = run.freeze_next[:] = False
  run.clipped[:3, 0] = True
  run.clipped[2:4, 1] = True
  run.freeze_next[:2, 0] = True
  run.freeze_next[2:4, 1] = True
  result = passages.transitions(c, s, 100, run, detail, at, at + NS)
  assert (result['base_clip'], result['extra_clip'], result['clip_delta']) == (3, 1, -1)
  assert (result['base_freeze'], result['freeze'], result['freeze_delta']) == (2, 2, 0)
