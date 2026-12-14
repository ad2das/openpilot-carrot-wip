"""Deterministic offline cases with deliberate time and direction ambiguities."""

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib import lane_center_blend as lcb
from openpilot.tools.lane_center.observe import duration, intervals, match, observe, previous, streak
from openpilot.tools.lane_center.records import DTYPES, MS, NS, Recording
from openpilot.tools.lane_center.replay import replay
from openpilot.tools.lane_center.scoring import center_labels, score
from openpilot.tools.lane_center.tracking import tracking


def synthetic(n=101, offset=0.2, road=0.0, traced=True):
  """20 Hz model rows with a newer command after, and older output before, each decision."""
  streams = {name: np.zeros(n + int(name == 'carControl'), dtype).view(np.recarray) for name, dtype in DTYPES.items()}
  r = Recording(
    streams, segments=[0], settings={'UseLaneLineSpeed': '0', 'LaneCenterBlend': '1', 'LaneRecenterAssist': '1', 'LaneCenterBlendMap': '[0,0,0,0,0,0,0]'}
  )
  ns = 2 * NS + np.arange(n) * 50 * MS
  for name, a in streams.items():
    a.valid = True
    a.ns[:] = np.r_[ns[0] - 50 * MS, ns] if name == 'carControl' else ns
  m, p, c = r['modelV2'], r['lateralPlan'], r['controlsState']
  state, cmd, output = r['carState'], r['carControl'], r['carOutput']
  m.frame = np.arange(n) + 100
  m['std'] = 0.10
  m.prob = 0.95
  t = np.linspace(0, 4, 33)
  x = 30 * t
  y = np.broadcast_to(offset, (n,))[:, None]
  mid = np.broadcast_to(road, (n,))[:, None] / 30**2 * x**2 / 2 - y
  m.geom[:, 0] = x
  m.geom[:, 1] = mid - 1.75
  m.geom[:, 2] = mid + 1.75
  m.geom[:, 3] = t
  m.geom[:, 4] = x
  m.geom[:, 5] = mid + y * np.maximum(0, 1 - t / 3)
  state.ns -= 2 * MS
  state.v = 30
  cmd.ns += 6 * MS
  cmd.active = True
  output.ns -= MS
  p.ns += 2 * MS
  p.model = ns
  c.ns += 5 * MS
  c.model = ns
  r['selfdriveState'].ns += 3 * MS
  r['livePose'].ok = True
  if traced:
    p.frame = np.arange(1, n + 1)
    p.state = state.ns
    p.command = cmd.ns[:-1]
    p.received = ns + MS
    p.blend_on = p.assist_on = True
    r.start_tables[int(p.ns[0])] = [0.0] * 7
    cmd.control[1:] = c.ns
    output.command = cmd.ns[:-1]
    output.applied = output.command + MS
    c.plan = p.ns
    c.state = state.ns
    c.output = output.ns
    c.params = r['liveParameters'].ns
    c.pose = r['livePose'].ns
    c.frame = np.arange(1, n + 1)
    c.model_recv = ns + MS
    c.plan_recv = p.ns + MS
    c.used = c.traced = True
  return r


def analyze(r):
  obs = observe(r)
  return score(r, obs, replay(r, obs), tracking(r, obs))


def pick(result, band='100+', zone='straight'):
  return next(d for d in result.summary if d['band'] == band and d['zone'] == zone)


def test_time_and_exact_id_guards():
  ids = np.array([12, 11, 11, 0, 14])
  i, ok = match(ids, np.array([14, 11, 0, 12, 15, 10]))
  assert ok.tolist() == [True, False, False, True, False, False]
  assert ids[i[ok]].tolist() == [14, 12]
  ns = np.array([1, 51, 101, 400, 420, 480]) * MS
  state = np.array([1, 1, -1, -1, -1, 0])
  assert list(intervals(ns, state)) == [slice(0, 2), slice(2, 3), slice(3, 5)]
  assert streak(ns, state).tolist() == [0.0, 0.05, 0.0, 0.0, 0.02, 0.0]
  assert duration(ns).tolist() == [0.05, 0.05, 0.0, 0.02, 0.06, 0.0]
  a = synthetic(3)['carControl']
  x, ok = previous(a, a.ns[:1] - 1)
  assert not ok.any() and not x.active.any()


def test_centered_labels_stop_at_missing_and_file_boundaries():
  ns = np.arange(6) * 50 * MS
  assert np.allclose(
    center_labels(ns, np.array([0, 0, 0, 0, 1, 1]), np.array([0.2, 0.2, np.nan, 0.6, -0.3, -0.5])), [0.2, 0.2, np.nan, 0.6, -0.4, -0.4], equal_nan=True
  )


@pytest.mark.parametrize(('offset', 'side'), [(0.2, 'R'), (-0.2, 'L')])
def test_side_and_duration_in_elapsed_time(offset, side):
  rec = synthetic(offset=offset)
  results = analyze(rec)
  row = pick(results)
  # The very first model has no older controlsState, so it cannot be
  # classified using a later steering observation.
  assert row['seconds'] == pytest.approx(4.95)
  assert row['long_pct'] == 100 and row['within10_pct'] == 0
  assert row['left'] == (side == 'L') and row['right'] == (side == 'R')
  (event,) = [e for e in results.episodes if e['band'] == '100+']
  (marker,) = [e for e in results.markers if e['band'] == '100+']
  assert event['side'] == marker['side'] == side
  assert marker['model_ns'] == rec['modelV2'].ns[1] + NS and marker['outcome'] == 'matched'
  assert marker['profile'] == 'returning'
  assert event['end_ns'] == rec['modelV2'].ns[-1]
  assert pick(results, '60-100')['long_pct'] is None


def test_short_causal_timer_is_independent_of_outcome():
  a = synthetic(61)
  b = synthetic(61, offset=np.r_[np.full(23, 0.2), np.zeros(38)])
  one, two = analyze(a), analyze(b)
  assert one.markers[0]['model_ns'] == two.markers[0]['model_ns']
  assert one.markers[0]['profile'] == two.markers[0]['profile']
  assert one.markers[0]['outcome'] == 'matched' and two.markers[0]['outcome'] == 'other'
  short = analyze(synthetic(25))
  assert short.markers[0]['outcome'] == 'unknown' and not short.episodes


def test_missing_or_ambiguous_plans_do_not_connect_two_short_excursions():
  r = synthetic(61)
  p = r['lateralPlan']
  p.model[30] = p.model[29]
  obs = observe(r)
  assert not obs.paired[29:31].any()
  assert obs.flags['missing_input'][29:31].all()
  assert not analyze(r).episodes
  q = replay(r, obs)
  assert np.isfinite(q.modes['cold'][28]) and np.isnan(q.modes['cold'][29:]).all()
  assert q.source[29:31].tolist() == ['unknown', 'unknown']


def test_protection_flags_overlap_and_rejected_geometry_splits_labels():
  r = synthetic(101)
  c = r['carState']
  c.pressed[21] = c.blink[21] = c.blind[21] = True
  c.torque[21] = 110
  r['lateralPlan'].gates[21] = lcb.GATE_AVOID
  r['carOutput'].torque[21] = 0.96
  r['modelV2'].geom[80, 0, 4] = np.nan
  f = observe(r)
  assert all(f.flags[k][21] for k in ('driver', 'column', 'blinker', 'blind', 'avoid', 'near_limit'))
  assert f.intent[21] == 'unknown'
  assert not f.eligible[21:61].any() and f.eligible[61]
  assert not f.geometry_ok[80] and not f.eligible[80]
  assert np.isnan(analyze(r).center[80])


@pytest.mark.parametrize('sign', [1.0, -1.0])
def test_road_relative_sides_and_exit_coverage(sign):
  offsets = np.r_[np.zeros(10), np.full(30, 0.2), np.full(30, -0.25), np.zeros(80)]
  road = sign * np.r_[np.zeros(10), np.full(60, 1.8), np.zeros(80)]
  r = synthetic(len(road), offsets * sign, road)
  results = analyze(r)
  row = pick(results, zone='curve')
  assert row['seconds'] == pytest.approx(3.0) and row['long_s'] == 0
  (turn,) = results.turns
  assert turn['both_sides'] and turn['side'] == ('R' if sign == 1 else 'L')
  assert turn['peak_inside_cm'] == pytest.approx(20, abs=0.001)
  assert turn['peak_outside_cm'] == pytest.approx(25, abs=0.001)
  assert turn['tail_s'] == pytest.approx(3.0) and turn['tail_status'] == 'observed'
  short = analyze(synthetic(100, offsets[:100], road[:100])).turns[0]
  assert short['tail_status'] == 'end' and short['tail_s'] < 3.0


def test_explicit_plan_id_beats_nearer_publication_and_previous_output_is_not_current():
  r = synthetic(10)
  c, p = r['controlsState'], r['lateralPlan']
  c.plan[5] = p.ns[4]
  c.plan_recv[5] = c.plan_recv[4]
  p.total[4:6] = [0.0002, -0.0004]
  tr = tracking(r, observe(r))
  assert tr.valid.all()
  assert tr.audit['plan_for_other_model'] == 1 and tr.audit['alternate_plan'] == 0
  assert tr.terms['mix'][5] == pytest.approx(0.18)
  assert tr.ids['plan_model_ns'][5] == c.model[4]
  assert tr.ids['previous_command_ns'][5] == r['carControl'].ns[5] < tr.ids['command_ns'][5]
  assert tr.ids['apply_ns'][5] == r['carOutput'].applied[5]


@pytest.mark.parametrize('field', ['plan', 'model', 'output', 'params', 'state', 'plan_recv', 'model_recv'])
def test_broken_explicit_links_never_revert_to_inferred_input(field):
  r = synthetic(8)
  r['controlsState'][field][3] = 0
  tr = tracking(r, observe(r))
  assert tr.audit['traced_missing_input'] == 1
  assert not tr.valid[3] and np.isnan(tr.terms['mix'][3])
  assert tr.valid[2] and tr.valid[4] and tr.audit['inferred'] == 0


def test_prior_apply_and_command_identity_are_checked():
  r = synthetic(8)
  r['carOutput'].command[3] = r['carControl'].ns[4]
  r['carControl'].control[6] = 0
  r['livePose'].ok[7] = False
  tr = tracking(r, observe(r))
  assert not tr.valid[3] and not tr.valid[5]
  assert tr.ids['previous_command_ns'][3] == 0
  assert tr.valid[7] and np.isnan(tr.terms['imu'][7])
  assert tr.audit['missing_yaw'] == 1


def test_inferred_clocks_remain_separate_over_multiple_ticks():
  r = synthetic(13, traced=False)
  p = r['lateralPlan']
  p.ns[4] += 2 * MS
  p.total[4] = 0.0003
  tr = tracking(r, observe(r))
  assert tr.audit['recorded'] == 0 and tr.audit['alternate_plan'] == 1
  assert tr.terms['plan_varies'][4] and not tr.terms['plan_varies'][5]
  assert tr.terms['replay_spread'][4] > tr.terms['replay_spread'][5] > 0
  assert np.isnan(tr.terms['limits']).all()
  assert not tr.ids['previous_command_ns'].any()


def test_recorded_off_edge_distinguishes_latched_from_residual():
  r = synthetic()
  p = r['lateralPlan']
  p.active[10:40] = True
  p.extra[40:43] = -0.00005
  p.total[:] = p.extra
  p.checks[40] = lcb.REC_RATE_AWAY | lcb.REC_SIGN
  p.latched[40] = True
  result = analyze(r)
  (drop,) = result.drops
  assert drop['checks'] == 'sign|rate_away' and drop['latched']
  assert drop['source'] == 'recorded' and drop['residual_s'] == pytest.approx(0.15)
  row = pick(result)
  assert row['long_drops'] == row['long_drop_rate_away'] == row['long_drop_sign'] == 1
  assert row['long_map_omit'] == row['long_map_logged'] < 0


def test_restart_seed_and_bad_plan_input_do_not_propagate_an_invented_map():
  r = synthetic(60)
  p = r['lateralPlan']
  p.command[0] = 0
  p.state[15] = r['carState'].ns[16]
  p.frame[30:] = np.arange(1, 31)
  r.start_tables[int(p.ns[30])] = [0.05] * 7
  obs = observe(r)
  assert not obs.eligible[0] and not obs.eligible[15]
  q = replay(r, obs)
  assert np.isfinite(q.modes['cold'][1:15]).all()
  assert np.isnan(q.modes['cold'][15:30]).all()
  assert np.isfinite(q.modes['cold'][30:]).all()
  assert q.audit['replayed'] == 45


def test_driver_window_is_retrospective_and_ends_before_the_driver_edge():
  r = synthetic(81)
  r['carState'].pressed[50:55] = True
  r['lateralPlan'].active[10:20] = True
  r['lateralPlan'].extra[20:23] = 0.00001
  obs = observe(r)
  assert obs.eligible[49] and not obs.eligible[50]
  (row,) = analyze(r).driver_windows
  assert row['pressed'] and not row['column']
  assert row['pre_s'] == pytest.approx(2.0)
  assert row['pre_assist_s'] == pytest.approx(0.50) and row['pre_residual_s'] == pytest.approx(0.15)


def test_curve_with_missing_middle_is_not_counted_as_a_continuous_reversal():
  r = synthetic(100, offset=np.r_[np.full(50, -0.24), np.full(50, 0.19)], road=0.85)
  r['modelV2'].prob[45:55] = 0
  (turn,) = analyze(r).turns
  assert turn['both_sides'] and turn['reversal'] == ''


def test_short_clock_gap_and_repeated_frame_break_marker_history():
  r = synthetic(70)
  r['modelV2'].frame[35] -= 1
  result = analyze(r)
  assert np.isnan(result.center[35:37]).all() and not result.episodes


def test_duration_threshold_includes_exactly_two_seconds():
  assert pick(analyze(synthetic(42)))['right'] == 1
  assert pick(analyze(synthetic(41)))['right'] == 0


def test_mixed_legacy_and_traced_records_do_not_invent_control_links():
  r = synthetic(12)
  r['controlsState'].traced[4] = False
  r['carControl'].control[5] = 0
  trace = tracking(r, observe(r))
  assert not trace.valid[4] and not trace.audit['inferred']
  assert np.isnan(trace.terms['replay_error'][5])


def test_repeated_analysis_never_mutates_the_recording():
  r = synthetic(50)
  r['controlsState'].plan[5:10] = 0
  before = {name: a.tobytes() for name, a in r.streams.items()}
  one = analyze(r)
  two = analyze(r)
  assert one.summary == two.summary
  assert before == {name: a.tobytes() for name, a in r.streams.items()}
