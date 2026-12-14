"""Deterministic controller, timing and model tests. All inputs are synthetic."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment.bench import RESULT, baseline, possible_actions, starts, stock_checks, stress
from openpilot.tools.lane_center.experiment.dynamics import applied, desired, rack, torque
from openpilot.tools.lane_center.experiment.evaluate import drift_scores
from openpilot.tools.lane_center.experiment.followup import followup, inspect_tail
from openpilot.tools.lane_center.experiment.policy import (
  CANDIDATE,
  CURVE,
  DAMPED,
  FOLLOW,
  FRAME,
  PILOT,
  PROPOSAL,
  RELIEF,
  SPLIT,
  STOCK,
  STRAIGHT,
  VETOES,
  Policy,
  State,
  advance,
  motion_consistent,
)
from openpilot.tools.lane_center.experiment.timeline import OUTPUT, TICK, Timeline
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, STEP, trial
from openpilot.tools.lane_center.records import DTYPES, MS, NS


def plans(n=20, side=1, zone=STRAIGHT):
  z = np.zeros(n, dtype=FRAME).view(np.recarray)
  z.ns = 10 * NS + np.arange(n) * 50 * MS
  z.zone, z.speed, z.width = zone, 30.0, 3.5
  z.cruising = z.motion_ok = True
  z.error = side * 0.20
  z.future = side * np.array([0.18, 0.15, 0.11, 0.08, 0.05, 0.03])
  z.predicted, z.confirmed = side * 0.12, True
  z.nominal, z.wheel = -side * 0.04, -side * 0.05
  z.road = 0.6 if zone == CURVE else 0.0
  return z


def drive(z, policy=CANDIDATE, offset=0.0, rate=0.0, load=0.0):
  state = State()
  result = []
  for frame in z:
    state = advance(policy, state, frame, offset, rate, load, 0.0)
    result.append(state.value)
  return np.array(result)


@pytest.mark.parametrize('zone', [STRAIGHT, CURVE])
def test_signed_return_dwell_and_slew(zone):
  right = plans(zone=zone)
  u = drive(right)
  assert not u[:3].any()
  assert np.all(u[3:] < 0)
  assert np.max(abs(u)) <= 0.08
  assert np.max(abs(np.diff(u))) <= 0.0050001
  np.testing.assert_allclose(-u, drive(plans(side=-1, zone=zone)))
  assert not drive(right, STOCK).any()
  assert not drive(right, CANDIDATE._replace(roads=STRAIGHT if zone == CURVE else CURVE)).any()
  assert not drive(right, rate=-0.12).any()
  assert not drive(right, offset=-0.16).any()
  assert not drive(right, load=0.8).any()
  assert abs(drive(right, load=0.75)[-1]) < abs(u[-1])


@pytest.mark.parametrize(
  'field,value',
  [
    ('speed', 15.0),
    ('speed', np.nan),
    ('error', np.inf),
    ('width', 2.3),
    ('velocity', np.nan),
    ('future', np.nan),
    ('trim', np.nan),
    ('nominal', np.nan),
    ('predicted', np.nan),
    ('error', 0.05),
    ('error', 0.36),
    ('confirmed', False),
    ('cruising', False),
    ('motion_ok', False),
    ('soft_block', True),
    ('predicted', -0.01),
    ('predicted', 0.19),
    ('nominal', 0.05),
    ('nominal', -0.30),
    ('wheel', np.nan),
    ('wheel', 0.02),
    ('wheel', -0.18),
  ],
)
def test_no_untrusted_or_unneeded_action(field, value):
  z = plans()
  z[field][5] = value
  u = drive(z)
  assert u[4] < 0 and u[5] == 0


@pytest.mark.parametrize('bit', range(len(VETOES)))
def test_any_veto_disarms_and_requires_another_history(bit):
  z = plans()
  z.veto[8] = 1 << bit
  u = drive(z)
  assert u[7] < 0 and not u[8:12].any() and u[12] < 0


def test_stale_frame_crossing_and_wrong_side():
  z = plans()
  z.ns[5:] += 100 * MS
  z.future[10, -1] = -0.10
  z[16:] = plans(4, side=-1)
  u = drive(z)
  assert u[4] < 0 and not u[5:8].any() and u[8] < 0
  assert u[10] == 0 and not u[16:19].any() and u[19] > 0


def test_component_budget_and_existing_assist():
  z = plans()
  z.trim = 0.009
  z.lra = True
  relief = drive(z, Policy(RELIEF))
  assert np.all((relief <= 0) & (relief >= -0.009)) and relief[-1] < 0
  np.testing.assert_allclose(relief, drive(z, DAMPED))
  assert not drive(z, Policy(FOLLOW)).any()
  z.trim = -0.01
  assert not drive(z, DAMPED).any()
  z.lra = False
  assert not drive(z, Policy(RELIEF)).any()
  assert drive(z, Policy(FOLLOW))[-1] < 0
  z.soft_block = True
  assert not drive(z, DAMPED).any()


def timeline(n=550):
  t = np.zeros(n, dtype=TICK).view(np.recarray)
  a = np.zeros(n + 1, dtype=OUTPUT).view(np.recarray)
  z = plans(n // 5 + 1)
  z.lra = True
  # Requests every 10 ms. A request reaches the output two events later.
  t.ns = 10 * NS + np.arange(n) * STEP + 4 * MS
  t.time = t.ns - MS
  t.frame = t.model = np.arange(n) // 5
  t.output = np.arange(n)
  t.speed, t.factor, t.friction, t.mult = 30.0, 2.6, 0.1, 1.03
  t.low, t.high, t.inc = -0.004, 0.004, 0.05 / 900
  t.ok = True
  t.nominal = t.desired = -0.04 / 900
  t.actual = t.imu = -0.04
  a.ns = 10 * NS + np.arange(n + 1) * STEP + MS
  a.request = np.arange(n + 1) - 2
  a.ok = True
  a.torque = round(409 * 0.04 / 2.6) / 409
  return Timeline(t, a, z)


def run(clock, policy=CANDIDATE, steps=200, pulse=-1):
  return trial(clock, 5, steps, CONDITIONS[0], policy, False, False, pulse)


def test_reference_twin_and_actual_response():
  clock = timeline()
  b = run(clock, STOCK)
  stock_checks(b)
  a = run(clock)
  for name in ('target', 'actual', 'requests', 'outputs', 'offset', 'integral'):
    np.testing.assert_array_equal(getattr(a, name)[:, 0], getattr(b, name)[:, 0])
  assert np.any(a.delta < 0)
  assert np.any(a.outputs[:, 1] != a.outputs[:, 0])
  assert np.allclose(a.lateral, a.offset[:, 1] - a.offset[:, 0], atol=1e-14)
  assert a.lateral[-1] < 0
  first = np.flatnonzero(a.delta)[0]
  assert first >= 35
  assert np.flatnonzero(a.outputs[:, 1] != a.outputs[:, 0])[0] >= first + 2
  assert np.all(abs(a.requests) <= 1.0) and np.all(abs(a.outputs) <= 1.0)


def test_no_future_observation_or_reference_leakage():
  clock = timeline()
  a = run(clock)
  clock.ticks.imu += np.linspace(-5.0, 8.0, len(clock.ticks))
  clock.ticks.desired[6:] = 0.2
  clock.ticks.actual[6:] = 9.0
  clock.ticks.integral[6:] = -0.9
  clock.outputs.torque[9:] = -0.9
  b = run(clock)
  for name in ('delta', 'lateral', 'heading', 'target', 'requests', 'integral', 'outputs', 'actual'):
    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
  assert not np.allclose(a.offset[:, 0], b.offset[:, 0])
  clock.plans.error[25:] *= -1
  c = run(clock)
  assert np.array_equal(a.delta[:120], c.delta[:120])
  assert not c.delta[120:].any()


def test_inhibition_and_remaining_motion():
  clock = timeline()
  clock.ticks.inhibit[83] = True
  clock.ticks.pressed[83] = True
  clock.ticks.waiting[133] = True
  a = run(clock, steps=500, pulse=200)
  assert a.delta[77] and a.blocked[78] and not a.delta[78:95].any()
  assert a.delta[127] and a.blocked[128] and not a.delta[128]
  assert a.delta[:200].any() and not a.delta[200:].any()
  assert a.blocked[200:].all()
  assert a.target[200, 1] != a.target[200, 0]
  assert np.max(abs(a.lateral[201:])) > 0


@pytest.mark.parametrize('cause', ['future', 'invalid', 'request', 'truncated', 'conditioned', 'log'])
def test_invalid_replay_is_not_silent(cause):
  clock = timeline()
  if cause == 'future':
    clock.plans.ns[2] += NS
  elif cause == 'invalid':
    clock.ticks.ok[30] = False
  elif cause == 'request':
    clock.outputs.request[30] = 31
  with pytest.raises(ValueError):
    trial(clock, 5, 550 if cause == 'truncated' else 200, CONDITIONS[0], PILOT, cause == 'log', cause == 'conditioned', -1)


def test_fixed_window_population_and_cut():
  clock = timeline()
  assert list(starts([clock])) == [2, 102, 202, 302]
  clock.ticks.ok[260] = False
  assert list(starts([clock])) == [2, 263]
  clock.outputs.torque[52] = 0.96
  ref = baseline([clock], np.array([2, 263]))
  assert ref.restricted.tolist() == [False, True]
  assert ref.peak.shape == (2, 1, 4)
  assert np.isfinite(ref.position_rms).all()


def test_integer_command_and_integrator():
  assert applied(1.0, 90, 0.0) == (93, True)
  assert applied(-1.0, 90, 0.0) == (83, True)
  assert applied(-1.0, -90, 0.0) == (-93, True)
  assert applied(1.0, -90, 0.0) == (-83, True)
  assert applied(0.0, 0, 0.0) == (0, False)
  assert applied(1.0, 0, -300.0) == (0, True)
  t = timeline().ticks[5]
  goal, limited = desired(t, 0.0, 1.0)
  assert limited and goal == t.inc
  assert torque(t, 0.0, -0.05, 0.02, True)[1] == 0.02
  assert torque(t, 0.0, -0.05, 0.02, False)[1] > 0.02
  assert rack(0.0, 0.0, 0.0, 0.0, 2.6, 0.0, 1.0) == (0.0, 0.0)


@pytest.mark.skipif(sys.platform == 'win32', reason='The reference vehicle library needs Linux')
def test_clamps_match_the_reference_implementations():
  from opendbc.car.lateral import apply_driver_steer_torque_limits
  from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature

  limits = SimpleNamespace(STEER_MAX=409, STEER_DRIVER_ALLOWANCE=50, STEER_DRIVER_FACTOR=1, STEER_DRIVER_MULTIPLIER=2, STEER_DELTA_UP=3, STEER_DELTA_DOWN=7)
  rng = np.random.default_rng(20261214)
  t = timeline().ticks[0]
  for _ in range(2000):
    u, hand = rng.uniform(-1, 1), rng.uniform(-360, 360)
    last = int(rng.integers(-409, 410))
    want = round(u * 409)
    ref = apply_driver_steer_torque_limits(want, last, hand, limits)
    assert applied(u, last, hand) == (ref, ref != want)

    v = rng.uniform(5.0, 40.0)
    roll = rng.uniform(-0.1, 0.1)
    cap = np.interp(v, [80 / 3.6, 120 / 3.6], [4.5, 3.0])
    t.low, t.high = max(-0.2, (9.81 * roll - cap) / v**2), min(0.2, (9.81 * roll + cap) / v**2)
    t.inc, t.nominal = 0.05 / v**2, rng.uniform(-0.05, 0.05)
    prior, proposal = rng.uniform(-0.005, 0.005), rng.uniform(-0.001, 0.001)
    target = (1 - np.exp(-0.1)) * (t.nominal + proposal) + np.exp(-0.1) * prior
    expected, _ = clip_curvature(v, prior, target, roll)
    assert desired(t, prior, proposal)[0] == pytest.approx(expected, abs=1e-14, rel=0.0)


def test_motion_proxies_only_consume_past_samples():
  n = 60
  streams = {k: np.zeros(n, dtype=DTYPES[k]).view(np.recarray) for k in ('carState', 'carControl', 'controlsState')}
  for stream in streams.values():
    stream.ns = 3 * NS + np.arange(n) * STEP
    stream.valid = True
  cmd = streams['carControl']
  cmd.active = True
  streams['carState'].v = 30.0
  streams['controlsState'].wheel = -0.10 / 900
  cmd.yaw = -0.08 / 30
  samples = SimpleNamespace(ns=np.array([cmd.ns[27], cmd.ns[-1]]), road=np.zeros(2), raw=np.full(2, 0.2))
  assert motion_consistent(streams, samples).tolist() == [True, True]
  cmd.yaw[28:] = 0.10 / 30
  assert motion_consistent(streams, samples).tolist() == [True, False]
  cmd.yaw[28:] = -0.20 / 30
  assert motion_consistent(streams, samples).tolist() == [True, False]
  cmd.yaw[17] = np.nan
  assert not motion_consistent(streams, samples).any()


def test_request_guard_rejects_unreachable_step_and_keeps_limits():
  clock = timeline()
  # Force an abrupt baseline change at the first eligible tick. The
  # previous two requests and current sensed output are still near zero.
  clock.ticks.nominal[40] = -1.0 / 900
  a = run(clock)
  assert a.withheld[35]
  assert a.delta[35] == 0
  assert np.array_equal(a.target[35], run(clock, STOCK).target[35])
  assert not np.any(a.delta[a.withheld | a.blocked])
  # Stock clipping is not hidden by the proposal veto.
  assert a.clipped[:, 0].any() and a.clipped[:, 1].any()


def test_proposal_window_is_half_open():
  clock = timeline()
  pair = run(clock, steps=500, pulse=200)
  short = run(clock)
  assert np.array_equal(pair.delta[: len(short.delta)], short.delta)
  assert np.array_equal(pair.outputs[: len(short.outputs)], short.outputs)
  assert np.array_equal(pair.lateral[: len(short.lateral)], short.lateral)


@pytest.mark.parametrize('side', [1, -1])
def test_curve_trim_no_reversal_or_additional_authority(side):
  z = plans(side=side, zone=CURVE)
  z.mapped_ok = True
  z.trim = side * 0.012
  z.confirmed = False
  z.motion_ok = False
  u = drive(z, SPLIT)
  assert u[-1] * side < 0
  assert np.all((z.trim + u) * side >= -1e-14)
  assert np.all(abs(z.trim + u) <= abs(z.trim))
  z.trim *= -1
  assert not drive(z, SPLIT).any()
  z.trim *= -1
  z.mapped_ok = False
  assert not drive(z, SPLIT).any()
  z.mapped_ok = True
  z.road[:] = 1.6
  assert not drive(z, SPLIT).any()


@pytest.mark.parametrize('side', [1, -1])
def test_combined_proposal_always_requires_existing_curve_return(side):
  z = plans(side=side, zone=CURVE)
  z.mapped_ok = True
  z.motion_ok = z.confirmed = False
  z.trim = side * 0.012
  assert drive(z, SPLIT)[-1] * side < 0
  assert not drive(z, PROPOSAL).any()
  z.active_return = True
  z.active_return[9] = False
  u = drive(z, PROPOSAL)
  assert u[8] * side < 0 and u[13] * side < 0
  assert not u[9:13].any()
  assert np.all((z.trim + u) * side >= 0)
  z.trim *= -1
  assert not drive(z, PROPOSAL).any()


@pytest.mark.parametrize('zone', [STRAIGHT, CURVE])
def test_possible_actions_preserves_every_active_start_and_withheld_request(zone):
  clock = timeline(820)
  f = clock.plans
  f.zone = zone
  f.active_return = True
  if zone == CURVE:
    f.trim = 0.015
    f.motion_ok = f.confirmed = False
    f.mapped_ok = True
  # Alternate eligible observations, a long veto, and fresh observations.
  f.veto[41:112] = 1
  clock.ticks.nominal[40] = -1.0 / 900
  indices = np.array(list(starts([clock], 23)))
  possible = possible_actions(clock, indices, PROPOSAL)
  assert possible.any() and not possible.all()
  acted = withheld = False
  for i, keep in zip(indices, possible, strict=True):
    pair = trial(clock, i, 200, CONDITIONS[0], PROPOSAL, False, False, 200)
    acted |= bool(pair.delta.any())
    withheld |= bool(pair.withheld.any())
    if not keep:
      assert not pair.withheld.any()
      stock_checks(pair)
  assert acted and withheld


@pytest.mark.parametrize('side', [-1, 1])
def test_drift_scores_pair_all_forks_on_observation_time(side):
  stamps = np.array([10, 20, 20, 30, 40])
  events = [{'band': '100+', 'zone': 'straight', 'side': 'R' if side > 0 else 'L', 'start_ns': 20, 'end_ns': 40}]
  y = side * np.array([np.nan, 0.16, 0.159, 0.20, np.nan])
  keep = np.array([False, True, False, True, True])
  rows = np.zeros((5, 2, 4), dtype=RESULT)
  rows['delta_m'][1] = -0.02 * side
  rows['delta_m'][2, 0, 0] = -0.012 * side
  rows['delta_m'][3, 1, 0] = 0.003 * side
  rows['output_changed'] = rows['delta_m'] != 0
  rows['limit_steps'][2] = 3
  wide, limited = list(drift_scores(events, stamps, y, keep, {'test': rows}))
  assert wide['n'] == wide['changed'] == 3
  assert wide['cleared_any'] == 2 and wide['cleared_all'] == wide['worse_any'] == wide['new_clip'] == 1
  assert limited['n'] == limited['changed'] == 2
  assert limited['new_clip'] == 0
  assert limited['min_change_mm'] == pytest.approx(-20)
  assert limited['max_change_mm'] == pytest.approx(3)
  assert limited['smallest_mean_mm'] == pytest.approx(-10)
  assert limited['largest_mean_mm'] == pytest.approx(-8.5)
  keep[:] = False
  _, missing = list(drift_scores(events, stamps, y, keep, {'test': rows}))
  assert missing['n'] == 0 and 'min_change_mm' not in missing
  with pytest.raises(ValueError, match='Inconsistent observation'):
    list(drift_scores(events, stamps, -y, keep, {'test': rows}))


def test_extended_pulse_distinguishes_missing_from_clean():
  clock = timeline(1180)
  clock.plans.active_return = True
  arms = {'proposal': PROPOSAL}
  phases, _, _, _ = stress([clock], arms, stride=110)
  rows, totals = followup([clock], phases)
  assert len(rows) == sum(int(r['action_ticks'] > 0) for r in phases)
  assert totals['observed'] == 2 and totals['missing'] > 0
  assert totals['active'] == totals['observed'] + totals['missing']
  assert all(('extra_steps' in row) == row['complete'] for row in rows)
  assert followup([clock], [])[1]['active'] == 0


def test_late_flag_and_late_output_count_separately():
  clock = timeline(1070)
  clock.plans.active_return = True
  phases, _, _, _ = stress([clock], {'proposal': PROPOSAL}, stride=110)
  first = next(r for r in phases if r['action_ticks'])
  a = trial(clock, first['tick'], 1000, CONDITIONS[first['condition']], PROPOSAL, False, False, 200)
  pubs = clock.outputs.ns[a.first_output : a.first_output + len(a.outputs)]
  tail = int(np.searchsorted(pubs, first['start_ns'] + 5 * NS))
  a.clipped[tail:] = False
  a.outputs[tail:, 1] = a.outputs[tail:, 0]
  a.clipped[tail + 1, 1] = True
  a.clipped[tail + 4, 0] = True
  row = inspect_tail(clock, first, a)
  assert row['extra_steps'] == row['removed_steps'] == 1
  assert row['extra_changed'] == 0
  assert row['first_extra_ns'] == pubs[tail + 1]
  a.outputs[tail + 1, 1] += 1 / 409
  assert inspect_tail(clock, first, a)['extra_changed'] == 1
  with pytest.raises(ValueError, match='diverged'):
    inspect_tail(clock, {**first, 'end_m': first['end_m'] + 1}, a)
