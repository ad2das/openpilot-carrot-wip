"""Regression tests for the isolated lane-return controller and scorer."""

import numpy as np
import pytest

from openpilot.tools.lane_center.experiment import preview, scenarios as scenes
from openpilot.tools.lane_center.experiment.bench import stock_checks
from openpilot.tools.lane_center.experiment.policy import CURVE, STOCK, STRAIGHT, VETOES
from openpilot.tools.lane_center.experiment.preview_eval import (
  FIELDS,
  TAILS,
  Labels,
  check_shared_starts,
  diagnostics,
  gains,
  possible,
  recorded,
  recorded_requests,
  residuals,
  simulate,
  stress_check,
  tail_counts,
)
from openpilot.tools.lane_center.experiment.trial import CONDITIONS, Plant, preview_trial, trial
from openpilot.tools.lane_center.tests.test_experiment import timeline


def case(side=1, bend=0.0, count=1250):
  c = timeline(count)
  f = c.plans
  f.zone = STRAIGHT if not bend else CURVE
  f.error *= side
  f.future *= side
  f.predicted = 0.12 * side
  f.road = bend
  f.load = -bend / 2.6
  t = c.ticks
  t.nominal = t.desired = bend / t.speed**2
  t.actual = t.imu = bend
  c.outputs.torque = round(-409 * bend / 2.6) / 409
  return c


def schedule(c, design=preview.BOTH):
  return preview.agenda(c, np.tile(c.plans.road[:, None], (1, 3)), design)


def run(c, start=115, count=200, mode=preview.BOTH, j=0):
  return preview_trial(c, start, count, CONDITIONS[j], schedule(c, mode), 200)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('bend', [-0.35, 0.0, 0.35])
def test_camera_to_motion(side, bend):
  c = case(side, bend)
  a, s = run(c)
  t = c.ticks[115 : 115 + len(a.delta)]
  assert np.any(a.delta * side < 0)
  assert not a.delta[a.blocked].any()
  assert not np.any(a.delta * side > 0.0)
  assert not np.any((a.delta != 0) & (t.inhibit | t.waiting))
  assert np.max(abs(a.delta * t.speed**2)) <= preview.BOTH.peak + 1.0e-10
  assert a.lateral[-1] * side < -0.01
  assert np.max(abs(a.outputs)) <= 1.0
  assert not np.any(a.clipped[:, 1] & ~a.clipped[:, 0])
  assert np.any(s.constrained)
  assert np.any(s.estimated != 0.0)
  np.testing.assert_allclose(s.neutral + s.addition, a.requests[:, 1], atol=1.0e-12)
  stock = trial(c, 115, 200, CONDITIONS[0], STOCK)
  stock_checks(stock)
  for field in ('offset', 'actual', 'target', 'requests', 'integral', 'limited', 'freeze_next', 'outputs', 'clipped'):
    np.testing.assert_array_equal(getattr(stock, field)[:, 0], getattr(a, field)[:, 0])
  other = STRAIGHT if bend else CURVE
  disabled, _ = run(c, mode=preview.BOTH._replace(roads=other))
  stock_checks(disabled)


@pytest.mark.parametrize('bit', range(len(VETOES)))
def test_all_vetoes_remain_binding(bit):
  c = case()
  c.plans.veto[:] = 1 << bit
  a, s = run(c)
  stock_checks(a)
  assert not s.addition.any()
  assert not possible(c, schedule(c), np.array([115])).any()


def test_prediction_cannot_leak_later_positions():
  c = case()
  a, b = run(c)
  # Beyond the cutoff, change geometry, future plans and measured outputs.
  c.plans.error[49:] = -0.22
  c.plans.future[49:] *= -1
  c.ticks.nominal[245:] = -0.0003
  c.ticks.actual[245:] = 0.2
  c.ticks.imu[245:] = -0.18
  c.outputs.torque[245:] = -0.16
  v, w = run(c)
  for name in ('requests', 'actual', 'outputs', 'target', 'delta', 'integral', 'lateral'):
    np.testing.assert_array_equal(getattr(a, name)[:129], getattr(v, name)[:129])
  np.testing.assert_array_equal(b.addition[:129], w.addition[:129])
  assert np.any(a.requests[135:] != v.requests[135:])


@pytest.mark.parametrize('issue', ['load', 'waiting', 'hands', 'turn', 'entry', 'inhibit', 'forecast', 'untrusted'])
def test_no_pressure_on_block(issue):
  c = case()
  f, t = c.plans, c.ticks
  if issue == 'load':
    t.roll[:] = -0.61
  elif issue == 'waiting':
    t.waiting[:] = True
  elif issue == 'hands':
    t.driver[:] = 75.0
  elif issue == 'turn':
    f.zone[:] = 0
  elif issue == 'entry':
    f.zone[::3] = CURVE
  elif issue == 'inhibit':
    t.inhibit[:] = True
  elif issue == 'forecast':
    f.future[:, 2] = 0.19
  else:
    f.future[:, 0] = np.nan
  a, s = run(c)
  stock_checks(a)
  assert not s.addition.any()


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('duration', [3, 20])
def test_intervention_between_two_images(direction, duration):
  c = case()
  at = 157
  end = at + duration
  c.ticks.contact[at:end] = True
  c.ticks.pressed[at:end] = True
  c.ticks.driver[at:end] = direction * 110
  c.ticks.inhibit[at:] = True
  a, s = run(c)
  cut = at - 115
  assert a.delta[:cut].any()
  assert not a.delta[cut:].any()
  # The new objective vanishes on the very first touch. The quantized
  # actuator may still be catching up with previously issued requests.
  tail = s.addition[cut - 1 : cut + duration]
  assert tail[0] > 0
  assert np.all(tail >= -1.0e-10)
  assert np.all(np.diff(tail)[tail[:-1] > 1.0e-10] < 0)
  assert not np.any(abs(s.addition[cut + 10 :]) > 1.0e-10)
  assert not np.any(a.clipped[:, 1] & ~a.clipped[:, 0])
  assert not np.any(a.freeze_next[:, 1] & ~a.freeze_next[:, 0])


def test_estimate_future_bend_only_from_current_image():
  c = case()
  x = np.linspace(0.0, 110.0, 33)
  target = 0.21
  y = x**2 * target / (2 * 30.0**2)
  geometry = np.tile(np.stack([x, y - 1.75, y + 1.75]), (len(c.plans), 1, 1))
  result = preview.lookahead(geometry, c.plans)
  np.testing.assert_allclose(result, target, atol=1.0e-8)
  geometry[20, 2, :] = geometry[20, 1, :] + 3.5 + np.where(x > 40.0, (x - 40.0) ** 2 * 0.002, 0.0)
  changed = preview.lookahead(geometry, c.plans)
  assert changed[20, -1] > 0.6
  np.testing.assert_equal(result[:20], changed[:20])
  assert not preview.agenda(c, changed).allowed[100:105].any()
  assert not np.isfinite(preview.lookahead(geometry[:, :, :3], c.plans)).any()
  with pytest.raises(ValueError):
    preview.agenda(c, changed[:2])


def test_history_and_pulse():
  c = case()
  x = run(c, count=1000)
  y = run(c, count=200)
  for field in ('requests', 'outputs', 'lateral', 'target', 'delta'):
    expected = getattr(y[0], field)
    np.testing.assert_array_equal(expected, getattr(x[0], field)[: len(expected)])
  assert not x[0].delta[200:].any()
  assert not x[1].addition[-100:].any()
  assert not schedule(c).allowed[:100].any()
  assert not schedule(c).allowed[~c.ticks.ok].any()
  with pytest.raises(ValueError):
    preview_trial(c, 115, 200, CONDITIONS[0], schedule(case(count=300)), 200)


def test_scoring_never_changes_the_simulation():
  c = case()
  f = c.plans
  index = np.array([115], dtype=np.int64)
  ns = np.array([f.ns[62]], dtype=np.int64)
  missing = np.zeros(len(f), bool)
  table = np.zeros((1, 2, 1), dtype=FIELDS).view(np.recarray)
  for j, signal in enumerate((0.20, -0.20)):
    labels = Labels(f.ns, np.full(len(f), signal), missing, missing, missing, missing)
    simulate(c, index, np.array([500]), CONDITIONS[0], schedule(c), labels, ns, table[:, j, 0])
  assert table.delta[0, 0, 0] == table.delta[0, 1, 0] < -0.01
  assert diagnostics(table)['changed'] == 1
  # Partial recovery doesn't count. Any worsening condition is retained.
  g = gains(np.array([0.16, -0.16, 0.14]), np.array([[[-0.02, 0.0]], [[0.03, 0.02]], [[0.0, 0.02]]]))
  assert g['recovered_15'] == g['lost_15'] == 1
  assert g['better_1cm'] == g['worse_1cm'] == 1


@pytest.mark.parametrize('k', range(3))
@pytest.mark.parametrize('side', [-1, 1])
def test_fast_return_already_planned(k, side):
  c = case(side)
  c.plans.future[:, k] = side * ((preview.REMAINING[k] - preview.BOTH.straight_slack) * 0.20 - 0.001)
  assert not schedule(c).allowed.any()
  stock_checks(run(c)[0])


@pytest.mark.parametrize('bend', [-0.35, 0.35])
def test_bend_exit_and_quiet_period(bend):
  c = case(bend=bend)
  ahead = np.full((len(c.plans), 3), bend)
  ahead[32, 2] = bend * 0.70
  scheduled = preview.agenda(c, ahead)
  assert schedule(c).allowed[160:170].all()
  assert not scheduled.allowed[160:170].any()
  assert scheduled.allowed[170:175].all()


def test_missing_or_early_history_fails_closed():
  c = case()
  x = c.plans
  x.error[19] = np.nan
  mean = preview.past_mean(x.ns, x.error)
  assert np.isnan(mean[:40]).all()
  np.testing.assert_allclose(mean[40:], 0.2)
  assert not schedule(c).allowed[:200].any()
  with pytest.raises(ValueError):
    preview.agenda(c, np.zeros((len(x), 3)), urgent=np.zeros(len(x) - 1, bool))


@pytest.mark.parametrize('bend', [0.0, 0.36, -0.36])
def test_independent_motion_in_both_directions(bend):
  scene = scenes.Scene(bend=bend, disturbance=0.02)
  paired = scenes.pair(scene, 800)
  assert paired['active_ticks'] > 0
  assert paired['after_integral_m_s'] < paired['before_integral_m_s']
  assert paired['after_outside_15_s'] <= paired['before_outside_15_s']
  forward = scenes.drive(scene, n=360)
  mirror = scenes.drive(scene._replace(initial=-scene.initial, bend=-bend, disturbance=-scene.disturbance), n=360)
  signed = [scenes.OFFSET, scenes.HEADING, scenes.ACCELERATION, scenes.SUPPORT, scenes.OUTPUT]
  np.testing.assert_allclose(forward[:, signed], -mirror[:, signed], atol=1.0e-10)
  assert not forward[:100, scenes.SUPPORT].any()


@pytest.mark.parametrize('block', [scenes.PARALLEL, scenes.CROSSING, scenes.CLOSED, scenes.UNCERTAIN, scenes.BLIND, scenes.CHANGE])
def test_synthetic_exclusions_match_disabled(block):
  scene = scenes.Scene(block=block)
  np.testing.assert_array_equal(scenes.drive(scene, n=220), scenes.drive(scene, preview.BOTH._replace(roads=0), n=220))


@pytest.mark.parametrize('block', [scenes.AVOID, scenes.HAND])
@pytest.mark.parametrize('delay', [1, 2, 3, 4])
@pytest.mark.parametrize(('wind', 'takeover', 'active'), [(0.0, 129, True), (0.04, 129, True), (0.0, 200, False)])
def test_synthetic_handover(block, delay, wind, takeover, active):
  scene = scenes.Scene(block=block, delay=delay, takeover=takeover, disturbance=wind)
  paired = scenes.pair(scene, 365)
  assert paired['pre_event']
  assert paired['active_at_onset'] == active
  if not active:
    assert paired['residual_ticks'] == 0
  assert paired['new_pressure'] == paired['residual_grew'] == 0
  assert paired['new_clip'] == paired['new_cap'] == paired['new_freeze'] == 0
  assert paired['residual_ticks'] <= 10
  with pytest.raises(ValueError):
    scenes.drive(scene._replace(delay=0), n=125)


def test_synthetic_draws_are_repeatable():
  a = list(scenes.varied(5, 3163))
  assert a == list(scenes.varied(5, 3163))
  assert a != list(scenes.varied(5, 196))
  assert all(scene.block in (scenes.HAND, scenes.AVOID) for scene in a)
  assert all(1 <= scene.delay <= 4 for scene in a)


def test_first_press_leaves_a_loading_margin():
  c = case()
  a = c.ticks[115]
  design = preview.BOTH
  data = preview.trace(2, 2, 0.0)
  sent = np.zeros(2)
  # The primary request is already taking most of the next loading
  # step. No additional movement may begin in this tick.
  data.neutral[0] = 1.25 / preview.UNIT
  request, _ = preview.issue(a, 0, 0, sent, 0.0, 0.0, data, -0.06 / a.speed**2, False, design)
  assert request == data.neutral[0]
  assert data.constrained[0] and data.addition[0] == 0.0
  data.neutral[0] = 1.0 / preview.UNIT
  request, _ = preview.issue(a, 0, 0, sent, 0.0, 0.0, data, -0.06 / a.speed**2, False, design)
  assert request > data.neutral[0]


def test_fresh_turn_exclusion_cancels_and_declines():
  c = case()
  entry = 32
  seen = np.arange(len(c.plans)) >= entry
  q = preview.agenda(c, np.zeros((len(c.plans), 3)), urgent=seen)
  cut = int(np.nonzero(c.ticks.frame[115:] >= entry)[0][0])
  a, s = preview_trial(c, 115, 200, CONDITIONS[0], q, 200)
  assert np.any(a.delta[:cut])
  assert not np.any(a.delta[cut:])
  tail = s.addition[cut - 1 :]
  assert np.all(np.diff(abs(tail))[abs(tail[:-1]) > 1.0e-10] < 0)
  assert not np.any(abs(tail[15:]) > 1.0e-10)
  assert not np.any(a.clipped[:, 1] & ~a.clipped[:, 0])


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('k', [0, 1, 2])
def test_straight_tolerance_does_not_extend_into_curves(side, k):
  for bend in (0.0, -0.35, 0.35):
    c = case(side, bend)
    c.plans.future[:, k] = side * (preview.REMAINING[k] * 0.20 - 0.001)
    assert schedule(c).allowed.any() == (bend == 0.0)
    if bend:
      stock_checks(run(c)[0])


@pytest.mark.parametrize('gain, lag', [(0.9, 0.75), (1.0, 1.0), (1.1, 1.25)])
def test_response_from_past_measurements_only(gain, lag):
  # Generate a second-order motion without using the fitting implementation.
  state = preview.observer()
  offset, bank, scale = 0.02, 0.2, 2.6
  a, rate = bank, 0.0
  for i, u in enumerate((0.01, 0.04, -0.04, 0.05, 0.02, 0.01, 0.03, -0.05, -0.03, 0.04, 0.02, 0.05)):
    before = a
    goal = (bank + offset - a - u * gain * scale) / (0.18 * lag)
    rate += 0.01 * (goal - rate) / (0.035 * lag + 0.01)
    a += 0.01 * rate
    state = preview.measure(state, preview.BOTH, before, a, u, scale, bank, offset)
    if i < 8:
      assert not state.response.identified
  result = state.response
  assert result.identified and state.settled == 12
  assert result.beta == pytest.approx(0.035 * lag / (0.035 * lag + 0.01))
  assert result.scale == pytest.approx(0.01**2 / ((0.035 * lag + 0.01) * 0.18 * lag))
  assert result.force / result.scale == pytest.approx(gain)
  # A heavier load starts a fresh fit without erasing the tail being
  # propagated from commands that have already reached the plant.
  state = preview.measure(state, preview.BOTH, bank + 0.65, bank + 0.60, 0.0, scale, bank, offset)
  assert state.response == result and state.settled == 0 and not state.moments.any()
  state = preview.measure(state, preview.BOTH, bank + 0.60, bank, 0.01, scale, bank, offset)
  assert state.settled == 1 and state.response == result


def test_no_response_fabricated_from_constant_or_impossible_motion():
  for gain in (0.0, 0.7, 1.3):
    state = preview.observer()
    a, rate = 0.0, 0.0
    for i in range(30):
      u = 0.05 * np.sin(i) if gain else 0.0
      before = a
      rate += 0.01 * ((-u * gain * 2.6 - a) / 0.18 - rate) / 0.045
      a += 0.01 * rate
      state = preview.measure(state, preview.BOTH, before, a, u, 2.6, 0.0, 0.0)
    assert state.response == preview.NOMINAL
    state = preview.measure(state, preview.BOTH, a, np.nan, 0.0, 2.6, 0.0, 0.0)
    assert not state.moments.any() and state.settled == 0


def test_recorded_proposal_is_separate_from_response_and_replay():
  c = case()
  c.ticks.contact[300:350] = True
  c.ticks.waiting[420:480] = True
  q = schedule(c)
  amounts, fit = recorded_requests(c, q)
  assert np.any(amounts) and not fit.any()
  assert not amounts[300:350].any() and not amounts[420:480].any()
  audit, frames = recorded(c, q)
  assert audit['blocked_while_offered'] == 0
  assert audit['offered'] == np.count_nonzero(amounts) == frames.sum() == audit['without_fit']
  c.ticks.actual[800:] = 0.65
  altered, _ = recorded_requests(c, q)
  np.testing.assert_array_equal(amounts[:800], altered[:800])
  assert not altered[800:].any()


def test_wait_for_fresh_lightly_loaded_motion():
  c = case()
  a, _ = run(c)
  assert not a.delta[: preview.BOTH.settle_ticks].any()
  assert np.any(a.delta[preview.BOTH.settle_ticks :])
  c.ticks.actual[115] = 0.63
  a, _ = run(c)
  assert not a.delta[: preview.BOTH.settle_ticks + 1].any()


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('k', [3, 4, 5])
def test_two_recent_crossings_in_the_same_bend(side, k):
  c = case(side, 0.35)
  c.plans.future[:, 3:] = side * 0.08
  c.plans.future[31, k] = -side * 0.015
  c.plans.future[33, k] = -side * 0.020
  allowed = schedule(c).allowed
  for frame, expected in [(30, True), (31, True), (32, True), (33, False), (34, True)]:
    assert np.all(allowed[c.ticks.frame == frame] == expected)
  c.plans.future[33:, k] = -side * 0.03
  assert not schedule(c).allowed[c.ticks.frame >= 33].any()


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('pending', ['sent', 'sensed', 'previous', 'active'])
def test_primary_overtakes_assistance(direction, pending):
  c = case()
  tick = c.ticks[115]
  data = preview.trace(3, 2, 0.0)
  # The request is very close to the actuator boundary. Projecting it
  # back into the release interval must not create opposite pressure.
  sent = np.zeros(3)
  data.neutral[:] = 0.0
  data.addition[:] = 0.0
  sensed, base = 0.0, 0.0
  change = 0.0
  first = 2
  if pending == 'sent':
    first = 0
    sent[0] = direction * 0.2 / preview.UNIT
    data.addition[0] = sent[0]
  elif pending == 'sensed':
    base = -direction / preview.UNIT
  else:
    sent[1] = direction / preview.UNIT
    data.addition[1] = sent[1]
    if pending == 'active':
      change = -direction * 0.05 / tick.speed**2
  data.neutral[2] = direction * 3.48 / preview.UNIT
  request, _ = preview.issue(tick, 2, first, sent, sensed, base, data, change, False, preview.BOTH)
  assert request == data.neutral[2]
  assert data.addition[2] == 0.0 and data.constrained[2]


@pytest.mark.parametrize(('bend', 'expected'), [(0.0, 'straight'), (-0.29, 'straight'), (0.30, 'curve'), (-0.48, 'curve')])
def test_generated_roads_are_grouped_by_demand_before_feedback(bend, expected):
  assert scenes.road_class(scenes.Scene(bend=bend)) == expected


@pytest.mark.parametrize('side', [-1.0, 1.0])
def test_wheel_frame_reserve_for_sustained_bends(side):
  c = case(side, side * 0.40)
  ahead = np.full((len(c.plans), 3), side * 0.40)
  a = preview.agenda(c, ahead)
  # Road demand alone leaves ample room. After the conversion to wheel
  # demand, plus a full pulse and a margin, the bend is too heavily loaded.
  room = preview.BOTH.reserve - 0.05
  assert 0.40 + preview.BOTH.peak < room
  assert abs(preview.wheel_demand(side * 0.40)) + preview.BOTH.peak > room
  assert not a.allowed.any()
  c.plans.road = side * 0.35
  assert preview.agenda(c, ahead * 0.875).allowed.any()


@pytest.mark.parametrize('bend,bank,delay', [(0.46, -0.03, 3), (0.44, -0.05, 2), (-0.45, 0.03, 3)])
@pytest.mark.parametrize('mirror', [-1, 1])
def test_reserve_in_banked_synthetic_handover(bend, bank, delay, mirror):
  scene = scenes.Scene(initial=mirror * 0.26, bend=mirror * bend, bank=mirror * bank, delay=delay, block=scenes.HAND, takeover=110)
  m = scenes.pair(scene, 800)
  assert m['active_ticks'] == m['changed_ticks'] == m['new_clip'] == m['new_freeze'] == 0


@pytest.mark.parametrize('noise,fixed', [(False, False), (False, True), (True, False)])
def test_plant_perturbation_is_shared_and_never_reads_later_feedback(noise, fixed):
  c = case(bend=0.35)
  stress = Plant(0.9, 1.25, noise, fixed)
  c.ticks.actual[150:165] += 0.01
  idx = 115
  a, _ = preview_trial(c, idx, 200, CONDITIONS[0], schedule(c), 200, stress)
  baseline, _ = preview_trial(c, idx, 200, CONDITIONS[0], schedule(c, preview.BOTH._replace(roads=0)), 200, stress)
  stock_checks(baseline)
  assert np.any(a.delta)
  for field in ('requests', 'actual', 'outputs', 'target', 'integral', 'freeze_next'):
    np.testing.assert_array_equal(getattr(baseline, field)[:, 0], getattr(a, field)[:, 0])
  c.ticks.actual[245:] -= 0.07
  c.outputs.torque[245:] -= 0.03
  changed, _ = preview_trial(c, idx, 200, CONDITIONS[0], schedule(c), 200, stress)
  np.testing.assert_array_equal(a.requests[:125], changed.requests[:125])
  assert bool(np.any(a.requests[140:] != changed.requests[140:])) is noise


@pytest.mark.parametrize('gain,lag', [(np.nan, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, np.inf)])
def test_invalid_plant_is_rejected(gain, lag):
  c = case()
  with pytest.raises(ValueError, match='response assumptions'):
    preview_trial(c, 115, 200, CONDITIONS[0], schedule(c), 200, Plant(gain, lag, False, False))


@pytest.mark.parametrize('side', [-1, 1])
def test_followup_aligns_driver_at_delivery_and_distinguishes_reduced_assistance(side):
  c = case()
  start = 115
  run, detail = preview_trial(c, start, 1000, CONDITIONS[0], schedule(c), 200)
  run.outputs.fill(0.0)
  detail.addition.fill(0.0)
  c.ticks.contact.fill(False)
  c.ticks.driver.fill(0.0)
  # Each selected output is published 2 ms before the next control
  # sample in this timeline. A future contact must not be counted.
  for tick, original, updated, contact in ((199, 0, -5, True), (200, 2, 1, True), (400, 0, -9, False), (500, -3, -5, True), (900, -1, -2, True)):
    position = start + tick
    k = position + 1 - run.first_output
    assert c.ticks.time[position] < c.outputs.ns[run.first_output + k] < c.ticks.time[position + 1]
    run.outputs[k] = side * np.array([original, updated]) / preview.UNIT
    c.ticks.contact[position] = contact
    c.ticks.driver[position] = side * 100.0 if contact else 0.0
  c.ticks.contact[start + 401] = True
  c.ticks.driver[start + 401] = side * 100.0
  detail.addition[500] = 1 / preview.UNIT
  tails = np.zeros((1, 2, 1), dtype=TAILS).view(np.recarray)
  row = tails[0, 0, 0]
  residuals(c, start, run, detail, row)
  np.testing.assert_array_equal(row.contact, [2, 2, 1])
  np.testing.assert_array_equal(row.driver_difference, [1, 2, 1])
  np.testing.assert_array_equal(row.delivery_opposes, [1, 2, 1])
  np.testing.assert_array_equal(row.stronger, [0, 2, 1])
  np.testing.assert_array_equal(row.direct_overlap, [0, 1, 0])
  np.testing.assert_allclose(row.opposed_units, [1, 2, 1])
  measurements = np.zeros(tails.shape, dtype=FIELDS).view(np.recarray)
  measurements.proposals.fill(1)
  tails[0, 1, 0] = row
  summary = tail_counts(measurements, tails, np.array([1000]))
  assert summary['delivery_opposes_after'] == summary['contact_after'] == summary['stronger_after'] == 1
  assert summary['max_opposed_units'] == pytest.approx(2.0)
  assert summary['direct_overlap_middle'] == summary['direct_overlap_final'] == 0


def test_response_matrix_tracks_partial_and_complete_followup(tmp_path):
  c = case(count=1500)
  f = c.plans
  missing = np.zeros(len(f), bool)
  labels = Labels(f.ns, np.full(len(f), 0.20), missing, missing, missing, missing)
  index, length, pos = np.array([115, 215, 315]), np.array([1000, 500, 200]), np.array([62, 82, 102])
  s = schedule(c)
  for name in ('recorded', 'response_dense', 'fixed', 'recorded_dense'):
    duration = length if name in ('recorded', 'recorded_dense') else np.full(len(length), 200)
    info = stress_check([c, c], [s, s], labels, index, duration, pos, 3, name, tmp_path)
    assert info['varied']['changed'] == 3
    assert len(info['conditions']) == 9
    with np.load(tmp_path / f'stress_{name}.npz', allow_pickle=False) as data:
      assert data['metrics'].shape == (3, 2, 9)
      np.testing.assert_array_equal(data['reference_ns'], f.ns[pos])
      if name in ('recorded', 'recorded_dense'):
        assert info['followup']['varied']['complete_active'] == 1
        assert info['followup']['varied']['short_active'] == 2
        assert not data['tails']['output'][1:, :, :, 1:].any()
      else:
        assert 'tails' not in data and 'followup' not in info
    with pytest.raises(ValueError):
      stress_check([c], [s], labels, index, duration, pos, 0, name, tmp_path)
  check_shared_starts(tmp_path, index, index)
  with pytest.raises(ValueError, match='start indices'):
    check_shared_starts(tmp_path, index[::-1], index)
  dense = tmp_path / 'stress_recorded_dense.npz'
  with np.load(dense, allow_pickle=False) as inp:
    saved = {k: inp[k] for k in inp.files}
  saved['tails']['output'][0, 0, 0, 1] += 1
  np.savez(dense, **saved)
  with pytest.raises(ValueError, match='tails'):
    check_shared_starts(tmp_path, index, index)


@pytest.mark.parametrize('side', [-1, 1])
def test_straight_requires_two_successive_observations(side):
  c = case(side)
  f = c.plans
  f.error[35] = side * preview.BOTH.straight_min
  allowed = schedule(c).allowed
  assert allowed[170:175].all()
  assert not allowed[175:185].any()
  assert allowed[185:190].all()
  ahead = np.zeros((len(f), 3))
  for j in (34, 35, 36, 37):
    assert scenes.moving_clear(scenes.Scene(), j, f, preview.BOTH, ahead) == allowed[5 * j]
  f.error[36:] = -side * 0.25
  np.testing.assert_array_equal(allowed[:180], schedule(c).allowed[:180])


@pytest.mark.parametrize('side', [-1, 1])
def test_sustained_bend_return_needs_no_extra_support(side):
  c = case(side, side * 0.35)
  f = c.plans
  # A 6 cm residual clears the existing quarter-distance check at
  # 1.5 s. One quick prediction is insufficient to cancel the pulse.
  f.future[35:38, 2] = side * 0.06
  allowed = schedule(c).allowed
  assert allowed[175:180].all()
  assert not allowed[185:190].any()
  assert allowed[195:200].all()
  ahead = np.tile(f.road[:, None], (1, 3))
  for j in range(34, 40):
    assert scenes.moving_clear(scenes.Scene(), j, f, preview.BOTH, ahead) == allowed[5 * j]
  f.future[:, 2] = side * 0.06
  stock_checks(run(c)[0])


@pytest.mark.parametrize('side', [-1, 1])
def test_static_hypothesis_uses_only_deliveries_and_current_load(side):
  # The same observation could be motion or a disturbance in the
  # wheel signal. A nominally stuck rack is a veto, never authority.
  anchored = preview.static_anchor(np.nan, True, side * 0.65, side * 0.50, 0.0, 2.6, 0.0, 0.0)
  assert anchored == side * 0.65
  assert preview.static_anchor(anchored, False, side * 0.50, side * 0.20, 0.0, 2.6, 0.0, 0.0) == anchored
  assert np.isnan(preview.static_anchor(anchored, False, 0.50, 0.20, side * 0.05, 2.6, 0.0, 0.0))
  assert np.isnan(preview.static_anchor(anchored, False, 0.50, 0.20, 0.0, 2.6, side * 0.10, 0.0))
  assert np.isnan(preview.static_anchor(np.nan, False, side * 0.65, side * 0.5, 0.0, 2.6, 0.0, 0.0))
  assert preview.static_anchor(np.nan, False, side * 0.65, side * 0.65, 0.0, 2.6, 0.0, 0.0) == anchored


def test_heavy_load_before_the_fork_and_after_an_unknown_input():
  c = case()
  t = c.ticks
  assert preview.prior_recovery(t, 115) == 0
  t.actual[110] = -0.68
  deadline = t.time[110] + preview.RECOVERY
  assert preview.prior_recovery(t, 115) == deadline
  a, _ = run(c)
  early = t.time[115 : 115 + len(a.delta)] < deadline
  assert not a.delta[early].any() and a.delta[~early].any()
  assert preview.prior_recovery(t, 164) == 0
  t.actual[110] = np.nan
  assert preview.prior_recovery(t, 115) == deadline
  assert preview.recovery_deadline(0, t.time[110], np.nan, 0.0) == deadline
  t.ok[112] = False
  assert preview.prior_recovery(t, 115) == t.time[112] + preview.RECOVERY
  t.actual[150] = 0.99
  assert preview.prior_recovery(t, 115) == t.time[112] + preview.RECOVERY


def test_recorded_guard_survives_fit_reset_and_releases_after_evidence():
  c = case()
  t = c.ticks
  t.actual[150:154] = 0.65
  c.outputs.torque[240] = 0.10
  signal, _ = recorded_requests(c, schedule(c))
  assert signal[130:150].any()
  assert not signal[150:241].any()
  assert signal[245:260].any()
