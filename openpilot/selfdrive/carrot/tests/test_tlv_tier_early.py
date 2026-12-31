"""Early braking of tier 1 for a proven signal, see EARLY_RANGE_K in tlv_stop_tiers.py."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot.carrot_functions import CarrotPlanner
from openpilot.selfdrive.carrot.signal_stop_prepare import PrepareAccel
from openpilot.selfdrive.carrot.tests.test_tlv_tier_range import DT, tier_in
from openpilot.selfdrive.carrot.tlv_stop_tiers import (
  EARLY_A_END, EARLY_A_LATE, EARLY_AHEAD, EARLY_DECEL, EARLY_MAX_S, EARLY_MIN_S, EARLY_PAST_M, EARLY_PROOF_S, EARLY_RANGE_B, EARLY_RANGE_K, SOFT_DECEL,
  SOFT_FAST_NOCUE_S, SOFT_FAST_TIMEOUT_COOLDOWN_S, SOFT_MAX_MOVING_S, SOFT_MIN_MPS, SOFT_NOCUE_H_S, TIER_H_S, TlvStopTiers,
)

NO_RED = dict(raw_red=False, conf=False, gated_red=False, proven=False, seen=False)


class Car:
  """drives towards a red signal whose stop line is `left` metres ahead"""

  def __init__(self, v=16.7, left=130.):
    self.tiers, self.t, self.v, self.left, self.caps = TlvStopTiers(), 0., v, left, []

  def go(self, seconds, v=None, off=0., seen=True, **kw):
    """`off`: the light is seen this much farther away. The caps of these ticks -> self.caps"""
    self.v, self.caps = v or self.v, []
    for _ in range(round(seconds / DT)):
      range_m = max(self.left + off + EARLY_RANGE_B, 1.) / EARLY_RANGE_K if seen else 0.
      self.tiers.update(tier_in(round(self.t, 4), v=self.v, range_m=range_m, **{"proven": True, **kw}))
      self.caps.append(self.tiers.accel_cap())
      self.t, self.left = self.t + DT, self.left - self.v * DT
    return self

  @property
  def need(self):
    return self.v ** 2 / 2 / self.left


def test_a_proven_signal_asks_for_what_the_stop_needs():
  car = Car().go(1.5)
  assert car.tiers.early and car.caps[-1] == pytest.approx(-car.need, abs=.03) and car.need > 1.3
  assert min(car.caps[:round(EARLY_MIN_S / DT)]) >= -SOFT_DECEL


@pytest.mark.parametrize("start,kw", [
  (dict(), dict(proven=False)), (dict(), dict(conf=False)), (dict(left=210.), dict()),
  (dict(left=16.7 ** 2 / 2 / EARLY_A_LATE - 2.), dict()), (dict(v=12.4, left=70.), dict()), (dict(), dict(steer_ok=False))])
def test_otherwise_nothing_changes(start, kw):
  """not proven, only suspected, far enough away, too late for a comfortable stop, slow, or in a turn"""
  car, other = Car(**start).go(1., **kw), Car(**start).go(1., **{**kw, "proven": False})
  assert not car.tiers.early and car.caps == other.caps


def test_the_limit_holds_and_a_short_proof_is_not_enough():
  assert min(Car(left=70.).go(1.).caps) == -EARLY_DECEL   # needs 2.6 in the end
  car = Car(left=150.)
  for _ in range(12):   # a proof of 0.2 s, again and again
    car.go(.2).go(.3, proven=False)
    assert not car.tiers.early


def test_it_ends_when_little_is_needed_and_the_car_does_not_speed_up_again():
  car = Car().go(1.5).go(.5, v=12.6)
  assert car.need > EARLY_A_END + .05 and car.tiers.early
  car.go(.2, v=11.)
  assert car.need < EARLY_A_END and not car.tiers.early and car.tiers.early_hold
  assert max(car.go(1., v=10.).caps) <= 0.
  # a new need has to last again
  car.v, car.left = 14., 60.
  assert not car.go(EARLY_MIN_S - .1).tiers.early and car.go(.2).tiers.early


@pytest.mark.parametrize("early", [True, False])
def test_below_30_kph_only_the_braking_that_the_stop_needs_goes_on(early):
  cue = dict(rx=.7, stop_x=0.)   # the model slows down (-1.0 without an end above 30 km/h) but knows no line
  car = Car(left=100.).go(1.5, proven=early, **cue)
  car.go(.1, v=SOFT_MIN_MPS - .1, proven=early, **cue)
  if not early:
    assert car.caps[-1] is None   # as before
    return
  car.left = 48.
  car.go(EARLY_PROOF_S + 1., v=7.8, **cue)
  assert car.tiers.early and car.caps[-1] == pytest.approx(-car.need, abs=.05)
  car.go(.5, v=5., **cue)
  assert car.caps[-1] == 0. and car.tiers.soft_active and car.tiers.early_hold
  assert car.go(.1, go=True).caps[-1] is None


def test_the_model_ends_the_stop():
  car = Car(left=100.).go(1.5, rx=.7)
  far = dict(rx=.7, stop_x=car.left)
  assert car.tiers.committed and car.go(.5, **far).tiers.early
  car.go(.1, v=SOFT_MIN_MPS - .1, **far)
  assert car.caps[-1] == 0. and car.tiers.early_hold
  car.left = 30.
  assert min(car.go(1., v=7., **far).caps) == 0.


def test_it_does_not_go_on_forever_without_the_model():
  car = Car(v=24., left=320.).go(EARLY_MAX_S)   # above 80 km/h tier 1 ends after 4.5 s otherwise
  assert car.tiers.early
  assert not car.go(.5).tiers.early and not car.go(1.).tiers.early
  car = Car(v=24., left=330.).go(1.)
  assert car.go(EARLY_MAX_S, model_stop=True).tiers.early


@pytest.mark.parametrize("v0,left,slow", [(16.7, 130., 6.5), (24., 280., 6.5), (16.7, 130., 9.)])
@pytest.mark.parametrize("kw", [dict(proven=False), dict(proven=False, seen=False), dict(proven=False, off=80.)])
def test_afterwards_the_car_neither_speeds_up_before_the_line_nor_crawls_on_behind_it(v0, left, slow, kw):
  """The red stays, the model never stops, and the light is no longer proven, has no distance or is another one."""
  car = Car(v0, left).go(1.5)
  assert car.tiers.early
  car.left = 7.5 * slow + EARLY_PROOF_S * slow
  car.go(EARLY_PROOF_S, v=slow)
  line = car.t + car.left / slow
  assert SOFT_MAX_MOVING_S > line - car.t > SOFT_FAST_NOCUE_S
  car.go(line - car.t, **kw)
  assert None not in car.caps and max(car.caps) <= 0. and car.tiers.early_hold
  car.go(EARLY_PAST_M / slow + .2, **kw)
  assert car.caps[0] == 0. or slow > SOFT_MIN_MPS
  assert car.caps[-1] is None and not car.tiers.early_hold
  assert set(car.go(1., v=12., **kw).caps) == {None}   # over for this red


def test_it_holds_the_car_at_low_speed_for_a_limited_time_and_distance():
  """The red stays and stays proven: the range no longer falls, or it is the one of the next light."""
  for slow, off in ((2., 0.), (6.5, 120.), (4., 120.)):
    car = Car(left=100.).go(1.5)
    car.left = 20.
    car.go(EARLY_PROOF_S, v=slow, off=off)
    left = car.left
    car.go(SOFT_MAX_MOVING_S + .2, off=off)
    held = sum(cap is not None for cap in car.caps) * DT
    assert car.caps[-1] is None and 5. < held <= SOFT_MAX_MOVING_S + .1
    assert left - held * slow > -EARLY_PAST_M - 100. * EARLY_AHEAD


def test_one_look_of_the_model_does_not_make_the_hold_longer():
  car = Car().go(2.).go(.05, v=8., model_stop=True)
  assert car.tiers.early_hold and car.tiers.soft_stop_seen
  car.go(SOFT_MAX_MOVING_S - .5, v=1.)
  assert car.tiers.early_hold
  assert car.go(1.).caps[-1] is None


def test_it_does_not_brake_on_in_the_crossing():
  """the red came late and the model plans no stop: the car is over the line at 35 km/h"""
  car = Car(left=75.).go(1.)
  assert car.tiers.early
  car.v, car.left = 9.7, 1.
  car.tiers._odo = car.tiers._line - 1.
  assert car.go(.05).tiers.early
  car.go(.3)
  assert not car.tiers.early and car.caps[-1] >= -SOFT_DECEL


def test_a_red_no_longer_proven_at_high_speed_times_out_as_before():
  car = Car(v=25., left=330.).go(1.)
  assert car.tiers.early and car.tiers.early_hold
  car.go(EARLY_PROOF_S + SOFT_FAST_NOCUE_S + .2, proven=False)
  assert car.caps[-1] is None and car.tiers.last_fast_timeout_t is not None


@pytest.mark.parametrize("kw", [dict(go=True), dict(gas=True), dict(lead=True), dict(enabled=False)])
def test_green_driver_and_lead_end_it(kw):
  car = Car().go(1.).go(.6, **kw)
  assert car.caps[-1] is None and not car.tiers.early_hold


@pytest.mark.parametrize("kw", [dict(blinker=True), dict(steer_ok=False), dict(brake=True)])
def test_a_turn_or_the_brake_ends_it(kw):
  car = Car().go(1.).go(.1, **kw)
  assert not car.tiers.early and not car.tiers.early_hold and car.caps[-1] >= -SOFT_DECEL
  back = Car().go(1.).go(2., **kw).go(1., v=12.)   # below 45 km/h it does not come back after the turn, but above
  assert not back.tiers.early and not back.tiers.early_hold and back.need > 1.
  assert Car().go(1.).go(.5, **kw).go(.5).tiers.early
  assert car.go(.1, v=SOFT_MIN_MPS - .1, **kw).caps[-1] is None


def test_not_after_a_red_that_timed_out():
  car = Car(v=24., left=700.).go(SOFT_FAST_NOCUE_S + .2, proven=False, seen=False)
  assert car.tiers.last_fast_timeout_t is not None and car.caps[-1] is None
  car.go(TIER_H_S + .2, **NO_RED)
  car.left = 260.
  car.go(2.)
  assert set(car.caps) == {None} and not car.tiers.early
  car.left = 1200.
  car.go(SOFT_FAST_TIMEOUT_COOLDOWN_S - 4.)
  car.left = 230.
  assert car.go(2.).tiers.early


def test_it_never_waits_behind_a_lead():
  """The proof alone starts nothing: when the car ahead is gone, the need has to last again."""
  car = Car().go(2., lead=True)
  assert not car.tiers.early and not car.tiers.early_used
  assert not car.go(EARLY_MIN_S - .1).tiers.early and car.go(.2).tiers.early


def test_a_lost_red_asks_for_no_more_and_ends():
  car = Car().go(1.5)
  last = car.caps[-1]
  car.go(SOFT_NOCUE_H_S - DT, **NO_RED)
  assert min(car.caps) >= last - 1e-6 and car.tiers.early
  car.go(.2, **NO_RED)
  assert car.caps[-1] == 0. and car.tiers.early_hold and not car.tiers.early
  car.go(TIER_H_S, **NO_RED)
  assert car.caps[-1] is None and not car.tiers.early and not car.tiers.early_hold


def test_it_ends_without_a_new_proof():
  car = Car().go(1.5)
  car.go(EARLY_PROOF_S - .1, proven=False)
  assert car.tiers.early
  car.go(.2, proven=False)
  assert not car.tiers.early and car.caps[-1] >= -SOFT_DECEL


def test_another_light_or_a_held_value_does_not_move_the_line():
  car, same = Car().go(2.).go(.6, off=70.), Car().go(2.6)
  assert car.caps[-1] == pytest.approx(same.caps[-1], abs=.03)
  car = Car().go(2.)
  held = (car.left + EARLY_RANGE_B) / EARLY_RANGE_K
  for _ in range(16):   # carrot_serv holds the last value for 0.8 s
    car.tiers.update(tier_in(round(car.t, 4), v=car.v, range_m=held, proven=True))
    car.t, car.left = car.t + DT, car.left - car.v * DT
  assert car.tiers.accel_cap() >= -car.need - .03 and len({line for _, line in car.tiers._lines}) > 1


@pytest.mark.parametrize("early,rate", [(True, PrepareAccel.EARLY_RAMP), (False, .25)])
def test_the_brake_comes_and_goes_faster_than_the_soft_one(early, rate):
  accel, a = PrepareAccel(), 0.
  for _ in range(20):
    a = accel.apply(0., a, DT, True, follow_target=True, floor_override=-1.5, early=early)
  assert a == pytest.approx(-rate)
  for _ in range(100):
    a = accel.apply(0., a, DT, True, follow_target=True, floor_override=-9., early=early)
    assert a >= -EARLY_DECEL
  low = a
  for _ in range(10):
    a = accel.apply(0., a, DT, True, follow_target=True, floor_override=0., early=early)
  assert a - low == pytest.approx((PrepareAccel.EARLY_RAMP if early else PrepareAccel.RAMP_UP) / 2)


@pytest.mark.parametrize("hold", [True, False])
def test_the_planner_keeps_the_car_from_speeding_up(hold):
  path = Path(__file__).parents[2] / "controls/lib/longitudinal_planner.py"
  cls = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef) and n.name == "LongitudinalPlanner")
  names = {}
  exec(compile(ast.Module([n for n in cls.body if getattr(n, "name", "") == "apply_signal_stop_prepare"], type_ignores=[]), str(path), "exec"), names)
  NS = SimpleNamespace
  planner = NS(output_a_target=1., output_v_target_now=20., output_j_target_now=1., output_should_stop=False, mpc=NS(mode="acc"), dt=DT,
               a_desired=1., coasting_target=70.)
  sm = {"carState": NS(gasPressed=False, brakePressed=False, aEgo=0., vEgo=8.), "radarState": NS(leadOne=NS(status=False), leadTwo=NS(status=False))}
  names["apply_signal_stop_prepare"](planner, sm, NS(tlv_soft_active=True, tlv_soft_cap=0., tlv_soft_early=True, tlv_soft_hold=hold), False)
  assert planner.output_a_target == (0. if hold else 1.)


def test_the_planner_reads_the_proof_with_the_range():
  man = SimpleNamespace(tlvProven=True)
  dummy = SimpleNamespace(_read_tlv_range_m=lambda sm: 80.)
  assert CarrotPlanner._read_tlv_proven(dummy, {"carrotMan": man}) is True
  dummy._read_tlv_range_m = lambda sm: 0.
  assert CarrotPlanner._read_tlv_proven(dummy, {"carrotMan": man}) is False
