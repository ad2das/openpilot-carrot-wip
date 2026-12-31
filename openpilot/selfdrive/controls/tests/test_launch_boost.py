"""Launch boost: behind a lead that gets away the Palisade falls short of the request, so LongControl asks for more.
Launch shape: the K5 answers an even request with a surge, a hole and a surge, so LongControl evens it out."""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.tests.test_stop_law import AGE, LIMITS, NominalPlant, make_control, tick_inputs
from openpilot.selfdrive.controls.lib import longcontrol as lc

KPH = 1 / 3.6
CAR_LIMITS = (-4.0, 2.5)


def ticks(control, kph, a_target, away=3.0, n=1, lead=True, speed_error=0.0, active=True, gap=30.0, steer=0.0, limits=LIMITS):
  """Commands of the real LongControl at a fixed speed; the lead is `away` m/s faster than us."""
  plant = NominalPlant(kph * KPH, a_target)
  out = []
  for _ in range(n):
    cs, plan, radar = tick_inputs(plant, gap, v_lead=plant.v + away, lead_status=lead, a_target=a_target,
                                  v_target_now=plant.v + speed_error, should_stop=False)
    cs.steeringAngleDeg = steer
    out.append(float(control.update(active, cs, plan, limits, AGE, radar)[0]))
  return np.array(out)


def started(monkeypatch, fingerprint="HYUNDAI_PALISADE"):
  """In control and standing still, about to go."""
  control, _ = make_control(monkeypatch, fingerprint=fingerprint)
  ticks(control, 0.0, 0.0)
  return control


def settled(monkeypatch, fingerprint, *args, **kwargs):
  return ticks(started(monkeypatch, fingerprint), *args, n=300, **kwargs)[-1]


def ordinary(monkeypatch, *args, **kwargs):
  """A car without any launch correction."""
  with monkeypatch.context() as m:
    m.setattr(lc, "LAUNCH_SHAPE_CARS", ())
    return settled(m, "KIA_K5_DL3_24", *args, **kwargs)


def boosted(request):
  return request + min(lc.LAUNCH_BOOST_GAIN * (request - lc.LAUNCH_BOOST_FREE_ACCEL), 0.4)


@pytest.mark.parametrize("kph", (2.0, 6.0, 10.0))
def test_a_start_behind_a_lead_asks_for_more_on_the_palisade_only(monkeypatch, kph):
  assert ordinary(monkeypatch, kph, 1.2) == pytest.approx(1.2, abs=0.02)
  assert settled(monkeypatch, "HYUNDAI_PALISADE", kph, 1.2) == pytest.approx(boosted(1.2), abs=0.02)


@pytest.mark.parametrize(("kph", "a_target", "kwargs"), [
  (14.1, 1.8, {}), (30.0, 1.8, {}), (100.0, 1.0, {}),                             # faster
  (6.0, 0.3, {}), (6.0, 0.0, {}), (6.0, -0.6, {}), (6.0, -3.0, {}),               # creeping and braking
  (6.0, 1.2, {"away": 0.5}), (6.0, 1.2, {"away": 0.0}), (6.0, 1.2, {"away": -2.0}),  # the lead does not get away
  (6.0, 1.2, {"lead": False}), (6.0, 1.2, {"away": float("nan")}),
  (6.0, 1.2, {"gap": 3.9}), (6.0, 1.2, {"steer": 46.0}), (6.0, 1.2, {"steer": -46.0}),  # too close, turning
])
def test_everything_else_is_unchanged(monkeypatch, kph, a_target, kwargs):
  assert settled(monkeypatch, "HYUNDAI_PALISADE", kph, a_target, **kwargs) == \
    ordinary(monkeypatch, kph, a_target, **kwargs)


@pytest.mark.parametrize(("a_target", "added"), [(0.9, 0.36), (1.0, 0.4), (1.5, 0.4)])
def test_boost_has_an_upper_limit(monkeypatch, a_target, added):
  more = settled(monkeypatch, "HYUNDAI_PALISADE", 6.0, a_target) - ordinary(monkeypatch, 6.0, a_target)
  assert more == pytest.approx(added, abs=0.01)


def test_boost_covers_the_speed_error_push(monkeypatch):
  assert settled(monkeypatch, "HYUNDAI_PALISADE", 6.0, 0.5, speed_error=0.3) == pytest.approx(boosted(0.8), abs=0.02)


@pytest.mark.parametrize("kwargs", [{"gap": 4.1}, {"steer": 44.0}, {"steer": -44.0}])
def test_boost_stays_in_a_normal_start(monkeypatch, kwargs):
  assert settled(monkeypatch, "HYUNDAI_PALISADE", 6.0, 1.2, **kwargs) == pytest.approx(boosted(1.2), abs=0.02)


def test_a_rolling_car_gets_no_boost(monkeypatch):
  control, _ = make_control(monkeypatch, fingerprint="HYUNDAI_PALISADE")
  assert ticks(control, 1.5, 1.2, n=300)[-1] == pytest.approx(1.2, abs=0.02)      # never stood still
  control = started(monkeypatch)
  ticks(control, 15.0, 1.2)                                                       # that start is over
  assert ticks(control, 6.0, 1.2, n=300)[-1] == pytest.approx(1.2, abs=0.02)


@pytest.mark.parametrize("ramp", ("_stop_release", "_stop_go_cap"))
def test_nothing_goes_on_top_of_the_ramps_after_a_stop(monkeypatch, ramp):
  control = started(monkeypatch)
  ticks(control, 1.0, 1.2, n=300)
  assert control._launch_boost == pytest.approx(1.0)
  setattr(control, ramp, 0.0 if ramp == "_stop_go_cap" else -0.5)
  assert ticks(control, 1.0, 1.2)[0] <= lc.STOP_LAW_GO_JERK * lc.DT_CTRL
  assert control._launch_boost == 0.0


def weight(kph, away, previous=0.0, n=200):
  for _ in range(n):
    previous = lc.launch_boost_weight(kph * KPH, 0.0, SimpleNamespace(status=True, dRel=8.0, vLead=kph * KPH + away), previous)
  return previous


def test_boost_fades_with_speed_and_with_the_lead():
  assert weight(5.0, 5.0) == pytest.approx(1.0)
  assert weight(12.0, 5.0) == pytest.approx(0.5)
  assert weight(5.0, 1.25) == pytest.approx(0.5)
  step = lc.LAUNCH_BOOST_RATE * lc.DT_CTRL
  assert weight(5.0, 5.0, 0.5, n=1) == pytest.approx(0.5 + step)
  assert weight(5.0, -5.0, 0.5, n=1) == pytest.approx(0.5 - step)


def test_losing_the_lead_takes_the_boost_out_without_a_step(monkeypatch):
  control = started(monkeypatch)
  before = ticks(control, 6.0, 1.2, n=300)[-1]
  after = ticks(control, 6.0, 1.2, n=100, lead=False)
  assert after[-1] == pytest.approx(1.2, abs=0.02)
  assert np.abs(np.diff(np.r_[before, after])).max() <= lc.LAUNCH_BOOST_GAIN * 0.9 * lc.LAUNCH_BOOST_RATE * lc.DT_CTRL + 1e-3


def test_boost_restarts_from_zero_when_control_was_off(monkeypatch):
  control = started(monkeypatch)
  ticks(control, 6.0, 1.2, n=300)
  assert control._launch_boost == pytest.approx(1.0)
  ticks(control, 6.0, 1.2, active=False)
  assert control._launch_boost == 0.0
  assert ticks(control, 6.0, 1.2, n=300)[-1] == pytest.approx(1.2, abs=0.02)      # taken over while rolling


@pytest.mark.parametrize(("kph", "limit"), [(14.0, 2.25), (16.0, 2.0), (20.0, 2.0), (26.0, 2.0), (28.0, 2.25)])
@pytest.mark.parametrize("lead", (True, False))
def test_the_push_between_second_and_third_gear_is_limited(monkeypatch, kph, limit, lead):
  args = {"speed_error": 0.9, "lead": lead, "limits": CAR_LIMITS}
  assert settled(monkeypatch, "HYUNDAI_PALISADE", kph, 2.0, **args) == pytest.approx(limit, abs=0.01)
  assert ordinary(monkeypatch, kph, 2.0, **args) == pytest.approx(CAR_LIMITS[1], abs=0.01)


@pytest.mark.parametrize(("kph", "a_target", "speed_error"), [
  (11.9, 2.0, 0.9), (30.1, 2.0, 0.9), (60.0, 2.0, 0.9),                           # other speeds
  (20.0, 1.9, 0.0), (20.0, 0.5, 0.3), (20.0, -1.0, 0.0), (20.0, -3.5, -0.4),      # ordinary requests and braking
])
def test_the_limit_touches_nothing_else(monkeypatch, kph, a_target, speed_error):
  args = {"speed_error": speed_error, "lead": False, "limits": CAR_LIMITS}
  assert settled(monkeypatch, "HYUNDAI_PALISADE", kph, a_target, **args) == ordinary(monkeypatch, kph, a_target, **args)


class SlowTorque:
  """What the car does (2026-12-25, 181 starts): the ESC adds torque in proportion to the missing acceleration."""
  x = 0.0

  def __init__(self):
    self.v, self.a, self.torque = 0.6, 1.1, 16.0

  def step(self, u):
    speeds, kph = [0, 6, 14, 22, 32], self.v / KPH
    self.torque = max(0.0, self.torque + 12.0 * (u - self.a) * lc.DT_CTRL)
    push = np.interp(kph, speeds, [0.099, 0.054, 0.041, 0.051, 0.034]) * self.torque
    self.a += (push + np.interp(kph, speeds, [-0.05, -0.38, -0.44, -0.93, -0.51]) - self.a) * lc.DT_CTRL / 0.55
    self.v += self.a * lc.DT_CTRL


def launch(monkeypatch, gain):
  monkeypatch.setattr(lc, "LAUNCH_BOOST_GAIN", gain)
  control = started(monkeypatch)
  car, v, a = SlowTorque(), [], []
  for i in range(700):
    v_lead = min(2.0 + 1.6 * i * lc.DT_CTRL, 40.0 * KPH)
    a_target = float(np.clip(1.0 + 0.35 * (v_lead - car.v), 0.4, 1.8))
    cs, plan, radar = tick_inputs(car, 30.0, v_lead=v_lead, a_target=a_target, v_target_now=car.v, should_stop=False)
    car.step(float(control.update(True, cs, plan, LIMITS, AGE, radar)[0]))
    v.append(car.v / KPH)
    a.append(car.a)
  return np.array(v), np.array(a)


def test_the_slow_car_starts_quicker_and_does_not_surge_more(monkeypatch):
  (v1, a1), (v0, a0) = launch(monkeypatch, lc.LAUNCH_BOOST_GAIN), launch(monkeypatch, 0.0)
  assert np.argmax(v1 > 10.0) < np.argmax(v0 > 10.0) - 10          # more than 0.1 s earlier
  assert np.argmax(v1 > 20.0) < np.argmax(v0 > 20.0) - 10
  assert a1.max() <= a0.max() + 0.05


def shape(kph):
  return float(np.interp(kph * KPH, lc.LAUNCH_SHAPE_V, lc.LAUNCH_SHAPE_ACCEL))


@pytest.mark.parametrize("kph", (0.0, 1.0, 3.0, 7.2, 10.0, 13.0))
@pytest.mark.parametrize("lead", (True, False))
def test_the_k5_start_is_evened_out(monkeypatch, kph, lead):
  assert settled(monkeypatch, "KIA_K5_DL3_24", kph, 1.4, lead=lead) == pytest.approx(1.4 + shape(kph), abs=0.02)
  assert settled(monkeypatch, "HYUNDAI_PALISADE", kph, 1.4, lead=False) == pytest.approx(1.4, abs=0.02)


@pytest.mark.parametrize("kph", (1.0, 7.2))
@pytest.mark.parametrize(("a_target", "kwargs"), [
  (0.5, {}), (0.3, {}), (0.0, {}), (-0.6, {}), (-3.0, {}),                        # creeping and braking
  (1.4, {"away": 0.5}), (1.4, {"away": -2.0}), (1.4, {"away": float("nan")}),     # the lead does not get away
  (1.4, {"steer": 46.0}), (1.4, {"steer": -46.0}),
])
def test_the_shape_leaves_everything_else_alone(monkeypatch, kph, a_target, kwargs):
  assert settled(monkeypatch, "KIA_K5_DL3_24", kph, a_target, **kwargs) == ordinary(monkeypatch, kph, a_target, **kwargs)


def test_the_shape_belongs_to_a_start_from_rest(monkeypatch):
  control, _ = make_control(monkeypatch, fingerprint="KIA_K5_DL3_24")
  assert ticks(control, 1.5, 1.4, n=300)[-1] == pytest.approx(1.4, abs=0.02)      # never stood still
  control = started(monkeypatch, "KIA_K5_DL3_24")
  ticks(control, 16.0, 1.4)                                                       # that start is over
  assert ticks(control, 7.2, 1.4, n=300)[-1] == pytest.approx(1.4, abs=0.02)
  control = started(monkeypatch, "KIA_K5_DL3_24")
  assert ticks(control, 7.2, 1.4, n=300)[-1] == pytest.approx(1.4 + shape(7.2), abs=0.02)
  ticks(control, 7.2, -0.1)                                                       # slowed down on the way
  assert ticks(control, 7.2, 1.4, n=300)[-1] == pytest.approx(1.4, abs=0.02)


@pytest.mark.parametrize("ramp", ("_stop_release", "_stop_go_cap"))
def test_the_shape_waits_for_the_ramps_after_a_stop(monkeypatch, ramp):
  control = started(monkeypatch, "KIA_K5_DL3_24")
  ticks(control, 1.0, 1.4, n=300)
  assert control._launch_shape == pytest.approx([1.0, 1.0])
  setattr(control, ramp, 0.0 if ramp == "_stop_go_cap" else -0.5)
  assert ticks(control, 1.0, 1.4)[0] <= lc.STOP_LAW_GO_JERK * lc.DT_CTRL
  assert control._launch_shape == [0.0, 0.0]


def test_no_extra_pull_close_behind_a_lead(monkeypatch):
  assert settled(monkeypatch, "KIA_K5_DL3_24", 7.2, 1.4, gap=3.9) == ordinary(monkeypatch, 7.2, 1.4, gap=3.9)
  assert settled(monkeypatch, "KIA_K5_DL3_24", 7.2, 1.4, gap=4.1) == pytest.approx(1.4 + shape(7.2), abs=0.02)


def test_the_shape_never_holds_a_start_back_below_a_gentle_one(monkeypatch):
  for request in np.arange(0.5, 2.0, 0.1):
    got = settled(monkeypatch, "KIA_K5_DL3_24", 0.0, float(request))
    assert got >= min(request, lc.LAUNCH_SHAPE_MIN) - 0.02


def test_a_lead_that_brakes_takes_the_extra_pull_out(monkeypatch):
  def lead(a):
    return SimpleNamespace(status=True, dRel=8.0, vLead=2.0 + 2.5, aLeadK=a)
  assert lc.launch_shape_weight(2.0, 0.0, lead(0.0), 1.4, 1, 1.0) == pytest.approx(1.0)
  assert lc.launch_shape_weight(2.0, 0.0, lead(1.0), 1.4, 1, 1.0) == pytest.approx(1.0)
  assert lc.launch_shape_weight(2.0, 0.0, lead(-2.0), 1.4, 1, 1.0) == pytest.approx(1.0 - lc.LAUNCH_SHAPE_RATE * lc.DT_CTRL)


@pytest.mark.parametrize(("a_target", "away"), [(0.9, 4.0), (1.4, 1.5)])
def test_a_lead_that_leaves_slowly_gets_no_extra_pull(monkeypatch, a_target, away):
  assert settled(monkeypatch, "KIA_K5_DL3_24", 7.2, a_target, away=away) == ordinary(monkeypatch, 7.2, a_target, away=away)
  assert settled(monkeypatch, "KIA_K5_DL3_24", 0.0, a_target, away=away) < ordinary(monkeypatch, 0.0, a_target, away=away) - 0.1


def test_the_shape_moves_the_request_without_steps(monkeypatch):
  control = started(monkeypatch, "KIA_K5_DL3_24")
  before = ticks(control, 7.2, 1.4, n=300)
  after = ticks(control, 7.2, 1.4, n=100, away=0.0)
  assert after[-1] == pytest.approx(1.4, abs=0.02)
  limit = max(map(abs, lc.LAUNCH_SHAPE_ACCEL)) * lc.LAUNCH_SHAPE_RATE * lc.DT_CTRL
  assert np.abs(np.diff(np.r_[before[-1], after])).max() <= limit + 1e-3
