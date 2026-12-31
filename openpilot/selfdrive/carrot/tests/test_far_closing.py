import ast
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot.radar_motion.far_closing import FarClosingTracker, lateral_lag_correction, needed_decel
from openpilot.selfdrive.carrot.radar_motion.predictor import project_to_model_path
from openpilot.selfdrive.carrot.radar_motion.primary import RadarPointSnapshot
from openpilot.selfdrive.controls.lib.far_closing_decel import (
  FAR_CLOSING_JERK,
  FAR_CLOSING_MAX_DECEL,
  FarClosingDecel,
  get_far_closing_accel,
)

DT = 0.05
V_EGO = 111.0 / 3.6
STRAIGHT = ((0.0, 0.0), (90.0, 0.0), (190.0, 0.0))


def point(d_rel, v_lead, y_rel=0.3, track_id=56, state=0, measured=True, source="frontRadar", v_ego=V_EGO):
  return RadarPointSnapshot(
    track_id=track_id, source=source, d_rel=d_rel, y_rel=y_rel, v_rel=v_lead - v_ego, a_rel=0.0, yv_rel=0.0,
    v_lead=v_lead, a_lead=0.0, j_lead=0.0, measured=measured, radar_track_state=state,
  )


def run(seconds, d0=160.0, v_lead=60.0 / 3.6, v_ego=V_EGO, path=STRAIGHT, y=lambda t: 0.3, tracker=None, t0=10.0, **kw):
  """Close in on one car at constant speed; returns [(time since start, result)]."""
  tracker = tracker or FarClosingTracker()
  point_kw = {k: kw.pop(k) for k in ("track_id", "state", "measured", "source") if k in kw}
  out = []
  for i in range(int(round(seconds / DT))):
    t = i * DT
    p = point(d0 - (v_ego - v_lead) * t, v_lead, y(t), v_ego=v_ego, **point_kw)
    out.append((t, tracker.update(t0 + t, v_ego, (p,), path, **kw)))
  return out


def first(out):
  return next((t for t, car in out if car is not None), None)


def test_slow_car_on_path_is_reported_after_confirmation():
  out = run(4.0)
  assert first(out) == pytest.approx(0.6, abs=DT + 1e-6)
  assert all(car is not None for t, car in out if t > 0.7)
  car = out[-1][1]
  assert car.point.track_id == 56
  assert car.need == pytest.approx(needed_decel(V_EGO, 60.0 / 3.6, car.point.d_rel))


@pytest.mark.parametrize("kw", [
  dict(y=lambda t: 1.9),                                   # adjacent lane
  dict(y=lambda t: -3.0 + 5.0 * t),                        # only sweeps across the path
  dict(v_lead=-60.0 / 3.6),                                # oncoming
  dict(v_lead=0.0),                                        # roadside object
  dict(v_lead=103.0 / 3.6),                                # not closing
  dict(v_lead=93.0 / 3.6),                                 # hardly any braking needed
  dict(d0=99.0),                                           # the lead selector already covers this range
  dict(v_ego=50.0 / 3.6, v_lead=20.0 / 3.6),               # city speed
  dict(state=1),
  dict(measured=False),
  dict(source="cornerRadar"),
  dict(lane_change_active=True),
  dict(path=((0.0, 0.0), (90.0, 0.0), (110.0, 0.0)), d0=170.0),   # beyond the measured path
])
def test_not_reported(kw):
  assert first(run(2.0, **kw)) is None


def bend_entry(side=0.0, radar_lag_s=0.9, yaw=None, sharpness=5.0e-6):
  """Drive at V_EGO into a bend that tightens steadily; the car ahead stays `side` m off our path. Model y is right+, radar y left+."""
  tracker, out, v_lead = FarClosingTracker(), [], 60.0 / 3.6
  def path_y(t, x):
    return sharpness * V_EGO * t * x * x / 2.0 + sharpness * x ** 3 / 6.0
  for i in range(int(round(2.0 / DT))):
    t = i * DT
    d_rel = 148.0 - (V_EGO - v_lead) * t
    path = tuple((float(x), -path_y(t, x)) for x in range(0, 191, 5))
    # The radar still shows the lateral position of radar_lag_s ago.
    p = point(d_rel, v_lead, path_y(t - radar_lag_s, d_rel) + side)
    true_yaw = sharpness * V_EGO * t * V_EGO
    out.append((t, tracker.update(10.0 + t, V_EGO, (p,), path, yaw_rate_rad_s=true_yaw if yaw is None else yaw)))
  return out


def test_car_in_our_lane_is_followed_into_a_bend():
  out = bend_entry()
  assert first(out) == pytest.approx(0.6, abs=DT + 1e-6)
  assert all(car is not None for t, car in out if t > 0.7)
  # The path is far from straight ahead here, so the position as measured is not accepted.
  assert first(bend_entry(yaw=0.0)) is None


@pytest.mark.parametrize("side", [-3.5, -3.0, 3.0, 3.5])
@pytest.mark.parametrize("yaw", [None, 0.0, float("nan")])
@pytest.mark.parametrize("radar_lag_s", [0.0, 0.45, 0.9])
@pytest.mark.parametrize("sharpness", [2.0e-6, 5.0e-6, 9.0e-6])
def test_car_of_the_next_lane_stays_out_in_a_bend(side, yaw, radar_lag_s, sharpness):
  assert first(bend_entry(side, radar_lag_s, yaw, sharpness)) is None


def test_bend_car_is_released_without_yaw_rate_or_when_the_radar_puts_it_in_the_next_lane():
  k = 1.0 / 1500.0
  path = tuple((float(x), -k * x * x / 2.0) for x in range(0, 191, 5))
  def bend(yaw=lambda t: k * V_EGO, shift=lambda t: 0.0):
    tracker, out = FarClosingTracker(), []
    for i in range(40):
      d_rel = 148.0 - (V_EGO - 60.0 / 3.6) * i * DT
      p = point(d_rel, 60.0 / 3.6, k * d_rel ** 2 / 2.0 + shift(i * DT))
      out.append((i * DT, tracker.update(10.0 + i * DT, V_EGO, (p,), path, yaw_rate_rad_s=yaw(i * DT))))
    return out
  assert all(car is not None for t, car in bend() if t > 0.7)
  # livePose becomes invalid: radard hands over 0.
  assert all(car is None for t, car in bend(yaw=lambda t: k * V_EGO if t < 1.0 else 0.0) if t >= 1.0)
  # The correction would still hide a car 3.5 m beside us (wrong yaw rate).
  drift = bend(yaw=lambda t: k * V_EGO if t < 1.0 else k * V_EGO - 0.016, shift=lambda t: 0.0 if t < 1.0 else -3.5)
  assert first(drift) < 1.0 and all(car is None for t, car in drift if t >= 1.0)


def test_lag_correction_sign_and_limit():
  # A path that swings to the left ahead (radar left+): the late radar shows the car too far right, so the correction is positive.
  left = tuple((float(x), -4.0e-6 * x ** 3 / 6.0) for x in range(0, 191, 5))
  d_path = project_to_model_path(left, 140.0, 0.0)
  assert lateral_lag_correction(d_path, 140.0, V_EGO, 0.0) == pytest.approx(0.9 * V_EGO * 4.0e-6 * 140.0 ** 2 / 2.0, rel=0.05)
  # In a steady bend the turning car's own rotation cancels the slope.
  k = 1.0 / 1500.0
  steady = tuple((float(x), -k * x * x / 2.0) for x in range(0, 191, 5))
  assert lateral_lag_correction(project_to_model_path(steady, 140.0, k * 140.0 ** 2 / 2.0), 140.0, V_EGO, k * V_EGO) == pytest.approx(0.0, abs=0.1)
  assert lateral_lag_correction(d_path, 140.0, V_EGO, -1.0) == 2.0
  assert lateral_lag_correction(d_path, 140.0, V_EGO, 1.0) == -2.0


def test_bend_needs_a_car_that_was_on_our_path_from_the_start():
  # Steady bend, right position, but the car comes over from the next lane first.
  k = 1.0 / 1500.0
  path = tuple((float(x), -k * x * x / 2.0) for x in range(0, 191, 5))
  def bend(shift):
    return run(2.5, d0=148.0, path=path, yaw_rate_rad_s=k * V_EGO, y=lambda t: k * (148.0 - (V_EGO - 60.0 / 3.6) * t) ** 2 / 2.0 + shift(t))
  assert first(bend(lambda t: 0.0)) == pytest.approx(0.6, abs=DT + 1e-6)
  assert first(bend(lambda t: min(3.5, max(0.0, 7.0 - 3.5 * t)))) is None


def test_bend_test_starts_at_150_m():
  k = 1.0 / 1500.0
  path = tuple((float(x), -k * x * x / 2.0) for x in range(0, 191, 5))
  out = run(3.0, d0=172.0, path=path, yaw_rate_rad_s=k * V_EGO, y=lambda t: k * (172.0 - (V_EGO - 60.0 / 3.6) * t) ** 2 / 2.0)
  assert 148.0 < next(car for _, car in out if car is not None).point.d_rel <= 150.0
  # As measured on a straight road it still starts up to 175 m.
  assert next(car for _, car in run(3.0, d0=172.0) if car is not None).point.d_rel > 160.0


def cut_in(d_end, dv, side=3.2, yaw=0.0):
  """A car crosses from the next lane on to our path within 2 s and gets there at d_end; returns the distance of the first report."""
  v_lead = V_EGO - dv
  before = 3.0
  out = run(12.0, d0=d_end + dv * before, v_lead=v_lead, y=lambda t: side * min(1.0, max(0.0, (before - t) / 2.0)), yaw_rate_rad_s=yaw)
  return next((car.point.d_rel for t, car in out if car is not None), None)


@pytest.mark.parametrize("side", [3.2, -3.2])
def test_far_cut_in_waits_while_there_is_time_to_spare(side):
  # 12 m/s: 3 s before lead range is 136 m. It comes on to our path at 145 m.
  assert cut_in(145.0, 12.0, side) == pytest.approx(136.0, abs=1.0)
  # Fast approach: no time to spare, so it takes the usual confirmation only.
  assert cut_in(145.0, 18.0, side) >= 145.0 - 18.0 * 0.8


@pytest.mark.parametrize("yaw,reported", [
  (0.0145, False),    # the corrected position stays 1.3-2 m off: the radar shows it on our path too early
  (0.0045, True),     # both agree: only wait
])
def test_car_from_the_next_lane_needs_both_positions(yaw, reported):
  # Straight model path, but we turn slightly: 0.9 s * yaw * d of correction.
  tracker, first_d, d, v_lead = FarClosingTracker(), None, 174.0, V_EGO - 12.0
  for i in range(200):
    y = 3.4 if i < 48 else 0.0
    d -= 12.0 * DT
    if d <= 105.0:
      break
    car = tracker.update(i * DT, V_EGO, (point(d, v_lead, y),), STRAIGHT, yaw_rate_rad_s=yaw)
    if car is not None and first_d is None:
      first_d = d
  assert first_d is None if not reported else first_d == pytest.approx(135.0, abs=1.5)


@pytest.mark.parametrize("measured,corrected", [
  (0.6, -0.9),    # leaving a bend: more than 1.3 m apart, but both in our lane
  (1.2, 1.6),     # near the edge of our lane, but the two agree
])
def test_cut_in_is_reported_when_time_runs_out(measured, corrected):
  tracker, first_d, d, v_lead = FarClosingTracker(), None, 174.0, V_EGO - 12.0
  for i in range(200):
    d -= 12.0 * DT
    if d <= 100.0:
      break
    lag_unit = lateral_lag_correction(project_to_model_path(STRAIGHT, d, 0.0), d, V_EGO, 0.001) / 0.001
    y_unit = project_to_model_path(STRAIGHT, d, 1.0).d_path
    raw = 3.4 if i < 60 else measured
    car = tracker.update(i * DT, V_EGO, (point(d, v_lead, raw / y_unit),), STRAIGHT, yaw_rate_rad_s=(corrected - measured) / lag_unit)
    if car is not None and first_d is None:
      first_d = d
  assert first_d == pytest.approx(130.0, abs=6.0)


@pytest.mark.parametrize("measured,corrected_off,at_once", [
  (0.2, 0.3, True),
  (0.2, 0.9, True),     # one good history is enough
  (0.9, 0.2, True),
  (0.8, 0.9, False),    # neither is certain: wait until 3 s before lead range
])
def test_corrected_test_with_time_to_spare_needs_one_certain_history(measured, corrected_off, at_once):
  # Below 0.3 m/s2 of need until 114 m, so that only the corrected test can start.
  dv = 7.0
  d0, v_lead = 149.0, V_EGO - dv
  tracker, first_d = FarClosingTracker(), None
  for i in range(200):
    d = d0 - dv * i * DT
    if d <= 100.0:
      break
    projection = project_to_model_path(STRAIGHT, d, 0.0)
    unit = lateral_lag_correction(projection, d, V_EGO, 0.001) / 0.001
    y_unit = project_to_model_path(STRAIGHT, d, 1.0).d_path - projection.d_path
    yaw = (corrected_off - measured) / unit
    car = tracker.update(i * DT, V_EGO, (point(d, v_lead, measured / y_unit),), STRAIGHT, yaw_rate_rad_s=yaw)
    if car is not None and first_d is None:
      first_d = d
  assert first_d is not None
  if at_once:
    assert first_d > d0 - dv * 0.75
  else:
    assert first_d == pytest.approx(100.0 + 3.0 * dv, abs=0.5)


def test_lane_change_confirms_again():
  tracker = FarClosingTracker()
  assert first(run(1.0, tracker=tracker)) is not None
  assert first(run(0.5, d0=145.8, tracker=tracker, t0=11.0, lane_change_active=True)) is None
  assert first(run(1.5, d0=138.7, tracker=tracker, t0=11.5)) == pytest.approx(0.6, abs=DT + 1e-6)


def test_released_when_the_car_leaves_the_path_or_gets_near():
  out = run(4.0, y=lambda t: 0.3 if t < 1.5 else 0.3 + 2.5 * (t - 1.5))
  assert first(out) < 1.0
  assert all(car is None for t, car in out if t > 2.6)
  near = run(5.5)
  assert all(car is None for t, car in near if 160.0 - 14.17 * t < 90.0)


def test_selected_lead_that_asks_for_as_much_braking_takes_over():
  def lead(d_rel, v_lead):
    return {"status": True, "dRel": d_rel, "vLead": v_lead}
  assert first(run(1.0, leads=(lead(120.0, 60.0 / 3.6), None))) is None
  # Camera lead read too far and much too fast (2026-12-24 17:41: 127 m, 97 km/h): keep the early braking.
  assert first(run(1.0, leads=(lead(127.0, 97.0 / 3.6), None))) is not None


@pytest.mark.parametrize("accel,reported", [(0.4, True), (1.5, False), (-1.0, True)])
def test_car_that_speeds_up_needs_less_braking(accel, reported):
  # 2026-11-13 08:51: a car pulling away from 20 to 50 km/h needed no braking.
  tracker, d_rel, v_lead, needs = FarClosingTracker(), 150.0, 60.0 / 3.6, []
  for i in range(40):
    car = tracker.update(10.0 + i * DT, V_EGO, (point(d_rel, v_lead),), STRAIGHT)
    needs.append(None if car is None else car.need - needed_decel(V_EGO, v_lead, d_rel))
    d_rel += (v_lead - V_EGO) * DT
    v_lead += accel * DT
  assert (needs[-1] is not None) == reported
  if reported:
    assert needs[-1] == pytest.approx(0.0)


def test_reused_track_id_starts_over():
  tracker = FarClosingTracker()
  assert first(run(1.0, tracker=tracker)) is not None
  assert first(run(0.5, d0=125.0, tracker=tracker, t0=11.0)) is None
  assert first(run(0.5, tracker=FarClosingTracker())) is None


def radar_state(need, status=True, d_rel=120.0):
  return SimpleNamespace(leadFarClosing=SimpleNamespace(status=status, radar=True, score=need, dRel=d_rel))


def test_requested_accel_is_capped():
  assert get_far_closing_accel(radar_state(5.0)) == -FAR_CLOSING_MAX_DECEL
  assert get_far_closing_accel(radar_state(0.4)) == pytest.approx(-0.52)
  assert get_far_closing_accel(radar_state(0.5, status=False)) is None
  assert get_far_closing_accel(radar_state(float("nan"))) is None
  assert get_far_closing_accel(SimpleNamespace()) is None


def test_decel_ramps_in_and_out_and_never_weakens_braking():
  decel, previous, out = FarClosingDecel(), 0.1, []
  for i in range(80):
    target = 0.1
    previous = decel.update(target, previous, -1.0 if i < 40 else None, True, DT)
    out.append(previous)
  assert min(out) == -1.0
  steps = [b - a for a, b in zip([0.1] + out, out, strict=False)]
  assert max(abs(s) for s in steps) <= FAR_CLOSING_JERK * DT + 1e-9
  assert out[-1] == 0.1 and decel.cap is None
  # A stronger plan passes through unchanged, also while the limit is active.
  for request in (-1.0, None):
    decel = FarClosingDecel()
    decel.cap = -0.8
    assert decel.update(-2.5, -2.4, request, True, DT) == -2.5
  # Driver input clears it at once.
  assert decel.update(0.4, -0.8, -1.0, False, DT) == 0.4 and decel.cap is None


def planner_step(a_target=0.2, need=1.0, d_rel=120.0, seen=None, mode="acc", carrot=None, reset=False, frames=1, valid=True, script=None, **car_state):
  # The real method, without the device-only planner imports.
  path = Path(__file__).parents[2] / "controls/lib/longitudinal_planner.py"
  cls = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef) and n.name == "LongitudinalPlanner")
  method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "apply_far_closing_decel")
  namespace = {"get_far_closing_accel": get_far_closing_accel}
  exec(compile(ast.Module([method], type_ignores=[]), str(path), "exec"), namespace)
  cs = dict(gasPressed=False, brakePressed=False, leftBlinker=False, rightBlinker=False, vEgo=V_EGO)

  class SM(dict):
    def all_checks(self, service_list):
      return valid

  sm = SM(carState=SimpleNamespace(**(cs | car_state)))
  p = SimpleNamespace(mpc=SimpleNamespace(mode=mode), far_closing_decel=FarClosingDecel(), far_seen_decel=FarClosingDecel(), dt=DT,
                      _far_closing_previous=a_target, _far_limited_previous=a_target, history=[])
  for a_target, need, seen in script or [(a_target, need, seen)] * frames:
    sm["radarState"] = radar_state(need, status=need is not None, d_rel=d_rel)
    sm["radarState"].leadFarSeen = radar_state(seen, status=seen is not None, d_rel=d_rel).leadFarClosing
    p.output_a_target, p.output_j_target_now, p.v_desired_filter = a_target, 0.5, SimpleNamespace(x=V_EGO)
    p.output_should_stop, p.a_desired, p.coasting_target = False, a_target, 110.0
    namespace["apply_far_closing_decel"](p, sm, carrot or SimpleNamespace(lane_change_active=False), reset)
    p.history.append(p.output_a_target)
  return p


def test_planner_takes_the_stronger_of_both_limits():
  assert planner_step(need=None, seen=0.5, frames=60).output_a_target == pytest.approx(-0.65)
  assert planner_step(need=0.3, seen=0.5, frames=60).output_a_target == pytest.approx(-0.65)
  assert planner_step(need=0.5, seen=0.3, frames=60).output_a_target == pytest.approx(-0.65)
  assert planner_step(need=None, seen=0.5, frames=60, gasPressed=True).output_a_target == 0.2
  for d_rel in (120.0, 95.0):   # it stands in for no lead: never while passing
    assert planner_step(need=None, seen=0.5, d_rel=d_rel, frames=60, leftBlinker=True).output_a_target == 0.2


def test_a_car_the_camera_confirmed_never_means_less_braking_than_without_it():
  # The radar's report comes back after a pause just as the plan drops.
  drop = [(0.88 if i < 82 else -0.2, 1.0 if 48 <= i < 54 or i >= 82 else None, 1.0 if 10 <= i < 50 else None) for i in range(120)]
  rng, scripts = random.Random(3), [drop]
  for _ in range(60):
    target, need, seen, script = 0.0, None, None, []
    for _ in range(300):
      target = max(-3.0, min(1.0, target + (rng.uniform(-0.2, 0.2) if rng.random() > 0.03 else rng.uniform(-2.0, 1.0))))
      need = rng.choice((None, 0.3, 0.8)) if rng.random() < 0.05 else need
      seen = rng.choice((None, 0.2, 0.6, 1.0)) if rng.random() < 0.05 else seen
      script.append((target, need, seen))
    scripts.append(script)
  for script in scripts:
    without = planner_step(script=[(target, need, None) for target, need, _ in script]).history
    assert all(a <= b for a, b in zip(planner_step(script=script).history, without, strict=True))


def test_planner_output_follows_the_limit():
  p = planner_step()
  assert p.output_a_target == pytest.approx(0.2 - FAR_CLOSING_JERK * DT)
  assert p.a_desired == p.output_a_target and p.coasting_target == 0.0
  assert p.output_j_target_now == pytest.approx(-FAR_CLOSING_JERK)
  # The desired speed loses exactly the part of this step that the limit takes away: no step in the speed error.
  assert p.v_desired_filter.x == pytest.approx(V_EGO - DT * (0.2 - p.a_desired) / 2.0)
  assert planner_step(frames=60).output_a_target == -FAR_CLOSING_MAX_DECEL
  assert not p.output_should_stop


@pytest.mark.parametrize("kw", [
  dict(gasPressed=True), dict(brakePressed=True), dict(leftBlinker=True), dict(rightBlinker=True), dict(reset=True),
  dict(carrot=SimpleNamespace(lane_change_active=True)), dict(need=0.0), dict(valid=False),
])
def test_planner_output_unchanged(kw):
  p = planner_step(frames=30, **kw)
  assert p.output_a_target == p.a_desired == 0.2
  assert p.v_desired_filter.x == V_EGO and p.output_j_target_now == 0.5 and p.coasting_target == 110.0


@pytest.mark.parametrize("kw", [{"leftBlinker": True}, {"rightBlinker": True}, {"carrot": SimpleNamespace(lane_change_active=True)}])
def test_unconfirmed_car_within_lead_range_limits_also_while_passing(kw):
  assert planner_step(d_rel=99.0, frames=60, **kw).output_a_target == -FAR_CLOSING_MAX_DECEL


def test_limit_also_works_in_blended_mode():
  assert planner_step(mode="blended", frames=60).output_a_target == -FAR_CLOSING_MAX_DECEL


def test_stronger_plan_is_unchanged_but_not_coasted_away():
  p = planner_step(a_target=-1.5, frames=30)
  assert p.output_a_target == p.a_desired == -1.5
  assert p.v_desired_filter.x == V_EGO and p.output_j_target_now == 0.5
  assert p.coasting_target == 0.0
