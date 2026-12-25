from dataclasses import replace
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot.radar_motion import front_cutin_risk as rule, trajectory_cutin
from openpilot.selfdrive.carrot.radar_motion.primary import RadarPointSnapshot
from openpilot.selfdrive.carrot.radar_motion.trajectory_cutin import TrajectoryCutInDetector


PATH = ((0.0, 0.0), (120.0, 0.0))
MODEL = SimpleNamespace(leadsV3=())
DT = 0.05


def drive(side, *, start=3.2, inward=1.0, still_s=1.0, d_rel=40.0, v_ego=25.0, v_rel=-5.0, seconds=3.0, wander=None,
          sensitivity=3, point=None, **update):
  """One car seen by the front radar: still in its lane, then moving towards our path."""
  detector = TrajectoryCutInDetector(sensitivity=sensitivity)
  estimates = []
  for index in range(round(seconds / DT)):
    t = index * DT
    y = start - max(0.0, t - still_s) * inward if wander is None else wander(t)
    car = RadarPointSnapshot(
      track_id=48, source="frontRadar", d_rel=d_rel + v_rel * t, y_rel=side * max(y, 0.0), v_rel=v_rel, a_rel=0.0,
      yv_rel=0.0, v_lead=v_ego + v_rel, a_lead=0.0, j_lead=0.0,
      **{"measured": True, **(point or {})},
    )
    estimates.extend(detector.update(t, v_ego, (car,), PATH, MODEL, **update))
  return estimates


def warned(estimates):
  return [round(e.history_s, 2) for e in estimates if e.predecel_risk]


def history(*, start=2.0, path_rate=-1.0, raw_rate=None, seconds=1.0):
  raw_rate = path_rate if raw_rate is None else raw_rate
  count = round(seconds / DT)
  return [
    SimpleNamespace(time_s=i * DT, d_path=start + path_rate * (i - count) * DT, y_rel=start + raw_rate * (i - count) * DT)
    for i in range(count + 1)
  ]


@pytest.mark.parametrize("side", (-1.0, 1.0))
@pytest.mark.parametrize("d_rel", (30.0, 68.0))
def test_slower_car_coming_in_is_announced_before_it_is_in_our_path(side, d_rel) -> None:
  estimates = drive(side, d_rel=d_rel, v_rel=-8.0)
  first = next(e for e in estimates if e.predecel_risk)

  assert abs(first.d_path) > 1.3


@pytest.mark.parametrize("side", (-1.0, 1.0))
def test_car_beyond_the_former_range_needs_to_be_nearer_to_our_path(side) -> None:
  near = next(e for e in drive(side, d_rel=40.0, v_rel=-8.0) if e.predecel_risk)
  far = next(e for e in drive(side, d_rel=74.0, v_rel=-8.0) if e.predecel_risk)

  assert far.point.d_rel >= rule.FAR_DREL_M
  assert abs(far.d_path) < abs(near.d_path)


@pytest.mark.parametrize("side", (-1.0, 1.0))
@pytest.mark.parametrize("d_rel", (30.0, 60.0))
def test_car_wandering_in_its_lane_is_not_announced(side, d_rel) -> None:
  # 0.5 m towards us within a second and back again, never nearer than 2.7 m
  assert not warned(drive(side, d_rel=d_rel, v_rel=-3.0, seconds=6.0, wander=lambda t: 3.2 - 0.5 * abs((t / 1.0) % 2.0 - 1.0)))


@pytest.mark.parametrize("v_rel", (0.0, 3.0))
def test_car_that_is_not_slower_is_not_announced(v_rel) -> None:
  assert not warned(drive(1.0, v_rel=v_rel))


def test_car_we_are_about_to_pass_is_not_announced() -> None:
  assert not warned(drive(1.0, d_rel=16.0, v_rel=-8.0, still_s=0.8, inward=0.8, seconds=2.0))


def test_both_sideways_readings_have_to_agree() -> None:
  assert rule.entering(history(), 40.0, 2.0, -8.0, 25.0)
  assert not rule.entering(history(raw_rate=0.0), 40.0, 2.0, -8.0, 25.0)   # only our path moved
  assert not rule.entering(history(path_rate=0.0, raw_rate=-1.0), 40.0, 2.0, -8.0, 25.0)


def test_slow_drift_is_no_entry() -> None:
  assert rule.entering(history(start=1.5, path_rate=-0.5), 40.0, 1.5, -8.0, 25.0)
  assert not rule.entering(history(start=1.5, path_rate=-0.3), 40.0, 1.5, -8.0, 25.0)


@pytest.mark.parametrize("sensitivity, frames", ((1, 3), (2, 2), (3, 1), (4, 1), (5, 1)))
def test_one_noisy_frame_is_never_enough(sensitivity, frames, monkeypatch) -> None:
  seen = []
  real = rule.entering
  monkeypatch.setattr(rule, "entering", lambda *args: seen.append(real(*args)) or seen[-1])
  monkeypatch.setattr(rule, "near_path", lambda *_: False)
  estimates = drive(1.0, v_rel=-8.0, sensitivity=sensitivity)
  asked_from = len(estimates) - len(seen)

  assert next(i for i, e in enumerate(estimates) if e.predecel_risk) == asked_from + seen.index(True) + frames


def test_the_former_rule_does_not_shorten_the_confirmation(monkeypatch) -> None:
  # the former rule is just about to warn when the new one says yes for one frame only
  monkeypatch.setattr(rule, "entering", lambda *_: False)
  former = next(i for i, e in enumerate(drive(1.0)) if e.predecel_risk)
  calls = []
  monkeypatch.setattr(rule, "entering", lambda *_: calls.append(1) or len(calls) == former)

  assert next(i for i, e in enumerate(drive(1.0)) if e.predecel_risk) == former


@pytest.mark.parametrize("point", ({"measured": False}, {"radar_track_state": 1}))
def test_unsure_radar_object_needs_the_usual_history(point) -> None:
  assert not warned(drive(1.0, start=2.3, still_s=0.0, inward=0.8, seconds=0.7, v_rel=-8.0, point=point))
  assert warned(drive(1.0, start=2.3, still_s=0.0, inward=0.8, seconds=0.7, v_rel=-8.0))


def test_warning_holds_when_the_car_reaches_our_path_in_a_curve() -> None:
  estimates = drive(1.0, start=2.3, still_s=0.0, inward=1.5, v_rel=-8.0, yaw_rate_rad_s=0.03)
  reached = next(i for i, e in enumerate(estimates) if abs(e.d_path) < rule.MIN_OFFSET_M)

  assert all(e.predecel_risk for e in estimates[reached - 2:reached + 4])


def test_sides_are_treated_alike() -> None:
  mirrored = [SimpleNamespace(time_s=h.time_s, d_path=-h.d_path, y_rel=-h.y_rel) for h in history(path_rate=-0.8)]

  assert rule.inward_speed(history(path_rate=-0.8)) == pytest.approx(0.8)
  assert rule.inward_speed(mirrored) == pytest.approx(0.8)


def test_short_or_flat_history_gives_no_warning() -> None:
  assert rule.inward_speed(history(seconds=0.2)) is None
  assert rule.inward_speed(history(seconds=rule.MIN_HISTORY_S - DT)) is None
  assert rule.inward_speed(history(path_rate=0.0)) == 0.0
  assert not rule.entering(history(seconds=0.2), 40.0, 2.0, -8.0, 25.0)


@pytest.mark.parametrize("d_rel, d_path, v_rel, v_ego, expected", (
  (40.0, 2.0, -8.0, 25.0, True),
  (76.0, 1.5, -12.0, 25.0, False),  # beyond the range
  (60.0, 2.0, -12.0, 25.0, False),  # far and not near enough to our path
  (60.0, 1.7, -12.0, 25.0, True),
  (40.0, 0.7, -8.0, 25.0, False),   # already in our path: lead selection
  (40.0, 2.0, -1.0, 25.0, False),   # hardly slower: nothing to do
  (6.0, 2.0, -7.0, 25.0, False),    # beside us in less than a second
))
def test_limits(d_rel, d_path, v_rel, v_ego, expected) -> None:
  assert rule.entering(history(start=d_path), d_rel, d_path, v_rel, v_ego) is expected


@pytest.mark.parametrize("d_rel, v_rel, v_ego", ((40.0, -8.0, 25.0), (12.0, -3.0, 15.0), (5.0, -1.0, 20.0)))
def test_needed_braking_ends_at_the_following_distance(d_rel, v_rel, v_ego) -> None:
  braking = rule.needed_decel(d_rel, v_rel, v_ego)
  room = max(3.0, d_rel - rule.FOLLOW_TIME_S * (v_ego + v_rel) - rule.FOLLOW_MARGIN_M)

  assert v_rel ** 2 == pytest.approx(2.0 * braking * room)
  assert rule.needed_decel(d_rel, -v_rel, v_ego) == 0.0


@pytest.mark.parametrize("change", (
  {"vision_required_front": True}, {"v_ego": 3.5, "v_rel": -1.0}, {"v_ego": 9.0, "v_rel": -7.0},
))
def test_corner_radar_cars_and_low_speeds_keep_the_former_rule(change, monkeypatch) -> None:
  before = drive(1.0, **change)
  monkeypatch.setattr(rule, "in_domain", lambda *_: False)

  assert before == drive(1.0, **change)


def test_only_the_early_warning_changes(monkeypatch) -> None:
  after = drive(1.0, seconds=4.0, v_rel=-6.0)
  monkeypatch.setattr(trajectory_cutin.front_cutin_risk, "in_domain", lambda *_: False)
  before = drive(1.0, seconds=4.0, v_rel=-6.0)

  assert warned(after)
  assert [replace(e, predecel_risk=False, reason="") for e in after] == [replace(e, predecel_risk=False, reason="") for e in before]
