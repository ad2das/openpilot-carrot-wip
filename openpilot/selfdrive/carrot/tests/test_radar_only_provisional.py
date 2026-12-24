"""A far car that only the front radar sees is not a lead before something confirms it."""
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot.radar_motion.controller import DPathRadarController
from openpilot.selfdrive.carrot.radar_motion.far_closing import needed_decel
from openpilot.selfdrive.carrot.radar_motion.primary import RADAR_ONLY_PROVISIONAL_MIN_TTC_S, RADAR_ONLY_PROVISIONAL_S

DT = 0.05
V_EGO = 115.0 / 3.6
V_TRUCK = 75.0 / 3.6


def radar(track_id, d_rel, v_lead, y_rel=0.2, source="frontRadar", v_ego=V_EGO):
  return SimpleNamespace(
    trackId=track_id, dRel=d_rel, yRel=y_rel, vRel=v_lead - v_ego, aRel=0.0, yvRel=0.0, vLead=v_lead,
    aLead=0.0, jLead=0.0, measured=True, trackState=0, radarSource=source,
  )


def model(d_rel=120.0, v=V_EGO, prob=0.0):
  lead = SimpleNamespace(prob=prob, x=(d_rel + 1.52,), y=(0.0,), v=(v,), a=(0.0,), xStd=(3.0,), yStd=(0.5,), vStd=(1.0,))
  return SimpleNamespace(position=SimpleNamespace(x=(0.0, 100.0, 200.0), y=(0.0, 0.0, 0.0)), leadsV3=(lead,))


def drive(seconds, d0=85.0, v_ego=V_EGO, v_lead=V_TRUCK, vision=lambda t, d: {}, points=None, controller=None, t0=0.0):
  """Close in on one car; returns [(t, distance, output)]."""
  controller = controller or DPathRadarController(prefer_corner_radar=False, enable_radar_tracks=1)
  out = []
  for i in range(int(round(seconds / DT))):
    t = i * DT
    d = d0 - (v_ego - v_lead) * t
    pts = (radar(33, d, v_lead, v_ego=v_ego),) if points is None else points(t, d)
    out.append((t, d, controller.update(time_s=t0 + t, v_ego=v_ego, radar_points=pts, model=model(**vision(t, d)))))
  return out


def lead_from(out):
  return next((t for t, _, o in out if o.lead_one is not None and o.lead_one["radar"]), None)


def test_passing_truck_is_only_reported_for_mild_braking():
  out = drive(1.0)
  assert lead_from(out) is None
  soft = [(d, o.lead_far_closing) for _, d, o in out if o.lead_far_closing is not None]
  assert len(soft) >= 10
  d, car = soft[-1]
  assert car["radarTrackId"] == 33 and car["radar"]
  assert car["score"] == pytest.approx(needed_decel(V_EGO, V_TRUCK, car["dRel"]))


def test_car_that_stays_on_the_path_becomes_the_lead():
  out = drive(3.0, d0=95.0)
  assert lead_from(out) == pytest.approx(RADAR_ONLY_PROVISIONAL_S, abs=2 * DT)
  assert out[-1][2].lead_far_closing is None


def test_short_swings_off_the_path_do_not_restart_the_wait():
  # In our lane, but every 1.2 s the radar places the car 1.6 m to the side for 0.2 s.
  out = drive(4.0, d0=97.0, v_lead=80.0 / 3.6, points=lambda t, d: (radar(33, d, 80.0 / 3.6, 1.6 if t % 1.2 > 0.99 else 0.2),))
  assert 2.0 < lead_from(out) < 3.0


def test_short_visits_to_the_path_do_not_add_up():
  # A truck in the next lane: 0.6 s on the path, then 1.6 s beside it.
  out = drive(5.0, d0=97.0, v_lead=80.0 / 3.6, points=lambda t, d: (radar(33, d, 80.0 / 3.6, 0.2 if t % 2.2 < 0.6 else 1.6),))
  assert all(o.lead_one is None for _, d, o in out if d > 41.0)


def test_near_car_is_a_lead_at_once():
  closing = V_EGO - 90.0 / 3.6
  t = lead_from(drive(1.5, d0=46.0, v_lead=90.0 / 3.6))
  assert 46.0 - closing * t == pytest.approx(40.0, abs=1.0)


def test_no_waiting_when_the_car_is_reached_soon():
  # 115 km/h towards 50 km/h: 81 m are 4.5 s.
  closing = V_EGO - 50.0 / 3.6
  t = lead_from(drive(1.5, d0=97.0, v_lead=50.0 / 3.6))
  assert 97.0 - closing * t == pytest.approx(RADAR_ONLY_PROVISIONAL_MIN_TTC_S * closing, abs=2.0)


def test_city_speed_is_unchanged():
  assert lead_from(drive(1.0, v_ego=55.0 / 3.6, v_lead=30.0 / 3.6)) == pytest.approx(0.25, abs=DT + 1e-6)


def test_weak_camera_view_of_the_same_car_confirms_it():
  out = drive(1.5, vision=lambda t, d: {"d_rel": d + 5.0, "v": V_TRUCK + 2.0, "prob": 0.3 if t > 0.6 else 0.0})
  assert 0.6 < lead_from(out) < 0.8


@pytest.mark.parametrize("vision", (
  lambda t, d: {"d_rel": 115.0, "v": V_EGO, "prob": 0.8},             # another car farther ahead
  lambda t, d: {"d_rel": 1.5 * d, "v": V_TRUCK + 7.0, "prob": 0.8},   # the same car, read too far and too fast
))
def test_camera_that_reads_something_else_neither_confirms_nor_blocks(vision):
  out = drive(2.6, d0=95.0, vision=vision)
  t = next(t for t, _, o in out if o.lead_one is not None and o.lead_one["radarTrackId"] == 33)
  assert t == pytest.approx(RADAR_ONLY_PROVISIONAL_S, abs=2 * DT)


def test_corner_radar_confirms_at_once():
  out = drive(1.0, points=lambda t, d: (radar(33, d, V_TRUCK), radar(1005, d - 1.5, V_TRUCK, 0.0, "corner235")))
  assert lead_from(out) == pytest.approx(0.25, abs=DT + 1e-6)


@pytest.mark.parametrize(("d_error", "confirmed"), ((1.0, True), (15.0, False)))
def test_scc_target_confirms_after_half_a_second(d_error, confirmed):
  out = drive(1.2, points=lambda t, d: (radar(33, d, V_TRUCK), radar(0, d + d_error, V_TRUCK, 0.0, "scc")))
  t = lead_from(out)
  assert (t == pytest.approx(0.5, abs=2 * DT)) if confirmed else t is None


def test_scc_target_followed_before_confirms_at_once():
  # The truck drives beside the path at first; the car's own cruise control already follows it.
  def points(t, d):
    return (radar(33, d, V_TRUCK, 0.2 if t >= 0.7 else 1.6), radar(0, d, V_TRUCK, 0.0, "scc"))
  assert lead_from(drive(1.3, points=points)) == pytest.approx(0.95, abs=2 * DT)


@pytest.mark.parametrize("renumbered", (False, True))
def test_car_followed_from_beyond_lead_range_is_a_lead_at_once(renumbered):
  def points(t, d):
    return (radar(34 if renumbered and d < 101.0 else 33, d, 60.0 / 3.6),)
  out = drive(5.0, d0=125.0, v_lead=60.0 / 3.6, points=points)
  t = lead_from(out)
  assert 98.0 > 125.0 - (V_EGO - 60.0 / 3.6) * t > 94.0
  if not renumbered:
    assert all(o.lead_one is not None or o.lead_far_closing is not None for s, _, o in out if s > 0.7)


def test_lead_stays_when_the_camera_loses_it():
  # Seen by the camera first; the camera then goes blind and the radar drops out for a moment.
  out = drive(
    2.5, d0=88.0,
    vision=lambda t, d: {"d_rel": d, "v": V_TRUCK, "prob": 0.9 if t < 1.0 else 0.0},
    points=lambda t, d: () if 1.4 < t < 1.7 else (radar(33, d, V_TRUCK),),
  )
  have = {round(t, 2): o.lead_one is not None for t, _, o in out}
  assert all(have[round(i * DT, 2)] for i in range(5, 28))
  # after the dropout only the ordinary 0.25 s confirmation applies again
  assert all(have[round(i * DT, 2)] for i in range(41, 50))


def test_unconfirmed_car_does_not_replace_the_camera_lead():
  def points(t, d):
    return (radar(33, d, V_TRUCK), radar(40, 105.0, V_EGO, 0.0))
  out = drive(1.2, vision=lambda t, d: {"d_rel": 105.0, "v": V_EGO, "prob": 0.9}, points=points)
  assert {o.lead_one["radarTrackId"] for t, _, o in out if t > 0.5} == {40}
