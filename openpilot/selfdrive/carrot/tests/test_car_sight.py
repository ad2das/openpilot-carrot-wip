import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.transformations.camera import get_view_frame_from_calib_frame
from openpilot.selfdrive.carrot.radar_motion import car_sight, far_closing
from openpilot.selfdrive.carrot.radar_motion.car_sight import CarPicture, CarSight, LaneEvidence, boxes_of_cars
from openpilot.selfdrive.carrot.radar_motion.far_closing import FarClosingTracker
from openpilot.selfdrive.carrot.tests.test_far_closing import DT, STRAIGHT, V_EGO, first, point

RPY = (0.0, 0.03, -0.01)
VIEW = (640, 420)


def picture(*cars, frame_id=1, rpy=RPY, seen_rpy=None, view=VIEW, score=0.8):
  """The boxes of cars at (distance, y left positive, width, height)."""
  to_view = get_view_frame_from_calib_frame(*(seen_rpy or rpy), 1.35)
  boxes = []
  for d, y, width, height in cars:
    corners = to_view @ np.array([[d, -y - width / 2, 0.0, 1.0], [d, -y + width / 2, 0.0, 1.0]]).T
    u, v = (c + 2648.0 * corners[i] / corners[2] - view[i] for i, c in enumerate((964.0, 604.0)))
    size = height * 2648.0 / d
    box = [u[0], v[1] - size, u[1], v[1]]
    box[0], box[2] = np.clip(box[0::2], 0.0, 640.0)
    boxes.append((box[0] + view[0], box[1] + view[1], box[2] + view[0], box[3] + view[1], score))
  return CarPicture(frame_id, tuple(boxes), *map(float, view), rpy)


def sides(pic, *cars):
  found = boxes_of_cars(pic, np.array([c[0] for c in cars], float), np.array([c[1] for c in cars], float), np.zeros(len(cars)))
  return {car: round(side, 1) for car, (side, clear, _) in found.items() if clear}


def test_box_gives_the_side_the_radar_reports_late():
  assert sides(picture((130.0, 0.2, 1.85, 1.5)), (130.0, 2.0)) == {0: 0.2}
  assert sides(picture((130.0, 0.2, 2.45, 3.4)), (130.0, 2.0)) == {0: 0.2}      # a truck


def test_a_hill_moves_all_boxes_alike():
  pic = picture((90.0, 3.5, 1.85, 1.5), (140.0, 0.0, 1.85, 1.5), seen_rpy=(0.0, 0.03 + np.radians(0.4), -0.01))
  assert sides(pic, (90.0, 3.4), (140.0, 1.0)) == {0: 3.5, 1: 0.0}


def test_one_box_confirms_one_car_only():
  assert sides(picture((120.0, 0.0, 1.85, 1.5)), (120.0, 0.2), (150.0, 3.0)) == {0: 0.0}
  # Two radar cars the box fits equally well: it says nothing about either.
  assert sides(picture((120.0, 0.0, 1.85, 1.5)), (119.5, 0.3), (120.5, -0.3)) == {}


def test_a_wide_car_of_ours_does_not_swap_its_box_with_a_narrow_neighbour():
  # Astra 036: width alone gives each box to the other car. The radar has the neighbour 1.1 m too close to us.
  pic = picture((155.0, 0.0, 2.12, 1.5), (142.0, 3.4, 1.65, 1.5))
  assert sides(pic, (155.0, 0.0), (142.0, 2.3)) == {0: 0.0, 1: 3.4}


def test_cars_the_radar_puts_side_by_side_are_not_told_apart_by_their_boxes():
  # Astra 045: our car at 0.5 and a narrow neighbour at 3.0, on the radar 0.4 m apart. The boxes come the other way round.
  assert sides(picture((155.0, 0.5, 2.12, 1.5), (142.0, 3.0, 1.65, 1.5)), (155.0, 1.25), (142.0, 1.65)) == {}
  # One box: whose? The radar has to put the other car clearly further to the side.
  assert sides(picture((155.0, 0.5, 1.85, 1.5)), (155.0, 1.25), (142.0, 2.4)) == {}
  assert sides(picture((155.0, 0.5, 1.85, 1.5)), (155.0, 1.25), (142.0, 2.6)) == {0: 0.5}
  # Astra 049: far enough apart on the radar, but the only box fits the other car as well.
  assert sides(picture((155.0, 0.5, 1.85, 1.5)), (155.0, 1.25), (142.0, -0.9)) == {}
  assert sides(picture((155.0, 0.5, 1.85, 1.5)), (155.0, 1.25), (142.0, -1.5)) == {0: 0.5}
  # Both in one lane: either way round it is the same answer.
  assert sides(picture((155.0, 0.0, 1.85, 1.5), (120.0, 0.4, 1.85, 1.5)), (155.0, 0.8), (120.0, 1.0)) == {0: 0.0, 1: 0.4}


def test_the_side_counts_with_what_the_late_radar_misses():
  pic = picture((130.0, 0.0, 1.85, 1.5))
  found = [boxes_of_cars(pic, np.array([130.0, 135.0]), np.array([2.5, -0.9]), np.array(lag)) for lag in ([-2.5, -2.5], [0.0, 0.0])]
  assert [{car for car, (_, clear, _) in f.items() if clear} for f in found] == [{0}, {1}]


@pytest.mark.parametrize("car", [
  (130.0, 9.0),      # far beside the box
  (60.0, 0.0),       # half as far: the box would be twice as wide and lower
])
def test_box_of_something_else_is_not_used(car):
  assert sides(picture((130.0, 0.0, 1.85, 1.5)), car) == {}


def test_box_cut_off_by_the_view_is_measured_from_its_whole_edge():
  # The left edge of the view runs through the car, then only a strip of it is left.
  assert sides(picture((130.0, -0.2, 1.85, 1.5), view=(935, 420)), (130.0, 0.5)) == {0: -0.2}
  assert sides(picture((130.0, -0.2, 1.85, 1.5), view=(950, 420)), (130.0, 0.5)) == {}


def test_nothing_without_boxes_or_cars():
  assert boxes_of_cars(picture(), np.array([120.0]), np.array([0.0]), np.zeros(1)) == {}
  assert boxes_of_cars(picture((120.0, 0.0, 1.85, 1.5)), np.zeros(0), np.zeros(0), np.zeros(0)) == {}


def test_best_pairs_have_the_least_total_cost():
  rng = np.random.default_rng(1)
  for _ in range(200):
    rows = int(rng.integers(1, 5))
    cost = rng.uniform(0.0, 5.0, (rows, rows + int(rng.integers(0, 4))))
    chosen = car_sight._best_pairs(cost)
    assert len(set(chosen)) == rows
    best = min(sum(cost[r, c] for r, c in enumerate(p)) for p in itertools.permutations(range(cost.shape[1]), rows))
    assert sum(cost[r, c] for r, c in enumerate(chosen)) == pytest.approx(best)


def drive(seconds=4.0, seen=lambda t: 0.1, radar=lambda t: 1.7, every=0.4, until=9.0, delay=3, v_lead=60.0 / 3.6, d0=160.0,
          tracker=None, others=(), radar_only=None, **kw):
  """One slow car, the radar puts it at `radar`, the pictures at `seen` (None: no box).
  Returns [(time, car the camera confirms)]; `radar_only` gets what the tests of the radar report."""
  tracker = tracker or FarClosingTracker()
  out, pictures, last = [], {}, -9.0
  for i in range(int(round(seconds / DT))):
    t = i * DT
    d = d0 - (V_EGO - v_lead) * t
    if every and t - last >= every - 1e-6 and t < until:
      last = t
      pictures[i + delay] = picture(*([(d, seen(t), 1.85, 1.5)] if seen(t) is not None else []), frame_id=1000 + i)
    points = (point(d, v_lead, radar(t)), *others)
    car = tracker.update(10.0 + t, V_EGO, points, STRAIGHT, frame_id=1000 + i, picture=pictures.get(i), **kw)
    out.append((t, tracker.seen_car))
    if radar_only is not None:
      radar_only.append(car)
  return out


def test_car_seen_in_our_lane_is_reported_although_the_radar_puts_it_beside_us():
  assert first(drive(every=None)) is None
  out = drive()
  assert first(out) == pytest.approx(3 * DT)
  assert out[-1][1].d_path == pytest.approx(0.1, abs=0.05)


@pytest.mark.parametrize("kw", [
  dict(seen=lambda t: 3.3),                       # the picture has it in the next lane as well
  dict(seen=lambda t: None),                      # nothing seen
  dict(seen=lambda t: 0.1, radar=lambda t: 2.5),  # too far apart to be the same car
  dict(v_lead=100.0 / 3.6),                       # hardly any braking needed
  # Another car follows our path much nearer.
  dict(others=(point(80.0, 90.0 / 3.6, 0.0, track_id=7),), leads=({"status": True, "dRel": 80.0, "vLead": 25.0},)),
  dict(lane_change_active=True),
  dict(delay=60),                                 # the frame is long gone
])
def test_not_reported(kw):
  assert first(drive(**kw)) is None


def test_a_car_on_its_way_out_of_our_lane_is_not_reported():
  def seen(newest):
    return LaneEvidence(own_lane=3.0, offset=0.8, newest_offset=newest, newest_s=2.0, since_s=1.0, score=0.9)
  assert far_closing._seen_in_our_lane(seen(-1.3), 0.5, 0.5, False)
  assert not far_closing._seen_in_our_lane(seen(-1.45), 0.5, 0.5, False)
  assert far_closing._seen_in_our_lane(seen(-1.45), 0.5, 0.5, True)      # a little further once reported
  assert not far_closing._seen_in_our_lane(seen(-1.55), 0.5, 0.5, True)


def test_released_when_the_pictures_end_or_put_it_in_the_next_lane():
  stopped = drive(5.0, until=1.0)
  assert max(t for t, car in stopped if car is not None) == pytest.approx(0.8 + far_closing.FAR_CLOSING_SEEN_MAX_AGE_S, abs=0.1)
  gone = drive(5.0, seen=lambda t: 0.1 if t < 1.0 else None)
  assert max(t for t, car in gone if car is not None) == pytest.approx(0.8 + 4 * 0.4 + 3 * DT, abs=0.1)
  leaving = drive(5.0, seen=lambda t: 0.1 if t < 1.0 else 1.6)
  assert max(t for t, car in leaving if car is not None) == pytest.approx(1.2 + 3 * DT, abs=0.1)
  moved = drive(5.0, seen=lambda t: 0.1 if t < 1.0 else 2.6)
  assert max(t for t, car in moved if car is not None) == pytest.approx(1.2 + 3 * DT, abs=0.1)


def test_released_when_the_radar_or_a_nearer_lead_speaks_against_it():
  beside = drive(4.0, radar=lambda t: 1.7 if t < 2.0 else 3.4)
  assert 2.0 < max(t for t, car in beside if car is not None) < 2.5
  tracker = FarClosingTracker()
  assert drive(1.0, tracker=tracker)[-1][1] is not None
  lead = ({"status": True, "dRel": 90.0, "vLead": 28.0},)
  tracker.update(11.0, V_EGO, (point(146.0, 60.0 / 3.6, 1.7),), STRAIGHT, leads=lead)
  assert tracker.seen_car is None


def test_an_unsure_box_has_to_be_seen_for_a_while(monkeypatch):
  monkeypatch.setattr(far_closing, "FAR_CLOSING_SEEN_SURE_SCORE", 0.9)
  assert first(drive()) == pytest.approx(0.8 + 3 * DT)
  assert first(drive(every=2.4)) is None      # not two looks far apart


@pytest.mark.parametrize("seen", [0.1, 3.0])
def test_pictures_change_nothing_the_radar_reports(seen):
  reports = []
  for every in (None, 0.4):
    for radar in (0.3, 1.7):
      tracker = FarClosingTracker()
      reports.append([])
      drive(every=every, seen=lambda t: seen, radar=lambda t, radar=radar: radar, tracker=tracker, radar_only=reports[-1])
      reports[-1].append(tracker.followed_car)
  assert reports[0] == reports[2] and reports[1] == reports[3]
  assert reports[0][-1] is not None and reports[1][-1] is None


def test_no_gap_when_the_radar_confirms_it_too():
  """The evidence ends while the radar's own test has the car: the slow-down must not let go in between."""
  out = drive(4.0, radar=lambda t: 0.3, until=1.0)
  assert all(car is not None for t, car in out if t > 0.2)


def test_a_new_car_with_the_same_number_does_not_inherit_the_pictures():
  sight = CarSight(far_closing.lateral_lag_correction)
  sight.update(10.0, 1, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0)
  sight.update(10.05, 2, (point(149.5, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((150.0, 0.0, 1.85, 1.5), frame_id=1))
  assert sight.evidence(56).own_lane > 2.0
  sight.update(10.1, 3, (point(120.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0)
  assert sight.evidence(56) is None
  sight.update(10.15, 4, (point(119.5, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((149.5, 0.0, 1.85, 1.5), frame_id=2))
  assert sight.evidence(56) is None


def test_an_ambiguous_box_beside_our_path_ends_the_evidence(monkeypatch):
  sight = CarSight(far_closing.lateral_lag_correction)
  sight.update(10.0, 1, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((150.0, 0.0, 1.85, 1.5), frame_id=1))
  for frame, side, kept in ((2, 0.5, True), (3, 3.0, False)):
    monkeypatch.setattr(car_sight, "boxes_of_cars", lambda *a, side=side: {0: (side, False, 0.8)})
    sight.update(9.95 + DT * frame, frame, (point(149.5, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture(frame_id=frame))
    assert (sight.evidence(56) is not None) == kept


def test_another_speed_means_another_car():
  sight = CarSight(far_closing.lateral_lag_correction)
  sight.update(10.0, 1, (point(150.0, 23.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((150.0, 0.0, 1.85, 1.5), frame_id=1))
  assert sight.evidence(56) is not None
  sight.update(10.15, 4, (point(149.0, 14.0, 1.0),), STRAIGHT, V_EGO, 0.0)
  assert sight.evidence(56) is None


def looks_at(*looks):
  """(time, side, score) of clear boxes -> evidence after the last one."""
  sight = CarSight(far_closing.lateral_lag_correction)
  end = looks[-1][0]
  for i in range(int(round(end / DT)) + 1):
    look = next((x for x in looks if abs(x[0] - i * DT) < DT / 2), None)
    boxes = picture((150.0, look[1], 1.85, 1.5), frame_id=i, score=look[2]) if look else None
    sight.update(10.0 + i * DT, i, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, boxes)
  return sight.evidence(56)


def test_nothing_from_before_a_gap_or_a_look_beside_us_counts():
  seen = looks_at((0.0, 0.1, 0.9), (0.4, 0.1, 0.3))
  assert seen.score == pytest.approx(0.9) and seen.newest_s - seen.since_s == pytest.approx(0.4)
  seen = looks_at((0.0, 0.1, 0.9), (2.2, 0.1, 0.3))
  assert seen.score == pytest.approx(0.3) and seen.newest_s == seen.since_s
  beside = (0.0, 0.1, 0.9), (0.4, 2.05, 0.9)
  assert looks_at(*beside, (0.8, 0.1, 0.9), (1.6, 0.1, 0.9)) is None
  seen = looks_at(*beside, (0.8, 0.1, 0.3), (1.8, 0.1, 0.3))
  assert seen.score == pytest.approx(0.3) and seen.newest_s - seen.since_s == pytest.approx(1.0)


def test_a_camera_that_starts_again_brings_nothing_along():
  sight = CarSight(far_closing.lateral_lag_correction)
  late = picture((150.0, 0.0, 1.85, 1.5), frame_id=500)
  sight.update(10.0, 500, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, late)
  sight.update(10.05, 501, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0)
  assert sight.evidence(56) is not None
  sight.update(10.1, 1, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0)
  assert sight.evidence(56) is None
  sight.update(10.15, 2, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, late)
  assert sight.evidence(56) is None
  sight.update(10.2, 3, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((150.0, 0.0, 1.85, 1.5), frame_id=2))
  assert sight.evidence(56) is not None


def test_looks_count_once_and_in_order():
  sight = CarSight(far_closing.lateral_lag_correction)
  for i, frame in enumerate((3, 2, 3, 4)):
    if not i:
      for f in range(1, 4):
        sight.update(9.8 + f * DT, f, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0)
    sight.update(10.0 + i * DT, 4 + i, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((150.0, 0.0, 1.85, 1.5), frame_id=frame))
  assert [round(look.time_s, 2) for look in sight._cars[56].looks] == [9.95, 10.0]


def test_a_late_picture_from_before_a_reset_is_not_used():
  sight = CarSight(far_closing.lateral_lag_correction)
  sight.update(10.0, 101, (point(150.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0)
  sight.reset()
  sight.update(10.05, 102, (point(149.5, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((150.0, 0.0, 1.85, 1.5), frame_id=101))
  assert sight.evidence(56) is None
  sight.update(10.1, 103, (point(149.0, 20.0, 1.0),), STRAIGHT, V_EGO, 0.0, picture((149.0, 0.0, 1.85, 1.5), frame_id=103))
  assert sight.evidence(56) is not None


def test_a_broken_picture_switches_the_pictures_off_but_not_the_tracker(monkeypatch):
  def broken(*args):
    raise ValueError("no")
  monkeypatch.setattr(car_sight, "boxes_of_cars", broken)
  tracker = FarClosingTracker()
  reports = []
  assert first(drive(tracker=tracker, radar=lambda t: 0.3, radar_only=reports)) is None
  assert reports[-1] is not None
  assert not tracker._sight_ok


def test_radard_takes_new_looks_only():
  radard = pytest.importorskip("openpilot.selfdrive.carrot.radar.radard_dpath")

  class Messages(dict):
    updated = {"carrotTlv": True}
    valid = {"liveCalibration": True, "carrotTlv": True}
    alive = {"liveCalibration": True}
  look = SimpleNamespace(carFrameId=7, cars=[SimpleNamespace(x1=1.0, y1=2.0, x2=3.0, y2=4.0, score=0.5)], carsX0=640.0, carsY0=420.0, carsLight=20.0)
  status = log.LiveCalibrationData.Status
  sm = Messages(carrotTlv=look, liveCalibration=SimpleNamespace(rpyCalib=[0.0, 0.1, 0.2], calStatus=status.calibrated))
  assert radard._car_picture(sm, 0.0) == CarPicture(7, ((1.0, 2.0, 3.0, 4.0, 0.5),), 640.0, 420.0, (0.0, 0.1, 0.2))
  sm["liveCalibration"].rpyCalib = []
  assert radard._car_picture(sm, 0.0) is None
  sm["liveCalibration"].rpyCalib = [0.0, 0.1, 0.2]
  sm["liveCalibration"].calStatus = status.recalibrating
  assert radard._car_picture(sm, 0.0) is None
  sm["liveCalibration"].calStatus = status.calibrated
  look.carFrameId = 0
  assert radard._car_picture(sm, 0.0) is None
  boxes, look.carFrameId, look.cars = look.cars, 7, 3
  assert radard._car_picture(sm, 0.0) is None      # and no exception
  look.cars = boxes
  look.carFrameId = 7
  for flags, name in ((sm.updated, "carrotTlv"), (sm.valid, "carrotTlv"), (sm.valid, "liveCalibration"), (sm.alive, "liveCalibration")):
    assert radard._car_picture(sm, 0.0) is not None
    flags[name] = False
    assert radard._car_picture(sm, 0.0) is None
    flags[name] = True
  assert radard._car_picture(sm, 20.0) is not None and radard._car_picture(sm, 20.1) is None


def test_the_pictures_of_the_k5_do_not_count_in_the_dark():
  radard = pytest.importorskip("openpilot.selfdrive.carrot.radar.radard_dpath")
  k5 = SimpleNamespace(brand="hyundai", flags=int(radard.HyundaiFlags.CANFD))
  assert radard.min_picture_light(k5) == radard.DARK_BELOW
  assert radard.min_picture_light(SimpleNamespace(brand="hyundai", flags=0)) == 0.0
  assert radard.min_picture_light(SimpleNamespace(brand="toyota", flags=int(radard.HyundaiFlags.CANFD))) == 0.0
