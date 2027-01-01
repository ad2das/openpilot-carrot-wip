import math
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.common.transformations.camera import get_view_frame_from_calib_frame
from openpilot.selfdrive.carrot.radar_motion import picture_closing
from openpilot.selfdrive.carrot.radar_motion.car_sight import CarPicture
from openpilot.selfdrive.carrot.radar_motion.controller import DPathRadarController
from openpilot.selfdrive.carrot.radar_motion.picture_closing import HOLD_S, PictureClosingTracker, lead_from_picture_car
from openpilot.selfdrive.carrot.radar_motion.primary import RadarPointSnapshot
from openpilot.selfdrive.carrot.tests.test_far_closing import DT, STRAIGHT
from openpilot.selfdrive.controls.lib.far_closing_decel import FAR_CLOSING_MAX_DECEL, FarClosingDecel, get_far_closing_accel

RPY = (0.0, 0.01, 0.005)
VIEW = (644.0, 364.0)
KPH = 1.0 / 3.6
TO_VIEW = get_view_frame_from_calib_frame(*RPY, 1.35)
CAR, SMALL, WIDE, VAN, BUS = (1.85, 1.5, 4.6), (1.6, 1.5, 3.6), (2.0, 1.75, 5.15), (1.74, 2.3, 4.8), (2.5, 3.3, 11.0)


@dataclass
class Seen:
  """A car on the road: distance along it from our bumper, side from the middle of our lane (left positive)."""
  d: float
  y: float = 0.0
  size: tuple = CAR                  # width, height, length
  bottom: float = 0.0                # above the road
  score: float = 0.8


def network_noise(rng, px):
  """As measured on the boxes of radar leads: 0.85 px in width and height at any distance, now and then much more."""
  return 0.85 * rng.standard_t(5), 0.85 * rng.standard_t(5), rng.normal(0.0, 0.25) * px


def box(car, curvature=0.0, noise=(0.0, 0.0, 0.0)):
  """The car as the network boxes it: on a bend a part of its side is seen too."""
  road_y = curvature * car.d ** 2 / 2.0 + car.y
  px = 2648.0 / car.d
  point = TO_VIEW @ np.array([car.d, -road_y, 0.0, 1.0])
  u, v = 964.0 + 2648.0 * point[0] / point[2], 604.0 + 2648.0 * point[1] / point[2]
  aspect = curvature * car.d - road_y / car.d
  side = car.size[2] * math.sin(aspect)            # the side we see is ahead of the rear
  w = (car.size[0] * math.cos(aspect) + abs(side)) * px + 2.0 + noise[0]
  h = car.size[1] * px + 2.0 + noise[1]
  u, v = u - side / 2.0 * px + noise[2], v - car.bottom * px
  return [u - w / 2, v - h, u + w / 2, v, car.score]


def path_of(curvature, length=190.0):
  return tuple((10.0 * i, -curvature * (10.0 * i) ** 2 / 2) for i in range(int(length / 10.0) + 1))


@dataclass
class Step:
  t: float
  road: float
  v: float
  car: object                        # the report
  limit: float                       # m/s^2 taken by the planner for it
  need: float                        # what the cars of our lane really ask for


def true_need(cars, v, before, dt):
  need = 0.0
  for i, car in enumerate(cars):
    if abs(car.y) < 1.5 and car.bottom < 2.0 and 0.0 < car.d and before is not None and i < len(before):
      closing = min(v, (before[i].d - car.d) / dt)
      need = max(need, max(0.0, closing) ** 2 / (2.0 * max(5.0, car.d - 5.0 - (v - closing))))
  return need


def drive(cars, v_ego=75.0 * KPH, seconds=6.0, every=0.4, seed=None, lost=0.0, curvature=0.0, path=None, leads=lambda road: (), until=99.0,
          lane_change=lambda t: False, tracker=None, t0=10.0, delay=3, merge=None, obey=False):
  """`cars(t, road)`: the cars at a time and after a part of the road. `obey`: we brake as the limit says."""
  tracker, limiter, rng, out, road, v = tracker or PictureClosingTracker(), FarClosingDecel(), np.random.default_rng(seed), [], 0.0, v_ego
  waiting, next_look, accel, before = {}, 0.0, 0.0, None
  for i in range(int(round(seconds / DT))):
    t = i * DT
    now = cars(t, road)
    if t >= next_look - 1e-6 and t < until:
      next_look += every
      seen = [box(car, curvature, network_noise(rng, 2648.0 / car.d) if seed is not None else (0.0, 0.0, 0.0))
              for car in now if car.d > 5.0 and rng.random() >= lost]
      if merge is not None and len(seen) == 2 and t >= merge:
        a, b = seen
        seen = [[min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), 0.8]]
      seen = [(max(b[0], VIEW[0]), max(b[1], VIEW[1]), min(b[2], VIEW[0] + 640), min(b[3], VIEW[1] + 320), b[4]) for b in seen]
      waiting[i + delay] = CarPicture(i, tuple(b for b in seen if b[2] - b[0] > 4 and b[3] - b[1] > 4), *VIEW, RPY)
    car = tracker.update(t0 + t, v, path or path_of(curvature), leads(road), lane_change(t), i, waiting.get(i))
    request = None
    if car is not None:
      request = get_far_closing_accel(SimpleNamespace(leadFarSeen=SimpleNamespace(**lead_from_picture_car(car, v))), name="leadFarSeen")
    accel = limiter.update(0.0, accel, request, True, DT)
    out.append(Step(t, road, v, car, -accel, true_need(now, v, before, DT)))
    before = [Seen(c.d + 0.0, c.y) for c in now]
    road += v * DT
    if obey:
      v = max(0.0, v + accel * DT)
  assert tracker._ok
  return out


def at(d0, speed=0.0, y=0.0, size=CAR, **kw):
  """One car that stands or drives at the same speed."""
  return lambda t, road: [Seen(d0 + speed * t - road, y, size, **kw)]


def queue_that_drives_off(d0=185.0, start=2.5, accel=1.5, top=60.0 * KPH):
  def cars(t, road):
    t = max(0.0, t - start)
    ramp = min(t, top / accel)
    return [Seen(d0 + accel * ramp ** 2 / 2 + top * (t - ramp) - road)]
  return cars


def over_a_crest(d, seconds=2.0):
  """As fast as we are; first its roof, then all of it."""
  def cars(t, road):
    part = min(1.0, 0.3 + 0.7 * t / seconds)
    return [Seen(d, 0.0, (1.3 + 0.55 * part, 1.5 * part, 0.0))]
  return cars


def reports(out):
  return [step for step in out if step.car is not None]


def taken_for_nothing(out):
  """km/h taken off while no car of our lane asks for it."""
  return sum(step.limit * DT for step in out if step.need < 0.15) / KPH


# What it is for.

@pytest.mark.parametrize("v_ego", [50.0, 60.0, 75.0, 90.0])
@pytest.mark.parametrize("size,nearest", [(CAR, 105.0), (WIDE, 105.0), (BUS, 110.0), (VAN, 90.0)])
def test_a_standing_car_in_our_lane_is_reported_early(v_ego, size, nearest):
  first = []
  for seed in range(15):
    found = reports(drive(at(185.0, size=size), v_ego * KPH, 7.0, seed=seed, lost=0.15, obey=True))
    if not found:
      continue
    step = found[0]
    first.append(185.0 - step.road)
    assert step.car.d_rel == pytest.approx(185.0 - step.road, rel=0.35) and abs(step.car.offset) < 0.6
    assert step.car.v_lead < 0.5 * v_ego * KPH
  # At 50 km/h it comes later and not always: braking in comfort does not begin before 125 m.
  assert len(first) >= (13 if v_ego > 50.0 else 8) and np.median(first) > (nearest if v_ego > 50.0 else 85.0)


def test_report_is_right_and_a_little_careful():
  step = reports(drive(at(180.0), seconds=5.0))[-1]
  assert step.car.d_rel == pytest.approx(180.0 - step.road, rel=0.03) and step.car.v_lead == pytest.approx(0.0, abs=1.0)
  assert 0.75 * step.need < step.car.need < 1.05 * step.need


def test_a_car_that_crawls_is_reported_with_its_speed():
  found = reports(drive(at(150.0, 25.0 * KPH), 100.0 * KPH))
  assert found and found[-1].car.v_lead == pytest.approx(25.0 * KPH, abs=1.5)


@pytest.mark.parametrize("v_ego,v_lead", [(100.0, 50.0), (80.0, 45.0), (60.0, 30.0)])
def test_moving_cars_are_left_to_the_radar(v_ego, v_lead):
  assert not reports(drive(at(150.0, v_lead * KPH), v_ego * KPH, 5.0))


def test_on_a_straight_road_only():
  assert reports(drive(at(185.0), curvature=1 / 6000.0, seconds=7.0))
  for curvature in (1 / 1000.0, -1 / 1000.0):
    never(at(185.0), 75.0 * KPH, 6.0, curvature=curvature)


# What must never happen: every scene many times, with the noise of the network and boxes it loses. More of them, and with
# more noise patterns, were run while the rule was made. A scene in a hundred thousand of bad noise may take off a little.

def never(cars, *args, seeds=8, **kw):
  for seed in range(seeds):
    out = drive(cars, *args, seed=seed, obey=True, **({"lost": 0.1} | kw))
    assert not reports(out), f"seed {seed}: {reports(out)[0]}"


@pytest.mark.parametrize("v_ego,v_lead", [(50.0, 50.0), (60.0, 52.0), (80.0, 80.0), (80.0, 70.0), (110.0, 110.0), (110.0, 95.0), (80.0, 95.0)])
@pytest.mark.parametrize("size", [CAR, VAN, BUS])
def test_never_for_a_car_about_as_fast_as_we_are(v_ego, v_lead, size):
  for d0 in (60.0, 100.0, 150.0):
    never(at(d0, v_lead * KPH, size=size), v_ego * KPH, 9.0, seeds=5)


def test_one_look_out_of_the_noise_is_not_enough():
  # 1 in 20 runs of this scene has one.
  never(at(150.0, 95.0 * KPH), 110.0 * KPH, 9.0, seeds=60)


@pytest.mark.parametrize("radius", [math.inf, 2000.0, -2000.0, 1000.0, -1000.0, 500.0, -500.0, 300.0, -300.0])
@pytest.mark.parametrize("size", [CAR, SMALL, WIDE, VAN, BUS])
def test_never_for_a_car_of_the_next_lane(radius, size):
  for side in (3.4, -3.4):
    for d0, speed in ((185.0, 0.0), (120.0, 30.0), (185.0, -60.0)):      # standing, slower, towards us
      never(at(d0, speed * KPH, side, size), 75.0 * KPH, 6.0, seeds=3, curvature=1.0 / radius)


@pytest.mark.parametrize("lane", [2.8, 3.0])
@pytest.mark.parametrize("size", [CAR, WIDE, VAN, BUS])
def test_never_in_narrow_lanes_with_a_path_that_is_wrong(lane, size):
  """Streets of a town, the path of the model 0.9 m off to the side of the car at 100 m."""
  for side in (1, -1):
    wrong = tuple((10.0 * i, -side * 0.9 * min(1.0, i / 10.0)) for i in range(20))
    for d0, speed in ((185.0, 0.0), (120.0, 20.0)):
      never(at(d0, speed * KPH, side * lane, size), 60.0 * KPH, 7.0, path=wrong)


def test_never_for_what_moves_across_our_path():
  """A truck that stands beside a slight bend: each look is in our lane, all of them together are not."""
  assert reports(drive(at(160.0), 75.0 * KPH, 4.0))
  assert not reports(drive(lambda t, road: [Seen(160.0 - road, -1.2 + 0.9 * t)], 75.0 * KPH, 2.8))


@pytest.mark.parametrize("radius", [1000.0, 300.0])
def test_never_beside_a_path_that_ends_early_in_a_bend(radius):
  for side in (3.0, -3.0):
    never(at(185.0, y=side), 60.0 * KPH, 7.0, seeds=40, curvature=1.0 / radius, path=path_of(1.0 / radius, 90.0))


@pytest.mark.parametrize("v_ego,v_lead,side", [(75.0, 60.0, 3.0), (75.0, 30.0, 3.0), (50.0, 25.0, 3.0), (60.0, 20.0, 2.7)])
def test_never_for_a_car_that_comes_towards_us_on_a_narrow_road(v_ego, v_lead, side):
  never(at(230.0, -v_lead * KPH, side), v_ego * KPH, 7.0)


@pytest.mark.parametrize("v_ego", [75.0, 108.0])
@pytest.mark.parametrize("before,after", [(170.0, 143.0), (170.0, 136.0), (150.0, 126.0), (150.0, 120.0), (130.0, 109.0), (130.0, 90.0)])
def test_never_when_the_box_goes_over_to_another_car(v_ego, before, after):
  never(lambda t, road: [Seen(before if t < 2.5 else after)], v_ego * KPH, 7.0, seeds=15)


@pytest.mark.parametrize("d,seconds", [(90.0, 1.2), (115.0, 1.2), (140.0, 0.8)])
def test_seldom_for_a_box_that_grows_with_the_brake_lights(d, seconds):
  def cars(t, road):
    grown = 1.0 + 0.2 * min(1.0, max(0.0, (t - 1.0) / seconds))
    return [Seen(d, 0.0, (1.85 * grown, 1.45 * grown, 0.0))]
  found = [bool(reports(drive(cars, 75.0 * KPH, 7.0, seed=seed, lost=0.1, obey=True))) for seed in range(60)]
  assert np.mean(found) < 0.12


@pytest.mark.parametrize("v_ego,v_lead,d0", [(75.0, 58.0, 60.0), (75.0, 58.0, 90.0), (90.0, 75.0, 60.0)])
def test_never_for_a_motorcycle(v_ego, v_lead, d0):
  """Much narrower than a car: it would look far away and much slower than it is."""
  never(at(d0, v_lead * KPH, size=(0.8, 1.4, 2.0)), v_ego * KPH, 8.0)


@pytest.mark.parametrize("near,d", [(45.0, 90.0), (65.0, 110.0), (45.0, 130.0)])
@pytest.mark.parametrize("seconds", [1.2, 3.0])
def test_never_for_a_car_that_another_one_uncovers(near, d, seconds):
  def cars(t, road):
    side = -3.5 * max(0.0, t - 1.0) / seconds
    right = (side + CAR[0] / 2.0) / near * d                         # of the part that is free
    free = CAR[0] / 2.0 - max(-CAR[0] / 2.0, right)
    return [Seen(near, side)] + ([Seen(d, CAR[0] / 2.0 - free / 2.0, (free, 1.5, 0.0))] if free > 0.3 else [])
  never(cars, 75.0 * KPH, 9.0)


def test_never_for_a_box_that_shakes():
  def cars(t, road):
    grown = 1.1 if int(t / 0.4 + 0.01) % 2 else 0.9
    return [Seen(185.0 - road, 0.0, (1.85 * grown, 1.5 * grown, 0.0))]
  never(cars, 75.0 * KPH, 6.0)


def test_four_looks_are_not_enough():
  assert not reports(drive(at(120.0), 100.0 * KPH, until=1.4))
  assert reports(drive(at(120.0), 100.0 * KPH, until=1.8))


def test_never_for_what_closes_faster_than_a_standing_car():
  assert not reports(drive(at(230.0, -45.0 * KPH), seconds=5.0))


def test_never_for_a_box_that_grows_in_width_only():
  def cars(t, road):
    width = 1.85 * 110.0 / (110.0 - 11.0 * t)
    return [Seen(110.0, 0.0, (width, 1.5, 0.0))]
  assert not reports(drive(cars, 50.0 * KPH, 5.0))
  assert reports(drive(lambda t, road: [Seen(110.0 - 11.0 * t)], 50.0 * KPH, 5.0))


def test_never_for_two_cars_whose_boxes_melt_into_one():
  for merge in (1.5, 3.0):
    never(lambda t, road: [Seen(110.0, 0.3), Seen(112.0, -2.0 - 0.1 * t)], 75.0 * KPH, 8.0, merge=merge)


@pytest.mark.parametrize("far,near", [(130.0, 90.0), (110.0, 75.0), (110.0, 95.0), (90.0, 70.0)])
def test_never_when_the_box_of_a_nearer_car_takes_over(far, near):
  # The far one is hidden, the nearer one comes into view; both as fast as we are.
  never(lambda t, road: [Seen(far if t < 2.5 else near)], 80.0 * KPH, 8.0)


@pytest.mark.parametrize("d", [70.0, 110.0, 140.0])
def test_never_for_a_car_that_comes_up_behind_a_crest(d):
  for seconds in (2.0, 3.0):
    never(over_a_crest(d, seconds), 80.0 * KPH, 6.0)


@pytest.mark.parametrize("bottom", [4.5, 5.5, 7.0])
def test_never_for_a_car_on_a_bridge(bottom):
  never(at(190.0, bottom=bottom), 75.0 * KPH, 8.0)


def test_it_waits_until_braking_in_comfort_has_to_begin():
  step = reports(drive(at(185.0), 50.0 * KPH, 9.0))[0]
  assert 0.75 < step.need < 1.05


@pytest.mark.parametrize("v_ego", [50.0, 65.0, 80.0])
def test_a_queue_that_drives_off_ends_it(v_ego):
  for start, accel, top in ((2.5, 1.5, 60.0), (2.0, 2.5, 70.0)):
    for seed in range(8):
      out = drive(queue_that_drives_off(185.0, start, accel, top * KPH), v_ego * KPH, 11.0, seed=seed, lost=0.08, obey=True)
      assert taken_for_nothing(out) < 4.0
      assert out[-1].limit == 0.0 or out[-1].need > 0.15


def test_it_ends_when_the_car_leaves_our_lane():
  left = []
  def cars(t, road):
    x = 185.0 - road
    if x < 100.0:
      left.append(t)
    return [Seen(x, min(3.2, 2.5 * (t - left[0])) if left else 0.0)]
  out = drive(cars, seconds=6.0)
  over = left[0] + 1.6 / 2.5 + 0.4 + 4 * DT                          # out of our lane, the next look at it, its way to us
  assert any(step.car for step in out if step.t < left[0]) and not any(step.car for step in out if step.t > over)


@pytest.mark.parametrize("kw", [
  {"leads": lambda road: ({"status": True, "radar": True, "dRel": 80.0 - road / 2, "vLead": 10.0},)},        # the radar has somebody nearer
  {"leads": lambda road: (None, {"status": True, "radar": False, "dRel": 150.0 - road, "vLead": 1.0})},      # known already
  {"lane_change": lambda t: True},
  {"every": 99.0},                                                                                              # one look
  {"path": ((0.0, 0.0),)},
])
def test_not_reported(kw):
  assert not reports(drive(at(150.0), **({"seconds": 5.0} | kw)))


def test_not_when_we_are_slow_already():
  for v_ego, found in ((39.0, False), (44.0, False), (46.0, True)):
    assert bool(reports(drive(at(120.0), v_ego * KPH, 5.5))) == found


def test_a_lead_the_model_takes_for_a_moving_one_does_not_stop_it():
  assert reports(drive(at(180.0), leads=lambda road: ({"status": True, "radar": False, "dRel": 110.0, "vLead": 19.0},)))


def test_old_looks_end_it():
  last = reports(drive(at(180.0), until=3.0))[-1].t
  assert 3.0 < last < 3.0 + HOLD_S + 0.1


def test_one_lucky_look_is_not_enough():
  # As fast as we are, but one box comes out much too big.
  def cars(t, road):
    return [Seen(100.0, 0.0, (2.1, 1.7, 4.6) if 3.9 < t < 4.1 else CAR)]
  assert not reports(drive(cars, seconds=8.0))


def test_nothing_is_left_after_a_reset_or_a_camera_that_starts_again():
  tracker = PictureClosingTracker()
  assert reports(drive(at(180.0), tracker=tracker, seconds=4.0))
  # Frame numbers start at 0 again.
  found = reports(drive(at(110.0), tracker=tracker, seconds=3.0, t0=14.0))
  assert found and found[0].t > 1.0


@pytest.mark.parametrize("broken", [
  CarPicture(60, ((float("nan"),) * 5,), *VIEW, RPY),
  CarPicture(60, ((float("inf"), 500.0, float("inf"), 520.0, 0.9),), *VIEW, RPY),
  CarPicture(60, ((700.0, 500.0, 700.0, 500.0, 0.9),), *VIEW, RPY),
  CarPicture(60, ((700.0, 500.0, 730.0, 530.0, 0.9),), *VIEW, (float("nan"), 0.0, 0.0)),
  CarPicture(60, (), *VIEW, RPY),
])
def test_odd_pictures_do_no_harm(broken):
  tracker = PictureClosingTracker()
  for i in range(80):
    assert tracker.update(10.0 + i * DT, 20.0, STRAIGHT, (), False, i, broken if i == 61 else None) is None
  assert tracker._ok


def test_not_in_the_dark():
  def last(light):
    tracker, out = PictureClosingTracker(), []
    for i in range(120):
      look = CarPicture(i, (tuple(box(Seen(180.0 - i * DT * 20.0))),), *VIEW, RPY, light(i)) if i % 8 == 0 else None
      out.append(tracker.update(10.0 + i * DT, 20.0, STRAIGHT, (), False, i, look) is not None)
    return out
  assert last(lambda i: 40.0)[-1] and not any(last(lambda i: 20.0))
  into_the_dark = last(lambda i: 40.0 if i < 80 else 20.0)
  assert into_the_dark[80] and not any(into_the_dark[80 + int(HOLD_S / DT):])


def test_an_error_switches_it_off_and_leaves_the_leads_alone(monkeypatch):
  tracker = PictureClosingTracker()
  monkeypatch.setitem(sys.modules, "openpilot.common.swaglog", SimpleNamespace(cloudlog=SimpleNamespace(exception=lambda text: None)))
  monkeypatch.setattr(picture_closing, "distinct", lambda boxes: 1 / 0)
  for i in range(20):
    assert tracker.update(10.0 + i * DT, 20.0, STRAIGHT, (), False, i, CarPicture(i, (tuple(box(Seen(100.0))),), *VIEW, RPY)) is None
  assert not tracker._ok


def controller_step(pictures, seen_by_radar=None, seconds=4.0):
  """The whole lead selection without a radar point; the model sees nobody."""
  controller = DPathRadarController(prefer_corner_radar=False, enable_radar_tracks=1, cut_in_sensitivity=0)
  if seen_by_radar is not None:
    controller.far_closing_tracker.update = lambda *args, **kw: None
    controller.far_closing_tracker.seen_car = seen_by_radar
  out = []
  for i in range(int(seconds / DT)):
    model = SimpleNamespace(
      frameId=i, position=SimpleNamespace(x=tuple(6.0 * k for k in range(33)), y=(0.0,) * 33), meta=SimpleNamespace(laneChangeState="off"),
      leadsV3=(SimpleNamespace(prob=0.0, x=(150.0,), y=(0.0,), v=(0.0,), xStd=(9.0,), yStd=(9.0,), vStd=(9.0,)),),
    )
    out.append(controller.update(time_s=10.0 + i * DT, v_ego=75.0 * KPH, radar_points=(), model=model, car_picture=pictures.get(i)))
  return out


def test_it_reaches_the_radar_state_and_never_makes_a_lead():
  pictures = {i + 3: CarPicture(i, (tuple(box(Seen(180.0 - i * DT * 75.0 * KPH))),), *VIEW, RPY) for i in range(0, 80, 8)}
  out = controller_step(pictures)
  found = [o.lead_far_seen for o in out if o.lead_far_seen is not None]
  assert found and not any(lead["radar"] for lead in found) and found[-1]["score"] > 1.0
  assert all(o.lead_one is None and o.lead_two is None and o.lead_far_closing is None for o in out)
  assert all(o.lead_far_seen is None for o in controller_step({}))
  # The stronger need of both wins.
  point = RadarPointSnapshot(
    source="front", track_id=7, d_rel=120.0, y_rel=0.0, v_rel=-15.0, a_rel=0.0, yv_rel=0.0, v_lead=6.0, a_lead=0.0, j_lead=0.0, measured=True,
  )
  for need, by_radar in ((0.1, False), (9.0, True)):
    last = controller_step(pictures, SimpleNamespace(point=point, d_path=0.0, need=need))[-1].lead_far_seen
    assert last["radar"] is by_radar


def test_the_limit_itself_never_brakes_harder_than_requested():
  """The plan brakes hard for a nearer car that turns off just when the report comes."""
  limiter = FarClosingDecel()
  assert limiter.update(-2.5, -2.5, -0.7, True, DT) == -2.5
  assert limiter.update(0.0, -2.5, -0.7, True, DT) == -0.7
  assert FarClosingDecel().update(0.2, 0.1, -0.7, True, DT) == pytest.approx(0.1 - DT)      # else gently


def test_the_planner_gets_a_gentle_limit():
  step = reports(drive(at(150.0), 90.0 * KPH))[-1]
  lead = lead_from_picture_car(step.car, 25.0)
  assert lead["radar"] is False and lead["vRel"] == pytest.approx(step.car.v_lead - 25.0)
  state = SimpleNamespace(leadFarSeen=SimpleNamespace(**lead), leadFarClosing=SimpleNamespace(**lead))
  assert get_far_closing_accel(state, name="leadFarSeen") == -FAR_CLOSING_MAX_DECEL
  assert get_far_closing_accel(state) is None      # the other one is for radar cars only
  assert get_far_closing_accel(SimpleNamespace(leadFarSeen=SimpleNamespace(status=False, radar=False, score=1.0)), name="leadFarSeen") is None
