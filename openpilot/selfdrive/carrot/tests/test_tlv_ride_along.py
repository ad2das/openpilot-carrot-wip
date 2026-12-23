"""Roof lamps of the truck ahead, read as a red light that never came closer (route 58b, 12-23 19:05-19:11)."""
import random
import time
from types import SimpleNamespace

import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.carrot import tlv_ride_along
from openpilot.selfdrive.carrot.tests.test_tlv_fusion import carrot_man_message, gate_sm, planner_for_gate
from openpilot.selfdrive.carrot.tlv_ride_along import RideAlong

V = 17.


def drive(ride, metres, light, lead=35., v=V, start=0., lead_id=39):
  """light(x), lead(x): range to the red and to the lead after x metres. Returns the travel of the first True."""
  first, x = None, start
  while x < start + metres:
    x += v * DT_MDL
    red = light(x) if callable(light) else light
    if ride.update(DT_MDL, v, lead(x) if callable(lead) else lead, lead_id, red) and first is None:
      first = x
  return first


def noisy(mean, spread=8.):
  rng = random.Random(4)
  return lambda x: mean + rng.uniform(-spread, spread)


def test_a_light_that_keeps_its_distance_rides_along():
  assert drive(RideAlong(), 300., noisy(95.)) == pytest.approx(tlv_ride_along.TRAVEL_M, abs=5.)


def test_it_is_known_at_once_when_it_comes_back():
  ride = RideAlong()
  drive(ride, 200., noisy(95.))
  drive(ride, tlv_ride_along.KEEP_M - 10., 0.)
  assert ride.active
  assert drive(ride, 100., noisy(95.), start=500.) == pytest.approx(500., abs=1.)
  drive(ride, tlv_ride_along.KEEP_M + 10., 0.)
  assert not ride.active


@pytest.mark.parametrize("start", [130., 200., 300.])
@pytest.mark.parametrize("scale", [.6, 1., 1.3])
def test_a_signal_comes_closer(start, scale):
  noise = noisy(0.)
  ride = RideAlong()
  assert drive(ride, start - 20., lambda x: scale * (start - x) + noise(x)) is None


@pytest.mark.parametrize("first_seen", [100., 150., 250.])
def test_a_real_red_after_the_truck_light_ends_it(first_seen):
  ride = RideAlong()
  assert drive(ride, 200., noisy(100., 4.))
  noise = noisy(0., 4.)
  x = 200.
  while ride.active:
    x += 1.
    drive(ride, 1., lambda y: first_seen + 200. - y + noise(y), start=x - 1.)
  assert x < 200. + tlv_ride_along.FALL_M


@pytest.mark.parametrize("gap", [0., 15., 30., 50.])
@pytest.mark.parametrize("second", [80., 120., 160.])
def test_one_signal_after_another_is_no_constant_range(gap, second):
  """80 -> 35 m, passed, then the next one: the average over both hardly falls."""
  noise = noisy(0., 4.)

  def light(x):
    if x <= 45.:
      return 80. - x + noise(x)
    return 0. if x < 45. + gap else second - (x - 45. - gap) + noise(x)

  ride = RideAlong()
  for lap in range(3):
    assert drive(ride, 45. + gap + second - 25., lambda x, x0=lap * 1000.: light(x - x0), start=lap * 1000.) is None


def test_another_vehicle_ahead_starts_again():
  for change in (dict(lead=50.), dict(lead_id=40), dict(lead=None), dict(lead_id=-1), dict(lead_id=0)):
    ride = RideAlong()
    assert drive(ride, 200., 100.)
    drive(ride, .3 * V, 0., **change)
    assert not ride.active
  # A short radar gap and a lead that pulls away are still the same vehicle.
  ride = RideAlong()
  drive(ride, 200., 100.)
  drive(ride, .15 * V, 100., lead=None)
  drive(ride, 200., 100., lead=lambda x: 35. + .1 * x)
  drive(ride, .15 * V, 100., lead=55., lead_id=-1)
  drive(ride, 20., 100., lead=55.)
  assert ride.active


@pytest.mark.parametrize("lead_id", [-1, 0])
def test_only_a_radar_track_is_followed(lead_id):
  """Vision has no track id and SCC gives 0 to every vehicle: a change would not be seen."""
  assert drive(RideAlong(), 400., 100., lead_id=lead_id) is None


@pytest.mark.parametrize("quiet", [0., 100., 250.])
@pytest.mark.parametrize("first_seen", [50., 40., 25.])
def test_a_close_red_after_the_truck_light_is_real_at_once(first_seen, quiet):
  """The truck hides the signal until it is close."""
  ride = RideAlong()
  assert drive(ride, 200., noisy(100., 4.))
  drive(ride, quiet, 0.)
  assert ride.active
  drive(ride, .1 * V, lambda x: first_seen - x)
  assert not ride.active


@pytest.mark.parametrize("first,seen,gap", [(110., 22., 25.), (90., 24., 40.), (130., 40., 10.), (120., 24., 55.)])
def test_many_short_reds_are_not_one(first, seen, gap):
  """Most are in sight for less than the 25 m that show one coming closer."""
  light = lambda x: first - x % (seen + gap) if x % (seen + gap) < seen else 0.
  assert drive(RideAlong(), 1000., light) is None


@pytest.mark.parametrize("gap", [5., 15.])
def test_short_reds_further_and_further_away_are_not_one(gap):
  """Each one comes closer, the average over all of them does not."""
  light = lambda x: 80. + 25. * (x // (22. + gap)) - x % (22. + gap) if x % (22. + gap) < 22. else 0.
  assert drive(RideAlong(), 220., light) is None


def test_a_stop_ends_it():
  ride = RideAlong()
  assert drive(ride, 200., 100.)
  assert not ride.update(DT_MDL, .5, 5., 39, 100.)
  assert drive(ride, 100., 100.) is None


def test_without_a_lead_or_a_known_range_nothing_happens():
  assert drive(RideAlong(), 400., 100., lead=None) is None
  assert drive(RideAlong(), 400., 0.) is None


def test_two_short_reds_far_apart_are_not_one():
  ride = RideAlong()
  drive(ride, 30., 100.)
  drive(ride, 80., 0., start=30.)
  assert drive(ride, 100., 100., start=110.) is None


def test_planner_lifts_only_the_coast_cap():
  planner = planner_for_gate(False)
  planner.tlv_ride_along, planner.tlv_red_rides_along = RideAlong(), False
  planner.tlv_red_active = True
  caps = []

  def tick(red_range, lead=True):
    message = carrot_man_message(state=1, src=1)
    message.tlvRangeM = red_range
    sm = gate_sm(message)
    sm.recv_time["carrotMan"] = time.monotonic()
    planner._update_ride_along(SimpleNamespace(status=lead, dRel=35., radarTrackId=39), sm, V, True)
    planner._update_coast_cap(V)
    caps.append(planner.coast_cap_active)

  frames = round(tlv_ride_along.TRAVEL_M / (V * DT_MDL))
  for _ in range(frames - 5):
    tick(100.)
  assert all(caps)
  # Much longer than TLV_COAST_MAX_MOVING_S: the time limit of the cap must not run out meanwhile.
  for _ in range(400):
    tick(100.)
  assert not any(caps[-390:]) and planner.tlv_red_active and not planner.tlv_coast_released
  for i in range(60):
    tick(100. - i * V * DT_MDL)
  assert caps[-1]
