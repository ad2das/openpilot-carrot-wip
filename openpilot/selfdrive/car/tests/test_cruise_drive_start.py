"""After shifting into D, cruise must not come on by itself during a parking move,
but a real start (30 km/h) or 20 s ends that wait. Drives the real update_v_cruise."""
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.car import cruise
from openpilot.selfdrive.car.cruise import DRIVE_STARTED_KPH, ButtonType, GearShifter, VCruiseCarrot


class Sm(dict):
  alive = {"longitudinalPlan": False, "radarState": False, "drivingModelData": False}


class FakeParams:
  VALUES = {"AutoCruiseControl": 1, "CruiseSpeedUnit": 10, "CruiseSpeedUnitBasic": 1, "CruiseButtonLongDelay": 40}

  def __init__(self, *args):
    pass

  def get_int(self, key):
    return self.VALUES.get(key, 0)

  get_float = get_int

  def get_bool(self, key):
    return False


@pytest.fixture
def helper(monkeypatch):
  monkeypatch.setattr(cruise, "Params", FakeParams)
  monkeypatch.setattr(cruise, "get_carrot_man", lambda sm: None)
  h = VCruiseCarrot(SimpleNamespace(brand="hyundai", pcmCruise=False, openpilotLongitudinalControl=True))
  h.bluetooth_commands = SimpleNamespace(read=lambda **kwargs: None, is_repeat=False)
  return h


def step(h, seconds, kph, gear=GearShifter.drive, gas=False, steer=0.0, buttons=()):
  """Runs the frames and returns whether cruise asked to engage on any of them."""
  engaged = False
  for i in range(round(seconds * 100)):
    CS = SimpleNamespace(vEgo=kph / 3.6, vEgoCluster=kph / 3.6, aEgo=0.0, gas=0.2 if gas else 0.0, gasPressed=gas,
                         brakePressed=False, gearShifter=gear, steeringAngleDeg=steer, leftBlinker=False, rightBlinker=False,
                         cruiseState=SimpleNamespace(available=True, standstill=False), brakeHoldActive=False, parkingBrake=False,
                         canValid=True, cruiseSpeedBigStep=False, pcmCruiseGap=0, buttonEvents=buttons if i == 0 else ())
    h.update_v_cruise(CS, Sm(carControl=SimpleNamespace(enabled=False)), True)
    engaged |= h._activate_cruise > 0
  return engaged


def start(h):
  step(h, 1.0, 0, gear=GearShifter.park)


def test_parking_move_does_not_engage(helper):
  start(helper)
  assert not step(helper, 5.0, 18, gas=True)
  assert not step(helper, 5.0, 18)


def test_real_start_engages_on_the_first_gas_release(helper):
  start(helper)
  assert not step(helper, 4.0, 15, gas=True)
  assert not step(helper, 2.0, DRIVE_STARTED_KPH, gas=True)
  assert step(helper, 0.1, DRIVE_STARTED_KPH)


def test_device_booted_while_already_driving(helper):
  assert not step(helper, 1.0, 90, gear=GearShifter.unknown, gas=True)
  assert not step(helper, 1.0, 90, gas=True)
  assert step(helper, 0.1, 90)


def test_slow_start_still_waits_20_seconds(helper):
  start(helper)
  assert not step(helper, 19.5, 15, gas=True)
  assert not step(helper, 0.1, 15)
  assert not step(helper, 1.0, 15, gas=True)
  assert step(helper, 0.1, 15)


def test_reverse_starts_the_wait_again(helper):
  start(helper)
  step(helper, 1.0, DRIVE_STARTED_KPH, gas=True)
  step(helper, 1.0, 5, gear=GearShifter.reverse)
  assert not step(helper, 2.0, 15, gas=True)
  assert not step(helper, 0.1, 15)


def test_tight_turn_still_blocks(helper):
  start(helper)
  step(helper, 2.0, DRIVE_STARTED_KPH, gas=True, steer=90.0)
  assert not step(helper, 0.1, DRIVE_STARTED_KPH, steer=90.0)


def test_speed_button_still_lifts_the_wait(helper):
  start(helper)
  press = (SimpleNamespace(type=ButtonType.accelCruise, pressed=True), SimpleNamespace(type=ButtonType.accelCruise, pressed=False))
  step(helper, 1.0, 10, gas=True, buttons=press)
  assert step(helper, 0.1, 10)
