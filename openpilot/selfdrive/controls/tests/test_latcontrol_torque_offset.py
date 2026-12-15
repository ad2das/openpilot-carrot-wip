import math

import pytest

from openpilot.cereal import car, log
from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR as HYUNDAI
from opendbc.car.vehicle_model import ACCELERATION_DUE_TO_GRAVITY, VehicleModel
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.latcontrol_torque import LAT_ACCEL_OFFSET_MAX, LatControlTorque

LAF = 2.4
FRICTION = 0.1

CUSTOM_KEYS = ("LateralTorqueCustom", "LateralTorqueAccelFactor", "LateralTorqueFriction",
               "LateralTorqueKpV", "LateralTorqueKiV", "LateralTorqueKf", "LateralTorqueKd")


@pytest.fixture(autouse=True)
def clean_custom_params():
  params = Params()
  saved = {key: params.get(key) for key in CUSTOM_KEYS}
  saved_fingerprints = params.get("FingerPrints")
  saved_nnff = {key: params.get_int(key) for key in ("NNFF", "NNFFLite")}
  params.put_int("LateralTorqueCustom", 0)
  params.put_int("NNFF", 0)
  params.put_int("NNFFLite", 0)
  params.put("FingerPrints", repr(gen_empty_fingerprint()))
  try:
    yield params
  finally:
    for key, old in saved.items():
      if old is None:
        params.remove(key)
      else:
        params.put_int(key, old)
    for key, old in saved_nnff.items():
      params.put_int(key, old)
    if saved_fingerprints is None:
      params.remove("FingerPrints")
    else:
      params.put("FingerPrints", saved_fingerprints)


def _make_controller():
  CarInterface = interfaces[HYUNDAI.HYUNDAI_PALISADE]
  CP = CarInterface.get_non_essential_params(HYUNDAI.HYUNDAI_PALISADE)
  CI = CarInterface(CP)
  VM = VehicleModel(CP)
  return CP, VM, LatControlTorque(CP.as_reader(), CI)


def _update(ctl, VM, offset, roll=0.0, steering_angle_deg=0.0):
  ctl.update_live_torque_params(LAF, offset, FRICTION)
  CS = car.CarState.new_message()
  CS.vEgo = 30.0
  CS.steeringAngleDeg = steering_angle_deg
  CS.steeringPressed = False
  params = log.LiveParametersData.new_message()
  params.roll = roll
  CC = car.CarControl.new_message()
  CC.angularVelocity = [0.0, 0.0, 0.0]
  _, _, pid_log = ctl.update(True, CS, VM, params, False, 0.0, CC, False)
  return pid_log.f


def test_u0_torque_tune():
  CP, _, _ = _make_controller()
  assert CP.lateralTuning.which() == 'torque'


def test_u1_offset_feedforward():
  _, VM, ctl = _make_controller()
  f = _update(ctl, VM, -0.342)
  assert f == pytest.approx(0.342 / LAF, abs=1e-6)
  assert f > 0


def test_u1b_zero_offset():
  _, VM, ctl = _make_controller()
  assert _update(ctl, VM, 0.0) == 0.0


def test_u1c_roll_crossterm():
  _, VM, ctl = _make_controller()
  roll = 0.0349
  g = ACCELERATION_DUE_TO_GRAVITY
  # Steer with the road-roll curvature so measured lateral accel is zero and
  # the friction term vanishes, isolating the roll compensation cross-term.
  steer_deg = math.degrees(-VM.roll_compensation(roll, 30.0) * VM.sR / VM.curvature_factor(30.0))
  f = _update(ctl, VM, -g * math.sin(roll), roll=roll, steering_angle_deg=steer_deg)
  assert f == pytest.approx((-(roll * g) + g * math.sin(roll)) / LAF, abs=1e-6)


def test_u2_clip_and_nonfinite():
  _, VM, ctl = _make_controller()
  assert _update(ctl, VM, -1.0) == pytest.approx(LAT_ACCEL_OFFSET_MAX / LAF, abs=1e-6)
  assert _update(ctl, VM, 1.0) == pytest.approx(-LAT_ACCEL_OFFSET_MAX / LAF, abs=1e-6)
  f = _update(ctl, VM, float('nan'))
  assert math.isfinite(f)
  assert f == 0.0


def test_u3_custom_tune_unaffected(clean_custom_params):
  params = clean_custom_params
  params.put_int("LateralTorqueCustom", 1)
  params.put_int("LateralTorqueAccelFactor", 2400)
  params.put_int("LateralTorqueFriction", 100)
  params.put_int("LateralTorqueKpV", 100)
  params.put_int("LateralTorqueKiV", 10)
  params.put_int("LateralTorqueKf", 100)
  params.put_int("LateralTorqueKd", 0)

  _, VM, ctl = _make_controller()
  _, _, ctl_zero = _make_controller()
  ctl.update_live_torque_params(LAF, -0.342, FRICTION)
  ctl_zero.update_live_torque_params(LAF, 0.0, FRICTION)

  for _ in range(101):
    f = _update_last(ctl, VM)
    f_zero = _update_last(ctl_zero, VM)

  assert ctl.torque_params.latAccelOffset == ctl.latAccelOffset_default
  assert f == f_zero


def _update_last(ctl, VM):
  CS = car.CarState.new_message()
  CS.vEgo = 30.0
  CS.steeringAngleDeg = 0.0
  CS.steeringPressed = False
  params = log.LiveParametersData.new_message()
  CC = car.CarControl.new_message()
  CC.angularVelocity = [0.0, 0.0, 0.0]
  _, _, pid_log = ctl.update(True, CS, VM, params, False, 0.0, CC, False)
  return pid_log.f
