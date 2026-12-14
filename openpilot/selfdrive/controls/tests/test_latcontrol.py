from openpilot.common.parameterized import parameterized

from openpilot.cereal import car, log
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.values import CAR as HONDA
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.car.nissan.values import CAR as NISSAN
from opendbc.car.gm.values import CAR as GM
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle
from openpilot.tools.lane_center.records import read_segments


class TestLatControl:

  @parameterized.expand([(HONDA.HONDA_CIVIC, LatControlPID), (TOYOTA.TOYOTA_RAV4, LatControlTorque),
                         (NISSAN.NISSAN_LEAF, LatControlAngle), (GM.CHEVROLET_BOLT_EUV, LatControlTorque)])
  def test_saturation(self, car_name, controller):
    CarInterface = interfaces[car_name]
    CP = CarInterface.get_non_essential_params(car_name)
    CI = CarInterface(CP)
    VM = VehicleModel(CP)

    field = {LatControlPID: 'pidState', LatControlAngle: 'angleState', LatControlTorque: 'torqueState'}[controller]
    controller = controller(CP.as_reader(), CI)

    CC = car.CarControl.new_message()
    CS = car.CarState.new_message()
    CS.vEgo = 30
    CS.steeringPressed = False

    params = log.LiveParametersData.new_message()

    # Curvature limited, released, then controller limited. The offline
    # observer must retain the same saturation signal across all three modes.
    for desired, limited, expected in [(0, True, True), (0, False, False), (1, False, True)]:
      for _ in range(1000):
        _, _, lac_log = controller.update(True, CS, VM, params, False, desired, CC, limited)
      assert lac_log.saturated == expected
      event = log.Event.new_message(logMonoTime=1, valid=True)
      setattr(event.init('controlsState').lateralControlState, field, lac_log)
      rec = read_segments([(0, [event.as_reader()])])
      assert rec['controlsState'].limit_known[0]
      assert rec['controlsState'].saturated[0] == expected
