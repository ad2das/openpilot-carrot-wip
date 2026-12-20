from openpilot.cereal import car, messaging
from openpilot.selfdrive.locationd.paramsd import VehicleParamsLearner

CP = car.CarParams.new_message(mass=2000., rotationalInertia=3000., centerToFront=1.3, wheelbase=2.9,
                               tireStiffnessFront=2.0e5, tireStiffnessRear=2.0e5, steerRatio=15.)


def make_learner():
  return VehicleParamsLearner(CP, 15.0, 1.0, 0.0)


def car_state(v, angle, gear):
  msg = messaging.new_message('carState')
  msg.carState.vEgo = v
  msg.carState.steeringAngleDeg = angle
  msg.carState.gearShifter = gear
  return msg.carState.as_reader()


def test_active_gating_by_gear_speed_and_angle():
  learner = make_learner()
  cases = [
    (5.0, 2.0, 'drive', True),
    (5.0, 2.0, 'reverse', False),
    (0.5, 2.0, 'drive', False),
    (5.0, 60.0, 'drive', False),
  ]
  for v, angle, gear, expected in cases:
    learner.handle_log(0.0, 'carState', car_state(v, angle, gear))
    assert learner.active is expected


def test_active_toggles_across_gear_changes():
  learner = make_learner()
  seen = []
  for t, gear in [(0.0, 'drive'), (0.01, 'reverse'), (0.02, 'drive')]:
    learner.handle_log(t, 'carState', car_state(5.0, 2.0, gear))
    seen.append(learner.active)
  assert seen == [True, False, True]
