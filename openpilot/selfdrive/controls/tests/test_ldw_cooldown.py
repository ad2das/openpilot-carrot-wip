from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.ldw import LDW_MIN_SPEED, LaneDepartureWarning


def _stand_ins(left_blinker: bool):
  desire_prediction = [0.0] * (log.Desire.laneChangeRight + 1)
  desire_prediction[log.Desire.laneChangeLeft] = 0.5
  lane_lines = [SimpleNamespace(y=[0.0]) for _ in range(3)]
  lane_lines[1].y[0] = 100.0  # close to left lane line

  modelV2 = SimpleNamespace(
    meta=SimpleNamespace(desirePrediction=desire_prediction),
    laneLineProbs=[0.0, 1.0, 0.0],
    laneLines=lane_lines,
  )
  CS = SimpleNamespace(leftBlinker=left_blinker, rightBlinker=False, vEgo=LDW_MIN_SPEED + 1.0)
  CC = SimpleNamespace(latActive=False)
  return modelV2, CS, CC


def test_blinker_cooldown_uses_model_timestep():
  ldw = LaneDepartureWarning()

  modelV2, CS, CC = _stand_ins(left_blinker=True)
  ldw.update(10, modelV2, CS, CC)
  assert ldw.last_blinker_frame == 10
  assert not ldw.warning

  # blinker off: 99 model frames later is 99 * DT_MDL = 4.95 s, still in the 5 s cooldown
  modelV2, CS, CC = _stand_ins(left_blinker=False)
  ldw.update(10 + 99, modelV2, CS, CC)
  assert not ldw.warning

  # 100 model frames later is 100 * DT_MDL = 5.0 s, cooldown expired
  ldw.update(10 + 100, modelV2, CS, CC)
  assert ldw.warning
