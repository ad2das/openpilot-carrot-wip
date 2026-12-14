"""Read local observations and extra data needed to test the steering response."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.lane_center.records import Recording, events_from_file, read_segments, route_files


@dataclass
class Samples:
  recording: Recording
  parameters: np.recarray
  edges: np.ndarray
  torque_active: np.ndarray
  actual: np.ndarray
  applied: np.ndarray
  configuration: dict[str, str]


CONFIG = {
  'CustomSteerDeltaUp': '3',
  'CustomSteerDeltaDown': '7',
  'CustomSteerMax': '409',
  'NNFF': '0',
  'NNFFLite': '0',
  'LateralTorqueCustom': '0',
  'LaneCenterBlend': '1',
  'LaneRecenterAssist': '1',
  'UseLaneLineSpeed': '0',
  'PathOffset': '0',
  'AdjustLaneOffset': '0',
}
PARAMS = [('ns', 'i8'), ('valid', '?'), ('factor', 'f8'), ('offset', 'f8'), ('friction', 'f8')]


def _edges(m):
  # Positive distance from the camera origin on each side. Check the near
  # road edge as well as lane markings. This is a veto, not a clearance label.
  if len(m.roadEdges) == len(m.roadEdgeStds) == 2 and all(len(edge.y) for edge in m.roadEdges):
    return -m.roadEdges[0].y[0], m.roadEdges[1].y[0], *m.roadEdgeStds
  return np.nan, np.nan, np.nan, np.nan


def capture(parts) -> Samples:
  params, edges, torques, applied = [], [], [], []
  configuration: dict[str, str] = {}
  cars = set()

  def extend(events):
    for ev in events:
      name = ev.which()
      if name == 'initData':
        for item in ev.initData.params.entries:
          if item.key in CONFIG:
            value = bytes(item.value).decode('utf8')
            if value != configuration.setdefault(item.key, value):
              raise ValueError('Different steering configurations in a single recording')
      elif name == 'carParams':
        cp = ev.carParams
        cars.add(cp.carFingerprint)
        if cp.lateralTuning.which() != 'torque' or not cp.lateralTuning.torque.useSteeringAngle:
          raise ValueError('Unsupported feedback source')
        tuning = cp.lateralTuning.torque
        if not np.allclose([tuning.kp, tuning.ki, tuning.kf, tuning.steeringAngleDeadzoneDeg], [1, 0.1, 1, 0]):
          raise ValueError('Unsupported torque controller')
      elif name == 'liveTorqueParameters':
        lt = ev.liveTorqueParameters
        params.append((ev.logMonoTime, ev.valid and lt.useParams, lt.latAccelFactorFiltered, lt.latAccelOffsetFiltered, lt.frictionCoefficientFiltered))
      elif name == 'modelV2':
        edges.append((ev.logMonoTime, *_edges(ev.modelV2)))
      elif name == 'carOutput':
        applied.append((ev.logMonoTime, ev.carOutput.actuatorsOutput.torqueOutputCan))
      elif name == 'controlsState':
        state = ev.controlsState.lateralControlState
        torque = state.torqueState if state.which() == 'torqueState' and state._has('torqueState') else None
        torques.append((ev.logMonoTime, torque.active if torque is not None else False, torque.actualLateralAccel if torque is not None else np.nan))
      yield ev

  recording = read_segments((number, extend(events)) for number, events in parts)
  if cars != {'HYUNDAI_PALISADE'} or configuration != CONFIG:
    raise ValueError('This offline steering model requires the covered Palisade configuration')
  parameters = np.array(params, dtype=PARAMS).view(np.recarray)
  parameters.sort(order='ns')
  if not len(parameters) or np.any(np.diff(parameters.ns) <= 0):
    raise ValueError('Missing or duplicate torque-parameter records')

  def aligned(rows, service):
    rows.sort(key=lambda x: x[0])
    if not rows or not np.array_equal([x[0] for x in rows], recording[service].ns):
      raise ValueError(f'Missing {service} samples')
    return np.array([r[1:] for r in rows], dtype=float)

  active, actual = aligned(torques, 'controlsState').T
  return Samples(recording, parameters, aligned(edges, 'modelV2'), active.astype(bool), actual, aligned(applied, 'carOutput').ravel(), configuration)


def read_route(root: Path, route: str, last: int | None = None):
  return capture((i, events_from_file(path)) for i, path in route_files(root, route, last))
