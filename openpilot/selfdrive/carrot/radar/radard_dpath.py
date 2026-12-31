#!/usr/bin/env python3
"""Independent RadarD using vision primary matching and physical dPath leadTwo."""

from __future__ import annotations

import time
from typing import Any

from openpilot.cereal import car, log, messaging
from openpilot.common.params import Params
from openpilot.common.realtime import Priority, config_realtime_process
from openpilot.common.runtime_diagnostics import RuntimeDiagnostics
from openpilot.selfdrive.carrot.radar_motion.native import BACKEND as MOTION_BACKEND
from openpilot.common.swaglog import cloudlog
from opendbc.car.hyundai.values import HyundaiExtFlags, HyundaiFlags
from openpilot.selfdrive.carrot.radar import effective_radar_track_mode
from openpilot.selfdrive.carrot.radar_motion.car_sight import CarPicture
from openpilot.selfdrive.carrot.radar_motion.coordinates import device_yaw_to_radar
from openpilot.selfdrive.carrot.radar_motion.timing import front_radar_distance_delay_s
from openpilot.selfdrive.carrot.radar_motion import (
  DPathRadarController,
)


CORNER_RADAR_FLAGS = int(
  HyundaiExtFlags.CORNER_RADAR_OBJECTS_235
  | HyundaiExtFlags.CORNER_RADAR_OBJECTS_180
  | HyundaiExtFlags.CORNER_RADAR_OBJECTS_430
)
PRODUCTION_CUT_IN_SENSITIVITY = 3
DARK_BELOW = 30.0   # carrotTlv.carsLight: 99 % of the K5's pictures from 18 to 6 h, 1 % of those from 8 to 16 h
EMPTY_LEAD = {
  "dRel": 0.0,
  "yRel": 0.0,
  "vRel": 0.0,
  "aRel": 0.0,
  "vLead": 0.0,
  "aLead": 0.0,
  "dPath": 0.0,
  "vLat": 0.0,
  "vLeadK": 0.0,
  "aLeadK": 0.0,
  "fcw": False,
  "status": False,
  "aLeadTau": 0.0,
  "modelProb": 0.0,
  "radar": False,
  "radarTrackId": -1,
  "jLead": 0.0,
  "score": 0.0,
  "cutOutTime": 0.0,
  "cutOutConfidence": 0.0,
}


def empty_lead() -> dict[str, Any]:
  return EMPTY_LEAD.copy()


def corner_radar_enabled(CP: car.CarParams, enable_corner_radar: int) -> bool:
  return (
    CP.brand == "hyundai"
    and enable_corner_radar > 0
    and bool(int(CP.extFlags) & CORNER_RADAR_FLAGS)
  )


def _yaw_rate(live_pose: Any) -> float:
  angular_velocity = getattr(live_pose, "angularVelocityDevice", None)
  if (
    angular_velocity is not None
    and bool(getattr(angular_velocity, "valid", False))
    and bool(getattr(live_pose, "inputsOK", False))
    and bool(getattr(live_pose, "sensorsOK", False))
  ):
    value = float(getattr(angular_velocity, "z", 0.0))
    return device_yaw_to_radar(value)
  return 0.0


def _model_measurement_time_s(sm: messaging.SubMaster) -> float:
  """Use the camera exposure time, not model publication time."""
  timestamp_eof_ns = int(getattr(sm["modelV2"], "timestampEof", 0))
  model_log_ns = int(sm.logMonoTime["modelV2"])
  return float(timestamp_eof_ns if timestamp_eof_ns > 0 else model_log_ns) * 1e-9


def min_picture_light(CP: car.CarParams) -> float:
  """Pictures and the CAN FD radar have too few recordings in the dark to trust them together. The boxes are in the log."""
  return DARK_BELOW if CP.brand == "hyundai" and CP.flags & HyundaiFlags.CANFD else 0.0


def _car_picture(sm: messaging.SubMaster, min_light: float) -> CarPicture | None:
  """A new look of the road camera at the cars ahead. None whenever tlvd or its car network does not run."""
  if not sm.updated["carrotTlv"] or not sm.valid["carrotTlv"] or not sm["carrotTlv"].carFrameId:
    return None
  if sm["carrotTlv"].carsLight < min_light:
    return None
  if not sm.alive["liveCalibration"] or not sm.valid["liveCalibration"]:
    return None
  look, calibration = sm["carrotTlv"], sm["liveCalibration"]
  try:
    rpy_calib = tuple(calibration.rpyCalib)
    if calibration.calStatus != log.LiveCalibrationData.Status.calibrated or len(rpy_calib) != 3:
      return None
    return CarPicture(look.carFrameId, tuple((b.x1, b.y1, b.x2, b.y2, b.score) for b in look.cars), look.carsX0, look.carsY0, rpy_calib)
  except Exception:   # a broken picture must never stop the leads
    cloudlog.exception("far cars: unreadable picture")
    return None


class DPathRadarD:
  """Own and publish radarState without importing controls.radard."""

  def __init__(self, CP: car.CarParams) -> None:
    params = Params()
    enable_radar_tracks = effective_radar_track_mode(
      CP.brand,
      CP.radarUnavailable,
      params.get_int("EnableRadarTracks"),
    )
    self.min_picture_light = min_picture_light(CP)
    self.controller = DPathRadarController(
      prefer_corner_radar=corner_radar_enabled(
        CP,
        params.get_int("EnableCornerRadar"),
      ),
      enable_radar_tracks=enable_radar_tracks,
      cut_in_sensitivity=PRODUCTION_CUT_IN_SENSITIVITY,
      front_radar_measurement_delay_s=front_radar_distance_delay_s(CP),
      production_live_tracks=True,
    )
    self.radar_state = log.RadarState.new_message()
    self.radar_state_valid = False

  def update(self, sm: messaging.SubMaster, rr: car.RadarData) -> None:
    self.radar_state_valid = sm.all_checks()
    # Cap'n Proto arenas cannot reclaim replaced lists/structs. Keeping this
    # builder across frames retains old allocations for the whole drive, even
    # though publish() copies only the currently reachable data.
    self.radar_state = log.RadarState.new_message()
    self.radar_state.mdMonoTime = sm.logMonoTime["modelV2"]
    self.radar_state.carStateMonoTime = sm.logMonoTime["carState"]
    self.radar_state.radarErrors = rr.errors

    model_time_s = _model_measurement_time_s(sm)
    radar_time_s = float(sm.logMonoTime["liveTracks"]) * 1e-9
    time_s = (
      model_time_s
      if model_time_s > 0.0
      else 1e-9 * max(sm.logMonoTime.values())
    )
    output = self.controller.update(
      time_s=time_s,
      v_ego=float(sm["carState"].vEgo),
      radar_points=rr.points,
      model=sm["modelV2"],
      yaw_rate_rad_s=_yaw_rate(sm["livePose"]),
      radar_to_model_time_s=model_time_s - radar_time_s,
      car_picture=_car_picture(sm, self.min_picture_light),
    )
    self.radar_state.leadOne = output.lead_one or empty_lead()
    self.radar_state.leadTwo = output.lead_two or empty_lead()
    self.radar_state.leadLeft = output.lead_left or empty_lead()
    self.radar_state.leadRight = output.lead_right or empty_lead()
    self.radar_state.leadsLeft = output.leads_left
    self.radar_state.leadsCenter = output.leads_center
    self.radar_state.leadsRight = output.leads_right
    self.radar_state.leadsCutIn = output.leads_cutin
    self.radar_state.leadCutInRisk = output.lead_cutin_risk or empty_lead()
    self.radar_state.leadFarClosing = output.lead_far_closing or empty_lead()
    self.radar_state.leadFarSeen = output.lead_far_seen or empty_lead()
    self.radar_state.leadsLeft2 = output.leads_left2
    self.radar_state.leadsRight2 = output.leads_right2

  def publish(self, pm: messaging.PubMaster) -> None:
    radar_msg = messaging.new_message("radarState")
    radar_msg.valid = self.radar_state_valid
    radar_msg.radarState = self.radar_state
    pm.send("radarState", radar_msg)


def main() -> None:
  config_realtime_process(5, Priority.CTRL_LOW)

  cloudlog.info("dPath radard is waiting for CarParams")
  CP = messaging.log_from_bytes(
    Params().get("CarParams", block=True),
    car.CarParams,
  )
  cloudlog.info("dPath radard got CarParams")

  sm = messaging.SubMaster(
    ["modelV2", "carState", "liveTracks", "livePose", "carrotTlv", "liveCalibration"],
    poll="modelV2",
    ignore_alive=["livePose", "carrotTlv", "liveCalibration"],
    ignore_valid=["livePose", "carrotTlv", "liveCalibration"],
  )
  pm = messaging.PubMaster(["radarState"])
  radar = DPathRadarD(CP)
  diagnostics = RuntimeDiagnostics('radard', cloudlog.event)

  while True:
    sm.update()
    if sm.updated["modelV2"]:
      start, cpu_start = time.monotonic(), time.thread_time()
      radar.update(sm, sm["liveTracks"])
      radar.publish(pm)
      diagnostics.record(context={'motion_backend': MOTION_BACKEND}, work_ms=(time.monotonic() - start) * 1000,
                         thread_cpu_ms=(time.thread_time() - cpu_start) * 1000,
                         model_age_ms=(start - sm.logMonoTime['modelV2'] * 1e-9) * 1000,
                         tracks_age_ms=(start - sm.logMonoTime['liveTracks'] * 1e-9) * 1000)


if __name__ == "__main__":
  main()
