"""Wide-camera photos of traffic lights. Recording only: no light is read here and nothing tlvd publishes depends on it.

A car that stops close to a light loses it over the top of the road camera's picture, 13 degrees above the horizon.
The red is then held and the driver has to start the car. The wide camera sees 47 degrees up. These photos show how
a light looks there, by day and by night, before anything is built on it (12-28).
A light the car drives past leaves the road picture the same way: 21 times an hour, a stop only every few days.
"""
from __future__ import annotations

import math

import numpy as np

from openpilot.common.transformations.camera import view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.selfdrive.carrot.tlv import crops, tracker

FOCAL_REFERENCE_PX = 567.0  # nominal, _ar_ox_fisheye in common/transformations/camera.py

MAX_V_MS = 8.0
AFTER_RED_S = 120.0       # the longest time the red is held without a light in view (TLV_TOP_EXIT_MAX_S)
AFTER_RED_M = 40.0        # by then the car has passed the light
GONE_INTERVAL_S = 1.0     # no light in view any more, or still rolling
LIGHT_INTERVAL_S = 10.0   # standing with the light in view: the same picture, and no credit to spare for long
STANDSTILL_V_MS = 1.0
LIGHT_CREDIT_S = 1.0      # of 2 s, with a light in view: a photo costs 20 ms on the car, half a look at the light.
                          # Half of the red stops never have that much, so the first photo of a stop ("stop") needs less

PASS_LIGHT_PX = 80.0      # width of the light in the road picture: 41 m away
PASS_AFTER_M = 15.0       # it leaves the road picture 12 to 30 m ahead and this one 7 m ahead
PASS_STEP_M = 5.0

MAX_ROAD_OFFSET_S = 0.3
MAX_AGE_S = 0.7           # camerad comes back to the same buffer after 0.9 s

RED_STATES = (tracker.SignalState.red, tracker.SignalState.redLeft)


class WidePhotos:
  """When a wide photo is due: slow, at most 120 s and 40 m after a red, or driving past a light that is not red."""

  def __init__(self) -> None:
    self.last_red = self.last_photo = self.last_tick = -math.inf
    self.red_m = self.light_m = self.photo_m = math.inf  # driven since a red, a near light, the last photo
    self.stop_taken = False  # the visible red of this stop has its photo

  def due(self, now: float, v_ego: float, state, light_px: float) -> str | None:
    step = max(0.0, v_ego * (now - self.last_tick)) if math.isfinite(self.last_tick) else 0.0
    self.last_tick = now
    self.red_m, self.light_m, self.photo_m = self.red_m + step, self.light_m + step, self.photo_m + step
    standing = v_ego < STANDSTILL_V_MS
    self.stop_taken &= self.photo_m < PASS_STEP_M
    if state in RED_STATES:
      self.last_red, self.red_m = now, 0.0
    if state in RED_STATES or state == tracker.SignalState.redLikely:
      self.light_m = math.inf
    elif light_px >= PASS_LIGHT_PX and state != tracker.SignalState.none:
      self.light_m = 0.0
    if v_ego <= MAX_V_MS and now - self.last_red <= AFTER_RED_S and self.red_m <= AFTER_RED_M:
      gone = state == tracker.SignalState.none
      stop = state in RED_STATES and standing and not self.stop_taken
      interval = GONE_INTERVAL_S if gone or stop or not standing else LIGHT_INTERVAL_S
      if now - self.last_photo < interval:
        return None
      return "gone" if gone else "stop" if stop else "light"
    if self.light_m <= PASS_AFTER_M and self.photo_m >= PASS_STEP_M:
      return "pass"
    return None

  def taken(self, now: float, reason: str) -> None:
    self.last_photo, self.photo_m = now, 0.0
    self.stop_taken |= reason == "stop"


def vanishing_point(rpy_calib, wide_from_device, focal_px: float, width: int, height: int) -> tuple[float, float]:
  """Where the car's heading meets the horizon in the wide picture (its centre without a calibration)."""
  centre = 0.5 * width, 0.5 * height
  if rpy_calib is None or len(rpy_calib) != 3:
    return centre
  euler = wide_from_device if wide_from_device is not None and len(wide_from_device) == 3 else (0.0, 0.0, 0.0)
  ahead = view_frame_from_device_frame @ rot_from_euler(euler) @ rot_from_euler(rpy_calib) @ np.array([1.0, 0.0, 0.0])
  if not (np.isfinite(ahead).all() and ahead[2] > 1e-3):
    return centre
  return centre[0] + focal_px * float(ahead[0] / ahead[2]), centre[1] + focal_px * float(ahead[1] / ahead[2])


def crop_geometry(x: float, y: float, width: int, height: int, focal_px: float) -> crops.ViewGeometry:
  """640x320 above the horizon: 29 degrees up and to either side."""
  w, h = crops.FAR_CROP
  x0, y0 = (max(0, min(round(v) & ~1, limit)) for v, limit in ((x - w / 2, width - w), (y - h, height - h)))
  return crops.ViewGeometry("wide", x0, y0, w, h, 1, focal_px)


class WideCamera:
  """The newest wide frame, on demand."""

  def __init__(self) -> None:
    self.client = None
    self.preprocess: crops.FramePreprocessor | None = None

  def connect(self) -> None:
    """Only together with the road camera: the handshake blocks, camerad has just answered one, and no light is being
    read yet. One subscriber for the life of the process, its queue has a limited number of places."""
    if self.client is None:
      from msgq.visionipc import VisionIpcClient, VisionStreamType
      self.client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
    self.client.connect(False)

  def grab(self, road_sof: int, rpy_calib, wide_from_device) -> dict | None:
    """Copy the newest wide frame into the workspace, or None. The first call after a long pause has no frame yet."""
    if self.client is None or not self.client.is_connected() or not self.client.num_buffers:
      return None
    if self.preprocess is None:
      self.preprocess = crops.FramePreprocessor()
    frame = self.client.recv(timeout_ms=0)
    if frame is None:
      return None
    frame_id, sof = int(self.client.frame_id), int(self.client.timestamp_sof)
    if abs(sof - road_sof) > MAX_ROAD_OFFSET_S * 1e9:
      return None
    width, height = frame.width, frame.height
    focal = crops.focal_px_for_width(width, FOCAL_REFERENCE_PX)
    ahead = vanishing_point(rpy_calib, wide_from_device, focal, width, height)
    geom = crop_geometry(*ahead, width, height, focal)
    self.preprocess.capture_nv12(frame.data, width, height, frame.stride, frame.uv_offset, geom)
    if frame.frame_id != frame_id:
      return None  # camerad has already written the next picture into this buffer
    return {"model_input": self.preprocess, "geom": geom, "ahead": ahead, "frame_id": frame_id, "timestamp_sof": sof}
