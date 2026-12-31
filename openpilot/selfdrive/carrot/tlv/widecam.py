"""Wide-camera photos of traffic lights, and the green of a light the road camera has lost (WideGreen, a chime only).

A car that stops close to a light loses it over the top of the road camera's picture, 13 degrees above the horizon.
The red is then held and the driver has to start the car. The wide camera sees 47 degrees up. These photos show how
a light looks there, by day and by night, before anything is built on it (12-28).
A light the car drives past leaves the road picture the same way: 21 times an hour, a stop only every few days.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from openpilot.common.transformations.camera import view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.selfdrive.carrot.tlv import crops, tracker

FOCAL_REFERENCE_PX = 567.0  # nominal, _ar_ox_fisheye in common/transformations/camera.py

MAX_V_MS = 8.0
AFTER_RED_S = 120.0       # the longest time the red is held without a light in view (TLV_TOP_EXIT_MAX_S)
RED_HELD_M = 15.0         # and the furthest (TLV_TOP_EXIT_MAX_M)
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

# The green of a light that is out of the road camera's picture. Never a start: on 12-30 10:51 a red with an arrow was
# read as green while the driving model wanted to go too, and a red against a bright sky turns "green" when the picture
# gets a little brighter. This rule keeps both out: no green in 8600 s of red (325 stops of the road camera shrunk to
# this size), 128 of 153 changes seen. But there is only one real change in a wide picture to show for it.
READ_WAIT_S = 0.68        # while it is red: 90 ms of processor time each. The loop runs every 0.1 s, not exactly
READ_GREEN_S = 0.18       # once a green has been seen
READ_CREDIT_S = 0.4       # so that there is enough left for the greens
READ_GREEN_CREDIT_S = 0.2  # and for the road camera, which looks at once when the light comes back
GO_S = 2.0                # how long the green is published
DETECT_MIN = 0.10         # the road camera needs 0.25: far fewer lights at night, and here the place and the colour count
HEAD_MIN_PX = 14.0
HOUSING_M = 1.28          # width of a housing with four lamps
AIM_X, AIM_Y = 45.0, 30.0  # the light stands within 10 px of the computed place up to 10 degrees up, unknown above. Next
                          # crossing: 32 px lower on 12-28 15:33
SAME_PLACE = 0.45         # of the width of the housing. A green box is a little off the red one
ROW_Y, ROW_X, ROW_SIZE = 0.35, 4.0, 1.4  # its neighbour, also in widths: on 12-30 10:17 only that one was read as green
RED_READS = 3
GREEN_READS = 3
GREEN_GAP_S = 1.0         # one after the other
READ_PROB = 0.5
GREEN_PROB = 0.8
GREEN_LIGHT = 50.0        # 0 to 255: how much greener the lamp is than its housing. The hazy one of 12-30 10:17: 57
GREEN_PLACE = 0.6         # the lamp is not further left in the housing, in widths: 388 of 389 real greens. A red against a
                          # bright sky that looks green, 12-29 09:48: 0.45
CHANGE_S = 5.0            # a light changes at once
STAND_V_MS = 0.3
STAND_M = 0.3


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


class Head(NamedTuple):
  """One light in the wide picture: centre and width in pixels of the whole picture."""
  x: float
  y: float
  width: float
  red: float
  green: float        # with an arrow too, but no arrow alone
  green_light: float


class WideGreen:
  """The light that left the road camera's picture while it was red turns green in the wide picture."""

  def __init__(self) -> None:
    self.forget()

  def forget(self) -> None:
    self.box = None       # the last red box of the road camera, its time and the distance driven so far
    self.seen_s, self.seen_m = -math.inf, 0.0
    self._restart(-math.inf, 0.0)

  def _restart(self, now: float, driven_m: float) -> None:
    self.row: list[list] = []  # the lights of this stop side by side: [place, times it was red]
    self.greens = 0
    self.last_red = self.last_green = -math.inf
    self.stood_m = driven_m
    self.last_read = now
    self.go_s = -math.inf

  def road_red(self, now: float, box, driven_m: float) -> None:
    self.box, self.seen_s, self.seen_m = box, now, driven_m
    self._restart(-math.inf, driven_m)

  def due(self, now: float, v_ego: float, driven_m: float, credit: float) -> bool:
    if self.box is None:
      return False
    if now - self.seen_s > AFTER_RED_S or driven_m - self.seen_m > RED_HELD_M:
      self.forget()
      return False
    if v_ego >= STAND_V_MS or driven_m - self.stood_m > STAND_M:
      self._restart(self.last_read, driven_m)
    if v_ego >= STAND_V_MS or math.isfinite(self.go_s):
      return False
    wait, need = (READ_GREEN_S, READ_GREEN_CREDIT_S) if self.greens else (READ_WAIT_S, READ_CREDIT_S)
    return now - self.last_read >= wait and credit >= need

  def aim(self, driven_m: float, road_ahead, road_focal: float, ahead, focal: float) -> tuple[float, float]:
    """Where the light stands in the wide picture. The fit is from 243 photos of the Palisade, 5 to 10 degrees up."""
    x1, y1, x2, y2 = self.box
    distance = HOUSING_M * road_focal / max(1.0, x2 - x1)
    scale = distance / max(distance - (driven_m - self.seen_m), 0.4 * distance) * focal / road_focal
    right, up = (0.5 * (x1 + x2) - road_ahead[0]) * scale, (road_ahead[1] - 0.5 * (y1 + y2)) * scale
    return ahead[0] + 1.12 * right - 0.04 * up - 12.5, ahead[1] - 1.25 * up - 4.5

  @staticmethod
  def nearest(aim: tuple[float, float], boxes: list) -> list:
    """The lights to read, the ones near the place we expect first."""
    boxes = [b for b in boxes if b[2] - b[0] >= HEAD_MIN_PX]
    return sorted(boxes, key=lambda b: math.hypot(0.5 * (b[0] + b[2]) - aim[0], 0.5 * (b[1] + b[3]) - aim[1]))[:crops.MAX_LAMP_CROPS]

  def _place(self, head: Head) -> list | None:
    """The light of the row that stands here: [place, times it was red]."""
    return next((p for p in self.row if max(abs(head.x - p[0].x), abs(head.y - p[0].y)) <= SAME_PLACE * p[0].width), None)

  def read(self, now: float, aim: tuple[float, float], heads: list[Head]) -> bool:
    """One wide picture. True once: the light we wait for has turned green."""
    reds = [h for h in heads if h.red >= READ_PROB]
    if not self.row:
      near = [h for h in reds if abs(h.x - aim[0]) <= AIM_X and abs(h.y - aim[1]) <= AIM_Y]
      if not near:
        return False
      self.row = [[min(near, key=lambda h: math.hypot(h.x - aim[0], h.y - aim[1])), 0]]
    first = self.row[0][0]
    for h in reds:
      place = self._place(h)
      if place is None and (abs(h.y - first.y) <= ROW_Y * first.width and abs(h.x - first.x) <= ROW_X * first.width
                            and 1 / ROW_SIZE <= h.width / first.width <= ROW_SIZE):
        place = [h, 0]
        self.row.append(place)
      if place is not None:
        place[1] += 1
        self.last_red = now
    if now - self.last_green > GREEN_GAP_S:
      self.greens = 0
    if self.greens == 0 and now - self.last_red > CHANGE_S:
      if max(n for _, n in self.row) < RED_READS:
        self.row = []  # it was none, or it cannot be read here: look for the light again
      return False
    green = any(h.green >= GREEN_PROB and h.green_light >= GREEN_LIGHT and (p := self._place(h)) is not None and p[1] >= RED_READS
                for h in heads)
    self.greens = self.greens + 1 if green and not reds else 0
    if self.greens:
      self.last_green = now
    if self.greens < GREEN_READS:
      return False
    self.go_s = now
    return True


def head(image: np.ndarray, geom, box, probs) -> Head:
  """image: 3 x height x width, red first. box in pixels of the whole picture. probs: the eight colours of the lamp network."""
  x1, y1, x2, y2 = box
  return Head(0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, float(probs[0] + probs[3] + probs[5]), float(probs[2] + probs[4]),
              green_light(image, (x1 - geom.x0, y1 - geom.y0, x2 - geom.x0, y2 - geom.y0)))


def green_light(image: np.ndarray, box) -> float:
  """How much greener the lamp is than its surroundings, 0 to 255. None (0) when the greenest spot of the housing is not
  where the green lamp is, or when something in it or beside it is as red as that is green."""
  x1, y1, x2, y2 = (int(round(v)) for v in box)
  pad = max(2, (x2 - x1) // 4)
  top, left = max(0, y1 - 2), max(0, x1 - pad)
  red, green, blue = image[:, top:y2 + 3, left:x2 + pad + 1].astype(np.float32)
  light = np.stack([np.minimum(green, blue) - red, red - np.maximum(green, blue)])
  light = (light[:, :-1] + light[:, 1:]) * 0.5
  light = (light[:, :, :-1] + light[:, :, 1:]) * 0.5  # one bright pixel is no lamp
  housing = light[0, max(0, y1 - top):max(0, y2 - top - 1), max(0, x1 - left):max(0, x2 - left - 1)]  # no sign beside it
  if not housing.size:
    return 0.0
  peak = np.percentile(housing, 98)
  lit = peak - np.median(light[0])
  red_lit = np.percentile(light[1], 98) - np.median(light[1])
  place = (max(0, x1) + 1 + np.nonzero(housing >= peak)[1].mean() - x1) / (x2 - x1)
  return float(lit) if red_lit < lit and place >= GREEN_PLACE else 0.0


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
