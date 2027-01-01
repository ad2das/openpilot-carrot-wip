"""A standing or crawling car far ahead in our lane on a straight road, from the road camera alone.

Behind a queue in town or at a country crossing the front radar often has no point before 100 m, and the driving model
takes a standing car for a moving one until about 80 m: at 75 km/h that ends in hard braking. The picture shows the car
from 170 m on. Its width says roughly how far it is, and how fast it grows on the road we drive says how fast we come
nearer: as fast as we drive if it stands, not at all if it is as fast as we are.

Like far_closing.py this never selects a lead: it only reports the car, so that the planner may start to slow down.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from openpilot.common.transformations.camera import get_view_frame_from_calib_frame
from openpilot.selfdrive.carrot.radar_motion.car_sight import (
  CAMERA_HEIGHT_M, CAR_WIDTH_M, CENTRE_PX, FOCAL_PX, SIGHT_FRAMES, TRUCK_MIN_HEIGHT_TO_WIDTH, VIEW_PX,
  CarPicture, centre_of, distinct,
)


MIN_VEGO_MPS = 45.0 / 3.6
MIN_HOLD_VEGO_MPS = 40.0 / 3.6        # tlv/cars.py looks from here on
MIN_DREL_M, MAX_DREL_M = 45.0, 175.0
MIN_LIGHT = 30.0                     # by day only: lamps change the size of a box, and 977 km at night had no use of it
TALL_WIDTH_M = 2.1                   # vans 1.75, trucks and buses 2.5
MAX_HEIGHT_TO_WIDTH = 1.7            # trucks up to 1.6, more is a motorcycle
# Straight roads only. In a bend the box shows the side of the car too, and another size would be another lane.
MAX_BEND = 0.02
MIN_BOTTOM_M, MAX_BOTTOM_M = -2.5, 2.5   # above the road: not a car on a bridge
BOX_MARGIN_PX = 2.0                  # of a box around the car, near or far (55,000 boxes of radar leads)
# Boxes of one car in pictures after each other.
MIN_BOX_DREL_M, MAX_BOX_DREL_M = 25.0, 230.0
MAX_BOX_OFFSET_M = 3.0
MAX_GAP_S = 2.6
MAX_MISSED_PICTURES = 2
OFFSET_STEP_M, WIDTH_STEP, SHAPE_STEP = 0.6, 0.12, 0.25   # usual change from picture to picture, the last two as a log
MAX_LINK_COST = 3.5
MAX_OFFSET_STEP_M, MAX_WIDTH_STEP = 1.3, 0.45
# The looks of the last seconds make the estimate.
LOOKS_S = 3.0
MAX_LOOKS = 16
MIN_LOOKS = 4                        # a step goes through three as well
MIN_ROAD_M = 18.0                    # driven between the first and the last of them
BOX_ERROR_PX = 0.85                  # of one width or height, near or far (27,000 groups of four looks)
MAX_MISFIT_PX = 1.5
SURE_ERRORS = 1.0                    # so many errors less than measured: rather too little than too much
MIN_SCORE = 0.5                      # of the network, mean
# Part of our speed at which we come nearer: 1 is a standing car, 2 one that comes towards us.
# The radar sees moving cars itself from far away.
MIN_CLOSING, MAX_CLOSING = 0.65, 1.35
MIN_HEIGHT_TO_WIDTH_CLOSING = 0.8    # two cars side by side that become one box grow in width only
MAX_HEIGHT_TO_WIDTH_CLOSING = 1.35   # a car that comes up behind a crest in height first
MAX_OFFSET_M = 1.3
MAX_MEAN_OFFSET_M = 1.0
MAX_OFFSET_SPREAD_M = 1.2            # what stands beside a slight bend moves across our path
NEARER_BOX = 0.8                     # another car nearer than this part of the distance
NEARER_BOX_OFFSET_M = 1.9
# A radar lead up to here says it better.
LEAD_DREL_FACTOR, LEAD_DREL_MARGIN_M = 1.15, 8.0
KNOWN_LEAD_MPS = 3.0
MIN_NEED_MPS2, MIN_HOLD_NEED_MPS2 = 0.4, 0.3
MIN_START_NEED_MPS2 = 0.8            # as measured: until then a queue may drive off
MIN_GOOD_LOOKS = 2
HOLD_S = 1.0                         # without a good look


@dataclass(frozen=True)
class PictureCar:
  d_rel: float
  v_lead: float
  offset: float                      # from the middle of our path, left positive
  need: float                        # m/s^2, rather too little than too much
  measured_need: float


@dataclass(frozen=True)
class _Look:
  time_s: float
  road_m: float
  width: float
  height: float
  offset: float
  d_rel: float
  score: float
  tall: bool
  bend: float                        # angle between our line of sight and the road there


@dataclass
class _Car:
  looks: deque = field(default_factory=lambda: deque(maxlen=MAX_LOOKS))
  missed: int = 0
  good: int = 0
  estimate: PictureCar | None = None


def _closing(road: np.ndarray, size: np.ndarray, real_size: float) -> tuple[float, float, float, float]:
  """The distance falls in a line with the road driven. (part of our speed at which we come nearer, its error, distance now, misfit in pixels)"""
  distance = real_size * FOCAL_PX / size
  weight = (size / distance) ** 2                  # one pixel is so much less of a big box
  weight_sum = float(weight.sum())
  road_mean, distance_mean = float((weight * road).sum()) / weight_sum, float((weight * distance).sum()) / weight_sum
  x, y = road - road_mean, distance - distance_mean
  spread = float((weight * x * x).sum())
  slope = float((weight * x * y).sum()) / spread
  now = distance_mean + slope * (float(road[-1]) - road_mean)
  return -slope, BOX_ERROR_PX / math.sqrt(spread), now, float(np.sqrt(np.mean(weight * (y - slope * x) ** 2)))


def _is_step(size: np.ndarray, misfit: float) -> bool:
  """A box that goes over to another car or grows with the lights of its car: one size before, another one after, at most one look between."""
  parts = [(size[:i], size[i + between:]) for between in (0, 1) for i in range(1, len(size) - between)]
  return any((a.var() * len(a) + b.var() * len(b)) / (len(a) + len(b)) < misfit ** 2 for a, b in parts)


def _estimate(looks: Sequence[_Look], v_ego: float) -> PictureCar | None:
  newest = looks[-1]
  looks = [look for look in looks if newest.time_s - look.time_s <= LOOKS_S]
  road = np.array([look.road_m for look in looks])
  if len(looks) < MIN_LOOKS or road[-1] - road[0] < MIN_ROAD_M:
    return None
  width, height = np.array([look.width for look in looks]), np.array([look.height for look in looks])
  real_width = TALL_WIDTH_M if 2 * sum(look.tall for look in looks) > len(looks) else CAR_WIDTH_M
  closing, error, d_rel, misfit = _closing(road, width, real_width)
  by_height, height_error, _, _ = _closing(road, height, real_width * float(np.median(height / width)))
  weights = np.array([1.0 / look.d_rel ** 2 for look in looks])
  offset = float(np.average([look.offset for look in looks], weights=weights))
  if not (
    MIN_CLOSING <= closing <= MAX_CLOSING and misfit < MAX_MISFIT_PX and not _is_step(width, misfit)
    and by_height + height_error >= MIN_HEIGHT_TO_WIDTH_CLOSING * closing and by_height - height_error <= MAX_HEIGHT_TO_WIDTH_CLOSING * closing
    and MIN_DREL_M <= d_rel <= MAX_DREL_M and abs(newest.offset) < MAX_OFFSET_M and abs(offset) < MAX_MEAN_OFFSET_M
    and np.ptp([look.offset for look in looks]) < MAX_OFFSET_SPREAD_M
    and np.mean([look.bend for look in looks]) < MAX_BEND and np.mean([look.score for look in looks]) >= MIN_SCORE
  ):
    return None
  v_lead = max(0.0, 1.0 - closing) * v_ego
  need, measured_need = (
    (max(0.0, min(part, 1.0)) * v_ego) ** 2 / (2.0 * max(5.0, d_rel - 5.0 - v_lead)) for part in (closing - SURE_ERRORS * error, closing)
  )
  return PictureCar(d_rel, v_lead, offset, need, measured_need)


def lead_from_picture_car(car: PictureCar, v_ego: float) -> dict[str, float | bool]:
  return {
    "dRel": car.d_rel, "dPath": car.offset, "vRel": car.v_lead - v_ego, "vLead": car.v_lead, "vLeadK": car.v_lead,
    "status": True, "radar": False, "score": car.need,
  }


class PictureClosingTracker:
  def __init__(self) -> None:
    self._cars: list[_Car] = []
    self._frames: deque = deque(maxlen=SIGHT_FRAMES)
    self._picture_id = -1
    self._road_m = 0.0
    self._held: tuple[float, float, PictureCar] | None = None   # time and road of the look, car
    self._ok = True

  def reset(self) -> None:
    self._cars.clear()
    self._frames.clear()
    self._picture_id = -1
    self._held = None

  def update(self, *args, **kwargs) -> PictureCar | None:
    """The leads come from the same process: nothing here may stop it."""
    if not self._ok:
      return None
    try:
      return self._update(*args, **kwargs)
    except Exception:
      self._ok = False
      self.reset()
      # Here only: the replay tools run this module without the packages of the device.
      from openpilot.common.swaglog import cloudlog
      cloudlog.exception("cars of the picture are off")
      return None

  def _update(
    self,
    time_s: float,
    v_ego: float,
    path: Sequence[tuple[float, float]],
    leads: Iterable[dict | None],
    lane_change_active: bool,
    frame_id: int,
    picture: CarPicture | None = None,
  ) -> PictureCar | None:
    """Every model frame; `picture` with the message that brings a look at one of the last frames."""
    if (
      not math.isfinite(time_s) or not math.isfinite(v_ego) or v_ego < MIN_HOLD_VEGO_MPS or len(path) < 2 or lane_change_active
      or (self._frames and (frame_id < self._frames[-1][0] or not 0.0 <= time_s - self._frames[-1][1] < 0.5))
    ):
      self.reset()
      return None
    if self._frames:
      self._road_m += v_ego * (time_s - self._frames[-1][1])
    self._frames.append((frame_id, time_s, path, self._road_m, v_ego))
    if picture is not None and picture.light >= MIN_LIGHT and all(map(math.isfinite, picture.rpy_calib)):
      self._look(picture)
    if self._held is None:
      return None
    seen_s, seen_m, car = self._held
    if time_s - seen_s > HOLD_S:
      self._held = None
      return None
    d_rel = car.d_rel - (self._road_m - seen_m) + car.v_lead * (time_s - seen_s)
    for lead in leads:
      if (
        lead is not None and lead.get("status") and float(lead["dRel"]) < LEAD_DREL_FACTOR * d_rel + LEAD_DREL_MARGIN_M
        and (lead.get("radar") or float(lead["vLead"]) < car.v_lead + KNOWN_LEAD_MPS)
      ):
        return None
    return replace(car, d_rel=d_rel)

  def _look(self, picture: CarPicture) -> None:
    # The model may have skipped the frame; then the one before.
    frame = next((f for f in reversed(self._frames) if 0 <= picture.frame_id - f[0] <= 1), None)
    if frame is None or picture.frame_id <= self._picture_id:
      return
    self._picture_id = picture.frame_id
    _, time_s, path, road_m, v_ego = frame
    self._cars = [car for car in self._cars if time_s - car.looks[-1].time_s < MAX_GAP_S and car.missed <= MAX_MISSED_PICTURES]
    boxes, nearest = self._boxes(picture, path, time_s, road_m)
    pairs = []
    for c, car in enumerate(self._cars):
      last = car.looks[-1]
      for b, box in enumerate(boxes):
        offset_step = abs(box.offset - last.offset)
        width_step = math.log(box.width / last.width)
        shape_step = abs(math.log(box.height / box.width * last.width / last.height))
        cost = offset_step / OFFSET_STEP_M + abs(width_step - 0.5 * (road_m - last.road_m) / last.d_rel) / WIDTH_STEP + shape_step / SHAPE_STEP
        if cost < MAX_LINK_COST and offset_step < MAX_OFFSET_STEP_M and abs(width_step) < MAX_WIDTH_STEP:
          pairs.append((cost, c, b))
    found: dict[int, int] = {}
    for _, c, b in sorted(pairs):
      if c not in found and b not in found.values():
        found[c] = b
    best = None
    for c, car in enumerate(self._cars):
      if c not in found:
        car.missed += 1
        continue
      car.missed = 0
      car.looks.append(boxes[found[c]])
      car.estimate = _estimate(car.looks, v_ego)
      newest = car.looks[-1]
      held = car.good >= MIN_GOOD_LOOKS
      need = 0.0 if car.estimate is None or nearest < NEARER_BOX * newest.d_rel else car.estimate.need
      if need < (MIN_HOLD_NEED_MPS2 if held else MIN_NEED_MPS2) or (
        not held and (v_ego < MIN_VEGO_MPS or car.estimate.measured_need < MIN_START_NEED_MPS2)
      ):
        car.good = max(0, car.good - 1)
        if held and abs(newest.offset) > MAX_OFFSET_M:
          self._held = None              # it left our lane
        continue
      car.good = min(car.good + 1, MIN_GOOD_LOOKS)
      if car.good >= MIN_GOOD_LOOKS and (best is None or car.estimate.need > best.need):
        best = car.estimate
    self._cars += [_Car(deque([box], MAX_LOOKS)) for b, box in enumerate(boxes) if b not in found.values()]
    if best is not None:
      self._held = time_s, road_m, best

  @staticmethod
  def _boxes(picture: CarPicture, path: Sequence[tuple[float, float]], time_s: float, road_m: float) -> tuple[list[_Look], float]:
    """Cars near our lane by the distance their width says, and the distance of the nearest one in it."""
    if not picture.boxes:
      return [], math.inf
    boxes = distinct(np.array(picture.boxes, dtype=float))
    x1, x2 = boxes[:, 0] - picture.view_x0, boxes[:, 2] - picture.view_x0
    top = boxes[:, 1] - picture.view_y0
    width, height = np.maximum(x2 - x1 - BOX_MARGIN_PX, 1.0), np.maximum(boxes[:, 3] - boxes[:, 1] - BOX_MARGIN_PX, 1.0)
    centre = centre_of(path)
    to_view = get_view_frame_from_calib_frame(*picture.rpy_calib, CAMERA_HEIGHT_M)
    ahead = to_view @ np.array([100.0, 0.0, 0.0, 1.0])
    sight = (CENTRE_PX[0] - picture.view_x0 + FOCAL_PX * ahead[0] / ahead[2] - (x1 + x2) / 2.0) / FOCAL_PX   # angle, left positive
    shape = height / width
    tall = shape > TRUCK_MIN_HEIGHT_TO_WIDTH
    d_rel = np.where(tall, TALL_WIDTH_M, CAR_WIDTH_M) * FOCAL_PX / width
    offset = sight * d_rel - centre(d_rel)
    road = to_view @ np.stack([d_rel, np.zeros_like(d_rel), np.zeros_like(d_rel), np.ones_like(d_rel)])
    bottom = (CENTRE_PX[1] + FOCAL_PX * road[1] / road[2] - boxes[:, 3]) * d_rel / FOCAL_PX
    whole = (x1 >= 2.0) & (x2 <= VIEW_PX[0] - 2.0) & (top >= 2.0) & (boxes[:, 3] - picture.view_y0 <= VIEW_PX[1] - 2.0)
    near = (np.abs(offset) < MAX_BOX_OFFSET_M) & (d_rel > MIN_BOX_DREL_M) & (d_rel < MAX_BOX_DREL_M)
    near &= (shape < MAX_HEIGHT_TO_WIDTH) & (bottom > MIN_BOTTOM_M) & (bottom < MAX_BOTTOM_M)
    bend = np.abs((centre(d_rel + 5.0) - centre(d_rel - 5.0)) / 10.0 - sight)
    nearest = float(d_rel[np.abs(offset) < NEARER_BOX_OFFSET_M].min(initial=math.inf))
    return [
      _Look(time_s, road_m, *map(float, (width[i], height[i], offset[i], d_rel[i], boxes[i, 4])), bool(tall[i]), float(bend[i]))
      for i in np.flatnonzero(whole & near)
    ], nearest
