"""Which lane a car far ahead is in, seen by the road camera.

The front radar knows how far a car at 100 to 200 m is and how fast, but it reports
the side about 0.9 s late, up to a lane off in a bend. The picture has the side but
hardly the distance. Together: all boxes of a picture are given to all radar cars of
the same moment at once, by width, height on the road and side, so that a box can
only confirm one car. A picture never makes a car by itself.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from openpilot.common.transformations.camera import get_view_frame_from_calib_frame
from openpilot.selfdrive.carrot.radar_motion.predictor import ModelPathProjection, project_to_model_path
from openpilot.selfdrive.carrot.radar_motion.primary import RadarPointSnapshot


FOCAL_PX = 2648.0                    # road camera, 1928 x 1208
CENTRE_PX = (964.0, 604.0)
VIEW_PX = (640.0, 320.0)
CAMERA_HEIGHT_M = 1.35               # a wrong height or pitch shifts all boxes of a picture alike
PIXELS_TO_DEG = 57.3 / FOCAL_PX

# Every radar car that may own a box takes part, only the far ones are judged.
SIGHT_MIN_DREL_M = 12.0
SIGHT_JUDGE_MIN_DREL_M = 85.0
SIGHT_MAX_DREL_M = 210.0
SIGHT_MIN_VLEAD_MPS = 3.0
SIGHT_MAX_TRACK_GAP_S = 0.35
SIGHT_MAX_TRACK_JUMP_M = 6.0
SIGHT_MAX_SPEED_JUMP_MPS = 3.0
SIGHT_FRAMES = 30                    # a look comes back 0.1 to 0.3 s after its picture was taken

CAR_WIDTH_M, CAR_WIDTH_LOG_SD = 1.85, 0.085
TRUCK_WIDTH_M, TRUCK_WIDTH_LOG_SD = 2.35, 0.15
TRUCK_MIN_HEIGHT_TO_WIDTH = 1.1
CUT_OFF_WIDTH_COST = 0.8             # the view ends inside the box
CUT_OFF_MIN_VISIBLE = 0.4            # of the width
OTHER_WIDTH_COST = 0.7
# The radar's side against the box, measured on 26,000 looks: more doubt the more of it is a correction.
SIDE_SD_M, SIDE_SD_PER_M, SIDE_SD_PER_LAG = 0.4, 0.006, 0.3
ROW_SD_DEG = 0.1
SHIFT_SD_DEG = 0.25
SHIFTS_DEG = np.arange(-0.7, 0.71, 0.07)   # hills and pitch move all boxes of a picture alike
NO_BOX_COST = 4.0
IMPOSSIBLE = 9e3

# A box counts for its car if it fits well and nothing else fits nearly as well.
LOOK_MAX_COST = 3.0
LOOK_MIN_MARGIN = 0.3
# Another radar car about as far away makes a box unclear if the two may be the other way round: the radar has them side by
# side, and the other one has no box or one in another lane. So does one without a box that this box fits as well.
RIVAL_DISTANCE_M = 40.0
RIVAL_RADAR_SIDE_M = 1.25
RIVAL_PICTURE_SIDE_M = 2.0
RIVAL_BOX_SIDE_M = 1.7
LANE_WIDTH_M = 3.4
IN_LANE_SD_M = 0.4                   # cars do not drive exactly in the middle
# Error of the model path and of the calibration: the same in all looks at a car. The other error differs from look to look.
COMMON_ERROR_M, COMMON_ERROR_PER_M = 0.19, 0.0026
PATH_SLOPE_ERROR = 0.7
LOOK_ERROR_M = 0.45
LOOKS_S = 7.0
# What was seen before no longer counts after a gap, or once the car was taken for a box this far beside our path, even an ambiguous one.
MAX_GAP_S = 2.0
BESIDE_OFFSET_M = 1.7
AFTER_BESIDE_S = 1.3                 # then several looks have to agree again
MAX_MISSED_PICTURES = 3
MAX_LOOKS = 36


@dataclass(frozen=True)
class CarPicture:
  """Boxes (x1, y1, x2, y2, score) of one road camera frame in its pixels, the part of the frame that was searched, and its light."""
  frame_id: int
  boxes: tuple[tuple[float, float, float, float, float], ...]
  view_x0: float
  view_y0: float
  rpy_calib: tuple[float, float, float]
  light: float = 255.0               # mean of the view, 0 to 255


@dataclass(frozen=True)
class _Look:
  time_s: float
  offset: float
  common_error: float
  score: float


@dataclass(frozen=True)
class LaneEvidence:
  """Of a series of looks without a gap. `own_lane`: log odds of our lane against the lanes beside it."""
  own_lane: float
  offset: float
  newest_offset: float
  newest_s: float
  since_s: float
  score: float


@dataclass
class _SeenCar:
  since_s: float
  time_s: float
  d_rel: float
  v_lead: float
  missed: int = 0
  beside_s: float = -math.inf
  looks: deque = field(default_factory=lambda: deque(maxlen=MAX_LOOKS))
  evidence: LaneEvidence | None = None


def _best_pairs(cost: np.ndarray) -> list[int]:
  """Column of every row with the least total cost; needs at least as many columns as rows."""
  rows, columns = cost.shape
  row_price, column_price = np.zeros(rows), np.zeros(columns + 1)
  owner = np.full(columns + 1, -1)
  for row in range(rows):
    owner[columns] = row
    column = columns
    least, before, done = np.full(columns, np.inf), np.full(columns, columns), np.zeros(columns + 1, bool)
    while owner[column] >= 0:
      done[column] = True
      current = owner[column]
      step = cost[current] - row_price[current] - column_price[:columns]
      better = ~done[:columns] & (step < least)
      least[better], before[better] = step[better], column
      column = int(np.argmin(np.where(done[:columns], np.inf, least)))
      delta = least[column]
      row_price[owner[done]] += delta
      column_price[done] -= delta
      least[~done[:columns]] -= delta
    while column != columns:
      previous = before[column]
      owner[column] = owner[previous]
      column = previous
  result = [0] * rows
  for column in range(columns):
    if owner[column] >= 0:
      result[owner[column]] = column
  return result


def distinct(boxes: np.ndarray) -> np.ndarray:
  """Leaves out a second box around the same car."""
  keep: list[np.ndarray] = []
  for box in boxes[np.argsort(-boxes[:, 4], kind="stable")]:
    if all(
      min(box[2], other[2]) - max(box[0], other[0]) <= 0.75 * max(box[2] - box[0], other[2] - other[0])
      or min(box[3], other[3]) - max(box[1], other[1]) <= 0.6 * max(box[3] - box[1], other[3] - other[1])
      for other in keep
    ):
      keep.append(box)
  return np.array(keep)


def centre_of(path: Sequence[tuple[float, float]]) -> Callable:
  """y of our path (left positive) at a distance or several, straight on beyond its end."""
  path_x, path_y = np.array([p[0] for p in path]), np.array([-p[1] for p in path])
  slope = float((path_y[-1] - path_y[-2]) / max(0.1, path_x[-1] - path_x[-2]))
  return lambda x: np.interp(x, path_x, path_y) + np.maximum(0.0, x - path_x[-1]) * slope


def boxes_of_cars(picture: CarPicture, d_rel: np.ndarray, y_rel: np.ndarray, lag: np.ndarray) -> dict[int, tuple[float, bool, float]]:
  """{index of the radar car: (y of its box at the radar's distance, left positive; whether it is clearly this car's; score)}
  `lag`: what the radar's side still misses."""
  if not len(d_rel) or not picture.boxes:
    return {}
  boxes = distinct(np.array(picture.boxes, dtype=float))
  x1, y1, x2, y2 = (boxes[:, :4] - np.tile((picture.view_x0, picture.view_y0), 2)).T
  score = boxes[:, 4]
  # Where the road under every car is in the view.
  to_view = get_view_frame_from_calib_frame(*picture.rpy_calib, CAMERA_HEIGHT_M)
  road = to_view @ np.stack([d_rel, np.zeros_like(d_rel), np.zeros_like(d_rel), np.ones_like(d_rel)])
  road_x = (CENTRE_PX[0] - picture.view_x0 + FOCAL_PX * road[0] / road[2])[:, None]
  road_y = (CENTRE_PX[1] - picture.view_y0 + FOCAL_PX * road[1] / road[2])[:, None]
  metres = d_rel[:, None] / FOCAL_PX

  left_edge, right_edge = x1 < 2.0, x2 > VIEW_PX[0] - 2.0
  truck = (y2 - y1 > TRUCK_MIN_HEIGHT_TO_WIDTH * (x2 - x1)) & ~left_edge & ~right_edge
  width_m, width_sd = np.where(truck, TRUCK_WIDTH_M, CAR_WIDTH_M), np.where(truck, TRUCK_WIDTH_LOG_SD, CAR_WIDTH_LOG_SD)
  width = np.maximum((x2 - x1) * metres, 0.05)
  cut_left, cut_right = left_edge & (width < width_m), right_edge & (width < width_m)
  side = -((x1 + x2) / 2.0 - road_x) * metres
  side = np.where(cut_right, -((x1 - road_x) * metres + width_m / 2.0), side)
  side = np.where(cut_left, -((x2 - road_x) * metres - width_m / 2.0), side)
  z_width = np.abs(np.log(width / width_m)) / width_sd
  z_width = np.where(truck, np.minimum(z_width, np.abs(np.log(width / CAR_WIDTH_M)) / CAR_WIDTH_LOG_SD + OTHER_WIDTH_COST), z_width)
  z_width = np.where(cut_left | cut_right, np.where(width > CUT_OFF_MIN_VISIBLE * width_m, CUT_OFF_WIDTH_COST, IMPOSSIBLE), z_width)
  z_side = np.abs(side - (y_rel + lag)[:, None]) / (SIDE_SD_M + SIDE_SD_PER_M * d_rel + SIDE_SD_PER_LAG * np.abs(lag))[:, None]
  row = (y2 - road_y) * PIXELS_TO_DEG
  base = 0.5 * z_width ** 2 + np.minimum(0.5 * z_side ** 2, 2.0 + z_side) - 0.8 * score
  base = np.where((z_side > 5.0) | (z_width > 4.0), IMPOSSIBLE, base)

  z_row = np.where(y2 >= VIEW_PX[1] - 2.0, 0.0, (row - SHIFTS_DEG[:, None, None]) / ROW_SD_DEG)
  costs = np.where(np.abs(z_row) > 4.0, IMPOSSIBLE, base + 0.5 * z_row ** 2)
  totals = np.minimum(costs.min(axis=2), NO_BOX_COST).sum(axis=1) + 0.5 * (SHIFTS_DEG / SHIFT_SD_DEG) ** 2
  cost = costs[int(np.argmin(totals))]

  cars, count = cost.shape
  alone = np.full((cars, cars), IMPOSSIBLE)
  np.fill_diagonal(alone, NO_BOX_COST)
  found = {}
  box_of = {car: box for car, box in enumerate(_best_pairs(np.hstack([cost, alone]))) if box < count}
  rivals = (np.abs(d_rel - d_rel[:, None]) < RIVAL_DISTANCE_M) & (d_rel > SIGHT_JUDGE_MIN_DREL_M)
  np.fill_diagonal(rivals, False)
  side_by_side = np.abs(y_rel - y_rel[:, None]) < RIVAL_RADAR_SIDE_M
  for car, box in box_of.items():
    fit = float(cost[car, box])
    other_box = np.delete(cost[car], box).min(initial=99.0)
    other_car = np.delete(cost[:, box], car).min(initial=99.0)
    clear = fit < LOOK_MAX_COST and min(other_box, other_car) - fit > LOOK_MIN_MARGIN and not any(
      side_by_side[car, c] and abs(side[c, box_of[c]] - side[car, box]) > RIVAL_PICTURE_SIDE_M if c in box_of
      else side_by_side[car, c] or abs(side[c, box] - y_rel[c] - lag[c]) < RIVAL_BOX_SIDE_M
      for c in np.flatnonzero(rivals[car])
    )
    found[car] = float(side[car, box]), clear, float(score[box])
  return found


def _log_odds_own_lane(offset: float, error: float) -> float:
  error = math.hypot(error, IN_LANE_SD_M)

  def density(distance: float) -> float:
    return math.exp(-0.5 * (distance / error) ** 2) / error

  own = density(offset) + 0.004
  beside = 0.5 * (density(offset - LANE_WIDTH_M) + density(offset + LANE_WIDTH_M)) + 0.004
  if abs(offset) > LANE_WIDTH_M:
    beside += 0.3 / error
  return math.log(own / beside)


def _judge(looks: deque) -> LaneEvidence:
  weights = [1.0 / (look.common_error ** 2 + LOOK_ERROR_M ** 2) for look in looks]
  total = sum(weights)
  offset = sum(w * look.offset for w, look in zip(weights, looks, strict=True)) / total
  common = sum(w * look.common_error for w, look in zip(weights, looks, strict=True)) / total
  return LaneEvidence(
    own_lane=_log_odds_own_lane(offset, math.hypot(common, LOOK_ERROR_M / math.sqrt(len(looks)))),
    offset=offset, newest_offset=looks[-1].offset, newest_s=looks[-1].time_s, since_s=looks[0].time_s, score=max(look.score for look in looks),
  )


class CarSight:
  def __init__(self, side_lag: Callable[[ModelPathProjection, float, float, float], float]) -> None:
    self._side_lag = side_lag
    self._frames: deque = deque(maxlen=SIGHT_FRAMES)
    self._cars: dict[int, _SeenCar] = {}
    self._picture_id = -1

  def reset(self) -> None:
    self._frames.clear()
    self._cars.clear()
    self._picture_id = -1

  def evidence(self, track_id: int) -> LaneEvidence | None:
    car = self._cars.get(track_id)
    return car.evidence if car is not None else None

  def update(
    self,
    time_s: float,
    frame_id: int,
    points: Iterable[RadarPointSnapshot],
    path: Sequence[tuple[float, float]],
    v_ego: float,
    yaw_rate_rad_s: float,
    picture: CarPicture | None = None,
  ) -> None:
    """Every model frame; `picture` with the message that brings a look at one of the last frames."""
    if self._frames and frame_id < self._frames[-1][0]:   # the camera has started again
      self.reset()
    cars = tuple(
      (point.track_id, point.d_rel, point.y_rel, point.v_lead) for point in points
      if point.source == "frontRadar" and point.measured and point.v_lead > SIGHT_MIN_VLEAD_MPS
      and SIGHT_MIN_DREL_M < point.d_rel < SIGHT_MAX_DREL_M
    )
    for track_id, d_rel, _, v_lead in cars:
      if d_rel <= SIGHT_JUDGE_MIN_DREL_M:
        continue
      car = self._cars.get(track_id)
      if (
        car is None or not 0.0 <= time_s - car.time_s <= SIGHT_MAX_TRACK_GAP_S
        or abs(d_rel - car.d_rel) > SIGHT_MAX_TRACK_JUMP_M or abs(v_lead - car.v_lead) > SIGHT_MAX_SPEED_JUMP_MPS
      ):
        car = self._cars[track_id] = _SeenCar(time_s, time_s, d_rel, v_lead)
      car.time_s, car.d_rel, car.v_lead = time_s, d_rel, v_lead
    for track_id in [k for k, car in self._cars.items() if not 0.0 <= time_s - car.time_s <= SIGHT_MAX_TRACK_GAP_S]:
      del self._cars[track_id]
    self._frames.append((frame_id, time_s, cars, path, v_ego, yaw_rate_rad_s))
    if picture is not None and all(map(math.isfinite, picture.rpy_calib)):
      self._add(picture)

  def _add(self, picture: CarPicture) -> None:
    # The model may have skipped the frame; then the one before. Never one after a reset.
    frame = next((f for f in reversed(self._frames) if 0 <= picture.frame_id - f[0] <= 1), None)
    if frame is None or picture.frame_id <= self._picture_id:
      return
    self._picture_id = picture.frame_id
    _, time_s, cars, path, v_ego, yaw_rate_rad_s = frame
    if len(path) < 2 or not any(c[1] > SIGHT_JUDGE_MIN_DREL_M for c in cars):
      return
    d, y = np.array([c[1] for c in cars]), np.array([c[2] for c in cars])
    centre = centre_of(path)
    # The yaw rate is exactly 0 while it is unknown.
    lag = np.array([self._side_lag(project_to_model_path(path, c[1], c[2]), c[1], v_ego, yaw_rate_rad_s) if yaw_rate_rad_s else 0.0 for c in cars])
    boxes = boxes_of_cars(picture, d, y, lag)
    for index, (track_id, d_rel, _, _) in enumerate(cars):
      car = self._cars.get(track_id)
      if car is None or car.since_s > time_s:   # another car with this number since then
        continue
      side, clear, score = boxes.get(index, (math.nan, False, 0.0))
      offset = side - centre(d_rel)
      car.missed = 0 if clear else car.missed + 1
      if (
        car.missed > MAX_MISSED_PICTURES or abs(offset) >= BESIDE_OFFSET_M
        or (car.looks and time_s - car.looks[-1].time_s > MAX_GAP_S)
      ):
        car.looks.clear()
        car.evidence = None
      if abs(offset) >= BESIDE_OFFSET_M:
        car.beside_s = time_s
        continue
      if not clear:
        continue
      bend = abs(centre(d_rel * 1.06) / 1.06 - centre(d_rel / 1.06) * 1.06) / 2.0
      error = math.hypot(COMMON_ERROR_M + COMMON_ERROR_PER_M * d_rel, PATH_SLOPE_ERROR * bend)
      car.looks.append(_Look(time_s, offset, error, score))
      while time_s - car.looks[0].time_s > LOOKS_S:
        car.looks.popleft()
      if time_s - car.beside_s > AFTER_BESIDE_S:
        car.evidence = _judge(car.looks)
