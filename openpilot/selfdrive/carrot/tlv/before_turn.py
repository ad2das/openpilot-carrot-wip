"""Does the followed light stand at a crossing BEFORE the one where the route turns left?

A left turn on the route is announced from 160 m or more. Two stop lines in a row, and the car waits at the first light
for an arrow that only the second one shows (12-30 10:43: light 26 m ahead, the turn 125 m ahead). A plain green is a go
there. At the light of the turn itself it is not: oncoming traffic has it too.

Both must hold while the car stands:
- the turn is much farther than the light. In 66 left turns the route distance was good to 17 m (95 %), once 80 m too
  long; the light can be 1.8 times as far as it looks (95 % at night). Route - 1.8 x light at 13 stops in 6 weeks: up
  to 45 m at the light of the turn itself, 77 m and more at a light before it.
- a second light is seen beyond the first one and not beyond the turn. In 21 stops at the light of the turn
  itself one was seen for a single look.
"""
from __future__ import annotations

from openpilot.selfdrive.carrot.tlv import tracker

ROUTE_MARGIN_M = 65.0
LIGHT_SCALE = 1.8
LIGHT_LATERAL_M = 4.0        # a light farther to the side is followed only because of the left turn
BEYOND_HEIGHT = 0.65         # the second light is at most this high in the picture
BEYOND_LATERAL_M = 8.0
BEYOND_LOOKS = 5
MIN_LOOKS = 8
MIN_S = 1.0
STANDING_MPS = 0.3           # only a standing car collects looks
MISSES = 3                   # looks in a row against it end it
SAME_LIGHT = 0.7             # the other head of the same light is about as high
LOST_S = 3.0
MAX_MPS = 3.0
# A lamp with an arrow and no green for going straight belongs to a light for turning left.
ARROW_ONLY = (tracker.LampClass.RED_LEFT, tracker.LampClass.LEFT)

Box = tuple[float, float, float, float]


def _distance_and_side(box: Box, focal_px: float, ahead_x: float) -> tuple[float, float]:
  distance = tracker.estimate_distance_m(box[3] - box[1], focal_px)
  return distance, (0.5 * (box[0] + box[2]) - ahead_x) / focal_px * distance


class BeforeTurn:
  def __init__(self) -> None:
    self.on = False
    self._reset()

  def _reset(self) -> None:
    self.on = False
    self._since: float | None = None
    self._seen = 0.0
    self._track_id = -1
    self._height = 0.0
    self._looks = self._beyond = self._misses = 0

  def update(self, now: float, *, route_m: float | None, v_ego: float, track_id: int, box: Box | None, range_m: float,
             vote: int, others: list[Box], focal_px: float, ahead_x: float) -> bool:
    """One look. route_m: metres to an announced left turn, None without one. range_m: the fused distance of the light,
    0 when unknown. others: boxes of the other lights in the picture. ahead_x: the column the car is heading for."""
    # vEgo of a standing car can be a little below 0.
    if route_m is None or not v_ego < MAX_MPS or (self._since is not None and now - self._seen > LOST_S):
      self._reset()
    if route_m is None or not v_ego < MAX_MPS or track_id < 0 or box is None or box[3] <= box[1]:
      return self.on
    height = box[3] - box[1]
    if not self._same_light(track_id, height):
      self._reset()
    self._track_id, self._height, self._seen = track_id, height, now
    distance, side = _distance_and_side(box, focal_px, ahead_x)
    distance = max(distance, range_m)
    if vote in ARROW_ONLY:
      self._reset()
      return False
    if route_m - LIGHT_SCALE * distance <= ROUTE_MARGIN_M or abs(side) > LIGHT_LATERAL_M:
      self._misses += 1
      if self._misses >= MISSES:
        self._reset()
      return self.on
    self._misses = 0
    if v_ego >= STANDING_MPS:
      return self.on
    self._since = now if self._since is None else self._since
    self._looks += 1
    self._beyond += any(self._is_beyond(other, box, route_m, focal_px, ahead_x) for other in others)
    self.on = self.on or (self._looks >= MIN_LOOKS and now - self._since >= MIN_S and self._beyond >= BEYOND_LOOKS)
    return self.on

  def holds(self, *, v_ego: float, track_id: int, box: Box | None, vote: int) -> bool:
    """For the light, its latest vote and the speed of now, which can be newer than the last look."""
    return (self.on and v_ego < MAX_MPS and vote not in ARROW_ONLY
            and (track_id < 0 or box is None or self._same_light(track_id, box[3] - box[1])))

  def _same_light(self, track_id: int, height: float) -> bool:
    return track_id == self._track_id or SAME_LIGHT <= height / max(self._height, 1.0) <= 1.0 / SAME_LIGHT

  @staticmethod
  def _is_beyond(other: Box, box: Box, route_m: float, focal_px: float, ahead_x: float) -> bool:
    distance, side = _distance_and_side(other, focal_px, ahead_x)
    return (0.0 < other[3] - other[1] <= BEYOND_HEIGHT * (box[3] - box[1]) and other[1] + other[3] > box[1] + box[3]
            and distance <= route_m and abs(side) <= BEYOND_LATERAL_M)
