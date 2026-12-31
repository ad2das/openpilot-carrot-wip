"""Early mild braking for a slower car the front radar holds beyond lead range.

The lead selector accepts a radar-only moving car up to 100 m, because the
lateral position of a single return is not reliable farther out. On a fast road
that leaves only 3-4 s for a car driving 40-50 km/h slower, and the MPC then has
to brake hard. This tracker never selects a lead: it only reports a car that has
stayed on the model path long enough, so the planner may start a small, capped
deceleration before the selector takes over.

Two tests can confirm a car. The first takes the radar's position as it is and
asks for a nearly straight path. The second also works in bends: the radar's
lateral position is late, so where a bend begins or ends it shows a car that
keeps its lane where the lane was about 0.9 s ago, 2-4 m off at 100-175 m.
Measured on both front radars (Palisade Mando, K5 CAN-FD) against the road
driven afterwards. That test corrects the delay and also asks that the car has
been on our path ever since the radar found it.

The farther away, the more often the radar puts a car of the next lane on our
path. While there is time left before lead range, both tests therefore ask for
more: waiting a little costs hardly any comfort, a needless slow-down does.

A third test does not need the radar's side at all: the road camera has seen the car
in our lane (car_sight.py). Its cars are reported apart (`seen_car`), so nothing the other
two tests do depends on a picture.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from openpilot.selfdrive.carrot.radar_motion.car_sight import CarPicture, CarSight, LaneEvidence
from openpilot.selfdrive.carrot.radar_motion.predictor import ModelPathProjection, project_to_model_path
from openpilot.selfdrive.carrot.radar_motion.primary import (
  RADAR_ONLY_MOVING_MAX_PATH_Y_OFFSET_M, RadarPointSnapshot, VisionRadarMatch,
)


FAR_CLOSING_MIN_VEGO_MPS = 60.0 / 3.6
FAR_CLOSING_MIN_VLEAD_MPS = 5.0
FAR_CLOSING_MIN_ENTRY_DREL_M = 100.0
FAR_CLOSING_MAX_DREL_M = 175.0
FAR_CLOSING_MIN_HOLD_DREL_M = 90.0
FAR_CLOSING_MIN_ENTRY_CLOSING_MPS = 4.0
FAR_CLOSING_MIN_HOLD_CLOSING_MPS = 2.0
FAR_CLOSING_ENTRY_DPATH_M = 1.3
FAR_CLOSING_HOLD_DPATH_M = 2.0
# As measured, on a nearly straight path.
FAR_CLOSING_STRAIGHT_MIN_NEED_MPS2 = 0.3
# Corrected for the delay of the radar's lateral position.
FAR_CLOSING_LATERAL_LAG_S = 0.9
FAR_CLOSING_MAX_LATERAL_LAG_M = 2.0
FAR_CLOSING_CORRECTED_MIN_NEED_MPS2 = 0.2
# Farther out the K5 radar puts every fourth car of the next lane more than 2 m off.
FAR_CLOSING_CORRECTED_MAX_ENTRY_DREL_M = 150.0
# Mean |dPath| since the radar found the car: a car that was beside us before stays out.
FAR_CLOSING_CORRECTED_HISTORY_DPATH_M = 1.1
# Never report a car the radar itself puts in the next lane, however good the correction.
FAR_CLOSING_CORRECTED_RAW_DPATH_M = 2.5
# With another car this much nearer on our path, wait until the far one matters.
FAR_CLOSING_CORRECTED_NEARER_LEAD_M = 15.0
# More than this left until the car is in lead range: wait for better evidence.
FAR_CLOSING_TIME_TO_SPARE_S = 3.0
# With time to spare: mean |dPath| since the radar found the car, measured or corrected.
FAR_CLOSING_STRAIGHT_HISTORY_DPATH_M = 1.3
FAR_CLOSING_CORRECTED_CERTAIN_DPATH_M = 0.55
# A car that came from the next lane: the corrected position has to be on our path too, or close to the measured one.
FAR_CLOSING_STRAIGHT_MAX_DISAGREEMENT_M = 1.3
# Seen by the camera: log odds of our lane against the lanes beside it.
FAR_CLOSING_SEEN_MIN_NEED_MPS2 = 0.15
FAR_CLOSING_SEEN_OWN_LANE = 2.0
# Farther apart than this, camera and radar do not speak of the same car.
FAR_CLOSING_SEEN_MAX_ENTRY_DISAGREEMENT_M = 1.7
FAR_CLOSING_SEEN_MAX_HOLD_DISAGREEMENT_M = 2.5
FAR_CLOSING_SEEN_MAX_ENTRY_OFFSET_M = 1.4     # in the newest look: beyond this a car is changing the lane
FAR_CLOSING_SEEN_MAX_HOLD_OFFSET_M = 1.5
# One look is enough if the network is sure, otherwise the car has to be seen for a while.
FAR_CLOSING_SEEN_SURE_SCORE = 0.7
FAR_CLOSING_SEEN_FOR_S = 0.8
FAR_CLOSING_SEEN_MAX_AGE_S = 2.0
FAR_CLOSING_CONFIRMATION_S = 0.6
FAR_CLOSING_DPATH_SAMPLES = 10
FAR_CLOSING_VLEAD_SAMPLES = 20
FAR_CLOSING_STEADY_ACCEL_MPS2 = 0.5
FAR_CLOSING_MAX_ENTRY_GAP_S = 0.2
FAR_CLOSING_MAX_TRACK_GAP_S = 0.35
FAR_CLOSING_MAX_TRACK_JUMP_M = 6.0
# The selected lead already asks for at least this much braking.
FAR_CLOSING_LEAD_DREL_MARGIN_M = 4.0
FAR_CLOSING_LEAD_VLEAD_MARGIN_MPS = 2.0


def needed_decel(v_ego: float, v_lead: float, d_rel: float) -> float:
  """Uniform deceleration that matches the car's speed 1.2 s + 4 m behind it."""
  closing = max(0.0, v_ego - v_lead)
  return closing * closing / (2.0 * max(5.0, d_rel - 4.0 - 1.2 * max(0.0, v_lead)))


@dataclass
class _Track:
  time_s: float
  d_rel: float
  raw_d_paths: deque = field(default_factory=lambda: deque(maxlen=FAR_CLOSING_DPATH_SAMPLES))
  d_paths: deque = field(default_factory=lambda: deque(maxlen=FAR_CLOSING_DPATH_SAMPLES))
  v_leads: deque = field(default_factory=lambda: deque(maxlen=FAR_CLOSING_VLEAD_SAMPLES))
  since_s: float | None = None
  abs_raw_d_path_sum: float = 0.0
  abs_d_path_sum: float = 0.0
  samples: int = 0
  on_path_since_s: float | None = None
  straight_active: bool = False
  corrected_active: bool = False
  seen_active: bool = False


@dataclass(frozen=True)
class FarClosingCar:
  point: RadarPointSnapshot
  d_path: float
  need: float


def _accel(samples: Sequence[tuple[float, float]]) -> float:
  (t0, v0), (t1, v1) = samples[0], samples[-1]
  return (v1 - v0) / (t1 - t0) if t1 - t0 >= 0.5 else 0.0


def lateral_lag_correction(projection: ModelPathProjection, d_rel: float, v_ego: float, yaw_rate_rad_s: float) -> float:
  """What the late radar still misses of the lane's sideways motion at this distance (m, left positive)."""
  if projection.tangent_x < 0.5:
    return 0.0
  slope = projection.tangent_y / projection.tangent_x
  missing = FAR_CLOSING_LATERAL_LAG_S * (v_ego * slope - yaw_rate_rad_s * d_rel)
  return max(-FAR_CLOSING_MAX_LATERAL_LAG_M, min(FAR_CLOSING_MAX_LATERAL_LAG_M, missing))


def _nearer_lead(point: RadarPointSnapshot, leads: Iterable[dict | None]) -> bool:
  return any(
    lead is not None and lead.get("status")
    and float(lead["dRel"]) < point.d_rel - FAR_CLOSING_CORRECTED_NEARER_LEAD_M
    for lead in leads
  )


def _covered_by_lead(point: RadarPointSnapshot, leads: Iterable[dict | None]) -> bool:
  return any(
    lead is not None and lead.get("status")
    and float(lead["dRel"]) < point.d_rel + FAR_CLOSING_LEAD_DREL_MARGIN_M
    and float(lead["vLead"]) < point.v_lead + FAR_CLOSING_LEAD_VLEAD_MARGIN_MPS
    for lead in leads
  )


def nearer_provisional_car(
  car: FarClosingCar | None,
  provisional: VisionRadarMatch | None,
  v_ego: float,
  leads: Iterable[dict | None],
) -> FarClosingCar | None:
  """Report a radar-only car within lead range until it is confirmed as a lead."""
  if provisional is None or _covered_by_lead(provisional.point, leads):
    return car
  need = needed_decel(v_ego, provisional.point.v_lead, provisional.point.d_rel)
  if need <= 0.0 or (car is not None and car.need >= need):
    return car
  return FarClosingCar(provisional.point, provisional.d_path, need)


def _seen_in_our_lane(seen: LaneEvidence, raw_d_path: float, d_path: float, active: bool) -> bool:
  if active:
    return abs(seen.newest_offset) < FAR_CLOSING_SEEN_MAX_HOLD_OFFSET_M and abs(seen.offset - d_path) < FAR_CLOSING_SEEN_MAX_HOLD_DISAGREEMENT_M
  return (
    seen.own_lane >= FAR_CLOSING_SEEN_OWN_LANE and abs(seen.newest_offset) < FAR_CLOSING_SEEN_MAX_ENTRY_OFFSET_M
    # Neither the measured nor the corrected side fits: rather a box taken for the wrong car.
    and min(abs(seen.offset - raw_d_path), abs(seen.offset - d_path)) < FAR_CLOSING_SEEN_MAX_ENTRY_DISAGREEMENT_M
    and (seen.score >= FAR_CLOSING_SEEN_SURE_SCORE or seen.newest_s - seen.since_s >= FAR_CLOSING_SEEN_FOR_S)
  )


class FarClosingTracker:
  def __init__(self) -> None:
    self._tracks: dict[int, _Track] = {}
    self._sight = CarSight(lateral_lag_correction)
    self._sight_ok = True
    # The car reported last, for the lead selector that takes over from here.
    self.followed_car: tuple[float, RadarPointSnapshot] | None = None
    # The car of this frame that the camera confirms.
    self.seen_car: FarClosingCar | None = None

  def reset(self) -> None:
    self._tracks.clear()
    self._sight.reset()
    self.followed_car = None

  def _look(self, *args) -> None:
    """The leads come from the same process: a picture must never stop it."""
    if not self._sight_ok:
      return
    try:
      self._sight.update(*args)
    except Exception:
      self._sight_ok = False
      self._sight.reset()
      # Here only: the replay tools run this module without the packages of the device.
      from openpilot.common.swaglog import cloudlog
      cloudlog.exception("far cars: pictures are off")

  def update(
    self,
    time_s: float,
    v_ego: float,
    points: Iterable[RadarPointSnapshot],
    path: Sequence[tuple[float, float]],
    leads: Iterable[dict | None] = (),
    lane_change_active: bool = False,
    yaw_rate_rad_s: float = 0.0,
    frame_id: int = 0,
    picture: CarPicture | None = None,
  ) -> FarClosingCar | None:
    self.seen_car = None
    if (
      not math.isfinite(time_s) or not math.isfinite(v_ego) or v_ego <= FAR_CLOSING_MIN_VEGO_MPS or len(path) < 2
      # The path swings to the new lane: confirm every car again afterwards.
      or lane_change_active
    ):
      self.reset()
      return None

    leads, points = tuple(leads), tuple(points)
    self._look(time_s, frame_id, points, path, v_ego, yaw_rate_rad_s if math.isfinite(yaw_rate_rad_s) else 0.0, picture)
    path_end = path[-1][0]
    # radard hands over exactly 0 while livePose is invalid. Without the yaw rate the
    # correction would pull a car of the next lane on to our path in a steady bend.
    yaw_known = math.isfinite(yaw_rate_rad_s) and yaw_rate_rad_s != 0.0
    best: FarClosingCar | None = None
    for point in points:
      if (
        point.source != "frontRadar" or not point.measured
        # Native tentative state, as in the radar-only moving lead tier.
        or point.radar_track_state == 1
        or not FAR_CLOSING_MIN_HOLD_DREL_M < point.d_rel <= FAR_CLOSING_MAX_DREL_M
        or point.v_lead <= FAR_CLOSING_MIN_VLEAD_MPS
      ):
        continue
      track = self._tracks.get(point.track_id)
      if (
        track is None
        or not 0.0 < time_s - track.time_s <= FAR_CLOSING_MAX_TRACK_GAP_S
        or abs(point.d_rel - track.d_rel) > FAR_CLOSING_MAX_TRACK_JUMP_M
      ):
        track = self._tracks[point.track_id] = _Track(time_s, point.d_rel)
      gap_s = time_s - track.time_s
      track.time_s, track.d_rel = time_s, point.d_rel

      projection = project_to_model_path(path, point.d_rel, point.y_rel)
      lag = lateral_lag_correction(projection, point.d_rel, v_ego, yaw_rate_rad_s) if yaw_known else 0.0
      on_path_range = point.d_rel <= path_end
      track.raw_d_paths.append(projection.d_path)
      if on_path_range:
        if track.since_s is None:
          track.since_s = time_s
        track.d_paths.append(projection.d_path + lag)
        track.abs_raw_d_path_sum += abs(projection.d_path)
        track.abs_d_path_sum += abs(projection.d_path + lag)
        track.samples += 1
      raw_d_path = sum(track.raw_d_paths) / len(track.raw_d_paths)
      d_path = sum(track.d_paths) / max(1, len(track.d_paths))
      closing = v_ego - point.v_lead
      time_to_spare = point.d_rel - FAR_CLOSING_MIN_ENTRY_DREL_M > FAR_CLOSING_TIME_TO_SPARE_S * closing
      # The better of both: a bend spoils the measured position, a wrong yaw rate the corrected one.
      history_sum = min(track.abs_raw_d_path_sum, track.abs_d_path_sum)
      near_straight = abs(projection.center_y) <= RADAR_ONLY_MOVING_MAX_PATH_Y_OFFSET_M
      track.v_leads.append((time_s, point.v_lead))
      # A car that clearly speeds up opens the gap by itself.
      need = needed_decel(v_ego, point.v_lead, point.d_rel) - max(0.0, _accel(track.v_leads) - FAR_CLOSING_STEADY_ACCEL_MPS2)

      hold = on_path_range and closing > FAR_CLOSING_MIN_HOLD_CLOSING_MPS
      entry = on_path_range and closing > FAR_CLOSING_MIN_ENTRY_CLOSING_MPS

      if track.straight_active:
        track.straight_active = hold and abs(raw_d_path) <= FAR_CLOSING_HOLD_DPATH_M
        if not track.straight_active:
          track.on_path_since_s = None
      elif not (
        entry and near_straight and abs(raw_d_path) <= FAR_CLOSING_ENTRY_DPATH_M
      ):
        track.on_path_since_s = None
      else:
        if track.on_path_since_s is None or gap_s > FAR_CLOSING_MAX_ENTRY_GAP_S:
          track.on_path_since_s = time_s
        track.straight_active = (
          time_s - track.on_path_since_s >= FAR_CLOSING_CONFIRMATION_S - 1e-6
          and point.d_rel >= FAR_CLOSING_MIN_ENTRY_DREL_M
          and need >= FAR_CLOSING_STRAIGHT_MIN_NEED_MPS2
          and (
            history_sum <= FAR_CLOSING_STRAIGHT_HISTORY_DPATH_M * track.samples
            or (not time_to_spare and (
              abs(d_path) <= FAR_CLOSING_ENTRY_DPATH_M
              or abs(raw_d_path - d_path) <= FAR_CLOSING_STRAIGHT_MAX_DISAGREEMENT_M
            ))
          )
        )

      correction_ok = (yaw_known or near_straight) and abs(projection.d_path) <= FAR_CLOSING_CORRECTED_RAW_DPATH_M
      if track.corrected_active:
        track.corrected_active = hold and correction_ok and abs(d_path) <= FAR_CLOSING_HOLD_DPATH_M
      else:
        track.corrected_active = (
          entry and correction_ok and track.since_s is not None and abs(d_path) <= FAR_CLOSING_ENTRY_DPATH_M
          and time_s - track.since_s >= FAR_CLOSING_CONFIRMATION_S - 1e-6
          and len(track.d_paths) == FAR_CLOSING_DPATH_SAMPLES
          and track.abs_d_path_sum <= FAR_CLOSING_CORRECTED_HISTORY_DPATH_M * track.samples
          and (not time_to_spare or history_sum <= FAR_CLOSING_CORRECTED_CERTAIN_DPATH_M * track.samples)
          and FAR_CLOSING_MIN_ENTRY_DREL_M <= point.d_rel <= FAR_CLOSING_CORRECTED_MAX_ENTRY_DREL_M
          and need >= FAR_CLOSING_CORRECTED_MIN_NEED_MPS2
          and not _nearer_lead(point, leads)
        )

      seen = self._sight.evidence(point.track_id)
      # Once reported it stays as long as any test has it: no gap in the slow-down when another one takes over.
      track.seen_active = (track.seen_active and (track.straight_active or track.corrected_active)) or (
        seen is not None and time_s - seen.newest_s <= FAR_CLOSING_SEEN_MAX_AGE_S
        and _seen_in_our_lane(seen, raw_d_path, d_path, track.seen_active) and not _nearer_lead(point, leads)
        and (hold if track.seen_active else (
          entry and point.d_rel >= FAR_CLOSING_MIN_ENTRY_DREL_M and need >= FAR_CLOSING_SEEN_MIN_NEED_MPS2
        ))
      )

      if need <= 0.0 or _covered_by_lead(point, leads):
        continue
      if (track.straight_active or track.corrected_active) and (best is None or need > best.need):
        best = FarClosingCar(point, raw_d_path if track.straight_active else d_path, need)
      if track.seen_active and (self.seen_car is None or need > self.seen_car.need):
        self.seen_car = FarClosingCar(point, seen.offset if seen is not None else d_path, need)

    for track_id in [k for k, track in self._tracks.items() if time_s - track.time_s > FAR_CLOSING_MAX_TRACK_GAP_S]:
      del self._tracks[track_id]
    if best is not None:
      self.followed_car = (time_s, best.point)
    return best
