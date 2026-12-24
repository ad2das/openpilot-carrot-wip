"""Early mild braking for a slower car the front radar holds beyond lead range.

The lead selector accepts a radar-only moving car up to 100 m, because the
lateral position of a single return is not reliable farther out. On a fast road
that leaves only 3-4 s for a car driving 40-50 km/h slower, and the MPC then has
to brake hard. This tracker never selects a lead: it only reports a car that has
stayed on a nearly straight model path long enough, so the planner may start a
small, capped deceleration before the selector takes over.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from openpilot.selfdrive.carrot.radar_motion.predictor import project_to_model_path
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
FAR_CLOSING_MIN_NEED_MPS2 = 0.3
FAR_CLOSING_ENTRY_DPATH_M = 1.3
FAR_CLOSING_HOLD_DPATH_M = 2.0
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
  d_paths: deque = field(default_factory=lambda: deque(maxlen=FAR_CLOSING_DPATH_SAMPLES))
  v_leads: deque = field(default_factory=lambda: deque(maxlen=FAR_CLOSING_VLEAD_SAMPLES))
  on_path_since_s: float | None = None
  active: bool = False


@dataclass(frozen=True)
class FarClosingCar:
  point: RadarPointSnapshot
  d_path: float
  need: float


def _accel(samples: Sequence[tuple[float, float]]) -> float:
  (t0, v0), (t1, v1) = samples[0], samples[-1]
  return (v1 - v0) / (t1 - t0) if t1 - t0 >= 0.5 else 0.0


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


class FarClosingTracker:
  def __init__(self) -> None:
    self._tracks: dict[int, _Track] = {}
    # The car reported last, for the lead selector that takes over from here.
    self.followed_car: tuple[float, RadarPointSnapshot] | None = None

  def reset(self) -> None:
    self._tracks.clear()
    self.followed_car = None

  def update(
    self,
    time_s: float,
    v_ego: float,
    points: Iterable[RadarPointSnapshot],
    path: Sequence[tuple[float, float]],
    leads: Iterable[dict | None] = (),
    lane_change_active: bool = False,
  ) -> FarClosingCar | None:
    if (
      not math.isfinite(time_s) or not math.isfinite(v_ego) or v_ego <= FAR_CLOSING_MIN_VEGO_MPS or len(path) < 2
      # The path swings to the new lane: confirm every car again afterwards.
      or lane_change_active
    ):
      self.reset()
      return None

    leads = tuple(leads)
    path_end = path[-1][0]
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

      raw_d_path = project_to_model_path(path, point.d_rel, point.y_rel).d_path
      track.d_paths.append(raw_d_path)
      d_path = sum(track.d_paths) / len(track.d_paths)
      closing = v_ego - point.v_lead
      on_path_range = point.d_rel <= path_end
      track.v_leads.append((time_s, point.v_lead))
      # A car that clearly speeds up opens the gap by itself.
      need = needed_decel(v_ego, point.v_lead, point.d_rel) - max(0.0, _accel(track.v_leads) - FAR_CLOSING_STEADY_ACCEL_MPS2)

      if track.active:
        track.active = (
          on_path_range and abs(d_path) <= FAR_CLOSING_HOLD_DPATH_M
          and closing > FAR_CLOSING_MIN_HOLD_CLOSING_MPS
        )
        if not track.active:
          track.on_path_since_s = None
      elif not (
        on_path_range and abs(d_path) <= FAR_CLOSING_ENTRY_DPATH_M
        and abs(raw_d_path - point.y_rel) <= RADAR_ONLY_MOVING_MAX_PATH_Y_OFFSET_M
        and closing > FAR_CLOSING_MIN_ENTRY_CLOSING_MPS
      ):
        track.on_path_since_s = None
      else:
        if track.on_path_since_s is None or gap_s > FAR_CLOSING_MAX_ENTRY_GAP_S:
          track.on_path_since_s = time_s
        track.active = (
          time_s - track.on_path_since_s >= FAR_CLOSING_CONFIRMATION_S - 1e-6
          and point.d_rel >= FAR_CLOSING_MIN_ENTRY_DREL_M
          and need >= FAR_CLOSING_MIN_NEED_MPS2
        )

      if track.active and need > 0.0 and not _covered_by_lead(point, leads) and (best is None or need > best.need):
        best = FarClosingCar(point, d_path, need)

    for track_id in [k for k, track in self._tracks.items() if time_s - track.time_s > FAR_CLOSING_MAX_TRACK_GAP_S]:
      del self._tracks[track_id]
    if best is not None:
      self.followed_car = (time_s, best.point)
    return best
