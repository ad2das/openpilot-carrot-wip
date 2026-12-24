"""Capped early deceleration for radarState.leadFarClosing."""

import math
from typing import Any


FAR_CLOSING_MAX_DECEL = 1.0    # m/s^2, never more than comfortable braking for an unconfirmed car
FAR_CLOSING_NEED_GAIN = 1.3
FAR_CLOSING_JERK = 1.0         # m/s^3, both directions


def get_far_closing_accel(radar_state: Any) -> float | None:
  """Requested (negative) acceleration, or None without a far closing car."""
  lead = getattr(radar_state, "leadFarClosing", None)
  if lead is None or not bool(getattr(lead, "status", False)) or not bool(getattr(lead, "radar", False)):
    return None
  need = float(getattr(lead, "score", 0.0))
  if not math.isfinite(need) or need <= 0.0:
    return None
  return -min(FAR_CLOSING_MAX_DECEL, FAR_CLOSING_NEED_GAIN * need)


class FarClosingDecel:
  """Upper acceleration limit that ramps in and out; stronger braking always wins."""

  def __init__(self) -> None:
    self.cap: float | None = None

  def update(self, target: float, previous: float, requested: float | None, enabled: bool, dt: float) -> float:
    if not enabled or not all(math.isfinite(x) for x in (target, previous)):
      self.cap = None
      return target
    step = FAR_CLOSING_JERK * dt
    if requested is not None:
      # Start from where the plan already is, never above it.
      start = min(previous, target) if self.cap is None else self.cap
      self.cap = min(max(requested, start - step), start + step)
    elif self.cap is not None:
      self.cap += step
      if self.cap >= target:
        self.cap = None
    return target if self.cap is None else min(target, self.cap)
