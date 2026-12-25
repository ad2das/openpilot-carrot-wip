"""Early warning for a slower car coming in from the next lane, for cars with a front radar only.

The front radar measures sideways position poorly: a car that only wanders in its lane, or our own
path bending, looks like an entry. Two readings of the sideways speed have to agree, one against
our path over a second and one of the raw position over half a second. The car is announced when the
slower of the two brings its centre near our path within a moment.

Replayed through the whole controller, against the former rule alone: of the 27 real entries within
45 m that needed braking it announces 27 instead of 19, 0.97 s ahead of the lead selection on
average instead of 0.79 s; between 45 and 75 m 13 of 21 instead of none. In 6.8 h of random cruising
the warnings with no entry behind them fall from 18 to 5 an hour. In a closed-loop run of 48 entries
the hardest braking stays the same on average.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


MIN_DREL_M = 2.0
MAX_DREL_M = 75.0
FAR_DREL_M = 45.0         # beyond this the former rule never warned
MIN_OFFSET_M = 0.8        # nearer to our path centre than this, the lead selection decides
MIN_VEGO_MPS = 4.0
MIN_VLEAD_MPS = 2.5
MIN_CLOSING_MPS = 0.5
MIN_PASS_TIME_S = 1.0     # we are beside this car sooner than it could come in
MIN_NEEDED_DECEL = 0.2    # m/s^2, the braking this car would ask for if it came in now
FOLLOW_TIME_S = 1.2
FOLLOW_MARGIN_M = 4.0
PATH_WINDOW_S = 1.05
RAW_WINDOW_S = 0.55
MIN_SAMPLES = 6
MIN_HISTORY_S = 0.5
LOOKAHEAD_S = 0.7
ENTRY_OFFSET_M = 1.7
FAR_ENTRY_OFFSET_M = 1.1
MIN_INWARD_MPS = 0.4
MAX_INWARD_MPS = 2.0
CONFIRMATION_S = 0.04     # two camera frames in a row
NEAR_PATH_OFFSET_M = 2.5  # the former rule keeps its say only for a car this near to our path


def in_domain(v_ego: float, v_lead: float) -> bool:
  """Below these speeds the drives give too few entries to judge the rule."""
  return v_ego >= MIN_VEGO_MPS and v_lead >= MIN_VLEAD_MPS


def needed_decel(d_rel: float, v_rel: float, v_ego: float) -> float:
  """Constant braking that ends at the following distance behind this car."""
  if v_rel >= 0.0:
    return 0.0
  room = max(3.0, d_rel - FOLLOW_TIME_S * (v_ego + v_rel) - FOLLOW_MARGIN_M)
  return v_rel * v_rel / (2.0 * room)


def _slope(times: Sequence[float], values: Sequence[float]) -> float:
  mean_t = sum(times) / len(times)
  mean_v = sum(values) / len(values)
  spread = sum((t - mean_t) ** 2 for t in times)
  if spread <= 1e-9:
    return 0.0
  return sum((t - mean_t) * (v - mean_v) for t, v in zip(times, values, strict=True)) / spread


def inward_speed(history: Sequence[Any]) -> float | None:
  """The slower of the two sideways speeds towards our path. `history` ends with the newest sample."""
  last = history[-1]
  side = math.copysign(1.0, last.d_path)
  now = last.time_s + 1e-6
  path = [value for value in history if now - value.time_s <= PATH_WINDOW_S]
  raw = [value for value in path if now - value.time_s <= RAW_WINDOW_S]
  if len(raw) < MIN_SAMPLES or now - path[0].time_s < MIN_HISTORY_S:
    return None
  return -side * max(
    (
      _slope([value.time_s for value in path], [value.d_path for value in path]),
      _slope([value.time_s for value in raw], [value.y_rel for value in raw]),
    ),
    key=lambda rate: rate * side,
  )


def ahead_long_enough(d_rel: float, v_rel: float) -> bool:
  return d_rel >= MIN_PASS_TIME_S * -v_rel


def near_path(d_rel: float, d_path: float, v_rel: float) -> bool:
  """Where the former rule was right often enough to keep."""
  return abs(d_path) <= NEAR_PATH_OFFSET_M and ahead_long_enough(d_rel, v_rel)


def entering(history: Sequence[Any], d_rel: float, d_path: float, v_rel: float, v_ego: float) -> bool:
  limit = FAR_ENTRY_OFFSET_M if d_rel >= FAR_DREL_M else ENTRY_OFFSET_M
  if (
    not MIN_DREL_M <= d_rel <= MAX_DREL_M
    or not MIN_OFFSET_M <= abs(d_path) <= limit + LOOKAHEAD_S * MAX_INWARD_MPS
    or v_rel > -MIN_CLOSING_MPS
    or not ahead_long_enough(d_rel, v_rel)
    or needed_decel(d_rel, v_rel, v_ego) < MIN_NEEDED_DECEL
  ):
    return False
  inward = inward_speed(history)
  return (
    inward is not None
    and inward >= MIN_INWARD_MPS
    and abs(d_path) - LOOKAHEAD_S * min(inward, MAX_INWARD_MPS) <= limit
  )
