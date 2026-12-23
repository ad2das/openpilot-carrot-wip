"""A "red light" that rides on the vehicle ahead (route 58b, 12-23 19:05-19:11).

The marker lamps on a truck's roof were read as a red light for 100 s of a 3 min
follow, each time as a new light at the same 90-130 m. The coast cap kept our car
from closing up, so the driver had to press the gas.

A signal comes closer by every metre we drive. A light that is still as far away
after TRAVEL_M, and never came closer on the way, rides along. So does every later
one within KEEP_M while the same vehicle is ahead. As soon as the range does fall,
or a light shows up much closer, the light is real again. The caller only lifts the
coast cap; braking for a red and following the lead are not touched.

Checked on 810 Palisade segments (12-14 to 12-23, 3,286 s of red): it lifts 104 s
behind that truck, 7 s behind another one, and nothing else. These two trucks are
the only examples so far, and no K5 log has the range yet.
"""
from __future__ import annotations

from collections import deque

TRAVEL_M = 130.
MAX_FALL = .15          # metres of range lost per metre driven: riding along
MIN_FALL = .5           # ... and a light that comes closer, over FALL_M
FALL_M = 50.
SAMPLE_M = .5
SEEN_M = 5.             # samples this close count as seen without a break
NEXT_LIGHT_M = 25.      # the range grows by this much from one look to the next: another light
CLOSER_M = 40.          # ... and this much closer than the lamps ahead is a real one
GAP_M = 60.             # without a red for this long the measurement starts again
KEEP_M = 300.           # ... and a light known to ride along is forgotten
LEAD_JUMP_M = 5.
LEAD_CLOSING_MPS = 10.
LEAD_LOST_S = .2
MIN_V_MPS = 1.          # after a stop everything starts again


def _fall(samples) -> float:
  """Least-squares range loss per metre driven."""
  n = len(samples)
  mx, mr = sum(x for x, _ in samples) / n, sum(r for _, r in samples) / n
  spread = sum((x - mx) ** 2 for x, _ in samples)
  return -sum((x - mx) * (r - mr) for x, r in samples) / spread if spread > 0. else 1.


def _seen(samples) -> float:
  """Metres driven with the red in sight."""
  x = [q[0] for q in samples]
  return sum(b - a for a, b in zip(x, x[1:], strict=False) if b - a <= SEEN_M)


class RideAlong:
  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self.active = False
    self.travel = self.light_from = 0.
    self.samples: deque[tuple[float, float]] = deque()
    self.lamp_range = 0.
    self.lead_d: float | None = None
    self.lead_id = 0
    self.lead_gap_s = 0.

  def _follow(self, dt: float, lead_d: float | None, lead_id: int) -> bool:
    """True with a lead. Start again when the vehicle ahead changes or is lost."""
    # Only a radar track says that it is still the same one: vision has no id, and SCC gives 0 to every vehicle.
    if lead_d is None or lead_id <= 0:
      self.lead_gap_s += dt
      if self.lead_gap_s > LEAD_LOST_S:
        self.reset()
      return False
    if self.lead_d is not None and (lead_id != self.lead_id
                                    or abs(lead_d - self.lead_d) > LEAD_JUMP_M + LEAD_CLOSING_MPS * self.lead_gap_s):
      self.reset()
    self.lead_d, self.lead_id, self.lead_gap_s = lead_d, lead_id, 0.
    return True

  def update(self, dt: float, v_ego: float, lead_d: float | None, lead_id: int, red_range: float) -> bool:
    """lead_d: None without a lead. lead_id: its radar track. red_range: 0 without a red or with an unknown range."""
    if v_ego < MIN_V_MPS:
      self.reset()
      return False
    following = self._follow(dt, lead_d, lead_id)
    self.travel += v_ego * dt
    s = self.samples
    gap = self.travel - s[-1][0] if s else 0.
    if gap > (KEEP_M if self.active else GAP_M):
      self.active = False
      s.clear()
    if self.active and 0. < red_range < self.lamp_range - CLOSER_M:
      self.active = False
      s.clear()
    if not following or red_range <= 0. or (s and gap < SAMPLE_M):
      return self.active
    if not s or red_range > s[-1][1] + NEXT_LIGHT_M:
      self.light_from = self.travel
      if not self.active:    # one light after another also keeps its range on average
        s.clear()
    s.append((self.travel, red_range))
    while self.travel - s[0][0] > TRAVEL_M + 10.:
      s.popleft()
    near = [q for q in s if self.travel - q[0] <= FALL_M]
    latest = [q for q in near if q[0] >= self.light_from]
    if any(_seen(q) >= .5 * FALL_M and _fall(q) >= MIN_FALL for q in (near, latest)):
      self.active = False
      s.clear()
    elif self.travel - s[0][0] >= TRAVEL_M and _seen(s) >= .5 * TRAVEL_M and _fall(s) <= MAX_FALL:
      self.active = True
      self.lamp_range = sum(r for _, r in s) / len(s)
    return self.active
