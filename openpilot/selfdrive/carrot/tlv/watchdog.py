"""Self-throttle watchdog for tlvd.

Suspends inference when the rest of the stack shows stress so the detector can
never add load on top of an already struggling system. Pure logic (no messaging
imports); tlvd feeds it the latest modelV2 / deviceState / carState values.

Rule: every watchdog signal must be intrinsic to each message (a value the
publisher wrote), never an inter-arrival time measured by tlvd. tlvd loops at
10 Hz and blocks for about 0.7 s in each detect, so any gap it samples reflects
its own blocking, not the system's; field route 447 measured those gaps as
"controls_jitter" and suspended tlvd right after every resume.

Suspend triggers (per task spec):
  - modelV2.frameDropPerc rises > 1.0 above its rolling baseline (intrinsic),
  - modelV2 modelExecutionTime p95 rises > 10% above baseline (intrinsic),
  - device temperature: deviceState.maxTempC >= 88 C (until it is below 85 C)
    while thermalStatus is yellow, or thermalStatus >= red (intrinsic),
  - carState.cumLagMs (card loop lateness, written per message by card.py:338)
    p99 exceeds its baseline + controls_lag_slack_ms (intrinsic).
Baseline = rolling window of samples observed while tlvd was NOT inferring.
Resume after 30 s clean with exponential backoff (30 -> 60 -> 120 -> 240 s) when
suspensions repeat within the re-arm window.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

STATUS_BASELINE = "baseline"
STATUS_RUNNING = "running"
STATUS_SUSPENDED = "suspended"

THERMAL_YELLOW = 1
THERMAL_RED = 2
# Yellow alone (entered above 80 C, left below 75 C) is the normal highway
# temperature of a C3X: 12-12..12-21 lost 21 % of the moving time to it, while
# suspending tlvd cooled the device by about 1 C (two suspensions of 51 and
# 62 min never passed 82.7 C). 228 routes from October to 12-22 peaked at
# 82.7 C, but on 01-01 a warm car reached 85.0 C: with a limit of 85 C the
# lights were gone for 3 min 48 s at up to 96 km/h. 88 C leaves 8 C to red
# (96 C). The gap to the resume temperature is wider than what suspending
# gains, so tlvd cannot cycle on its own heat.
THERMAL_SUSPEND_C = 88.0
THERMAL_RESUME_C = 85.0


class SuspendWatchdog:
  def __init__(self, *, baseline_min_s: float = 10.0, baseline_min_samples: int = 50, window: int = 600,
               frame_drop_delta: float = 1.0, exec_p95_ratio: float = 1.10,
               controls_lag_slack_ms: float = 4.0,
               clean_resume_s: float = 30.0, rearm_window_s: float = 60.0, max_clean_resume_s: float = 240.0,
               thermal_suspend_c: float = THERMAL_SUSPEND_C, thermal_resume_c: float = THERMAL_RESUME_C) -> None:
    self.baseline_min_s = float(baseline_min_s)
    self.baseline_min_samples = int(baseline_min_samples)
    self.frame_drop_delta = float(frame_drop_delta)
    self.exec_p95_ratio = float(exec_p95_ratio)
    # Route 447 baseline p99 22.5 ms, max 24.1 ms; a 2 ms slack sits inside the
    # noise, so use 4 ms.
    self.controls_lag_slack_ms = float(controls_lag_slack_ms)
    self.clean_resume_s = float(clean_resume_s)
    self.rearm_window_s = float(rearm_window_s)
    self.max_clean_resume_s = float(max_clean_resume_s)
    self.thermal_suspend_c = float(thermal_suspend_c)
    self.thermal_resume_c = float(thermal_resume_c)

    self._window = int(window)
    # Keep exactly the samples used by the live tests. Baseline windows
    # remain independent and can span the entire configured interval.
    self._fd_live: deque[float] = deque(maxlen=min(self._window, 50))
    self._exec_live: deque[float] = deque(maxlen=min(self._window, 150))
    self._lag_live: deque[float] = deque(maxlen=min(self._window, 150))
    self._fd_base: deque[float] = deque(maxlen=self._window)
    self._exec_base: deque[float] = deque(maxlen=self._window)
    self._lag_base: deque[float] = deque(maxlen=self._window)
    # Only the live windows change while inference is running.
    self._running_baseline: tuple[float, float, float] | None = None

    self._first_sample_t: float | None = None
    self._last_sample_t: float | None = None
    self._samples = 0
    self._thermal = 0
    self._too_hot = False

    self._inferring = False
    self._status = STATUS_BASELINE
    self._reason = STATUS_BASELINE
    self._clean_since: float | None = None
    self._clean_required = self.clean_resume_s
    self._last_resume_t: float | None = None
    self._suspends = 0

  @property
  def inferring(self) -> bool:
    return self._inferring

  @property
  def status(self) -> str:
    return self._status

  @property
  def reason(self) -> str:
    return self._reason

  @property
  def clean_required_s(self) -> float:
    return self._clean_required

  def update(self, now: float, *, frame_drop: float | None = None, exec_time: float | None = None,
             thermal: int | None = None, controls_lag_ms: float | None = None,
             max_temp_c: float | None = None) -> bool:
    """Feed one loop tick; returns whether inference may run."""
    if frame_drop is not None:
      value = float(frame_drop)
      if math.isfinite(value):
        self._fd_live.append(value)
        if not self._inferring:
          self._fd_base.append(value)
    if exec_time is not None:
      value = float(exec_time)
      if math.isfinite(value) and value > 0.0:
        self._exec_live.append(value)
        if not self._inferring:
          self._exec_base.append(value)
    if thermal is not None:
      self._thermal = int(thermal)
      # The temperature comes from the same deviceState as the status; when it
      # is unusable the status alone decides.
      usable = max_temp_c is not None and math.isfinite(max_temp_c) and max_temp_c > 0.0
      limit = self.thermal_resume_c if self._too_hot else self.thermal_suspend_c
      self._too_hot = self._thermal >= THERMAL_RED or (self._thermal >= THERMAL_YELLOW and (not usable or max_temp_c >= limit))
    if controls_lag_ms is not None:
      value = float(controls_lag_ms)
      if math.isfinite(value) and value > 0.0:
        self._lag_live.append(value)
        if not self._inferring:
          self._lag_base.append(value)
    if frame_drop is not None or exec_time is not None or thermal is not None or controls_lag_ms is not None:
      self._last_sample_t = float(now)
      if self._first_sample_t is None:
        self._first_sample_t = float(now)
      self._samples += 1

    if self._inferring:
      reason = self._trigger_reason()
      if reason is not None:
        self._suspend(now, reason)
    elif self._status == STATUS_BASELINE:
      if self._baseline_ready():
        # Never grant one inference between finishing the baseline and
        # noticing an already hot device or a regressing control loop.
        reason = self._trigger_reason()
        if reason is None:
          self._arm(now)
        else:
          self._suspend(now, reason)
    elif self._status == STATUS_SUSPENDED:
      if self._trigger_reason() is None:
        if self._clean_since is None:
          self._clean_since = float(now)
        if now - self._clean_since >= self._clean_required:
          self._arm(now)
      else:
        self._clean_since = None
    return self._inferring

  def _baseline_ready(self) -> bool:
    if self._samples < self.baseline_min_samples or self._first_sample_t is None or self._last_sample_t is None:
      return False
    return (self._last_sample_t - self._first_sample_t) >= self.baseline_min_s

  def _arm(self, now: float) -> None:
    self._running_baseline = _mean(self._fd_base), _quantile(self._exec_base, .95), _quantile(self._lag_base, .99)
    self._last_resume_t = float(now)
    self._inferring = True
    self._status = STATUS_RUNNING
    self._reason = ""
    self._clean_since = None

  def _suspend(self, now: float, reason: str) -> None:
    # Backoff: re-suspending within the re-arm window of the last resume doubles
    # the clean requirement for the next resume (30 -> 60 -> 120 -> 240 s).
    if self._suspends > 0 and self._last_resume_t is not None and (now - self._last_resume_t) <= self.rearm_window_s:
      self._clean_required = min(self._clean_required * 2.0, self.max_clean_resume_s)
    else:
      self._clean_required = self.clean_resume_s
    self._suspends += 1
    self._inferring = False
    self._status = STATUS_SUSPENDED
    self._reason = reason
    self._clean_since = None
    # Drop the live stress samples and re-baseline from the now interference-free
    # stream before the next resume. Without this the *_live deques keep the
    # stress samples and get no fresh samples while suspended, so
    # _trigger_reason() stays non-None forever and every resume is blocked
    # (field route 447: never resumed after the 2nd suspension).
    self._fd_live.clear()
    self._exec_live.clear()
    self._lag_live.clear()
    self._fd_base.clear()
    self._exec_base.clear()
    self._lag_base.clear()
    self._running_baseline = None

  def _trigger_reason(self) -> str | None:
    if self._too_hot:
      return f"thermal({self._thermal})"
    baseline = self._running_baseline
    if len(self._fd_live) >= 20 and len(self._fd_base) >= 20:
      live = _mean(self._fd_live)
      base = baseline[0] if baseline is not None else _mean(self._fd_base)
      if live > base + self.frame_drop_delta:
        return "model_frame_drop"
    if len(self._exec_live) >= 20 and len(self._exec_base) >= 20:
      live_p95 = _quantile(self._exec_live, .95)
      base_p95 = baseline[1] if baseline is not None else _quantile(self._exec_base, .95)
      if base_p95 > 0.0 and live_p95 > base_p95 * self.exec_p95_ratio:
        return "model_exec_time"
    if len(self._lag_live) >= 20 and len(self._lag_base) >= 20:
      live_p99 = _quantile(self._lag_live, .99)
      base_p99 = baseline[2] if baseline is not None else _quantile(self._lag_base, .99)
      if base_p99 > 0.0 and live_p99 > base_p99 + self.controls_lag_slack_ms:
        return "controls_jitter"
    return None


def _mean(values: deque[float]) -> float:
  return float(np.mean(np.fromiter(values, dtype=np.float64, count=len(values)))) if values else 0.0


def _quantile(values: deque[float], q: float) -> float:
  """Linear p95/p99 on small windows of finite positive floats."""
  if not values:
    return 0.0
  ordered = sorted(values)
  position = (len(ordered) - 1) * q
  i = int(position)
  weight = position - i
  if weight == 0.0:
    return ordered[i]
  lo, hi = ordered[i], ordered[i + 1]
  # Match NumPy's interpolation from the nearer endpoint, including
  # rounding at the exact suspension boundary.
  return lo + (hi - lo) * weight if weight < .5 else hi - (hi - lo) * (1.0 - weight)
