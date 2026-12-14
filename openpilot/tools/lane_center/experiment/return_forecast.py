"""Local, delayed calibration of a 1.5 s lane-centre forecast for paired PC trials.

The recorded path is an intention. A later camera estimate need not land on it.
Update a small ridge regression only after both ends of an interval have been
observed. Do not carry learned state between recordings or edit the path itself.
"""

from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment.policy import VETOES
from openpilot.tools.lane_center.records import MS, NS

HORIZON = 1500 * MS
# No observation inside a two-second intervention can enter its own fit.
# Leave an additional 50 ms for publication of the matching plan.
EMBARGO = 2 * NS + 50 * MS
MAX_GAP = 85 * MS
UPDATE = 200 * MS
REFIT = 500 * MS
MAX_AGE = 20 * NS
MEMORY = 600 * NS
MIN_WEIGHT = 10.0
RIDGE = 20.0
MAX_RESIDUAL = 0.16
MAX_CORRECTION = 0.10
PERSISTENT = 0.15
CREDIT = 0.125
# The shape of the forecast is a controller veto, not a criterion for
# selecting the outcomes from which to learn its tendency to miss.
SHAPE = 1 << VETOES.index('forecast')


class Forecast(NamedTuple):
  value: np.ndarray
  valid: np.ndarray
  adjusted: np.ndarray
  updates: np.ndarray
  trained_until: np.ndarray


def predictors(clock):
  """Return signed, dimensionless features known at the matched plan."""
  frames = clock.plans
  t = clock.ticks
  if not len(t) or not len(frames) or np.any(np.diff(t.ns) <= 0) or np.any(np.diff(frames.ns) <= 0):
    raise ValueError('Expected nonempty, strictly increasing control and model publications')
  # The control publication can be later than its poll time. Never use
  # an estimate which would only be visible after this image.
  j = t.ns.searchsorted(frames.ns, 'right') - 1
  at = j.clip(0)
  ready = (j >= 0) & t.ok[at] & (frames.ns - t.ns[at] <= 35 * MS)
  ready &= (frames.zone > 0) & ((frames.veto & ~np.uint16(SHAPE)) == 0) & (frames.speed >= 60 / 3.6)
  ready &= (abs(frames.error) < 0.36) & np.isfinite(frames.speed) & np.isfinite(frames.future).all(axis=1)
  y = frames.error
  half, one, ahead = frames.future[:, :3].T
  # No intercept or route position. Mirroring every signed input must
  # also mirror the estimate. The wheel response is not a predictor.
  x = np.column_stack(
    (
      y / 0.15,
      (ahead - y) / 0.12,
      (half - y) / 0.05,
      (half - 2 * one + ahead) / 0.03,
      frames.nominal / 0.15,
      frames.trim / 0.05,
      t.roll[at] / 0.40,
    )
  )
  ready &= np.isfinite(x).all(axis=1)
  return ready, np.where(ready[:, None], np.clip(x, -4.0, 4.0), 0.0)


def pairs(ns, valid):
  """Indices into the current and past streams, never across a bad frame."""
  past = ns.searchsorted(ns - HORIZON, 'right') - 1
  j = past.clip(0)
  gaps = np.r_[0, np.cumsum(np.diff(ns) > MAX_GAP)]
  invalid = np.r_[0, np.cumsum(~valid)]
  eligible = (past >= 0) & (ns - ns[j] <= HORIZON + MAX_GAP)
  eligible &= (gaps == gaps[j]) & (invalid[1:] == invalid[j])
  last = None
  for end in np.flatnonzero(eligible):
    if last is None or ns[end] - ns[last] >= UPDATE:
      last = end
      yield past[end], end


def estimate(clock):
  """Calibrate each path with a fit available before its intervention window.

  The scoring labels, simulation outcomes, route identifiers and settings
  are absent. Stale estimates and insufficient history leave the original
  path forecast unchanged.
  """
  ready, x = predictors(clock)
  f = clock.plans
  ns = f.ns
  original = f.future[:, 2]
  result = original.copy()
  trained_until = np.full(len(f), -1, dtype=np.int64)
  updates = np.zeros(len(f), dtype=np.int64)
  adjusted = np.zeros(len(f), dtype=bool)
  dim = x.shape[1]
  gram = np.zeros((dim, dim))
  rhs = np.zeros(dim)
  prior = RIDGE * np.eye(dim)
  weight = 0.0
  previous = fitted = None
  count = 0
  coefficients = np.zeros(dim)
  stream = iter(pairs(ns, ready))
  sample = next(stream, None)
  for i, now in enumerate(ns):
    while sample is not None and ns[sample[1]] <= now - EMBARGO:
      start, end = sample
      stamp = ns[end]
      older = 0.0 if previous is None else np.exp(-(stamp - previous) / MEMORY)
      previous = stamp
      residual = np.clip(f.error[end] - original[start], -MAX_RESIDUAL, MAX_RESIDUAL)
      gram = older * gram + np.outer(x[start], x[start])
      rhs = older * rhs + x[start] * residual
      weight = older * weight + 1.0
      count += 1
      if weight >= MIN_WEIGHT and (fitted is None or stamp - fitted >= REFIT):
        coefficients = np.linalg.solve(gram + prior, rhs)
        fitted = stamp
      sample = next(stream, None)
    updates[i] = count
    if fitted is not None and ready[i] and weight >= MIN_WEIGHT and now - fitted < MAX_AGE:
      result[i] += np.clip(x[i] @ coefficients, -MAX_CORRECTION, MAX_CORRECTION)
      trained_until[i] = fitted
      adjusted[i] = True
  return Forecast(result, ready, adjusted, updates, trained_until)


def return_credit(frames, forecast):
  """Distance allowance for an existing return request on three consistent images.

  The ordinary proposal still uses the recorded plan and the position of
  its own simulated vehicle. An adjusted forecast cannot admit a new tick.
  """
  side = np.sign(frames.error)
  projected = side * forecast.value
  extra = projected - side * frames.future[:, 2]
  eligible = forecast.adjusted & (frames.veto == 0) & (frames.zone != 0) & frames.cruising
  eligible &= (projected > PERSISTENT) & (side * (frames.error - frames.predicted) > 0.0) & (extra > 0.0)
  fresh = np.r_[False, np.diff(frames.ns) <= MAX_GAP]
  same = fresh & np.r_[False, (side[1:] == side[:-1]) & (frames.zone[1:] == frames.zone[:-1])]
  confirmed = np.zeros(len(frames), dtype=bool)
  confirmed[2:] = eligible[2:] & eligible[1:-1] & eligible[:-2] & same[2:] & same[1:-1]
  return np.where(confirmed, CREDIT * extra, 0.0)
