"""A deliberately passive, two-second motion sensitivity for PC replay.

Only the component from changes in already delivered outputs is constrained.
Matching a recording does not establish causality for different commands.
The fit is never exposed to either controller, saved as a tune, or loaded
from vehicle parameters.
"""

from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment.dynamics import njit
from openpilot.tools.lane_center.records import MS

LAGS = np.array([0, 5, 10, 20, 50])
EDGES = np.array([0, 5, 10, 20, 35, 55, 80, 120, 160, 200])
WIDTHS = np.diff(EDGES)
TRAIN_AT = np.array([4, 8, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200])
STEPS = 200
GRID = 10 * MS
MAX_GAIN = 1.2
DECAY = 1 - np.exp(-np.arange(1, STEPS + 1)[:, None] * 0.01 / np.array([0.075, 0.35, 1.25]))


class Context(NamedTuple):
  valid: np.ndarray
  history: np.ndarray
  factor: np.ndarray
  initial: np.ndarray


class Training(NamedTuple):
  history: np.ndarray
  effort: np.ndarray
  observed: np.ndarray


class Fit(NamedTuple):
  memory: np.ndarray
  weights: np.ndarray


class Motion(NamedTuple):
  """One fork. Only information available by the fork is needed to build it."""

  carry: np.ndarray
  weights: np.ndarray


def context(clock, index):
  """Take the last observations available at each of five pre-fork times."""
  t, u, _ = clock
  if not len(u) or not len(t) or np.any((index < 0) | (index >= len(t))):
    raise ValueError('Missing pre-fork samples')
  if np.any(np.diff(t.time) < 0) or np.any(np.diff(u.ns) <= 0):
    raise ValueError('Unordered motion history')
  when = t.time[index, None] - GRID * LAGS
  j = np.searchsorted(t.time, when, 'right') - 1
  k = np.searchsorted(u.ns, when, 'right') - 1
  ok = (j[:, -1] >= 0) & (k[:, -1] >= 0) & (j[:, 0] == index)
  j, k = j.clip(min=0), k.clip(min=0)
  for stream, times, pos in ((t, t.time, j), (u, u.ns, k)):
    bad = np.cumsum(np.r_[0, ~stream.ok | np.r_[False, np.diff(times) > 35 * MS]])
    ok &= bad[pos[:, 0] + 1] == bad[pos[:, -1]]
    ok &= np.all(when - times[pos] <= 35 * MS, axis=1)
  a = t.actual[j]
  scale = t.factor[index]
  effort = -u.torque[k] * scale[:, None]
  roll, trim = t.roll[index], t.offset[index]
  gap = effort[:, 0] + roll + trim - a[:, 0]
  raw = np.column_stack((a[:, 0], effort[:, 0], roll, trim, gap, a[:, :1] - a[:, 1:], effort[:, :1] - effort[:, 1:]))
  # Sign reversal changes only the sign of the state-dependent prediction.
  x = np.column_stack((raw, raw * abs(raw), raw * t.speed[index, None], raw * abs(gap[:, None])))
  ok &= np.isfinite(x).all(axis=1) & np.isfinite(scale) & (scale > 0)
  return Context(ok, x, scale, effort[:, 0])


def observed(clock, index, prior):
  """Training targets or scoring only. Never call from a simulated controller."""
  t, u, _ = clock
  if not prior.valid.all() or len(index) != len(prior.valid):
    raise ValueError('Invalid motion history')
  edges = t.time[index, None] + np.arange(1, STEPS + 1) * GRID
  j = np.searchsorted(t.time, edges, 'right') - 1
  k = np.searchsorted(u.ns, edges, 'right') - 1
  if len(index) and (edges.max() > t.time[-1] or np.any(j < 0) or np.any(k < 0)):
    raise ValueError('Truncated motion record')
  for stream, times, lookup in ((u, u.ns, k), (t, t.time, j)):
    seed = times.searchsorted(t.time[index], 'right') - 1
    bad = np.cumsum(np.r_[0, ~stream.ok | np.r_[False, np.diff(times) > 35 * MS]])
    if np.any(bad[lookup[:, -1] + 1] != bad[seed]) or np.any(edges - times[lookup] > 35 * MS):
      raise ValueError('Discontinuity in motion record')
  effort = -u.torque[k] * prior.factor[:, None] - prior.initial[:, None]
  target = t.actual[j] - t.actual[index, None]
  if not np.isfinite(effort).all() or not np.isfinite(target).all():
    raise ValueError('Nonfinite response sample')
  return Training(prior.history, effort, target)


def _simplex(matrix, rhs):
  """Exact active-set search over nine lag bins, including the total-gain bound.

  The reduced least-squares objective is strictly convex. The optimum lies
  on a face on which the nonzero components are free, with either a binding
  sum or an inactive cap. Enumerate those small systems without a QP package.
  """
  n = len(rhs)
  best = np.zeros(n)
  minimum = 0.0
  for mask in range(1, 1 << n):
    active = np.flatnonzero(mask & (1 << np.arange(n)))
    sub = matrix[np.ix_(active, active)]
    optimum, direction = np.linalg.solve(sub, np.column_stack((rhs[active], np.ones(len(active))))).T
    if optimum.sum() > MAX_GAIN:
      optimum -= direction * ((optimum.sum() - MAX_GAIN) / direction.sum())
    if np.any(optimum < 0):
      continue
    score = optimum @ (0.5 * sub @ optimum - rhs[active])
    if score < minimum:
      minimum = score
      best.fill(0.0)
      best[active] = optimum
  return best


def fit(training):
  """One joint response across horizons. Use independent reference drives only."""
  x, seq, y = training
  if not len(x) or seq.shape != y.shape or seq.shape != (len(x), STEPS):
    raise ValueError('Expected a nonempty batch of two-second reference windows')
  # A one-step delay is mandatory. Each column contains a lag-bin average
  # including zeros for input changes that precede the fork.
  prefix = np.cumsum(np.column_stack((np.zeros(len(seq)), seq)), axis=1)
  pos = np.maximum(0, TRAIN_AT[:, None] - 1 - EDGES[None, :])
  lag = -np.diff(prefix[:, pos], axis=2) / WIDTHS
  history = (x[:, None, :, None] * DECAY[TRAIN_AT - 1][None, :, None, :]).reshape(len(x) * len(TRAIN_AT), -1)
  scale = np.sqrt(np.mean(history**2, axis=0)).clip(min=1e-7)
  history /= scale
  n = len(WIDTHS)
  target = y[:, TRAIN_AT - 1].ravel()
  samples = np.column_stack((history, lag.reshape(-1, n), target))
  if not np.isfinite(samples).all():
    raise ValueError('Invalid reference data')
  weights = np.ones(len(samples))
  # Fit once and reweight four times to reduce the influence of outliers.
  for _ in range(5):
    gram = (samples.T * weights) @ samples / len(samples)
    lhs = gram[:-1, :-1] + np.diag(np.r_[np.full(len(scale), 0.001), np.full(n, 0.00001)])
    rhs = gram[:-1, -1]
    # Eliminate the unconstrained history coefficients before solving for lag.
    cross = lhs[:-n, -n:]
    memory = np.linalg.solve(lhs[:-n, :-n], np.column_stack((rhs[:-n], cross)))
    kernel = _simplex(lhs[-n:, -n:] - cross.T @ memory[:, 1:], rhs[-n:] - cross.T @ memory[:, 0])
    coeff = memory[:, 0] - memory[:, 1:] @ kernel
    residual = target - samples[:, :-1] @ np.r_[coeff, kernel]
    weights = np.minimum(1.0, 0.06 / np.maximum(1e-12, abs(residual)))
  return Fit((coeff / scale).reshape(-1, DECAY.shape[1]), kernel)


def predict(model, history, effort):
  """Open-loop change from the recorded starting state. Measured targets are not an input."""
  change = (history @ model.memory) @ DECAY.T
  summed = np.cumsum(np.column_stack((np.zeros(len(change)), effort[:, :-1])), axis=1)
  for lo, hi, w in zip(EDGES[:-1], EDGES[1:], model.weights / WIDTHS, strict=True):
    change[:, lo:] += w * summed[:, : STEPS - lo]
    if hi < STEPS:
      change[:, hi:] -= w * summed[:, : STEPS - hi]
  return change


@njit
def update(carry, weights, prefix, g, effort):
  """Advance one arm. The contribution of a just-published effort starts later."""
  prefix[g] = prefix[g - 1] + effort
  delta = carry[g - 1]
  for i, w in enumerate(weights):
    high = g - 1 - EDGES[i]
    if high <= 0:
      break
    low = max(0, g - 1 - EDGES[i + 1])
    delta += w * (prefix[high] - prefix[low]) / WIDTHS[i]
  return delta
