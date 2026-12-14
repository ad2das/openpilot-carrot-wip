"""Offline Palisade response model used only for paired short-range tests.

Integer output units reproduce quantization and the stock slew constraints.
The two rack friction cases and the path conversion are held fixed across
arms. No vehicle port, device parameters, bus messages or settings are used.
"""

import math

import numpy as np

try:
  from numba import njit
except ImportError:

  def njit(fn):
    return fn


@njit
def bounded(x, lo, hi):
  return min(hi, max(lo, x))


@njit
def desired(tick, previous, additional):
  alpha = 1.0 - math.exp(-0.01 / 0.1)
  raw = alpha * (tick.nominal + additional) + (1.0 - alpha) * previous
  stepped = bounded(raw, previous - tick.inc, previous + tick.inc)
  value = bounded(stepped, tick.low, tick.high)
  return value, abs(value - raw) > 1e-12


@njit
def torque(tick, curvature, measured, integral, freeze):
  """Stock linear torque branch at 100 Hz with the prior limiter flag."""
  target = curvature * tick.speed**2
  error = target - measured
  proportional = error * tick.mult / tick.factor
  ff = (target - tick.roll) / tick.factor + bounded(error / 0.30, -1.0, 1.0) * tick.friction
  if not (freeze or tick.pressed or tick.speed < 5.0):
    no_i = bounded(proportional + ff, -1.0, 1.0)
    integral = bounded(integral + 0.10 * proportional * 0.01, -1.0 - no_i, 1.0 - no_i)
  return -bounded(proportional + integral + ff, -1.0, 1.0), integral


@njit
def applied(request, previous, driver):
  """Scalar version of the Palisade driver-torque and rate lookup for PC replay."""
  lo = min(0.0, max(-409.0, -409.0 + 2.0 * (driver - 50.0)))
  hi = max(0.0, min(409.0, 409.0 + 2.0 * (driver + 50.0)))
  wanted = round(request * 409)
  value = bounded(wanted, lo, hi)
  if previous > 0:
    result = round(bounded(value, max(previous - 7, -3), previous + 3))
  else:
    result = round(bounded(value, previous - 3, min(previous + 7, 3)))
  return result, result != wanted


@njit
def rack(actual, rate, output, roll, factor, offset, ratio, lag=1.0):
  """Frozen development model. The unloading friction ratio is a sensitivity."""
  acceleration = actual - roll
  net = -output - (acceleration - offset) / factor
  mu = 0.28 if abs(acceleration) > 0.6 and net * acceleration < 0.0 else 0.0
  if abs(rate) < 0.04 and abs(net) <= mu:
    return acceleration + roll, 0.0
  kinetic = mu * ratio
  friction = kinetic + (mu - kinetic) * math.exp(-((abs(rate) / 0.30) ** 2))
  drive = net - math.copysign(friction, rate if abs(rate) >= 0.04 else net)
  target = drive * factor / (0.18 * lag)
  nxt = rate + 0.01 / (0.035 * lag + 0.01) * (target - rate)
  if rate * nxt < 0.0 and abs(net) <= mu:
    nxt = 0.0
  return acceleration + 0.01 * nxt + roll, nxt


@njit
def centered_acceleration(actual):
  """Odd part of the fit. Avoid adding and subtracting the intercept in mirrored simulations."""
  return 0.89354696875033 * actual + 0.0011616830679356145 * actual * np.abs(actual)


@njit
def path_acceleration(actual):
  # Calibrated steering-angle to inertial acceleration mapping from the
  # earlier development cohort. No fit uses evaluation-window outcomes.
  return centered_acceleration(actual) + 0.0074382796609604685
