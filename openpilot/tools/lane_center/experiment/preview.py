"""Directional support for the PC lane-centering experiment.

The input is a camera observation and the controller's own delayed output.
The trajectory of the other car, evaluation labels, route identifiers and
simulated friction are deliberately absent from the control interface.
"""

import math
from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time
from openpilot.tools.lane_center.experiment.dynamics import applied, bounded, desired, njit, torque
from openpilot.tools.lane_center.experiment.policy import CURVE, STRAIGHT
from openpilot.tools.lane_center.records import MS, NS


class Design(NamedTuple):
  roads: int = STRAIGHT | CURVE
  deadband: float = 0.10
  persistent: float = 0.13
  straight_min: float = 0.15
  stiffness: float = 3.0
  damping: float = 1.0
  peak: float = 0.06
  ramp: float = 4.8
  stale_gain: float = 1.5
  max_return: float = 0.18
  min_remaining: float = 0.025
  bend_ratio: float = 0.8
  settle: float = 0.75
  settle_ticks: int = 10
  entry_gap: float = 1.0  # Straight, in integer actuator units.
  bend_entry_gap: float = 2.0  # Leave a full loading unit in a sustained bend.
  reserve: float = 0.55
  straight_slack: float = 0.05
  handover: bool = False


BOTH = Design()
HANDOVER = BOTH._replace(handover=True)
UNIT = 409
QUIET = 100 * MS
HISTORY = NS
SLOPE = 450 * MS
REMAINING = (0.75, 0.50, 0.25)  # Straight-line return to centre in 2 s at 0.5, 1.0 and 1.5 s.
RETURN_FRACTION = math.exp(-1.0)  # One time constant of an already decaying displacement.
# Nominal assumptions for the separate admission check. The simulated
# plant's actual gain, time constants and state are never observer inputs.
HEAVY = 0.6
RECOVERY = 3 * 180 * MS


class Agenda(NamedTuple):
  design: Design
  allowed: np.ndarray
  urgent: np.ndarray
  credit: np.ndarray  # Extra distance in metres, one entry per camera frame.
  anchors: np.ndarray  # Optional control-clock history. A trial reads only the entry at its start.


@njit
def wheel_demand(lateral):
  """Estimate wheel demand for a given path acceleration, before banking."""
  return lateral / (0.89354696875033 + 0.0011616830679356145 * np.abs(lateral / 0.89354696875033))


def lookahead(geometry, frames):
  """Estimate demand at three distances using only this image.

  Use time at current speed as the abscissa. Twice the quadratic coefficient
  is signed lateral acceleration, in the same local approximation as road.
  Ill-conditioned or short fits do not grant clearance.
  """
  live = (frames.zone != 0) & (frames.veto == 0) & np.isfinite(frames.speed) & (frames.speed > 0)
  values = np.full((len(frames), 3), np.nan)
  x, left, right = geometry[live, :3].transpose(1, 0, 2).astype(float)
  y = (left + right) * 0.5
  t = x / frames.speed[live, None]
  for j, start in enumerate((0.0, 0.75, 1.5)):
    inside = (t >= start) & (t <= start + 1.0)
    z = t - (start + 0.5)
    rows = np.stack((inside, inside * z, inside * z**2), axis=1)
    gram = rows @ rows.transpose(0, 2, 1)
    rhs = rows @ y[:, :, None]
    good = (inside.sum(axis=1) >= 4) & (np.linalg.det(gram) > 1e-9)
    fit = np.full(len(x), np.nan)
    fit[good] = 2 * np.linalg.solve(gram[good], rhs[good])[:, 2, 0]
    values[live, j] = fit
  return values


def past_mean(ns, error):
  """Signed trailing mean in a one-second camera window, including the current frame."""
  first = ns.searchsorted(ns - HISTORY)
  finite = np.isfinite(error)
  total = np.r_[0.0, np.cumsum(np.where(finite, error, 0.0))]
  missing = np.r_[0, (~finite).cumsum()]
  mean = (total[1:] - total[first]) / (np.arange(len(ns)) + 1 - first)
  valid = (missing[1:] == missing[first]) & (ns - ns[0] >= HISTORY)
  return np.where(valid, mean, np.nan)


@njit
def bend_exit_at(error, future, zone, near, far, deadband):
  """One current image. Used by both recorded and generated observations."""
  if zone != CURVE or not abs(far) < abs(near):
    return False
  side = np.sign(error)
  for k in range(2, len(future) - 1):
    if side * future[k] <= deadband < side * future[k + 1]:
      return True
  return False


@njit
def _exit_rows(frames, ahead, deadband):
  mask = np.empty(len(frames), dtype=np.bool_)
  for i, f in enumerate(frames):
    mask[i] = bend_exit_at(f.error, f.future, f.zone, ahead[i, 0], ahead[i, 2], deadband)
  return mask


def bend_exit_mask(frames, ahead, deadband):
  """Veto only a flattening bend whose plan leaves the return band again.

  Compare consecutive *distances in this one image*. A closer point at
  or across the boundary followed by a point outside on the original
  side qualifies. Do not infer that the car will actually follow it.
  """
  if ahead.shape != (len(frames), 3) or not (math.isfinite(deadband) and deadband >= 0):
    raise ValueError('Expected three bend estimates and a nonnegative deadband')
  return _exit_rows(frames, ahead, deadband)


def agenda(clock, ahead, design=BOTH, urgent=None, *, credit=None, anchor_history=False, bend_exit=False):
  """Precompute conditions that depend only on this or earlier observations.

  A later score or a simulation of the comparison arm must never be used
  to select a tick. Position, closing speed and available effort are
  checked again on the perturbed trajectory before a request is issued.
  """
  t, f = clock.ticks, clock.plans
  if ahead.shape != (len(f), 3) or not len(f) or np.any(np.diff(f.ns) <= 0):
    raise ValueError('Expected three current-image estimates per ordered camera frame')
  if urgent is None:
    urgent = np.zeros(len(f), dtype=bool)
  if urgent.dtype != np.bool_ or urgent.shape != (len(f),):
    raise ValueError('Expected one critical-withdrawal flag per frame')
  if credit is None:
    credit = np.zeros(len(f))
  elif credit.shape != (len(f),) or not np.isfinite(credit).all() or np.any(credit < 0.0):
    raise ValueError('Expected one nonnegative finite forecast credit per frame')
  i = t.frame
  valid = (i >= 0) & (i < len(f))
  i = i.clip(0, len(f) - 1)
  first = f.ns.searchsorted(f.ns - int(design.settle * NS))
  changes = np.cumsum(np.r_[False, np.diff(f.zone) != 0])
  stable = (changes == changes[first]) & (f.ns - f.ns[0] >= HISTORY)

  # A smaller hand disturbance can precede an explicit override. This
  # short quiet period only supplements the longer stock exclusion.
  hand = t.time[t.contact | (abs(t.driver) >= 50.0)]
  calm = np.ones(len(t), bool)
  if len(hand):
    last = hand.searchsorted(t.time, 'right') - 1
    calm = (last < 0) | (t.time - hand[last] > QUIET)

  # The bend may be flattening faster than the vehicle can unwind.
  # Compare the near and far fits from this image, never a later image.
  near, far = ahead[:, 0], ahead[:, 2]
  still_bending = (f.zone != CURVE) | (np.sign(near) * far >= design.bend_ratio * abs(near))
  last_exit = np.maximum.accumulate(np.where(still_bending, 0, f.ns))
  sustained = np.sign(f.error) * past_mean(f.ns, f.error) >= design.persistent
  # A single threshold crossing on a straight can be a brief outlier
  # even when the one-second mean is high. Confirm it on two images.
  previous = np.r_[np.nan, f.error[:-1]]
  sustained &= (f.zone != STRAIGHT) | ((abs(f.error) > design.straight_min) & (np.sign(f.error) * previous > design.straight_min))
  # In a bend avoid a second contribution when the 1.5 s forecast
  # already decays quickly. Use three successive forecasts from the
  # same side; reacting to a single low forecast chops up a pulse.
  excess = np.sign(f.error) * f.future[:, 2] - RETURN_FRACTION * abs(f.error)
  recent = np.full(len(f), np.nan)
  recent[2:] = excess[2:] + excess[1:-1] + excess[:-2]
  sustained &= (f.zone != CURVE) | (np.isfinite(recent) & (recent >= 0.0))
  # Compare the remaining miss with a two-second constant-speed return.
  # On straights allow a five percent band (1 cm for 20 cm error).
  # A bend retains the full threshold. All points are in this image.
  band = np.where(f.zone == STRAIGHT, design.straight_slack, 0.0)
  for k, fraction in enumerate(REMAINING):
    sustained &= np.sign(f.error) * f.future[:, k] >= (fraction - band) * abs(f.error)
  sustained &= still_bending & (f.ns - last_exit >= QUIET)

  # In bends a return can continue across the centre after 1.5 seconds.
  # Reject that second crossing if at least two of the last three images
  # predict it at 2, 2.5 or 3 seconds. Never inspect a later image.
  crosses = (np.sign(f.error[:, None]) * f.future[:, 3:] <= 0.0).any(axis=1)
  votes = np.cumsum(crosses)
  votes[3:] -= votes[:-3].copy()
  sustained &= (f.zone != CURVE) | (votes < 2)
  if bend_exit:
    sustained &= ~bend_exit_mask(f, ahead, design.deadband)

  good = (f.veto == 0) & ~urgent & ((f.zone & design.roads) != 0) & (abs(f.error) > design.deadband)
  good &= np.isfinite(f.velocity) & np.isfinite(f.road) & np.isfinite(f.future).all(axis=1)
  projected = np.sign(f.error) * f.future[:, 2]
  good &= (projected >= design.min_remaining) & (abs(f.error) - projected <= design.max_return)

  ok = valid & t.ok & ~t.inhibit & calm & stable[i] & sustained[i] & f.cruising[i] & (i >= 2)
  ok &= (t.speed >= 60 / 3.6) & (abs(t.nominal * t.speed**2 - t.roll) <= design.reserve)
  margin = np.where(f.zone[i] == STRAIGHT, 0.025, 0.05)
  ok &= np.max(abs(ahead[i] - t.roll[:, None]), axis=1) <= design.reserve - margin
  # The first comparison uses path acceleration. A second comparison
  # reserves the whole pulse in the wheel frame, including the same
  # geometric margin. The two differ on banked roads.
  ok &= np.max(abs(wheel_demand(ahead[i]) - t.roll[:, None]), axis=1) + design.peak <= design.reserve - margin
  for lag in (0, 1, 2):
    j = np.maximum(0, i - lag)
    ok &= good[j] & (f.zone[j] == f.zone[i]) & (f.error[j] * f.error[i] > 0)
    ok &= abs(f.road[j] - t.roll) <= design.reserve
  return Agenda(design, ok, urgent, credit, recorded_anchors(clock) if anchor_history else np.empty(0))


@njit
def demand(design, frame, error, velocity, credit=0.0):
  """Return a signed additional lateral acceleration in m/s²."""
  if frame.veto or not (frame.zone & design.roads) or not frame.cruising:
    return 0.0
  if not (2.6 <= frame.width <= 4.2 and 60 / 3.6 <= frame.speed <= 160 / 3.6):
    return 0.0
  side = 1.0 if error > 0.0 else -1.0
  distance = abs(error)
  if not (design.deadband < distance < 0.36 and side * frame.error > 0.0 and frame.width / 2 - 0.99 - distance > 0.20):
    return 0.0
  forecast = side * frame.future[2]  # 1.5 seconds in this image
  if not (math.isfinite(velocity) and math.isfinite(forecast) and math.isfinite(frame.load) and math.isfinite(frame.predicted)):
    return 0.0
  if distance - forecast < 0.05 or forecast < design.min_remaining:
    return 0.0
  # Compare position with what the plan one second ago expected by now.
  # Both a missed return and a residual left in the new plan are needed.
  deficit = max(0.0, distance - side * frame.predicted)
  room = min(distance - design.deadband, forecast - 0.02, design.stale_gain * deficit)
  # Dampen a return already under way. Never accelerate away from centre.
  effort = design.stiffness * room + design.damping * min(0.0, side * velocity)
  # A forecast can reinforce a missed return only if the original controller
  # requests one on its own. Never change the deadband, damping or peak.
  if credit > 0.0 and deficit > 0.0 and effort > 0.0:
    adjusted = design.stale_gain * (deficit + min(deficit, credit))
    revised = min(distance - design.deadband, forecast - 0.02, adjusted)
    effort += min(effort, design.stiffness * (revised - room))
  return -side * bounded(effort, 0.0, design.peak) * bounded((0.8 - abs(frame.load)) / 0.2, 0.0, 1.0)


@njit
def observation(plans, index, t0, lateral, step):
  """Update camera error and its backward difference at image capture time."""
  frame = plans[index]
  previous = index
  while previous and plans[previous].ns > frame.ns - SLOPE:
    previous -= 1
  # The recorded finite difference is over publications. Perturb its two
  # positions at image time, retaining the recorded interval and frame IDs.
  now = max(0, (frame_time.stamp(frame) - t0) // step)
  then = max(0, (frame_time.stamp(plans[previous]) - t0) // step)
  error = frame.error + lateral[now]
  prior = plans[previous].error + lateral[then]
  elapsed = max(1, frame.ns - plans[previous].ns)
  velocity = frame.velocity + (lateral[now] - lateral[then]) * NS / elapsed
  recovering = math.copysign(1.0, error) * (prior - error) >= 0.05
  requested = abs(error) - math.copysign(1.0, error) * frame.future[2] >= 0.05
  return error, velocity, requested and not recovering


class Memory(NamedTuple):
  goal: float = 0.0
  amount: float = 0.0


@njit
def propose(design, memory, tick, frame, new, permitted, error, velocity, measured, sensed, credit=0.0):
  """Refresh the objective at the camera rate and ramp it on the control clock."""
  request, amount = memory
  stop = not permitted or tick.inhibit or tick.contact or abs(sensed) >= 0.8 or abs(measured - tick.roll) > design.reserve
  stop = stop or tick.waiting or frame.veto != 0 or not (math.isfinite(measured) and math.isfinite(sensed))
  if stop:
    return Memory(0.0, 0.0), True
  if new:
    request = demand(design, frame, error, velocity, credit)
  if request * amount <= 0.0:
    amount = 0.0
  step = 0.01 * design.ramp
  amount = bounded(request, amount - step, amount + step)
  for acceleration in (tick.nominal * tick.speed**2, measured):
    load = acceleration - tick.roll
    amount = bounded(amount, -max(0.0, design.reserve + load), max(0.0, design.reserve - load))
  return Memory(request, amount), False


class Trace(NamedTuple):
  neutral: np.ndarray  # candidate's own calculated request before support
  addition: np.ndarray  # actual request difference including any release
  estimated: np.ndarray  # incremental wheel acceleration
  constrained: np.ndarray
  held: np.ndarray  # additional, conservative integral holds
  normal: np.ndarray  # estimated applied samples without support


@njit
def trace(n, count, seed):
  normal = np.empty(count)
  normal[0] = seed
  return Trace(np.empty(n), np.empty(n), np.empty(n), np.zeros(n, np.bool_), np.zeros(n, np.bool_), normal)


@njit
def receive(log, out, src, driver, received, previous, issued):
  """Estimate the portion of an observed output due to the support.

  Only commands already delivered to the actuator are consumed here. In
  particular the reference arm of the benchmark is not an observer input.
  Anchor to the observation whenever both quantized paths are aligned.
  """
  if src < 0 or (abs(log.normal[out - 1] - previous) < 1e-9 and abs(log.neutral[src] - issued) < 1e-9):
    log.normal[out] = received
  else:
    value, _ = applied(log.neutral[src], round(log.normal[out - 1] * UNIT), driver)
    log.normal[out] = value / UNIT


class Response(NamedTuple):
  beta: float
  scale: float
  force: float
  identified: bool


# Nominal 10 ms discretization of the two time constants in dynamics.rack.
# This is an offline development prior, not an estimate from a road test.
NOMINAL = Response(0.035 / 0.045, 0.01**2 / (0.045 * 0.18), 0.01**2 / (0.045 * 0.18), False)


class Observer(NamedTuple):
  moments: np.ndarray
  response: Response
  change: float
  samples: int
  settled: int


@njit
def observer():
  return Observer(np.zeros(11), NOMINAL, 0.0, 0, 0)


@njit
def prior_recovery(ticks, start):
  """Carry a recent heavy load into a fork, using only pre-fork samples."""
  now = prior = ticks[start].time
  for j in range(start - 1, -1, -1):
    tick = ticks[j]
    if not 0 < prior - tick.time <= 35 * MS:
      return prior + RECOVERY
    if tick.time <= now - RECOVERY:
      return 0
    if not tick.ok or not abs(tick.actual - tick.roll) <= HEAVY:
      return tick.time + RECOVERY
    prior = tick.time
  return prior + RECOVERY


@njit
def recovery_deadline(until, now, observed, bank):
  """Allow three nominal response times after a high or unknown load."""
  return until if abs(observed - bank) <= HEAVY else now + RECOVERY


@njit
def static_anchor(anchor, fresh, previous, current, delivered, factor, bank, offset):
  """Keep a possible stuck position until the applied effort rules it out.

  An unknown initial rate or a nearly stationary 10 ms observation can
  start this hypothesis. While unloading, a small delivered command need
  not have moved the wheel. A change in the measured angle alone cannot
  distinguish motion from a sensor disturbance. This veto can only
  withhold additional support; it never supplies a steering request.
  """
  if not math.isfinite(anchor):
    if not (fresh or abs(current - previous) < 0.04 * 0.01):
      return np.nan
    anchor = previous
  load = anchor - bank
  effort = -delivered - (load - offset) / factor
  if abs(load) > HEAVY and effort * load < 0.0 and abs(effort) <= 0.28:
    return anchor
  return np.nan


@njit
def recorded_anchors(clock):
  """Possible stationary positions after each observation of the unmodified drive.

  Each entry uses the current measurement and the output seen at the preceding
  control event. An interrupted history must start with a fresh observation.
  """
  ticks, outputs, plans = clock
  result = np.full(len(ticks), np.nan)
  fresh = True
  have_previous = False
  for i in range(len(ticks)):
    tick = ticks[i]
    if not tick.ok or not (0 <= tick.frame < len(plans) and 0 <= tick.output < len(outputs)):
      fresh = True
      have_previous = False
      continue
    if have_previous:
      old = ticks[i - 1]
      result[i] = static_anchor(result[i - 1], fresh, old.actual, tick.actual, outputs[old.output].torque, old.factor, old.roll, old.offset)
      fresh = False
    have_previous = True
  return result


@njit
def identify(sums, response, change, previous, output, offset, load):
  """Fit the local response of the candidate using preceding samples.

  The increments obey d[k+1] = beta*d[k] + scale*(bank + trim - a[k]) + force*u[k].
  The signed input u includes the nominal torque factor. Neither the actual
  plant parameters nor the reference vehicle's motion are inputs. Short
  synthetic trials can excite this model. Coarse real signals may never do so.
  """
  # Leave a margin before the discontinuous friction branch. Restart the
  # fit but retain the last estimate when propagating a prior displacement.
  if not (abs(load) <= 0.56 and math.isfinite(change) and math.isfinite(previous) and math.isfinite(output) and math.isfinite(offset)):
    sums[:] = 0.0
    return response
  # Six distinct entries of X'X, followed by X'y, y'y, and sample count.
  x, y, z = previous, offset, output
  sums[0] += x * x
  sums[1] += x * y
  sums[2] += x * z
  sums[3] += y * y
  sums[4] += y * z
  sums[5] += z * z
  sums[6] += x * change
  sums[7] += y * change
  sums[8] += z * change
  sums[9] += change * change
  sums[10] += 1.0
  if sums[10] < 8.0:
    return response

  # Symmetric 3 x 3 solve. Reject near-collinear predictors rather than
  # regularizing them toward an arbitrary response on a flat section.
  a, b, c, d, e, f, g, h, i = sums[:9]
  r0, r1, r2 = d * f - e * e, c * e - b * f, b * e - c * d
  det = a * r0 + b * r1 + c * r2
  if not det > max(1.0e-24, a * d * f * 1.0e-9):
    return response
  r3, r4, r5 = a * f - c * c, b * c - a * e, a * d - b * b
  beta = (r0 * g + r1 * h + r2 * i) / det
  scale = (r1 * g + r3 * h + r4 * i) / det
  force = (r2 * g + r4 * h + r5 * i) / det
  # Bound the coefficients and residual energy. A few data points alone
  # do not qualify as a transfer model simply because the solve succeeded.
  if not (0.50 <= beta <= 0.95 and 0.003 <= scale <= 0.04 and 0.8 * scale <= force <= 1.2 * scale):
    return response
  sse = sums[9] - beta * g - scale * h - force * i
  if not abs(sse) <= 0.005 * sums[9]:
    return response
  return Response(beta, scale, force, True)


@njit
def measure(state, design, before, current, output, factor, bank, trim):
  """Observe one completed movement before choosing a new action."""
  change = current - before
  response = state.response
  if state.samples:
    response = identify(state.moments, response, change, state.change, -output * factor, bank + trim - before, before - bank)
  settled = state.settled + 1 if abs(current - bank) <= design.reserve else 0
  return Observer(state.moments, response, change, state.samples + 1, settled)


@njit
def observe_change(acceleration, rate, difference, factor, response):
  """Propagate just the estimated contribution of prior delivered effort."""
  rate = response.beta * rate - response.scale * acceleration - response.force * difference * factor
  acceleration += rate
  if abs(acceleration) < 1.0e-8 and abs(rate) < 1.0e-10:
    return 0.0, 0.0
  return bounded(acceleration, -0.30, 0.30), rate


@njit
def allocate(tick, base, move, previous, sensed, predicted, outstanding, held, urgent, entry_gap, withdrawal):
  """Allocate a feasible feed-forward term upstream of the unchanged actuator.

  Use the physically different loading and unloading rates. A driver
  contact stops new proposals. During critical withdrawal only a strictly
  smaller residual in the previous direction is permitted. The actuator
  still enforces its own independent rate and driver bounds.
  """
  urgent = tick.contact or urgent
  if urgent:
    # Aim directly at the unassisted request. Any residual below is
    # from the reachable interval, never from following the lane plan.
    move = 0.0
  if abs(previous) < 1.0e-8 and (urgent or (move == 0.0 and not outstanding)):
    return base, False
  # The previous issued requests may still be in flight. Compute both
  # endpoints using the observed driver torque, never a future output.
  lo, _ = applied(-1.0, predicted, tick.driver)
  hi, _ = applied(1.0, predicted, tick.driver)
  low, high = max(lo - 0.45, -UNIT), min(hi + 0.45, UNIT)
  # An untagged request can be skipped or delivered twice. For new motion
  # reserve the intersection reachable from both queues. If the primary
  # already holds its integral, keep that hold and unload against the
  # pending queue. Neither case alters the actual actuator limits.
  old = round(sensed * UNIT)
  earlier_lo, _ = applied(-1.0, old, tick.driver)
  earlier_hi, _ = applied(1.0, old, tick.driver)
  if not held:
    low = max(low, earlier_lo - 0.45)
    high = min(high, earlier_hi + 0.45)
    low, high = max(low, sensed * UNIT - 4.0), min(high, sensed * UNIT + 4.0)
  # Reserve some unloading capacity from the very first tick of
  # a planned release. Waiting for driver contact can strand a
  # contribution behind several requests that have not arrived yet.
  if urgent or (abs(previous) > 1.0e-9 and move * previous <= previous * previous):
    if previous > 0.0 and withdrawal[0] < high:
      low = max(low, withdrawal[0])
    if previous < 0.0 and withdrawal[1] > low:
      high = min(high, withdrawal[1])
  if low >= high:
    return base, True
  nominal = base * UNIT
  intended = nominal + move
  request = bounded(intended, low, high)
  starting = abs(previous) < 1e-8 and not outstanding
  # A short pulse during a large primary transient can persist long
  # after the camera revokes it. Wait until the primary has caught up.
  if starting and abs(nominal - sensed * UNIT) > entry_gap:
    return base, True
  if urgent:
    remaining = request - nominal
    if remaining * previous <= 0.0 or abs(remaining) > max(0.0, abs(previous) - 0.01):
      return base, abs(remaining) > 0.0
  if abs(request - nominal) < 1e-8 or (starting and not min(nominal, intended) <= request <= max(nominal, intended)):
    return base, abs(intended - nominal) > 1e-8
  return request / UNIT, abs(request - intended) > 1e-8


@njit
def resolve(tick, previous, plan, measured, integral, freeze, held, estimate):
  """Track the estimated response while retaining actual motion feedback.

  The incremental reference avoids having the proportional and integral
  terms fight the planned motion. Remove its feed-forward contribution
  exactly once before allocating the additional request. Neither native
  curvature constraints nor the integral freeze can be disabled here.
  """
  ordinary, clipped = desired(tick, previous, 0.0)
  plan, _ = desired(tick, plan, 0.0)
  goal = plan + estimate / tick.speed**2
  if abs(goal - ordinary) > 1e-13:
    alpha = 1.0 - math.exp(-0.1)
    source = (goal - previous) / alpha + previous - tick.nominal
    ordinary, clipped = desired(tick, previous, source)
  request, nxt = torque(tick, ordinary, measured, integral, freeze or held)
  neutral = bounded(request + (ordinary - plan) * tick.speed**2 / tick.factor, -1.0, 1.0)
  return plan, ordinary, clipped, neutral, nxt


@njit
def can_release(neutral, sensed, driver, sent, first, row):
  """Is the current primary request reachable after every prefix of the known queue?

  This is a check on the current tick only. It assumes the measured driver
  input for each pending step and cannot cancel a request already in flight.
  Check the integer limits and the integral-hold margin independently.
  """
  target = neutral * UNIT
  position = round(sensed * UNIT)
  for i in range(first, row + 1):
    low, _ = applied(-1.0, position, driver)
    high, _ = applied(1.0, position, driver)
    if not (low - 0.45 <= target <= high + 0.45 and abs(target - position) <= 4.0):
      return False
    if i < row:
      position, _ = applied(sent[i], position, driver)
  return True


@njit
def issue(tick, row, first, sent, sensed, base_sensed, log, change, urgent, design, zone=STRAIGHT):
  """Project the current proposal using the candidate's pending queue."""
  outstanding = abs(sensed - base_sensed) > 1e-9
  predicted = round(sensed * UNIT)
  target_low, target_high = -float(UNIT), float(UNIT)
  for s in range(first, row):
    outstanding = outstanding or abs(sent[s] - log.neutral[s]) > 1e-9
    predicted, _ = applied(sent[s], predicted, tick.driver)
    # Each possible delayed acknowledgement carries both a driver/rate
    # constraint and a four-unit integral-hold margin. Leave a quarter
    # loading step per in-flight update for a moving primary demand.
    low, _ = applied(-1.0, predicted, tick.driver)
    high, _ = applied(1.0, predicted, tick.driver)
    margin = 0.75 * (s - first + 1)
    target_low = max(target_low, max(low - 0.45, predicted - 4.0) + margin)
    target_high = min(target_high, min(high + 0.45, predicted + 4.0) - margin)
  previous = log.addition[row - 1] * UNIT if row else 0.0
  held = abs(log.neutral[row] - base_sensed) > 0.01
  move = -change * tick.speed**2 / tick.factor * UNIT
  # Budget the contribution in quantized units. Every request still
  # awaiting acknowledgement consumes two 3-unit slew allowances, one
  # in each direction. With four pending sends no new effort is admitted.
  pending = row - first
  budget = 3.0 * max(0, 7 - 2 * pending)
  move = bounded(move, -budget, budget)
  entry_gap = design.bend_entry_gap if zone == CURVE else design.entry_gap
  request, constrained = allocate(tick, log.neutral[row], move, previous, sensed, predicted, outstanding, held, urgent, entry_gap, (target_low, target_high))
  # A moving primary can overtake a small pulse while a request is in
  # flight. Projecting the pulse into a disjoint interval would then
  # push in the opposite direction. Withdraw instead. The native
  # actuator still applies its own limits to this neutral request.
  direction = move
  if abs(direction) < 1.0e-8:
    direction = previous
  if abs(direction) < 1.0e-8:
    direction = sensed - base_sensed
  if abs(direction) < 1.0e-8 and row > first:
    direction = sent[first] - log.neutral[first]
  if (request - log.neutral[row]) * direction < 0.0:
    request = log.neutral[row]
    constrained = True
  # During driver contact the moving-target buffer in allocate() can
  # retain some opposing effort even though the unassisted request is
  # reachable now. The experimental release can only remove that remainder.
  if design.handover and tick.contact and previous * tick.driver < 0.0 and (request - log.neutral[row]) * tick.driver < 0.0:
    if can_release(log.neutral[row], sensed, tick.driver, sent, first, row):
      request = log.neutral[row]
      constrained = False
  log.constrained[row] = constrained
  log.addition[row] = request - log.neutral[row]
  return request, held
