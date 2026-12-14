"""Short paired trials on native plan, control and applied-output clocks.

Only the plant has a fixed 10 ms grid. Each arm starts with the same recorded
motion, integral, preceding output and controller state. The measured lateral
position is never integrated into either torque loop. It enters the extra
controller once per received plan. The paired change in pose feeds back into
that observation at its camera time. The vision model itself is not re-run.
"""

from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment import frame_time, motion, preview
from openpilot.tools.lane_center.experiment.dynamics import applied, desired, njit, path_acceleration, rack, torque
from openpilot.tools.lane_center.experiment.policy import HERMITE, RESERVE, SMOOTH, STOCK, TRACK, State, advance
from openpilot.tools.lane_center.records import MS

STEP = 10 * MS


class Condition(NamedTuple):
  friction_ratio: float
  zero_driver: bool


CONDITIONS = (Condition(1.0, False), Condition(1.0, True), Condition(0.65, False), Condition(0.65, True))


class Plant(NamedTuple):
  """Test assumptions shared by the two simulated vehicles, hidden from the controller."""

  gain: float = 1.0
  lag: float = 1.0
  measured_noise: bool = False
  fixed_observer: bool = False


DEFAULT_PLANT = Plant()


class Trial(NamedTuple):
  # Per 10 ms plant step. The two columns are current behaviour and candidate.
  offset: np.ndarray
  # Differential pose, independent of the IMU diagnostic reference.
  lateral: np.ndarray
  heading: np.ndarray
  actual: np.ndarray
  # Per control event.
  delta: np.ndarray
  target: np.ndarray
  requests: np.ndarray
  integral: np.ndarray
  limited: np.ndarray
  freeze_next: np.ndarray
  blocked: np.ndarray
  withheld: np.ndarray
  # Per native output publication, including common seed.
  outputs: np.ndarray
  clipped: np.ndarray
  first_output: int


@njit
def trial(timeline, start, steps, condition, policy, log_target=False, conditioned=False, intervention_steps=-1):
  return _simulate(timeline, start, steps, condition, policy, log_target, conditioned, intervention_steps, None, DEFAULT_PLANT)[0]


@njit
def _check_schedule(timeline, schedule):
  if len(schedule.allowed) != len(timeline.ticks) or len(schedule.urgent) != len(timeline.plans) or len(schedule.credit) != len(timeline.plans):
    raise ValueError('Mismatched control timeline')
  if len(schedule.anchors) and len(schedule.anchors) != len(timeline.ticks):
    raise ValueError('Mismatched anchor history')


@njit
def preview_trial(timeline, start, steps, condition, schedule, intervention_steps=-1, plant=DEFAULT_PLANT):
  """The standard paired plant with the preview controller in the second arm."""
  _check_schedule(timeline, schedule)
  if not (0.8 <= plant.gain <= 1.2 and 0.5 <= plant.lag <= 1.5):
    raise ValueError('Invalid response assumptions')
  return _simulate(timeline, start, steps, condition, STOCK, False, False, intervention_steps, schedule, plant)


@njit
def motion_trial(timeline, start, schedule, response, recorded_disturbance):
  """Two-second sensitivity with a common pre-fork state and separate delivery histories."""
  if len(response.carry) != motion.STEPS or len(response.weights) != len(motion.WIDTHS):
    raise ValueError('Motion horizon mismatch')
  if not np.isfinite(response.carry).all() or not np.isfinite(response.weights).all():
    raise ValueError('Invalid motion parameters')
  if np.any(response.weights < 0) or response.weights.sum() > motion.MAX_GAIN + 1e-10:
    raise ValueError('Invalid response weights')
  _check_schedule(timeline, schedule)
  plant = Plant(1.0, 1.0, recorded_disturbance, False)
  return _simulate(timeline, start, motion.STEPS, CONDITIONS[0], STOCK, False, False, -1, schedule, plant, response)


@njit
def _simulate(timeline, start, steps, condition, policy, log_target, conditioned, intervention_steps, schedule, plant, fitted=None):
  """Interleave events. log_target and conditioned are stock diagnostics only.

  A finite intervention_steps removes only the proposed input after a pulse.
  It keeps the two motion, controller and limit histories alive to audit tails.
  """
  ticks, published, plans = timeline
  if start < 1 or start >= len(ticks) or steps < 1 or (policy.parts and (conditioned or log_target)):
    raise ValueError('Invalid initial state or diagnostic mode')
  t0 = ticks[start].time
  end = t0 + steps * STEP
  # Bound each search to this short interval. np.searchsorted on the
  # strided record fields can copy an entire drive for every trial.
  stop = start
  while stop < len(ticks) and ticks[stop].time < end:
    stop += 1
  k0 = ticks[start].output
  if not ticks[start - 1].ok or not ticks[start].ok or k0 < 0 or k0 >= len(published) or published[k0].ns > t0:
    raise ValueError('Invalid fork')
  while k0 + 1 < len(published) and published[k0 + 1].ns <= t0:
    k0 += 1
  k1 = k0 + 1
  while k1 < len(published) and published[k1].ns < end:
    k1 += 1
  if k1 >= len(published) or stop >= len(ticks) or stop <= start or k1 <= k0 + 1 or not published[k0].ok:
    raise ValueError('Truncated interval')
  n = stop - start
  dy, rate, actual = np.zeros((3, steps + 1, 2))
  lateral, heading = np.zeros((2, steps + 1))
  delta = np.zeros(n)
  blocked = np.zeros(n, dtype=np.bool_)
  withheld = np.zeros(n, dtype=np.bool_)
  target, requests, integral = np.empty((3, n, 2))
  limited = np.zeros((n, 2), dtype=np.bool_)
  freeze_next = np.zeros((n, 2), dtype=np.bool_)
  outputs = np.empty((k1 - k0, 2))
  clipped = np.zeros((k1 - k0, 2), dtype=np.bool_)
  outputs[0, :] = published[k0].torque
  accel = np.full(2, ticks[start].actual)
  velocity = np.zeros(2)
  prior_k = np.full(2, ticks[start - 1].desired)
  accumulator = np.full(2, ticks[start - 1].integral)
  freeze = np.full(2, ticks[start].limited)
  state = State(0, 0, 0, 0.0)
  evidence = None
  if schedule is not None:
    evidence = preview.trace(n, k1 - k0, published[k0].torque)
    anchor = np.nan
    # The fixed grid and the control clock can see different samples. Keep
    # both vetoes. The optional history ends at the shared initial measurement.
    control_anchor = schedule.anchors[start] if len(schedule.anchors) else np.nan
    last_measured = last_sensed = 0.0
    recovery = preview.prior_recovery(ticks, start)
    estimate, slope = 0.0, 0.0
    dynamics = preview.observer()
    nominal = ticks[start - 1].desired
    held = ticks[start].limited
    movement = preview.Memory(0.0, 0.0)
  change = 0.0
  quiet_from = t0
  last = -1
  g, j, k = 0, start, k0 + 1
  actual[0, :] = accel
  recorded_wheel, recorded_rate = ticks[start].actual, 0.0
  prefix = np.zeros((3, steps + 1)) if fitted is not None else None
  while g < steps or j < stop or k < k1:
    nxt_ctrl = ticks[j].time if j < stop else end + STEP
    nxt_out = published[k].ns if k < k1 else end + STEP
    nxt_grid = t0 + (g + 1) * STEP if g < steps else end + STEP

    if k < k1 and nxt_out <= min(nxt_grid, nxt_ctrl):
      item = published[k]
      src = item.request
      if not item.ok or src < 0 or src >= j:
        raise ValueError('Invalid or noncausal applied request')
      for arm in range(2):
        if src < start:
          # Request already in flight at the fork. Preserve the original output.
          outputs[k - k0, arm] = item.torque
        else:
          driver = 0.0 if condition.zero_driver else item.driver
          prev = round(outputs[k - 1 - k0, arm] * 409)
          u, clip = applied(requests[src - start, arm], prev, driver)
          outputs[k - k0, arm] = u / 409
          clipped[k - k0, arm] = clip
      if schedule is not None:
        sent = requests[src - start, 1] if src >= start else 0.0
        preview.receive(evidence, k - k0, src - start, item.driver, outputs[k - k0, 1], outputs[k - k0 - 1, 1], sent)
      k += 1
    elif g < steps and nxt_grid <= nxt_ctrl:
      g += 1
      tick = ticks[j - 1]
      factor = tick.factor * plant.gain
      # A third, independent copy follows only past recorded deliveries.
      # Add the same measurement disturbance to both feedback signals.
      # Never use it as physical motion or a label in the pose comparison.
      if plant.measured_noise:
        if fitted is None:
          recorded_wheel, recorded_rate = rack(
            recorded_wheel, recorded_rate, published[k - 1].torque, tick.roll, factor, tick.offset, condition.friction_ratio, plant.lag
          )
        else:
          reference = (published[k0].torque - published[k - 1].torque) * ticks[start].factor
          recorded_wheel = ticks[start].actual + motion.update(fitted.carry, fitted.weights, prefix[2], g, reference)
      for arm in range(2):
        if fitted is None:
          accel[arm], velocity[arm] = rack(
            accel[arm], velocity[arm], outputs[k - k0 - 1, arm], tick.roll, factor, tick.offset, condition.friction_ratio, plant.lag
          )
        else:
          effort = (published[k0].torque - outputs[k - k0 - 1, arm]) * ticks[start].factor
          accel[arm] = ticks[start].actual + motion.update(fitted.carry, fitted.weights, prefix[arm], g, effort)
        actual[g, arm] = tick.actual + (accel[arm] - recorded_wheel) if plant.measured_noise else accel[arm]
        # Absolute residual against IMU is only a fidelity diagnostic.
        diff = path_acceleration(accel[arm]) - tick.imu
        rate[g, arm] = rate[g - 1, arm] + 0.01 * diff / tick.speed
        dy[g, arm] = dy[g - 1, arm] + 0.01 * tick.speed * rate[g, arm]
      if schedule is not None:
        # The standalone output stream is observable at publication. The
        # primary control loop continues to use its own recorded input IDs.
        observed = k - k0 - 1
        diff = outputs[observed, 1] - evidence.normal[observed]
        anchor = preview.static_anchor(anchor, g == 1, actual[g - 1, 1], actual[g, 1], outputs[observed, 1], tick.factor, tick.roll, tick.offset)
        dynamics = preview.measure(dynamics, schedule.design, actual[g - 1, 1], actual[g, 1], outputs[observed, 1], tick.factor, tick.roll, tick.offset)
        response = preview.NOMINAL if plant.fixed_observer else dynamics.response
        estimate, slope = preview.observe_change(estimate, slope, diff, tick.factor, response)
      # Feed the displacement of the candidate relative to the unchanged
      # trajectory back into its camera observation. No IMU label enters.
      change_a = path_acceleration(accel[1]) - path_acceleration(accel[0])
      heading[g] = heading[g - 1] + 0.01 * change_a / tick.speed
      lateral[g] = lateral[g - 1] + 0.01 * tick.speed * heading[g]
    else:
      tick = ticks[j]
      row = j - start
      if not tick.ok or tick.output < 0 or tick.output >= k or tick.frame < 0 or tick.frame >= len(plans):
        raise ValueError('Unknown controller inputs at this time')
      used = tick.output - k0
      sensed = published[tick.output].torque if used < 0 else outputs[used, 1]
      disabled = tick.inhibit or abs(sensed) >= 0.8 or (intervention_steps >= 0 and g >= intervention_steps)
      busy = policy.parts in (RESERVE, TRACK, HERMITE, SMOOTH) and tick.time - quiet_from < 200 * MS
      disabled = disabled or (busy and not policy.continuous)
      blocked[row] = disabled or tick.waiting or busy
      measured = tick.actual + (accel[1] - recorded_wheel) if plant.measured_noise else accel[1]
      if schedule is not None:
        frame = plans[tick.frame]
        snap = max(0, (frame_time.stamp(frame) - t0) // STEP)
        if snap > g or frame.ns > tick.time:
          raise ValueError('Camera sample after decision')
        # The additional policy sees one camera error and velocity. Neither
        # the reference branch nor an inertial-position label is passed in.
        error, speed, returning = preview.observation(plans, tick.frame, t0, lateral, STEP)
        urgent = schedule.urgent[tick.frame]
        recovery = preview.recovery_deadline(recovery, tick.time, measured, tick.roll)
        ready = np.isnan(anchor) and tick.time >= recovery and dynamics.settled >= schedule.design.settle_ticks
        if len(schedule.anchors):
          if row:
            old = ticks[j - 1]
            control_anchor = preview.static_anchor(control_anchor, False, last_measured, measured, last_sensed, old.factor, old.roll, old.offset)
          last_measured, last_sensed = measured, sensed
          ready = ready and np.isnan(control_anchor)
        permitted = ready and schedule.allowed[j] and not disabled and returning and not urgent
        movement, blocked[row] = preview.propose(
          schedule.design, movement, tick, frame, tick.frame != last, permitted, error, speed, measured, sensed, schedule.credit[tick.frame]
        )
        change = movement.amount / (tick.speed * tick.speed)
      elif disabled:
        state = State(0, 0, 0, 0.0)
        change = 0.0
      elif tick.waiting:
        # The latest model has arrived but its plan has not. Veto the
        # proposal. Only the previous plan's observation streak survives.
        change = 0.0
        state = State(state.last_ns, state.side, state.since, 0.0)
      elif tick.frame != last:
        frame = plans[tick.frame]
        # Frames before the fork have unperturbed geometry.
        snap = max(0, (frame_time.stamp(frame) - t0) // STEP)
        if snap > g or frame.ns > tick.time:
          raise ValueError('Camera sample after decision')
        wheel_change = actual[snap, 1] - actual[snap, 0]
        state = advance(policy, state, frame, lateral[snap], frame.speed * heading[snap], sensed, wheel_change)
        change = state.value / (frame.speed * frame.speed) if state.value else 0.0
      if busy and policy.continuous:
        state = State(state.last_ns, state.side, state.since, 0.0)
        change = 0.0
      last = tick.frame
      if change != 0.0 and policy.check_request:
        # A proposed change must fit the existing envelope both from the
        # output we have observed and from the request still in flight.
        # Only candidate-side state known at this tick is used. If it
        # cannot fit, withdraw the proposal and recompute normally below.
        goal, cap = desired(tick, prior_k[1], change)
        req, _ = torque(tick, goal, accel[1], accumulator[1], freeze[1])
        previous = requests[row - 1, 1] if row else sensed
        driver = 0.0 if condition.zero_driver else tick.driver
        _, measured_limit = applied(req, round(sensed * 409), driver)
        _, pending_limit = applied(req, round(previous * 409), driver)
        if cap or measured_limit or pending_limit or abs(req - sensed) > 0.01:
          withheld[row] = True
          change = 0.0
          state = State(0, 0, 0, 0.0)
      delta[row] = change
      for arm in range(2):
        if arm == 1 and schedule is not None:
          evidence.estimated[row] = estimate
          evidence.held[row] = held and not freeze[1]
          nominal, curvature, capped, evidence.neutral[row], acc = preview.resolve(
            tick, prior_k[1], nominal, measured, accumulator[1], freeze[1], held, estimate
          )
          base_sensed = published[tick.output].torque if used < 0 else evidence.normal[used]
          first = max(0, published[tick.output].request + 1 - start)
          req, held = preview.issue(tick, row, first, requests[:, 1], sensed, base_sensed, evidence, change, urgent, schedule.design, frame.zone)
        else:
          applied_delta = change if arm == 1 else 0.0
          curvature, capped = desired(tick, prior_k[arm], applied_delta)
          if log_target:
            curvature = tick.desired
          feedback = tick.actual if conditioned else accel[arm]
          if plant.measured_noise:
            feedback = tick.actual + (accel[arm] - recorded_wheel)
          req, acc = torque(tick, curvature, feedback, accumulator[arm], freeze[arm])
        prior_k[arm] = target[row, arm] = curvature
        limited[row, arm] = capped
        requests[row, arm] = req
        accumulator[arm] = integral[row, arm] = acc
        last_output = published[tick.output].torque if used < 0 else outputs[used, arm]
        freeze[arm] = freeze_next[row, arm] = abs(req - last_output) > 0.01
        if arm == 1 and policy.parts in (RESERVE, TRACK, HERMITE, SMOOTH):
          if freeze[arm] or capped or (row and abs(req - requests[row - 1, 1]) * 409 > 2):
            quiet_from = tick.time
      j += 1
  return Trial(dy, lateral, heading, actual, delta, target, requests, integral, limited, freeze_next, blocked, withheld, outputs, clipped, k0), evidence
