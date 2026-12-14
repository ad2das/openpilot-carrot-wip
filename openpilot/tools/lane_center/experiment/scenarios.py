"""Independent, two-way synthetic checks of the lane preview experiment.

The lane is a Frenet reference curve. Both the ordinary planner surrogate and
the support see the car they actually steer. No recorded camera path or
scored label is an input. These scenarios test dynamics, not network fidelity.
"""

import json
import math
from itertools import product
from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment import preview
from openpilot.tools.lane_center.experiment.dynamics import applied, bounded, centered_acceleration, njit, rack
from openpilot.tools.lane_center.experiment.evaluate import write_table
from openpilot.tools.lane_center.experiment.policy import CURVE, FRAME, STRAIGHT
from openpilot.tools.lane_center.experiment.timeline import TICK
from openpilot.tools.lane_center.records import MS


class Scene(NamedTuple):
  speed: float = 30.0
  bend: float = 0.0
  initial: float = 0.22
  drift: float = 0.0
  bank: float = 0.0
  disturbance: float = 0.0
  response: float = 1.0
  delay: int = 2
  friction: float = 1.0
  sensor: float = 0.0
  block: int = 0
  reverse: bool = False
  feedback: float = 0.38
  bias: float = 0.0
  takeover: int = 130
  polarity: int = -1
  quantum: float = 0.0
  phase: float = 0.0
  ripple: bool = False


@njit
def readback(scene, acceleration):
  """Quantize a feedback signal, never the physical state used to score the run."""
  if scene.quantum == 0.0:
    return acceleration
  return scene.quantum * (round(acceleration / scene.quantum + scene.phase) - scene.phase)


class RoadChange(NamedTuple):
  """Independent geometry, far forecast error, near sensor error and physical wind."""

  shape: int = 0  # -1 flattens, 0 keeps the bend, +1 tightens
  forecast: float = 0.0
  near: float = 0.0
  wind: float = 0.0
  timing: float = 2.75  # distance along the road divided by the initial speed, in seconds
  duration: float = 8.0  # seconds for a bend to flatten or tighten


UNCHANGED = RoadChange()


@njit
def pulse(elapsed):
  """Smooth three-second patch with compact support."""
  return math.sin(math.pi * (elapsed / 3.0)) ** 2 if 0.0 < elapsed < 3.0 else 0.0


@njit
def curvature(scene, distance, change=UNCHANGED):
  # A smooth lateral-acceleration reversal at the test speed for the S-bend.
  a = scene.bend
  if scene.reverse:
    a *= math.cos(math.pi * bounded(distance / scene.speed / 8.0, 0.0, 1.0))
  if change.shape:
    phase = bounded((distance / scene.speed - 1.5) / change.duration, 0.0, 1.0)
    a *= 1.0 + change.shape * (0.5 - 0.5 * math.cos(math.pi * phase))
  return a / scene.speed**2


@njit
def feed_forward(lateral):
  return preview.wheel_demand(lateral)


PARALLEL = 1
CROSSING = 2
CLOSED = 3
AVOID = 4
HAND = 5
UNCERTAIN = 6
BLIND = 7
CHANGE = 8

# Columns of the continuous 100 Hz simulation history.
OFFSET, HEADING, DISTANCE, ACCELERATION, OUTPUT, SUPPORT, ADDITION, CLIPPED, LIMITED, FROZEN, BLOCKED, WITHDRAW, DRIVER, REQUEST, NEUTRAL = range(15)


@njit
def moving_clear(scene, row, frames, design, ahead):
  """Online version of the agenda for regular 50 ms frames.

  These generated scenes have no lost or duplicated images. The staging
  of actual logs is tested separately on the two irregular input clocks.
  """
  if row < 20:
    return False
  f = frames[row]
  sign = math.copysign(1.0, f.error)
  band = design.straight_slack if f.zone == STRAIGHT else 0.0
  for k, fraction in enumerate(preview.REMAINING):
    if sign * f.future[k] < (fraction - band) * abs(f.error):
      return False
  if not (f.zone & design.roads):
    return False
  if f.zone == STRAIGHT and min(abs(f.error), sign * frames[row - 1].error) <= design.straight_min:
    return False
  total = 0.0
  for j in range(row - 20, row + 1):
    if j >= row - int(round(design.settle * 20)) and frames[j].zone != f.zone:
      return False
    total += frames[j].error
  if sign * total / 21 < design.persistent:
    return False
  crosses, excess = 0, 0.0
  for j in range(row - 2, row + 1):
    prior = frames[j]
    excess += sign * prior.future[2] - preview.RETURN_FRACTION * abs(prior.error)
    if f.zone == CURVE and (np.min(sign * prior.future[3:]) <= 0.0):
      crosses += 1
      if crosses >= 2:
        return False
    remaining = sign * prior.future[2]
    if prior.veto or sign * prior.error <= design.deadband or prior.zone != f.zone:
      return False
    if remaining < design.min_remaining or sign * prior.error - remaining > design.max_return:
      return False
    if abs(prior.road - scene.bank) > design.reserve:
      return False
  if f.zone == CURVE and not excess >= 0.0:
    return False
  for j in (row - 1, row):
    near, far = ahead[j, 0], ahead[j, 2]
    if frames[j].zone == CURVE and np.sign(near) * far < design.bend_ratio * abs(near):
      return False
  margin = 0.025 if f.zone == STRAIGHT else 0.05
  for j in range(3):
    if abs(preview.wheel_demand(ahead[row, j]) - scene.bank) + design.peak > design.reserve - margin:
      return False
    if abs(ahead[row, j] - scene.bank) > design.reserve - margin:
      return False
  return True


@njit
def loop(scene, design, ticks, frames, change, bend_exit):
  """100 Hz plant with an independent camera and ordinary plan at 20 Hz."""
  n = len(ticks)
  v = scene.speed
  initial_a = feed_forward(scene.bend)
  seed = round(-(initial_a - scene.bank) * 409 / 2.6) / 409
  out = np.full(n, seed)
  request = np.full(n, seed)
  nominal = prior = initial_a / v**2
  a, rate = initial_a, 0.0
  y, psi, s = scene.initial, scene.drift / v, 0.0
  log = preview.trace(n, n, seed)
  correction = preview.Memory(0.0, 0.0)
  estimate, slope, integral = 0.0, 0.0, 0.0
  dynamics = preview.observer()
  anchor, recovery = np.nan, 0
  last_a = readback(scene, a)
  frozen, held = False, False
  goal = nominal
  history = np.zeros((n, NEUTRAL + 1))
  safe = False
  ahead = np.zeros((len(frames), 3))
  critical = False
  mu = scene.friction
  for i in range(n):
    tick = ticks[i]
    # Events may be delayed. All information returned to the controller
    # precedes the next request. Both arms start from the same rolling state.
    src = i - scene.delay
    measured = readback(scene, a)
    if i:
      if src >= 0:
        raw, clipped = applied(request[src], round(out[i - 1] * 409), ticks[src].driver)
        out[i] = raw / 409.0
        history[i, CLIPPED] = clipped
        preview.receive(log, i, src, ticks[src].driver, out[i], out[i - 1], request[src])
      else:
        log.normal[i] = seed
      anchor = preview.static_anchor(anchor, i == 1, last_a, measured, out[i - 1], tick.factor, scene.bank, 0.0)
      dynamics = preview.measure(dynamics, design, last_a, measured, out[i - 1], tick.factor, scene.bank, 0.0)
      last_a = measured
      estimate, slope = preview.observe_change(estimate, slope, out[i - 1] - log.normal[i - 1], tick.factor, dynamics.response)
    road = curvature(scene, s, change) * v**2
    station = s / v
    frame = frames[i // 5]
    fresh = i % 5 == 0
    elapsed = i * 0.01
    if fresh:
      signal = math.sin(3.7 * elapsed)
      if scene.ripple:
        signal += 0.55 * math.sin(31.7 * elapsed) + 0.45 * math.sin(51.3 * elapsed)
      error = y + scene.bias + scene.sensor * signal
      if change.near:
        error += change.near * pulse(station - change.timing)
      cross_speed = v * math.sin(psi)
      frame.error = error
      old = max(0, i // 5 - 9)
      frame.velocity = (error - frames[old].error) / 0.45 if i >= 45 else cross_speed
      frame.predicted = frames[max(0, i // 5 - 20)].future[1]
      frame.zone = STRAIGHT if abs(road) < 0.30 and abs(measured) < 0.30 else CURVE if 0.30 <= abs(road) < 1.5 else 0
      frame.road = road
      frame.load = out[i]
      # A smooth intended return. The control law below only sees the
      # current sample, never the positions this forecast will be scored on.
      crossed = False
      for k in range(6):
        h = (k + 1) * 0.5
        path = (error + (cross_speed + error / 1.1) * h) * math.exp(-h / 1.1)
        if scene.block == PARALLEL:  # deliberate parallel offset
          path = error
        if scene.block == CROSSING:  # deliberate centre crossing
          path = error * (1.0 - h)
        # Only the far image is wrong here. The physical disturbance and
        # near measurement are independent and arrive at their own station.
        if change.forecast and h > 1.5:
          path += change.forecast * pulse(station + h - change.timing)
        frame.future[k] = path
        crossed = crossed or math.copysign(1.0, error) * path < -0.05
      returning = math.copysign(1.0, error) * (error - frame.future[2]) >= 0.05
      recovering = i >= 50 and math.copysign(1.0, error) * (frames[i // 5 - 10].error - error) >= 0.05
      frame.veto = 0 if returning and not crossed and not recovering else 64
      critical = (
        scene.block in (BLIND, CHANGE)
        or (scene.block == AVOID and scene.takeover <= i < scene.takeover + 150)
        or (scene.block == HAND and scene.takeover <= i < scene.takeover + 220)
      )
      if scene.block == CLOSED or critical:
        frame.veto = 16
      if scene.block == UNCERTAIN:
        frame.veto = 8
      # A causal path-following surrogate. No gains depend on which arm runs.
      kp = scene.feedback
      aim = scene.initial if scene.block == PARALLEL else 0.0
      predicted = road - kp * (error - aim) - 1.65 * math.sqrt(kp) * cross_speed
      goal = feed_forward(predicted) / v**2
      for j in range(3):
        ahead[i // 5, j] = curvature(scene, s + v * (0.5 + 0.75 * j), change) * v * v
      safe = moving_clear(scene, i // 5, frames, design, ahead)
      if safe and bend_exit:
        safe = not preview.bend_exit_at(error, frame.future, frame.zone, ahead[i // 5, 0], ahead[i // 5, 2], design.deadband)

    tick.nominal = goal
    tick.inhibit = frame.veto != 0 or tick.contact
    recovery = preview.recovery_deadline(recovery, tick.time, measured, scene.bank)
    ready = np.isnan(anchor) and tick.time >= recovery and dynamics.settled >= design.settle_ticks
    eligible = ready and safe and abs(goal * v * v - scene.bank) <= design.reserve
    correction, blocked = preview.propose(design, correction, tick, frame, fresh, eligible, frame.error, frame.velocity, measured, out[i])
    if blocked and correction.amount != 0.0:
      raise ValueError('New movement under veto')
    nominal, current, cap, log.neutral[i], integral = preview.resolve(tick, prior, nominal, measured, integral, frozen, held, estimate)
    request[i], held = preview.issue(tick, i, max(0, src + 1), request, out[i], log.normal[i], log, correction.amount / (v * v), critical, design, frame.zone)
    prior = current
    frozen = abs(request[i] - out[i]) > 0.01
    history[i, OFFSET] = y
    history[i, HEADING] = psi
    history[i, DISTANCE] = s
    history[i, ACCELERATION] = a
    history[i, OUTPUT] = out[i]
    history[i, SUPPORT] = correction.amount
    history[i, ADDITION] = log.addition[i]
    history[i, LIMITED] = cap
    history[i, FROZEN] = frozen
    history[i, BLOCKED] = blocked
    history[i, WITHDRAW] = critical or tick.contact
    history[i, DRIVER] = tick.driver
    history[i, REQUEST] = request[i]
    history[i, NEUTRAL] = log.neutral[i]
    # Realised motion can differ from the observer's initial calibration.
    a, rate = rack(a, rate, out[i], scene.bank, 2.6 * scene.response, 0.0, mu)
    physical = centered_acceleration(a) + scene.disturbance
    if change.wind:
      physical += change.wind * pulse(station - change.timing)
    k = road / (v * v)
    s_dot = v * math.cos(psi) / (1.0 - k * y)
    y += 0.01 * v * math.sin(psi)
    psi += 0.01 * (physical / v - k * s_dot)
    s += 0.01 * s_dot
  return history


def drive(scene, design=preview.BOTH, n=1600, *, change=UNCHANGED, bend_exit=False):
  if n < 100 or not (1 <= scene.delay <= 4) or not (0 < scene.speed <= 45) or scene.response <= 0 or scene.feedback <= 0:
    raise ValueError('Invalid synthetic scene')
  if not np.isfinite(tuple(scene)).all() or not (0 <= scene.block <= CHANGE) or not (0.0 < scene.friction <= 1.0):
    raise ValueError('Invalid synthetic scene')
  if scene.takeover < 0 or scene.polarity not in (-1, 1):
    raise ValueError('Invalid takeover')
  if not -0.5 <= scene.phase <= 0.5 or (scene.quantum != 0.0 and not 1e-6 <= scene.quantum <= 1.0):
    raise ValueError('Invalid feedback grid')
  if not np.isfinite(tuple(change)).all() or change.shape not in (-1, 0, 1) or change.timing < 0.0 or change.duration <= 0.0:
    raise ValueError('Invalid synthetic road change')
  v = scene.speed
  ticks = np.zeros(n, dtype=TICK).view(np.recarray)
  ticks.time = np.arange(n, dtype=np.int64) * (10 * MS)
  ticks.ns = ticks.time
  ticks.speed, ticks.factor, ticks.roll = v, 2.6, scene.bank
  ticks.friction, ticks.mult = 0.10, 1.0 + (np.interp(v, [0, 10, 20, 30], [15, 13, 10, 5]) / v) ** 2
  cap = np.interp(v, [80 / 3.6, 120 / 3.6], [4.5, 3.0])
  ticks.low, ticks.high, ticks.inc = (scene.bank - cap) / v**2, (scene.bank + cap) / v**2, 0.05 / v**2
  ticks.ok = True
  if scene.block == HAND:
    ticks.pressed[scene.takeover : scene.takeover + 20] = ticks.contact[scene.takeover : scene.takeover + 20] = True
    ticks.driver[scene.takeover : scene.takeover + 20] = scene.polarity * np.sign(scene.initial) * 110.0
  frames = np.zeros((n + 4) // 5, dtype=FRAME).view(np.recarray)
  frames.ns = ticks.time[::5]
  frames.speed, frames.width, frames.cruising = v, 3.55, True
  return loop(scene, design, ticks, frames, change, bend_exit)


def basic():
  for k, initial, feedback, shift in product((0.0, 0.36, -0.36), (0.18, 0.22, 0.28), (0.24, 0.38, 0.6), (0.0, 0.02, 0.06)):
    for mirror in [1.0, -1.0]:
      for speed in (80.0, 110.0):
        yield Scene(speed=speed / 3.6, initial=mirror * initial, bend=k * mirror, disturbance=shift * mirror, feedback=feedback)


def dynamics():
  for k, w, lag, res in product((0.0, 0.36, -0.36), (-0.04, 0.0, 0.04), (1, 2, 3), (0.9, 1.1)):
    for mirror in [1.0, -1.0]:
      for noise in (0.0, 0.01):
        yield Scene(initial=mirror * 0.22, bend=k * mirror, drift=w * mirror, response=res, delay=lag, sensor=mirror * noise, disturbance=0.02 * mirror)


def varied(count, seed):
  """Repeatable stress cases. The draw order is part of the experiment."""
  rng = np.random.default_rng(seed)
  sample = rng.uniform
  for _ in range(count):
    side = float(rng.choice((-1.0, 1.0)))
    yield Scene(
      speed=sample(65.0, 134.0) / 3.6,
      bend=sample(-0.48, 0.48),
      initial=side * sample(0.14, 0.30),
      disturbance=side * sample(-0.02, 0.07),
      feedback=sample(0.21, 0.66),
      drift=side * sample(-0.04, 0.04),
      response=sample(0.9, 1.1),
      delay=int(rng.integers(1, 5)),
      sensor=sample(-0.012, 0.012),
      bank=sample(-0.08, 0.08),
      block=int(rng.choice((HAND, AVOID))),
      takeover=int(rng.integers(103, 167)),
      polarity=int(rng.choice((-1, 1))),
    )


def cases(mixed=False):
  """Yield a deterministic factorial design. Every generated pair is reported."""
  for scene in basic():
    yield 'recovery', scene, 1600
  for scene in dynamics():
    yield 'response', scene, 1600
  for speed, bend, bank, mirror in product((80.0, 110.0), (0.36, -0.36, 1.8, -1.8), (-0.08, 0.08), (-1.0, 1.0)):
    yield 'reversal', Scene(speed=speed / 3.6, initial=mirror * 0.22, bend=mirror * bend, bank=mirror * bank, reverse=True), 1600
  for block, bend, mirror in product((PARALLEL, CROSSING, CLOSED, UNCERTAIN, BLIND, CHANGE), (0.0, 0.36, -0.36), (-1.0, 1.0)):
    yield 'veto', Scene(block=block, bend=bend * mirror, initial=mirror * 0.22, disturbance=0.02 * mirror), 800
  for bend, speed, mirror in product((0.0, 1.8, -1.8), (45.0, 105.0), (-1.0, 1.0)):
    if bend == 0.0 and speed >= 60.0:
      continue
    yield 'excluded', Scene(speed=speed / 3.6, bend=bend * mirror, initial=mirror * 0.24), 800
  # Bias is hidden from the controller. Score actual position in the generated
  # lane. Separate small starting deviations to expose spurious corrections.
  for bend, shift, initial, mirror in product((0.0, 0.36, -0.36), (-0.06, -0.02, 0.02, 0.06), (0.05, 0.15, 0.25), (-1.0, 1.0)):
    yield 'bias', Scene(initial=initial * mirror, bend=bend * mirror, bias=shift * mirror, disturbance=0.02 * mirror), 1600
  for delay, bend, wind, gain, initial, side in product(
    (1, 2, 3), (0.0, 0.36, -0.36), (0.0, 0.02, 0.04, 0.06), (0.24, 0.38, 0.60), (0.18, 0.22, 0.28), (-1.0, 1.0)
  ):
    yield 'handover', Scene(bend=bend * side, initial=initial * side, feedback=gain, delay=delay, disturbance=wind * side, block=HAND), 500
  phases = (100, 101, 103, 105, 109, 112, 118, 120, 125, 130, 139, 155, 169, 211)
  for block in (HAND, AVOID):
    signs = (-1, 1) if block == HAND else (-1,)
    for delay, bend, wind, initial, phase, side, polarity in product(
      (1, 2, 3, 4), (0.0, 0.36, -0.36), (0.0, 0.04, 0.06), (0.18, 0.22, 0.28), phases, (-1.0, 1.0), signs
    ):
      scene = Scene(bend=bend * side, initial=initial * side, delay=delay, disturbance=wind * side, block=block, takeover=phase, polarity=polarity)
      yield 'driver' if block == HAND else 'avoidance', scene, 400

  if mixed:
    for count, seed in ((7500, 12565), (21000, 963251), (20000, 196), (30000, 3163)):
      for scene in varied(count, seed):
        yield f'mixed_{seed}', scene, 385


def pair(scene, steps, design=preview.BOTH):
  """Run from identical initial positions, then let both vehicles close their own loops."""
  reference = drive(scene, design._replace(roads=0), steps)
  candidate = drive(scene, design, steps)
  return score_pair(scene, reference, candidate)


def score_pair(scene, reference, candidate):
  if reference.shape != candidate.shape or reference.shape[0] < 2 or reference.shape[1:] != (NEUTRAL + 1,):
    raise ValueError('Expected two matching simulated histories')
  if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
    raise ValueError('Non-finite simulation result')
  a, b = reference, candidate

  def metrics(history):
    e = history[:, OFFSET]
    return {
      'integral_m_s': float(np.sum(abs(e)) * 0.01),
      'outside_15_s': float(np.sum(abs(e) > 0.15) * 0.01),
      'opposite_peak_m': float(np.max(-np.sign(scene.initial) * e, initial=0.0)),
      'peak_m': float(max(abs(e))),
      'final_m': float(e[-1]),
      'peak_jerk': float(np.max(abs(np.diff(history[:, ACCELERATION]))) * 100),
      'clips': int(history[:, CLIPPED].sum()),
      'freeze': int(history[:, FROZEN].sum()),
      'cap': int(history[:, LIMITED].sum()),
    }

  observed = metrics(a)
  proposed = metrics(b)
  blocked = b[:, BLOCKED] != 0.0
  withdraw = b[:, WITHDRAW] != 0.0
  support = b[:, SUPPORT] != 0.0
  residual = b[:, ADDITION] * preview.UNIT
  before = np.r_[0.0, residual[:-1]]
  present = abs(residual) > 1.0e-7
  first = int(np.argmax(withdraw))
  tail = np.max(np.flatnonzero(withdraw & present) - first, initial=-1) + 1
  # These compare the actuator outputs as well as the pre-actuator
  # contribution. The two vehicles can follow different paths after
  # release, so output differences need not vanish with the proposal.
  gap = np.rint((b[:, OUTPUT] - a[:, OUTPUT]) * preview.UNIT)
  contact = b[:, DRIVER] != 0.0
  opposite = contact & (gap * b[:, DRIVER] < 0.0)
  # A decaying contribution can still be opposite to the measured
  # driver torque. Count that separately from new or rising pressure.
  return {
    **{'before_' + k: v for k, v in observed.items()},
    **{'after_' + k: v for k, v in proposed.items()},
    'active_ticks': int(support.sum()),
    'changed_ticks': int(np.sum(a[:, OUTPUT] != b[:, OUTPUT])),
    'new_clip': int(np.sum((b[:, CLIPPED] != 0) & (a[:, CLIPPED] == 0))),
    'new_freeze': int(np.sum((b[:, FROZEN] != 0) & (a[:, FROZEN] == 0))),
    'new_cap': int(np.sum((b[:, LIMITED] != 0) & (a[:, LIMITED] == 0))),
    'new_high_load': int(np.sum((abs(b[:, OUTPUT]) >= 0.95) & (abs(a[:, OUTPUT]) < 0.95))),
    'new_pressure': int(np.sum(support & (withdraw | blocked))),
    'residual_grew': int(np.sum(withdraw & present & ((abs(residual) >= abs(before)) | (residual * before < 0.0)))),
    'opposed_residual': int(np.sum(withdraw & present & (residual * b[:, DRIVER] < 0.0))),
    'opposed_output': int(opposite.sum()),
    'opposed_peak': int(np.max(abs(gap[opposite]), initial=0.0)),
    'stronger': int(np.sum(opposite & (b[:, OUTPUT] * b[:, DRIVER] < 0.0) & (abs(b[:, OUTPUT]) > abs(a[:, OUTPUT])))),
    'peak_output_difference': float(np.max(abs(gap[contact]), initial=0.0)),
    'contact_difference': int(np.sum(contact & (abs(gap) > 0.5))),
    'residual_ticks': int(tail),
    'peak_residual': float(np.max(abs(residual[withdraw]), initial=0.0)),
    'active_at_onset': bool(withdraw.any() and first > 0 and present[first - 1]),
    'pre_event': bool(withdraw.any() and support[:first].any()),
  }


def summarize(rows):
  out = {'pairs': len(rows)}
  for key in ('outside_15_s', 'integral_m_s', 'opposite_peak_m', 'peak_m', 'peak_jerk'):
    a = np.array([r['before_' + key] for r in rows])
    b = np.array([r['after_' + key] for r in rows])
    out[key] = {
      'baseline_median': float(np.median(a)),
      'candidate_median': float(np.median(b)),
      'change_median': float(np.median(b - a)),
      'min_change': float((b - a).min()),
      'max_change': float((b - a).max()),
      'lower': int(np.sum(b < a - 1.0e-9)),
      'higher': int(np.sum(b > a + 1.0e-9)),
    }
  for key in (
    'pre_event',
    'active_at_onset',
    'changed_ticks',
    'new_clip',
    'new_freeze',
    'new_cap',
    'new_high_load',
    'new_pressure',
    'residual_grew',
    'opposed_residual',
    'opposed_output',
    'contact_difference',
    'residual_ticks',
  ):
    out[key] = sum(bool(r[key]) for r in rows)
  out['peak_driver_difference_units'] = max(r['peak_output_difference'] for r in rows)
  out['longest_command_tail_ticks'] = max(r['residual_ticks'] for r in rows)
  out['peak_residual_units'] = max(r['peak_residual'] for r in rows)
  return out


def road_class(scene):
  """Group by initial road demand alone, before either car has moved."""
  return 'straight' if abs(scene.bend) < 0.30 else 'curve'


def evaluate(destination, mixed=False, *, design=preview.BOTH):
  if destination.exists():
    raise FileExistsError('Choose a new directory')
  rows = []
  for name, scene, ticks in cases(mixed):
    road = road_class(scene)
    rows.append({'family': name, 'road': road, 'ticks': ticks, **scene._asdict(), **pair(scene, ticks, design)})
  subsets = {}
  for name in dict.fromkeys(r['family'] for r in rows):
    group = [r for r in rows if r['family'] == name]
    subsets[name] = summarize(group)
    for zone in ('straight', 'curve'):
      subset = [r for r in group if r['road'] == zone]
      if subset:
        subsets[name + '_' + zone] = summarize(subset)
  result = {
    'scope': 'Generated closed loops with a surrogate planner. Not a measurement of on-road performance.',
    'pairs': len(rows),
    'design': design._asdict(),
    'results': subsets,
  }
  destination.mkdir(parents=True, exist_ok=False)
  write_table(destination / 'scenarios.csv', rows)
  (destination / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return result
