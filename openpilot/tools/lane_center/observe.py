"""Per-model observations. All histories use elapsed time and stop at gaps."""

from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.controls.lib import lane_center_blend as lcb
from openpilot.tools.lane_center.records import MS, NS, Recording

GAP = 150 * MS
OFFSET = 0.15  # descriptive thresholds only
LONG = 2.0
TERMS = 0.01  # m/s²


def previous(stream, now, age=50 * MS):
  """Last published record, with an independent validity/freshness mask."""
  if not len(stream):
    return np.zeros(len(now), stream.dtype).view(np.recarray), np.zeros(len(now), bool)
  i = stream.ns.searchsorted(now, 'right') - 1
  rows = stream[np.maximum(i, 0)]
  rows[i < 0] = np.zeros((), dtype=stream.dtype)
  return rows, (i >= 0) & rows.valid & (now - rows.ns < age)


def match(keys, wanted):
  """Exact unique joins. Repeated source IDs must not be resolved by row order."""
  if not len(keys):
    raise ValueError('Empty source for required join')
  order = np.argsort(keys, kind='stable')
  ids = keys[order]
  i = ids.searchsorted(wanted)
  return order[i.clip(max=len(keys) - 1)], (wanted > 0) & (ids.searchsorted(wanted, 'right') == i + 1)


def recent(times, now, limit):
  if not len(times):
    return np.zeros(len(now), bool)
  i = times.searchsorted(now, 'right') - 1
  return (i >= 0) & (now - times[i] <= limit)


def duration(ns, max_gap=GAP):
  d = np.diff(ns, append=ns[-1])
  return np.where((d > 0) & (d <= max_gap), d / NS, 0.0)


def streak(ns, state):
  start = np.r_[True, (np.diff(ns) > GAP) | (state[1:] != state[:-1])]
  origin = np.maximum.accumulate(np.where(start, np.arange(len(ns)), 0))
  return np.where(state != 0, (ns - ns[origin]) / NS, 0.0)


def intervals(ns, state):
  """Half-open constant nonzero runs. No interpolation over missing samples."""
  cuts = np.flatnonzero(np.r_[True, (np.diff(ns) > GAP) | (state[1:] != state[:-1]), True])
  for a, b in zip(cuts[:-1], cuts[1:], strict=True):
    if state[a]:
      yield slice(int(a), int(b))


@dataclass
class Observations:
  ns: np.ndarray
  dt: np.ndarray
  kph: np.ndarray
  raw: np.ndarray
  road: np.ndarray
  zone: np.ndarray
  profile: np.ndarray
  plan: np.recarray
  paired: np.ndarray
  active: np.ndarray
  eligible: np.ndarray
  intent: np.ndarray
  flags: dict[str, np.ndarray]
  geometry_ok: np.ndarray


def planner_inputs(r, plan):
  """Join what the planner read, not the closest samples at publication.

  A zero carControl ID is meaningful during startup. The planner explicitly
  treats an unseen command as inactive. It is never scored as active driving.
  """
  model_ns = r['modelV2'].ns
  traced = plan.frame > 0
  legacy = ~traced & ~np.any(r['lateralPlan'].frame)
  clock_ok = (model_ns <= plan.received) & (plan.received <= plan.ns)

  def read(name, stamp):
    stream = r[name]
    pos, found = match(stream.ns, stamp)
    i = stream.ns.searchsorted(model_ns, 'right') - 1
    rows = stream[np.where(traced, pos, i.clip(min=0))]
    ok = np.where(traced, clock_ok & found & (stamp <= plan.received) & (plan.received - stamp < 100 * MS), legacy & (i >= 0) & (model_ns - rows.ns < 50 * MS))
    rows[~ok] = np.zeros((), dtype=stream.dtype)
    return rows, ok

  car, state_ok = read('carState', plan.state)
  command, command_ok = read('carControl', plan.command)
  unseen = traced & clock_ok & (plan.command == 0)
  return car, command, state_ok & (command_ok | unseen)


def geometry(model, speed):
  """All offsets in metres, positive right. A forecast belongs to the current frame."""
  geom = model.geom
  ok = np.isfinite(geom).all(axis=(1, 2)) & np.isfinite(speed)
  ok &= (np.diff(geom[:, 0], axis=1) > 0).all(axis=1) & (np.diff(geom[:, 3], axis=1) > 0).all(axis=1)
  ok &= (geom[:, 3, 0] <= 0) & (geom[:, 3, -1] >= 3) & np.isfinite(model.dc)
  profile = np.full((len(geom), 7), np.nan)
  width = np.full((len(geom), 3), np.nan)
  road = np.full(len(geom), np.nan)
  horizon = np.arange(7) / 2
  for j in np.flatnonzero(ok):
    lx, left, right, t, x, y = geom[j].astype(float)
    center = (left + right) * 0.5
    fit = lx <= max(lcb.FIT_HORIZON_S * speed[j], lcb.FIT_MIN_M)
    if np.count_nonzero(fit) < 3:
      ok[j] = False
      continue
    road[j] = 2 * np.polyfit(lx[fit], center[fit], 2)[0] * speed[j] ** 2
    width[j] = np.interp([0.0, 15.0, 30.0], lx, right - left)
    profile[j] = np.interp(horizon, t, y - np.interp(x, lx, center))
  return profile, width, road, ok


def observe(r: Recording) -> Observations:
  m, plans, states = r['modelV2'], r['lateralPlan'], r['carState']
  if not all(len(r[k]) for k in ('modelV2', 'lateralPlan', 'carState', 'controlsState', 'carControl')):
    raise ValueError('Expected full rlogs with modelV2, lateralPlan, carState, controlsState and carControl')
  ns = m.ns
  i, found = match(plans.model, ns)
  p = plans[i]
  p[~found] = np.zeros((), dtype=p.dtype)
  finite = np.isfinite(p.total) & np.isfinite(p.extra) & np.isfinite(p.hybrid) & np.isfinite(p.weight) & np.isfinite(p.offset)
  paired = found & p.valid & finite & (p.ns >= ns) & (p.ns - ns < 50 * MS)
  car, command, linked = planner_inputs(r, p)
  controls, controls_ok = previous(r['controlsState'], ns)
  # The observation is available at plan publication. A plan published for
  # another model is never used as a substitute, even if closer in time.
  pub = np.where(paired, p.ns, ns)
  profile, widths, road, geom_ok = geometry(m, car.v)
  raw = profile[:, 0]
  wheel = controls.wheel * car.v**2
  active = command.valid & command.active
  valid = paired & linked & car.valid & command.valid & controls_ok & m.valid & geom_ok & (car.v >= 0) & np.isfinite(car.torque) & np.isfinite(wheel)
  lines = ((m.prob >= 0.7) & (m.prob <= 1) & (m['std'] >= 0) & (m['std'] < 0.5)).all(axis=1)
  lines &= (widths[:, 0] >= 2.5) & (widths[:, 0] <= 4.3)
  shape = ((widths >= 2.6) & (widths <= 4.2)).all(axis=1) & (abs(widths[:, 2] - widths[:, 0]) <= 0.45) & (m['std'] <= 0.25).all(axis=1)
  broken = np.r_[False, (np.diff(m.frame.astype(np.int64)) != 1) | (np.diff(ns) > GAP)]
  jumps = broken | np.r_[True, (abs(np.diff(raw)) > 0.3) | (abs(np.diff(widths[:, 0])) > 0.25)]
  # Keep the previous evaluation's camera/driver population separate from
  # stricter diagnostics. No extrapolation of scores to driver or avoidance cases.
  override_ns = states.ns[states.pressed | (abs(states.torque) >= 100) | states.blink]
  driver = recent(override_ns, ns, 2 * NS)
  change = recent(ns[paired & p.change], ns, 2 * NS)
  eligible = active & valid & lines & ~driver & ~change & ~broken
  zone = np.select([abs(road) >= 1.5, abs(road) >= 0.3, (abs(road) < 0.3) & (abs(wheel) < 0.3)], ['sharp', 'mild', 'straight'], default='transition')
  # Overlapping flags, not a priority list. A blind spot or a particular plan
  # shape cannot establish the driver's intent or the reason for an offset.
  output = r['carOutput']
  _, output_ok = previous(output, pub)
  near_limit = recent(output.ns[(abs(output.torque) >= 0.95) | ~output.valid | ~np.isfinite(output.torque)], pub, 500 * MS)
  radar, radar_ok = previous(r['radarState'], pub, 150 * MS)
  car_pub, state_pub_ok = previous(states, pub)
  cmd_pub, command_pub_ok = previous(r['carControl'], pub)
  turning = recent(ns[m.turn], ns, 2 * NS) | (paired & (p.turn | p.change | ((p.gates & lcb.GATE_LANE_CHANGE) != 0)))
  quiet = valid & ~broken & (p.gates == 0) & ~p.lanes & ~p.hybrid_on & ~turning & (abs(road) < lcb.LAT_ON)
  flags = {
    'missing_input': ~valid | ~state_pub_ok | ~command_pub_ok | ~output_ok | ~radar_ok,
    'discontinuity': broken,
    'inactive': ~active | ~cmd_pub.active,
    'driver': recent(states.ns[states.pressed], pub, 2 * NS),
    'column': recent(states.ns[abs(states.torque) >= 100], pub, 2 * NS),
    'blinker': recent(states.ns[states.blink], pub, 2 * NS),
    'lane_change': turning,
    'blind': recent(states.ns[states.blind], pub, 500 * MS),
    'near_lead': radar_ok & radar.near,
    'uncertain_lines': ~lines | ~shape | recent(ns[jumps], ns, 2 * NS),
    'avoid': paired & ((p.gates & lcb.GATE_AVOID) != 0),
    'near_limit': near_limit | controls.saturated | controls.limited | controls.limited_next,
    'limit_unknown': ~controls_ok | ~controls.limit_known | ~output_ok,
    'steer_fault': car.fault | car_pub.fault,
    'plan_blocked': streak(ns, quiet) < 0.5,
    'assist': paired & p.active,
    'residual': paired & ~p.active & (abs(p.extra) > 1e-10),
  }
  # The only signals used for this descriptive classification are the current
  # model profile and the previously observed half second, never a future label.
  stable = eligible & shape & ~turning & ~car.fault & ~flags['avoid'] & ~flags['driver'] & ~flags['blinker'] & ~flags['column']
  prior = np.maximum(0, ns.searchsorted(ns - 500 * MS, 'right') - 1)
  history = (streak(ns, stable) >= 0.5) & (ns - ns[prior] <= 590 * MS) & stable[prior]
  side = np.sign(raw)
  crossing = np.any(side[:, None] * profile[:, 1:] < -0.05, axis=1)
  recovering = history & (side * (raw[prior] - raw) >= 0.05)
  planned = side * (raw - profile[:, 3]) >= 0.05
  intent = np.select(
    [~history | ~paired | turning | flags['avoid'], abs(raw) <= 0.02, crossing, recovering, planned],
    ['unknown', 'center', 'crossing', 'recovering', 'returning'],
    default='holding',
  )
  return Observations(ns, duration(ns), car.v * 3.6, raw, road, zone, profile, p, paired, active, eligible, intent, flags, geom_ok)
