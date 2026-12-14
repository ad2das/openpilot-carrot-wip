"""Deterministic event tables for the paired Palisade experiment."""

from typing import NamedTuple

import numpy as np

from openpilot.tools.lane_center.experiment.policy import frames
from openpilot.tools.lane_center.experiment.samples import Samples
from openpilot.tools.lane_center.observe import Observations, match, previous, recent
from openpilot.tools.lane_center.records import MS, NS
from openpilot.tools.lane_center.replay import Replay
from openpilot.tools.lane_center.tracking import Tracking

TICK = np.dtype(
  [
    ('ns', 'i8'),
    ('time', 'i8'),
    ('frame', 'i8'),
    ('model', 'i8'),
    ('output', 'i8'),
    ('ok', '?'),
    ('inhibit', '?'),
    ('waiting', '?'),
    ('pressed', '?'),
    ('contact', '?'),
    ('driver', 'f8'),
    ('speed', 'f8'),
    ('roll', 'f8'),
    ('factor', 'f8'),
    ('offset', 'f8'),
    ('friction', 'f8'),
    ('mult', 'f8'),
    ('low', 'f8'),
    ('high', 'f8'),
    ('inc', 'f8'),
    ('nominal', 'f8'),
    ('desired', 'f8'),
    ('actual', 'f8'),
    ('integral', 'f8'),
    ('limited', '?'),
    ('imu', 'f8'),
  ]
)

OUTPUT = np.dtype([('ns', 'i8'), ('request', 'i8'), ('driver', 'f8'), ('torque', 'f8'), ('ok', '?')])


class Timeline(NamedTuple):
  ticks: np.ndarray
  outputs: np.ndarray
  plans: np.ndarray


def _outputs(samples, trace):
  r = samples.recording
  co, cs, cmd = r['carOutput'], r['carState'], r['carControl']
  # The output is published before the following request is applied. Older
  # logs lack explicit command IDs. Use the last request at the previous send.
  send = np.r_[0, co.ns[:-1]]
  legacy = cmd.ns.searchsorted(send, 'right') - 1
  exact, linked = match(cmd.ns, co.command)
  named = co.command != 0
  index = np.where(named, exact, legacy.clip(min=0))
  applied = np.where(named, co.applied, send)
  control, ok = match(trace.ids['command_ns'], cmd.ns[index])
  ok &= np.where(named, linked, legacy >= 0) & cmd.valid[index] & co.valid
  ok &= (cmd.ns[index] <= applied) & (applied <= co.ns) & (co.ns - cmd.ns[index] <= 50 * MS)
  # carState is the adjacent publication after carOutput in state_publish.
  state = cs.ns.searchsorted(send).clip(max=len(cs) - 1)
  ok &= cs.valid[state] & (cs.ns[state] < co.ns) & np.isfinite(cs.torque[state])
  ok &= np.isfinite(co.torque) & (abs(samples.applied / 409 - co.torque) < 1e-7)
  ok &= (abs(samples.applied) <= 409) & (samples.applied == np.rint(samples.applied))
  result = np.empty(len(co), dtype=OUTPUT)
  result['ns'], result['request'], result['ok'] = co.ns, control, ok
  result['driver'], result['torque'] = cs.torque[state], samples.applied / 409
  return result


def prepare(samples: Samples, obs: Observations, replay: Replay, trace: Tracking, late: bool) -> Timeline:
  """Use the same model and vehicle clocks on both branches.

  Only the plan lookup changes between the two historical clock hypotheses.
  An explicit identity is binding. Absent, nonfinite or broken inputs
  invalidate a window instead of silently changing its initial conditions.
  """
  r = samples.recording
  c, model, p = r['controlsState'], r['modelV2'], r['lateralPlan']
  if any(not len(r[k]) for k in ('carOutput', 'liveParameters', 'selfdriveState', 'carState', 'carControl')):
    raise ValueError('Missing vehicle outputs, control clock or state')
  t = np.zeros(len(c), dtype=TICK)
  o = _outputs(samples, trace)
  z = frames(samples, obs, replay)
  poll, have_poll = previous(r['selfdriveState'], c.ns)
  clock = np.where(have_poll & ~c.traced, poll.ns, c.ns)
  t['ns'] = c.ns
  mi = trace.model_index
  pi, have_plan = match(p.ns, trace.ids['plan_ns'])
  if late:
    later = p.ns.searchsorted(c.ns, 'right') - 1
    pi = np.where(c.traced, pi, later.clip(min=0))
    have_plan = np.where(c.traced, have_plan, later >= 0)
  plan = p[pi]
  fid, paired = match(model.ns, plan.model)
  # Publish-time sensitivity may use a newer plan. Its additional decision
  # cannot be evaluated before the corresponding camera and planner times.
  available = np.where(c.traced | (not late), clock, c.ns)
  t['time'] = available
  have_plan &= paired & plan.valid & (plan.ns <= available) & (available - plan.ns < 300 * MS)
  have_plan &= (plan.model <= plan.ns) & ~plan.lanes & ~plan.hybrid_on & (plan.hybrid == 0)
  have_plan &= obs.paired[fid] & (obs.plan.ns[fid] == plan.ns)
  t['frame'], t['model'] = fid, mi
  si, have_car = match(r['carState'].ns, trace.ids['state_ns'])
  cs = r['carState'][si]
  oi, have_output = match(o['ns'], trace.ids['output_ns'])
  t['output'] = oi
  params, have_parameters = previous(samples.parameters, clock, 500 * MS)
  li, have_roll = match(r['liveParameters'].ns, trace.ids['params_ns'])
  v = cs.v
  safe = np.maximum(1.0, v)
  roll = np.where(c.traced, c.roll, r['liveParameters'].roll[li]) * 9.81
  t['speed'], t['roll'] = v, roll
  t['factor'], t['offset'], t['friction'] = params.factor, params.offset, params.friction
  t['mult'] = 1.0 + (np.interp(v, [0, 10, 20, 30], [15, 13, 10, 5]) / safe) ** 2
  cap = np.interp(v, [80 / 3.6, 120 / 3.6], [4.5, 3.0])
  t['low'], t['high'] = np.maximum(-0.2, (roll - cap) / safe**2), np.minimum(0.2, (roll + cap) / safe**2)
  t['inc'] = 0.05 / safe**2
  t['nominal'] = model.dc[mi] + plan.total
  t['desired'], t['actual'], t['integral'] = c.desired, samples.actual, c.integral
  t['imu'] = trace.terms['imu']
  t['driver'] = cs.torque
  t['pressed'] = cs.pressed
  t['contact'] = cs.pressed | (abs(cs.torque) >= 100)
  limit = abs(trace.terms['request'] - trace.terms['previous_output']) > 0.01
  t['limited'] = np.where(c.traced, c.limited, np.r_[False, limit[:-1]])
  ok = trace.valid & (have_poll | c.traced) & have_plan & have_car & have_output & have_parameters & have_roll & samples.torque_active
  ok &= (model.ns[mi] <= available) & (r['liveParameters'].ns[li] <= available)
  ok &= (v >= 5.0) & (params.factor > 1.0) & (params.friction >= 0.0)
  ok &= (clock >= cs.ns) & (clock >= o['ns'][oi]) & (o['request'][oi] < np.arange(len(c))) & o['ok'][oi]
  ok &= np.r_[False, (np.diff(available) > 0) & (np.diff(available) <= 35 * MS)]
  ok &= np.r_[False, (np.diff(fid) >= 0) & (np.diff(fid) <= 1)]
  for name in t.dtype.names:
    if t[name].dtype.kind == 'f':
      ok &= np.isfinite(t[name])
  t['ok'] = ok

  # A newly observed hand, blinker, lead, fault or conflicting model must
  # cancel pending corrections, even between planner publications.
  state = r['carState']
  hand = state.pressed | (abs(state.torque) >= 100) | state.blink | state.fault | state.blind | ~state.valid | ~np.isfinite(state.torque)
  radar, radar_ok = previous(r['radarState'], clock, 150 * MS)
  # A newer model may already be visible while its plan has not yet been
  # published. Check only its raw geometry here, never its later plan.
  near = model.geom[:, 5, 0] - (model.geom[:, 1, 0] + model.geom[:, 2, 0]) * 0.5
  reliable = (model.prob >= 0.8).all(axis=1) & (model['std'] <= 0.2).all(axis=1)
  # Require the same observation for an extra decision. A newer model
  # and its older plan still drive the stock path. They cannot be paired
  # for deciding whether a new correction is consistent with intent.
  t['waiting'] = mi != fid
  wrong = ~(near[mi] * z['error'][fid] > 0) | ~reliable[mi] | (available - model.ns[mi] >= 85 * MS)
  wrong |= (mi < fid) | (mi > fid + 1) | (available - model.ns[fid] >= 85 * MS)
  t['inhibit'] = ~ok | recent(state.ns[hand], clock, 2 * NS) | ~radar_ok | radar.near | (v < 60 / 3.6)
  t['inhibit'] |= (abs(o['torque'][oi]) >= 0.8) | model.turn[mi] | wrong | (plan.gates != 0)
  return Timeline(t.view(np.recarray), o.view(np.recarray), z.view(np.recarray))
