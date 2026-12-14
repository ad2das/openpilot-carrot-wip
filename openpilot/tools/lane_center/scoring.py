"""Retrospective scoring only. Never feed these labels into the observer or replay."""

from dataclasses import dataclass

import numpy as np

from openpilot.tools.lane_center.observe import GAP, LONG, OFFSET, Observations, intervals, streak
from openpilot.tools.lane_center.records import NS, Recording
from openpilot.tools.lane_center.replay import CHECKS, Replay, describe_checks
from openpilot.tools.lane_center.tracking import Tracking

BANDS = {'0-20': (0, 20), '20-60': (20, 60), '60-100': (60, 100), '60+': (60, np.inf), '100+': (100, np.inf)}


@dataclass
class Results:
  center: np.ndarray
  summary: list[dict]
  episodes: list[dict]
  markers: list[dict]
  turns: list[dict]
  drops: list[dict]
  exclusions: list[dict]
  driver_windows: list[dict]


def center_spans(ns, segment, raw):
  """Half-open supports of the 0.5 s median, clipped to a valid run in one file."""
  lo = np.full(len(ns), -1, dtype=np.int64)
  hi = np.full(len(ns), -1, dtype=np.int64)
  before = ns.searchsorted(ns - NS // 4)
  after = ns.searchsorted(ns + NS // 4, 'right')
  for block in intervals(ns, np.where(np.isfinite(raw), segment + 1, 0)):
    lo[block] = np.maximum(before[block], block.start)
    hi[block] = np.minimum(after[block], block.stop)
  return lo, hi


def center_labels(ns, segment, raw):
  """Centered 0.5 s median. Do not bridge files, invalid geometry or gaps."""
  result = np.full(len(ns), np.nan)
  lo, hi = center_spans(ns, segment, raw)
  for i in np.flatnonzero(lo >= 0):
    result[i] = np.median(raw[lo[i] : hi[i]])
  return result


def avg(values, weights):
  keep = np.isfinite(values) & (weights > 0)
  if not keep.any():
    return None
  return float(np.average(values[keep], weights=weights[keep]))


def _tracking(trace, mask):
  chosen = mask[trace.model_index] & trace.valid & (trace.dt > 0)
  dt = trace.dt[chosen]
  row = {'ticks': int(chosen.sum()), 'tick_s': float(dt.sum()), 'recorded_ticks': int(trace.ids['traced'][chosen].sum())}
  for name, a in trace.terms.items():
    if a.dtype == bool or name in ('opposed_late', 'saturated'):
      values = a[chosen]
      row[name + '_s'] = float(dt[values == 1].sum()) if np.isfinite(values).any() else None
    else:
      row[name] = avg(a[chosen], dt)
  return row


def _components(obs, replay, mask):
  common = mask & np.logical_and.reduce([np.isfinite(v) for v in replay.modes.values()])
  rec = {'map_s': float(obs.dt[common].sum())}
  for key, values in replay.modes.items():
    rec['map_' + key] = avg(values[common], obs.dt[common])
  for name, flag in replay.conflicts.items():
    rec[name + '_s'] = float(obs.dt[mask & flag].sum())
  off = mask & replay.dropped
  rec['drops'] = int(off.sum())
  rec['unknown_drops'] = int((off & ~replay.known).sum())
  for bit, name in CHECKS.items():
    rec['drop_' + name] = int(np.count_nonzero(replay.checks[off & replay.known] & bit))
  for name in ('residual', 'avoid', 'driver', 'near_limit', 'blind'):
    rec[name + '_s'] = float(obs.dt[mask & obs.flags[name]].sum())
  return rec


def _turns(obs, y, replay):
  # Group continuous turns by direction, *before* filtering driver activity.
  # Post-turn residual observation is censored at a gap, next turn or file end.
  ns, dt = obs.ns, obs.dt
  turning = (abs(obs.road) >= 0.3) & (obs.kph >= 60) & np.isfinite(y)
  turns = np.where(turning, np.sign(obs.road), 0)
  for run in intervals(ns, turns):
    if dt[run].sum() < 1.0:
      continue
    start, stop = run.start, run.stop
    inward = y[run] * turns[start]
    good = obs.eligible[run] & np.isfinite(inward) & (dt[run] > 0)
    peak = start + int(np.argmax(abs(obs.road[run])))
    after = stop
    status = 'end'
    if stop < len(ns):
      while after < len(ns):
        if ns[after] - ns[after - 1] > GAP or dt[after - 1] == 0 or not replay.known[after] or not obs.geometry_ok[after] or not obs.active[after]:
          status = 'unknown'
          break
        if abs(obs.road[after]) >= 0.3:
          status = 'next_turn'
          break
        if ns[after] - ns[stop] >= 3 * NS and not replay.latched[after] and not obs.flags['residual'][after]:
          status = 'observed'
          break
        after += 1
    tail = slice(stop, after)
    valid_tail = obs.eligible[tail]
    opposing = np.sign(obs.road[start]) * (obs.plan.total[run] - obs.plan.extra[run] - obs.plan.hybrid[run]) * (obs.kph[run] / 3.6) ** 2 < -0.01
    entry = (ns[run] < ns[start] + NS) & good & opposing & obs.paired[run]
    inside = np.flatnonzero(good & (inward > OFFSET))
    outside = np.flatnonzero(good & (inward < -OFFSET))
    # Require an uninterrupted usable stretch for a confirmed reversal.
    # A loss of lane confidence between opposite extremes is not a crossing.
    sequence = ''
    for span in intervals(ns[run], good):
      excursion = inward[span]
      sides = np.sign(excursion[abs(excursion) > OFFSET])
      if len(sides) and (sides != sides[0]).any():
        sequence = 'in_out' if sides[0] > 0 else 'out_in'
        break
    yield {
      'start_ns': int(ns[start]),
      'end_ns': int(ns[stop - 1] + round(dt[stop - 1] * NS)),
      'side': 'R' if turns[start] > 0 else 'L',
      'seconds': float(dt[run].sum()),
      'valid_s': float(dt[run][good].sum()),
      'peak_road_ns': int(ns[peak]),
      'peak_road': float(obs.road[peak]),
      'pre_driver': bool(obs.flags['driver'][start]),
      'distance_m': float(dt[run] @ obs.kph[run] / 3.6),
      'reversal': sequence,
      'peak_inside_cm': float(100 * max(0, inward[good].max())) if good.any() else None,
      'peak_outside_cm': float(100 * max(0, -inward[good].min())) if good.any() else None,
      'inside20_s': float(dt[run][good & (inward > 0.20)].sum()),
      'outside20_s': float(dt[run][good & (inward < -0.20)].sum()),
      'inside30_s': float(dt[run][good & (inward > 0.30)].sum()),
      'outside30_s': float(dt[run][good & (inward < -0.30)].sum()),
      'both_sides': bool(len(inside) and len(outside)),
      'entry_against_turn_toward_s': float(dt[run][entry & (inward > 0.02)].sum()),
      'entry_against_turn_away_s': float(dt[run][entry & (inward < -0.02)].sum()),
      'tail_status': status,
      'tail_s': float(dt[tail].sum()),
      'tail_residual_s': float(dt[tail][obs.flags['residual'][tail]].sum()),
      'tail_peak_cm': float(100 * max(abs(y[tail][valid_tail]))) if valid_tail.any() else None,
    }


def _drops(obs, replay):
  for i in np.flatnonzero(replay.dropped):
    j = i
    while j < len(obs.ns) and obs.paired[j] and not obs.plan.active[j] and obs.ns[j] - obs.ns[j - 1] <= GAP and obs.flags['residual'][j]:
      j += 1
    yield {
      'ns': int(obs.ns[i]),
      'zone': str(obs.zone[i]),
      'kph': float(obs.kph[i]),
      'source': str(replay.source[i]),
      'checks': describe_checks(replay.checks[i]) if replay.known[i] else 'unknown',
      'latched': bool(replay.latched[i]) if replay.known[i] else None,
      'residual_s': float(obs.dt[i:j].sum()),
      'gates': int(obs.plan.gates[i]),
      'flags': '|'.join(name for name, a in obs.flags.items() if a[i]),
    }


def _driver_windows(r, obs):
  """Retrospective only. Never relabel the observer based on a later driver signal."""
  state = r['carState']
  high = np.isfinite(state.torque) & (abs(state.torque) >= 100)
  contact = state.valid & (state.pressed | high)
  # Keep every rising edge. Clip each observation to the preceding two
  # seconds, using plan publication so a later plan cannot leak into it.
  for i in np.flatnonzero(contact & ~np.r_[False, contact[:-1]]):
    end = state.ns[i]
    start = end - 2 * NS
    a, b = obs.ns.searchsorted([start - GAP, end])
    span = slice(a, b)
    left = np.maximum(obs.ns[span], start)
    right = np.minimum(obs.ns[span] + np.rint(obs.dt[span] * NS).astype(np.int64), end)
    dt = np.maximum(0, right - left) / NS
    paired = obs.paired[span] & (obs.plan.ns[span] < end)
    row = {
      'state_ns': int(end),
      'pressed': bool(state.pressed[i]),
      'column': bool(high[i]),
      'kph': float(state.v[i] * 3.6),
      'pre_s': float(dt[paired].sum()),
      'pre_active_s': float(dt[paired & obs.active[span]].sum()),
    }
    for name in ('assist', 'residual', 'near_limit', 'avoid', 'uncertain_lines', 'lane_change'):
      row['pre_' + name + '_s'] = float(dt[paired & obs.flags[name][span]].sum())
    yield row


def score(r: Recording, obs: Observations, replay: Replay, trace: Tracking) -> Results:
  m, ns, dt = r['modelV2'], obs.ns, obs.dt
  y = center_labels(ns, m.segment, np.where(m.valid & obs.geometry_ok & ~obs.flags['discontinuity'], obs.raw, np.nan))
  summary, episodes, markers, exclusions = [], [], [], []
  zones = {x: obs.zone == x for x in ('straight', 'mild', 'sharp', 'transition')}
  zones['curve'] = zones['mild'] | zones['sharp']
  for band, (lo, hi) in BANDS.items():
    speed = (obs.kph >= lo) & (obs.kph < hi)
    for zone, where in zones.items():
      mask = speed & where & obs.eligible & np.isfinite(y) & (dt > 0)
      recorded = float(dt[speed & where & obs.active].sum())
      seconds = float(dt[mask].sum())
      state = np.where(mask & (abs(y) > OFFSET), np.sign(y), 0)
      label = np.zeros(len(ns), int)
      sides = {'L': [], 'R': []}
      for run in intervals(ns, state):
        length = float(dt[run].sum())
        if ns[run.stop] - ns[run.start] < LONG * NS:
          continue
        side = 'L' if state[run.start] < 0 else 'R'
        sides[side].append(length)
        peak = run.start + int(np.argmax(abs(y[run])))
        label[run] = peak + 1
        if zone not in ('straight', 'curve'):
          continue
        use = np.zeros(len(ns), bool)
        use[run] = True
        event = dict(
          band=band,
          zone=zone,
          side=side,
          start_ns=int(ns[run.start]),
          peak_ns=int(ns[peak]),
          end_ns=int(ns[run.stop]),
          segment=int(m.segment[peak]),
          frame=int(m.frame[peak]),
          peak_cm=float(y[peak] * 100),
          seconds=length,
          mean_kph=avg(obs.kph[run], dt[run]),
          raw_cm=float(obs.raw[peak] * 100),
          forecast_15_cm=float(obs.profile[peak, 3] * 100),
          forecast_30_cm=float(obs.profile[peak, 6] * 100),
          peak_profile=str(obs.intent[peak]),
          **_components(obs, replay, use),
          **_tracking(trace, use),
        )
        episodes.append(event)

      # Timer uses only raw observations. Future data are used solely for the
      # outcome (including censoring), never to start or continue a streak.
      if zone in ('straight', 'curve'):
        live = speed & where & obs.eligible & (abs(obs.raw) > OFFSET)
        sign = np.where(live, np.sign(obs.raw), 0)
        reached = streak(ns, sign) >= 1.0
        seen = set()
        for i in np.flatnonzero(reached & ~np.r_[False, reached[:-1]]):
          hit = label[i] if np.sign(y[i]) == sign[i] else 0
          end = int(ns.searchsorted(ns[i] + NS))
          if hit:
            outcome = 'repeat' if hit in seen else 'matched'
            seen.add(hit)
          else:
            outcome = 'unknown' if end == len(ns) or not mask[i : end + 1].all() else 'other'
          markers.append(
            {
              'band': band,
              'zone': zone,
              'model_ns': int(ns[i]),
              'plan_ns': int(obs.plan.ns[i]) if obs.paired[i] else None,
              'side': 'L' if sign[i] < 0 else 'R',
              'outcome': outcome,
              'peak_ns': int(ns[hit - 1]) if hit else None,
              'profile': str(obs.intent[i]),
              'flags': '|'.join(name for name, a in obs.flags.items() if a[i]),
            }
          )

      long_s = float(dt[label > 0].sum())
      p90 = None
      if seconds:
        order = np.argsort(abs(y[mask]))
        p90 = float(abs(y[mask][order][np.cumsum(dt[mask][order]).searchsorted(0.90 * seconds)]) * 100)

      def pct(cond, selection=mask, total=seconds):
        return float(100 * dt[selection & cond].sum() / total) if total else None

      summary.append(
        dict(
          band=band,
          zone=zone,
          active_s=recorded,
          seconds=seconds,
          within10_pct=pct(abs(y) <= 0.10),
          over20_pct=pct(abs(y) > 0.20),
          over30_pct=pct(abs(y) > 0.30),
          mean_cm=avg(100 * y[mask], dt[mask]),
          p90_cm=p90,
          left=len(sides['L']),
          right=len(sides['R']),
          longest_left_s=max(sides['L'], default=0.0),
          longest_right_s=max(sides['R'], default=0.0),
          long_s=long_s,
          long_pct=pct(label > 0),
          excess_cm_s=float(100 * np.maximum(0, abs(y[mask]) - OFFSET) @ dt[mask]),
          **_components(obs, replay, mask),
          **_tracking(trace, mask),
        )
      )
      if zone in ('straight', 'curve') and long_s:
        summary[-1].update({f'long_{k}': v for k, v in {**_components(obs, replay, label > 0), **_tracking(trace, label > 0)}.items()})

    for name, flag in obs.flags.items():
      b = speed & flag
      exclusions.append(
        {
          'band': band,
          'reason': name,
          'seconds': float(dt[b].sum()),
          'scored_s': float(dt[b & obs.eligible].sum()),
          'residual_s': float(dt[b & obs.flags['residual']].sum()),
          'active_assist_s': float(dt[b & obs.flags['assist']].sum()),
        }
      )
  return Results(y, summary, episodes, markers, list(_turns(obs, y, replay)), list(_drops(obs, replay)), exclusions, list(_driver_windows(r, obs)))
