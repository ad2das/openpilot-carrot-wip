"""Read-only stock replay and decomposition of the recorded corrections."""

from dataclasses import dataclass
import json

import numpy as np

from openpilot.selfdrive.controls.lib import lane_center_blend as lcb
from openpilot.tools.lane_center.observe import GAP, TERMS, Observations, planner_inputs, previous
from openpilot.tools.lane_center.records import MS, Recording

CHECKS = {
  lcb.REC_DISABLED: 'disabled',
  lcb.REC_NO_PROFILE: 'no_profile',
  lcb.REC_CURVE: 'curve',
  lcb.REC_GATE: 'gate',
  lcb.REC_DRIVER: 'driver',
  lcb.REC_SIGN: 'sign',
  lcb.REC_MONO: 'monotonicity',
  lcb.REC_RETRACT: 'retraction',
  lcb.REC_RATE_AWAY: 'rate_away',
  lcb.REC_BELOW_ON: 'below_on',
  lcb.REC_ABOVE_MAX: 'above_max',
  lcb.REC_WIDTH: 'width',
  lcb.REC_HOLD: 'hold',
  lcb.REC_ENTER: 'entering',
  lcb.REC_BELOW_OFF: 'below_off',
}


def describe_checks(checks):
  return '|'.join(name for bit, name in CHECKS.items() if checks & bit)


@dataclass
class Replay:
  source: np.ndarray
  checks: np.ndarray
  latched: np.ndarray
  known: np.ndarray
  dropped: np.ndarray
  modes: dict[str, np.ndarray]
  conflicts: dict[str, np.ndarray]
  audit: dict


def _table(values):
  if isinstance(values, dict):
    values = values.get('t') if values.get('v') == lcb.MAP_VERSION else None
  try:
    data = np.array(values, float)
    if data.shape == lcb.KNOTS.shape and np.isfinite(data).all() and (abs(data) <= lcb.OFFSET_MAX).all():
      return data
  except (ValueError, TypeError, OverflowError):
    pass
  return None


def _project(offset, v, weight):
  look = np.clip(v * lcb.LOOKAHEAD_S, lcb.LOOKAHEAD_MIN, lcb.LOOKAHEAD_MAX)
  return np.clip(2 * weight * offset / look**2, -lcb.LAT_ACCEL_MAX / v**2, lcb.LAT_ACCEL_MAX / v**2)


def _step(instance, enabled, recenter, lane, v, probs, geom, change, pressed, active):
  lx, left, right, t, x, y = geom
  instance.update(enabled, lane, v, *probs, lx, left, right, t, x, y, change, pressed, recenter_enabled=recenter, lat_active=active)


def replay(r: Recording, obs: Observations) -> Replay:
  """Preserve planner state across files, even while disengaged.

  Historical logs have no planner input IDs. Carry that uncertainty through
  the entire run. A broken stream cannot resume exact history at the next row.
  """
  m, p = r['modelV2'], obs.plan
  n = len(m)
  stamped = p.frame > 0
  # A plan can be invalid during startup but still advance internal state.
  # Missing or ambiguous model references are zeroed by observe().
  cs, cc, ok = planner_inputs(r, p)
  ok &= (p.model == m.ns) & (p.ns >= m.ns) & obs.geometry_ok & np.isfinite(cs.v)
  ok &= np.isfinite(m.prob).all(1) & np.isfinite(m['std']).all(1)
  turn, turn_ok = previous(r['carrotMan'], m.ns, 200 * MS)
  changing = np.where(stamped, p.turn, m.turn | (turn_ok & turn.turn))
  cfg = r.settings
  legacy = cfg.get('UseLaneLineSpeed') == '0' and all(cfg.get(k) in ('0', '1') for k in ('LaneCenterBlend', 'LaneRecenterAssist'))
  enabled = np.where(stamped, p.blend_on, cfg.get('LaneCenterBlend') == '1')
  assist = np.where(stamped, p.assist_on, (cfg.get('LaneRecenterAssist') == '1') & ~p.lanes)
  seed = None
  if not stamped[0] and legacy and r.segments and r.segments[0] == 0:
    try:
      seed = _table(json.loads(cfg.get('LaneCenterBlendMap', 'null')))
    except ValueError:
      pass
  ref = cold = None
  checks = np.zeros(n, np.uint16)
  latched, active, reproduced = np.zeros((3, n), bool)
  frozen, relearn, total, extra, weight, offset = np.full((6, n), np.nan)
  gates = np.zeros(n, np.uint16)
  for j in range(n):
    restart = stamped[j] and p.frame[j] == 1
    if restart:
      seed = _table(r.start_tables.get(p.ns[j]))
    if restart or j == 0:
      ref = lcb.LaneCenterBlend(seed) if seed is not None else None
      cold = lcb.LaneCenterBlend()
    elif (
      stamped[j] != stamped[j - 1]
      or p.ns[j] <= p.ns[j - 1]
      or (stamped[j] and p.frame[j] != int(p.frame[j - 1]) + 1)
      or (not stamped[j] and p.ns[j] - p.ns[j - 1] > GAP)
    ):
      ref = None
    if not ok[j]:
      ref = None
    if ref is None:
      continue
    if not restart and j and enabled[j] and not enabled[j - 1]:
      ref.reset()
      cold.reset()
    geom = m.geom[j].astype(float)
    lx, left, right = geom[:3]
    v = max(1.0, float(cs.v[j]))
    widths = np.interp(np.array([0.0, 1.5, 3.0]) * (v + 7.0), lx, right - left)
    confidence = np.interp(widths.max(), [4.5, 6.0], [1.0, 0.0]) * np.interp(m['std'][j], [0.15, 0.3], [1.0, 0.0])
    args = (enabled[j], assist[j], p.lanes[j], v, m.prob[j] * confidence, geom, changing[j], cs.pressed[j], cc.active[j])
    _step(ref, *args)
    _step(cold, *args)
    if (ref.gates, ref.recenter_curvature, ref.w) != (cold.gates, cold.recenter_curvature, cold.w):
      raise ValueError('Cold learning changed non-map state. The projection is no longer isolated.')
    raw = float(lcb.knot_weights(ref.kappa_road) @ seed)
    if raw * ref.e < 0:
      raw *= np.interp(abs(ref.e), [lcb.WRONG_WAY_E_LO, lcb.WRONG_WAY_E_HI], [1.0, 0.0])
    frozen[j], relearn[j] = raw, cold.offset
    checks[j], latched[j] = ref.recenter_checks, ref.recenter_latched
    gates[j], active[j], extra[j] = ref.gates, ref.recenter_active, ref.recenter_curvature
    total[j], weight[j], offset[j] = ref.curvature + ref.recenter_curvature, ref.w, ref.offset
    reproduced[j] = True
  compared = reproduced & obs.paired
  delta = abs(total - (p.total - p.hybrid))
  mismatches = {
    'gates': gates != p.gates,
    'active': active != p.active,
    'weight': abs(weight - p.weight) > 1e-5,
    'offset': abs(offset - p.offset) > 0.001,
    'checks': stamped & (checks != p.checks),
    'latch': stamped & (latched != p.latched),
    'recenter': abs(extra - p.extra) > 1e-6,
    'correction': delta > 1e-6,
  }
  mismatch = np.logical_or.reduce(list(mismatches.values()))
  audit = {
    'paired': int(obs.paired.sum()),
    'recorded': int((stamped & obs.paired).sum()),
    'replayed': int(compared.sum()),
    'mismatches': {k: int((compared & a).sum()) for k, a in mismatches.items()},
    'max_error_per_m': float(delta[compared].max()) if compared.any() else None,
    'first_mismatch_ns': int(m.ns[compared & mismatch][0]) if (compared & mismatch).any() else None,
  }
  # Actual reasons take precedence. The legacy flags are hypotheses and only
  # reported where the reference agrees with the recorded plan on this frame.
  known = obs.paired & (stamped | (compared & ~mismatch & turn_ok))
  source = np.select([obs.paired & stamped, known], ['recorded', 'inferred'], default='unknown')
  checks = np.where(known, np.where(stamped, p.checks, checks), 0)
  latched = known & np.where(stamped, p.latched, latched)
  continuous = ~obs.flags['discontinuity'] & np.r_[False, obs.paired[:-1] & (np.diff(m.ns) <= GAP) & (np.diff(p.ns) > 0)]
  continuous[1:] &= ~stamped[1:] | (np.diff(p.frame.astype(np.int64)) == 1)
  dropped = continuous & obs.paired & ~p.active & np.r_[False, p.active[:-1]]

  # For all projections use recorded blending weight and recenter contribution.
  # Omit only the map term, never call update(enabled=False) as a substitute.
  usable = obs.paired & ~p.lanes & ~p.hybrid_on & (p.hybrid == 0) & ok & cs.valid & m.valid & cc.valid
  v = np.maximum(1.0, cs.v)
  trim = (p.total - p.extra - p.hybrid) * v**2
  assist_term = p.extra * v**2
  modes = {
    'logged': np.where(usable, trim + assist_term, np.nan),
    'frozen': np.where(usable & reproduced, _project(frozen, v, p.weight) * v**2 + assist_term, np.nan),
    'cold': np.where(usable & reproduced, _project(relearn, v, p.weight) * v**2 + assist_term, np.nan),
    'omit': np.where(usable, assist_term, np.nan),
  }
  side = np.sign(obs.raw)
  away = usable & (abs(obs.raw) > 0.02) & (side * trim > TERMS)
  conflicts = {
    'outward': away,
    'outward_forecast': away & (side * obs.profile[:, 3] > abs(obs.raw)),
    'opposed_by_model': away & (side * (m.dc * v**2 - obs.road) < -TERMS),
    'opposed_by_assist': away & p.active & (side * assist_term < -TERMS),
    'opposed_by_tail': away & ~p.active & (side * assist_term < -TERMS),
    'outward_assist_off': away & ~p.active,
  }
  return Replay(source, checks, latched, known, dropped, modes, conflicts, audit)
