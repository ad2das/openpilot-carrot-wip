"""S-arc shadow wiring: builds SArc's per-frame input from plannerd's messages and logs its would-be output.

SHADOW ONLY: nothing here changes a planner output. LateralPlanner.publish() calls SArcShadow.step() after
laneCenterBlendCurvature is written; step() writes only the lateralPlan.sArc* fields and never raises.
Inputs mirror build_data_from_dict (.analysis/scratch/2026-12-18-curve/neon_cs1e/cs1e_lib.py:159-236), the offline
replay that validated v2_final; kb uses the float32 laneCenterBlendCurvature exactly as that replay did.
"""
import time

import numpy as np

try:
  from openpilot.common.swaglog import cloudlog
except ImportError:  # slim CI job (pytest + numpy only) has no zmq
  cloudlog = None
from openpilot.selfdrive.controls.lib.s_arc import SArc, BIT_NAMES, ENTRY_FAIL_NAMES

SARC_ALPHA_MAX = 0.50  # Trial 1 level; logged only
SARC_D_MAX = 0.25
N_PTS = 33
IMMINENT_ATC = frozenset({'turn left', 'turn right', 'atc left', 'atc right', 'fork left', 'fork right'})  # cs1e_lib.py:45
# scalars that are not in modelV2, logged in lateralPlan.sArcIn in this order (all exact in float32)
SARC_IN_KEYS = ('v', 'lat', 'sp', 'drv', 'blk', 'bsd', 'sat', 'atc',
                'l1_st', 'l1_d', 'l1_y', 'll_st', 'll_d', 'll_y', 'll_v', 'lr_st', 'lr_d', 'lr_y', 'lr_v')
SARC_IN_BOOL = frozenset(('lat', 'sp', 'blk', 'bsd', 'sat', 'atc', 'l1_st', 'll_st', 'lr_st'))
STATUS_RAN, STATUS_SKIPPED, STATUS_ERROR = 1, 2, 3
SRC_FLAG_SERVICES = ('radarState', 'controlsState', 'carState', 'carControl', 'carrotMan')


def src_flags(sm):
  """bit 2i = alive, bit 2i+1 = valid for SRC_FLAG_SERVICES[i], as plannerd's SubMaster holds them."""
  b = 0
  alive, valid = getattr(sm, 'alive', {}), getattr(sm, 'valid', {})
  for i, s in enumerate(SRC_FLAG_SERVICES):
    if alive.get(s, False):
      b |= 1 << (2 * i)
    if valid.get(s, False):
      b |= 1 << (2 * i + 1)
  return b


def _vec(v):
  return np.array(v, dtype=np.float64)


def model_fields(md, lcb32):
  """modelV2 part of the SArc input; None when an array has the wrong shape (SArc is then not called)."""
  ll, re = md.laneLines, md.roadEdges
  if not (len(ll) == 4 and len(re) == 2 and len(md.laneLineProbs) == 4 and len(md.laneLineStds) == 4
          and len(md.roadEdgeStds) == 2):
    return None
  arrays = (ll[1].x, ll[1].y, ll[2].y, re[0].y, re[1].y, md.position.t, md.position.x, md.position.y,
            md.position.yStd, md.orientationRate.z, md.velocity.x)
  if any(len(a) != N_PTS for a in arrays):
    return None
  km = float(md.action.desiredCurvature)
  return {
    'x': _vec(ll[1].x), 'pos_t': _vec(md.position.t),
    'yL': _vec(ll[1].y), 'yR': _vec(ll[2].y),
    'pL': float(md.laneLineProbs[1]), 'pR': float(md.laneLineProbs[2]),
    'sL': float(md.laneLineStds[1]), 'sR': float(md.laneLineStds[2]),
    'eL': _vec(re[0].y), 'eR': _vec(re[1].y),
    'seL': float(md.roadEdgeStds[0]), 'seR': float(md.roadEdgeStds[1]),
    'pos_x': _vec(md.position.x), 'pos_y': _vec(md.position.y), 'pos_ystd': _vec(md.position.yStd),
    'k_plan': _vec(md.orientationRate.z) / np.maximum(_vec(md.velocity.x), 1.0),
    'km': km, 'kb': km + float(lcb32), 'desA_ct': 0.0,
    'lc_state': int(md.meta.laneChangeState.raw), 'desire': int(md.meta.desire.raw),
    'hard_brk': bool(md.meta.hardBrakePredicted),
  }


def live_scalars(cs, lat, ct, rs, atc_type):
  """the non-modelV2 scalars, as plannerd's SubMaster holds them at this model frame."""
  lcs = ct.lateralControlState
  out = {
    'v': float(cs.vEgo), 'lat': bool(lat), 'sp': bool(cs.steeringPressed), 'drv': float(cs.steeringTorque),
    'blk': bool(cs.leftBlinker) or bool(cs.rightBlinker),
    'bsd': bool(cs.leftBlindspot) or bool(cs.rightBlindspot),
    'sat': bool(lcs.which() == 'torqueState' and lcs.torqueState.saturated),
    'atc': str(atc_type).lower().strip() in IMMINENT_ATC,
  }
  for key, lead in (('l1', rs.leadOne), ('ll', rs.leadLeft), ('lr', rs.leadRight)):
    out[key + '_st'] = bool(lead.status)
    out[key + '_d'] = float(lead.dRel)
    out[key + '_y'] = float(lead.yRel)
  out['ll_v'] = float(rs.leadLeft.vRel)
  out['lr_v'] = float(rs.leadRight.vRel)
  return out


def pack_scalars(sc):
  return [float(sc[k]) for k in SARC_IN_KEYS]


def unpack_scalars(vals):
  if len(vals) != len(SARC_IN_KEYS):
    raise ValueError(f'sArcIn has {len(vals)} values, expected {len(SARC_IN_KEYS)}')
  return {k: (bool(v) if k in SARC_IN_BOOL else float(v)) for k, v in zip(SARC_IN_KEYS, vals, strict=True)}


def frame_from_log(md, lp):
  """offline: the exact input step() used, rebuilt from a logged modelV2 and the lateralPlan it produced."""
  f = model_fields(md, lp.laneCenterBlendCurvature)
  if f is None:
    return None
  f.update(unpack_scalars(list(lp.sArcIn)))
  return f


def _bits(out, names):
  b = 0
  for i, nm in enumerate(names):
    if out[nm]:
      b |= 1 << i
  return b


def write_outputs(lp, o):
  lp.sArcAlpha = float(o['alpha'])
  lp.sArcU = float(o['u'])
  lp.sArcKArc = float(o['k_arc'])
  lp.sArcKFf = float(o['k_ff'])
  lp.sArcBeta = float(o['beta'])
  lp.sArcKBarS = float(o['k_bar_s'])
  lp.sArcAI = float(o['AI'])
  lp.sArcABar = float(o['a_bar'])
  lp.sArcMaxDev = float(o['max_dev'])
  lp.sArcBits = _bits(o, BIT_NAMES)
  lp.sArcEntryFail = _bits(o, ENTRY_FAIL_NAMES)
  lp.sArcCok = bool(o['cok'])
  lp.sArcEntryOk = bool(o['entry_ok'])


class SArcShadow:
  def __init__(self):
    self.sarc = SArc(alpha_max=SARC_ALPHA_MAX, d_max=SARC_D_MAX)
    self.errors = 0

  def step(self, sm, lp):
    """lp = the lateralPlan builder after laneCenterBlendCurvature is set. Writes only lp.sArc*; never raises."""
    t0 = time.monotonic()
    status = STATUS_ERROR
    try:
      f = model_fields(sm['modelV2'], float(lp.laneCenterBlendCurvature))
      if f is None:
        # a frame SArc cannot read kills any active state, like the offline T0_nan path
        self.sarc.reset()
        status = STATUS_SKIPPED
      else:
        # same latActive expression as lateral_planner.py:586
        lat = bool(sm['carControl'].latActive) if getattr(sm, 'seen', {}).get('carControl', False) else False
        sc = live_scalars(sm['carState'], lat, sm['controlsState'], sm['radarState'], sm['carrotMan'].atcType)
        f.update(sc)
        o = self.sarc.update(f)
        write_outputs(lp, o)
        lp.sArcIn = pack_scalars(sc)
        status = STATUS_RAN
    except Exception:
      self.errors += 1
      self.sarc.reset()
      if cloudlog is not None and (self.errors == 1 or self.errors % 1000 == 0):
        try:
          cloudlog.exception('sArc shadow')
        except Exception:
          pass
    try:
      lp.sArcStatus = status
      lp.sArcErrors = self.errors
      lp.sArcMs = (time.monotonic() - t0) * 1000.0
    except Exception:
      pass
    try:
      lp.sArcRadarMonoTime = int(sm.logMonoTime['radarState'])
      lp.sArcControlsMonoTime = int(sm.logMonoTime['controlsState'])
      lp.sArcSrcFlags = src_flags(sm)
    except Exception:
      pass
