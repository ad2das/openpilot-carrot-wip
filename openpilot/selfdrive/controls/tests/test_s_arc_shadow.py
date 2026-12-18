"""S-arc shadow wiring: real capnp messages, synthetic data only (no log data in the repo)."""
import numpy as np
import pytest

from openpilot.cereal import messaging
from openpilot.selfdrive.controls.lib import s_arc_io as sio
from openpilot.selfdrive.controls.lib.s_arc import BIT_NAMES, ENTRY_FAIL_NAMES, SArc
from openpilot.selfdrive.controls.lib.s_arc_io import SArcShadow, unpack_scalars
from openpilot.selfdrive.modeld.constants import ModelConstants

X_IDXS = np.asarray(ModelConstants.X_IDXS, dtype=np.float64)
T_IDXS = np.asarray(ModelConstants.T_IDXS, dtype=np.float64)
N_PTS = len(X_IDXS)
_KEEP = []  # keeps serialized Event readers (and their buffers) alive for the session


class _Sm:
  """SubMaster stand-in: subscriptable messages plus the seen / alive / valid / logMonoTime maps."""

  def __init__(self, msgs, log_mono=None, alive=None, valid=None):
    self._m = msgs
    self.seen = {'carControl': True}
    self.logMonoTime = dict(log_mono or {})
    if alive is not None:
      self.alive = dict(alive)
    if valid is not None:
      self.valid = dict(valid)

  def __getitem__(self, key):
    return self._m[key]


def _reader(ev, service):
  r = messaging.log_from_bytes(ev.to_bytes())
  _KEEP.append(r)
  return getattr(r, service)


def make_md(k_road, offset=0.0):
  """Synthetic modelV2 reader: road centre curvature k_road, lanes at -/+1.8 m, edges -/+1.5 m."""
  ev = messaging.new_message('modelV2')
  md = ev.modelV2
  yc = 0.5 * k_road * X_IDXS * X_IDXS
  pos_x = 20.0 * T_IDXS
  md.position.x = pos_x.tolist()
  md.position.y = (0.5 * k_road * pos_x * pos_x).tolist()
  md.position.z = [0.0] * N_PTS
  md.position.t = T_IDXS.tolist()
  md.position.yStd = [0.1] * N_PTS
  md.orientation.x = [0.0] * N_PTS
  md.orientation.y = [0.0] * N_PTS
  md.orientation.z = [0.0] * N_PTS
  md.velocity.x = [20.0] * N_PTS
  md.velocity.y = [0.0] * N_PTS
  md.velocity.z = [0.0] * N_PTS
  md.orientationRate.x = [0.0] * N_PTS
  md.orientationRate.y = [0.0] * N_PTS
  md.orientationRate.z = [k_road * 20.0] * N_PTS
  md.acceleration.x = [0.0] * N_PTS

  md.init('laneLines', 4)
  lane_offs = (-3.6, -1.8, 1.8, 3.6)
  for i, off in enumerate(lane_offs):
    ln = md.laneLines[i]
    ln.x = X_IDXS.tolist()
    ln.y = (yc + off + offset).tolist()
    ln.z = [0.0] * N_PTS
    ln.t = T_IDXS.tolist()
  md.laneLineProbs = [0.1, 0.9, 0.9, 0.1]
  md.laneLineStds = [0.1, 0.1, 0.1, 0.1]

  md.init('roadEdges', 2)
  edge_y = (yc - 1.8 + offset - 1.5, yc + 1.8 + offset + 1.5)
  for i in range(2):
    re = md.roadEdges[i]
    re.x = X_IDXS.tolist()
    re.y = edge_y[i].tolist()
    re.z = [0.0] * N_PTS
    re.t = T_IDXS.tolist()
  md.roadEdgeStds = [0.3, 0.3]

  md.action.desiredCurvature = k_road
  return _reader(ev, 'modelV2')


def make_sm(md, lat=True, atc_type='', sat=False, leads=None, alive=None, valid=None,
            radar_mt=7001, controls_mt=7002):
  cs_ev = messaging.new_message('carState')
  cs_ev.carState.vEgo = 20.0
  cs_ev.carState.steeringPressed = False
  cs_ev.carState.steeringTorque = 0.0
  cs_ev.carState.leftBlinker = False
  cs_ev.carState.rightBlinker = False
  cs_ev.carState.leftBlindspot = False
  cs_ev.carState.rightBlindspot = False

  cc_ev = messaging.new_message('carControl')
  cc_ev.carControl.latActive = bool(lat)

  ct_ev = messaging.new_message('controlsState')
  ct_ev.controlsState.lateralControlState.init('torqueState').saturated = bool(sat)

  rs_ev = messaging.new_message('radarState')
  if leads:
    for lead_name, vals in leads.items():
      lead = getattr(rs_ev.radarState, lead_name)
      for k, v in vals.items():
        setattr(lead, k, v)

  cm_ev = messaging.new_message('carrotMan')
  cm_ev.carrotMan.atcType = atc_type

  msgs = {'modelV2': md}
  for name, ev in (('carState', cs_ev), ('carControl', cc_ev), ('controlsState', ct_ev),
                   ('radarState', rs_ev), ('carrotMan', cm_ev)):
    msgs[name] = _reader(ev, name)
  return _Sm(msgs, log_mono={'radarState': radar_mt, 'controlsState': controls_mt},
             alive=alive, valid=valid)


def _new_lp(lcb):
  ev = messaging.new_message('lateralPlan')
  lp = ev.lateralPlan
  lp.laneCenterBlendCurvature = lcb
  return ev, lp


def _bits(o, names):
  b = 0
  for i, nm in enumerate(names):
    if o[nm]:
      b |= 1 << i
  return b


def test_frame_round_trip():
  md = make_md(0.004)
  sm = make_sm(md, lat=True)
  lp_ev, lp = _new_lp(1.234e-4)
  shadow = SArcShadow()
  seen = {}
  orig = shadow.sarc.update

  def spy(f):
    seen['f'] = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in f.items()}
    return orig(f)

  shadow.sarc.update = spy
  shadow.step(sm, lp)
  assert int(lp.sArcStatus) == 1

  lp_reader = _reader(lp_ev, 'lateralPlan')
  f2 = sio.frame_from_log(md, lp_reader)
  assert f2 is not None
  f1 = seen['f']
  assert set(f1) == set(f2)
  for k in sorted(f1):
    a, b = f1[k], f2[k]
    if isinstance(a, np.ndarray):
      assert isinstance(b, np.ndarray) and np.array_equal(a, b), k
    elif isinstance(a, float) and np.isnan(a):
      assert isinstance(b, float) and np.isnan(b), k
    else:
      assert a == b, k


def test_twin_replay_bit_exact():
  shadow = SArcShadow()
  twin = SArc(alpha_max=0.50, d_max=0.25)
  flt_fields = (('sArcAlpha', 'alpha'), ('sArcU', 'u'), ('sArcKArc', 'k_arc'), ('sArcKFf', 'k_ff'),
                ('sArcBeta', 'beta'), ('sArcKBarS', 'k_bar_s'), ('sArcAI', 'AI'),
                ('sArcABar', 'a_bar'), ('sArcMaxDev', 'max_dev'))
  max_alpha = 0.0
  for frame in range(400):
    k_road = 0.004 if (frame // 40) % 2 == 0 else 0.002
    md = make_md(k_road)
    sm = make_sm(md, lat=True)
    lp_ev, lp = _new_lp(k_road * 0.25)
    shadow.step(sm, lp)
    st = int(lp.sArcStatus)
    if st in (2, 3):
      twin.reset()
      continue
    assert st == 1, frame
    lp_reader = _reader(lp_ev, 'lateralPlan')
    f = sio.frame_from_log(md, lp_reader)
    o = twin.update(f)
    for field, key in flt_fields:
      assert float(getattr(lp, field)) == float(np.float32(o[key])), (frame, field)
    assert int(lp.sArcBits) == _bits(o, BIT_NAMES), frame
    assert int(lp.sArcEntryFail) == _bits(o, ENTRY_FAIL_NAMES), frame
    assert bool(lp.sArcCok) == bool(o['cok']), frame
    assert bool(lp.sArcEntryOk) == bool(o['entry_ok']), frame
    max_alpha = max(max_alpha, float(lp.sArcAlpha))
  assert max_alpha == 0.5


def test_lat_inactive_alpha_zero():
  shadow = SArcShadow()
  t0_lat_bit = 1 << BIT_NAMES.index('T0_lat')
  for frame in range(200):
    md = make_md(0.004)
    sm = make_sm(md, lat=False)
    lp_ev, lp = _new_lp(0.001)
    shadow.step(sm, lp)
    assert int(lp.sArcStatus) == 1, frame
    assert float(lp.sArcAlpha) == 0.0, frame
    assert float(lp.sArcU) == 0.0, frame
    assert int(lp.sArcBits) & t0_lat_bit, frame


def test_atc_bit():
  g7_bit = 1 << BIT_NAMES.index('G7')
  for atc_type, expected in (('turn left', True), ('', False), ('none', False)):
    md = make_md(0.004)
    sm = make_sm(md, lat=True, atc_type=atc_type)
    lp_ev, lp = _new_lp(0.0)
    SArcShadow().step(sm, lp)
    assert int(lp.sArcStatus) == 1, atc_type
    assert bool(int(lp.sArcBits) & g7_bit) == expected, atc_type


def test_bad_shape_skipped():
  md = _reader(messaging.new_message('modelV2'), 'modelV2')
  sm = make_sm(md, lat=True)
  lp_ev, lp = _new_lp(0.0)
  shadow = SArcShadow()
  shadow.step(sm, lp)
  assert int(lp.sArcStatus) == 2
  assert int(lp.sArcErrors) == 0
  assert len(lp.sArcIn) == 0


def test_exception_isolated(monkeypatch):
  shadow = SArcShadow()
  for _ in range(40):
    md = make_md(0.004)
    sm = make_sm(md, lat=True)
    lp_ev, lp = _new_lp(0.001)
    shadow.step(sm, lp)

  orig = shadow.sarc.update

  def boom(f):
    raise RuntimeError('injected')

  monkeypatch.setattr(shadow.sarc, 'update', boom)
  md_bad = make_md(0.004)
  sm_bad = make_sm(md_bad, lat=True)
  lp_bad_ev, lp_bad = _new_lp(0.001)
  shadow.step(sm_bad, lp_bad)
  assert int(lp_bad.sArcStatus) == 3
  assert int(lp_bad.sArcErrors) == 1
  assert float(shadow.sarc.alpha) == 0.0
  assert float(shadow.sarc.u_prev) == 0.0

  monkeypatch.setattr(shadow.sarc, 'update', orig)
  md_next = make_md(0.004)
  sm_next = make_sm(md_next, lat=True)
  lp_next_ev, lp_next = _new_lp(0.001)
  shadow.step(sm_next, lp_next)
  assert int(lp_next.sArcStatus) == 1

  fresh = SArcShadow()
  lp_fresh_ev, lp_fresh = _new_lp(0.001)
  fresh.step(sm_next, lp_fresh)

  fields = ('sArcAlpha', 'sArcU', 'sArcKArc', 'sArcKFf', 'sArcBeta', 'sArcKBarS', 'sArcAI',
            'sArcABar', 'sArcMaxDev', 'sArcBits', 'sArcEntryFail', 'sArcCok', 'sArcEntryOk', 'sArcIn')
  for field in fields:
    a = getattr(lp_next, field)
    b = getattr(lp_fresh, field)
    if field == 'sArcIn':
      assert list(a) == list(b), field
    else:
      assert a == b, field


def test_sat_and_leads_mapping():
  md = make_md(0.002)
  leads = {
    'leadLeft': {'status': True, 'dRel': 12.5, 'yRel': -0.5, 'vRel': 1.5},
    'leadRight': {'status': True, 'dRel': 30.0, 'yRel': 0.5, 'vRel': -2.0},
  }
  sm = make_sm(md, lat=True, sat=True, leads=leads)
  lp_ev, lp = _new_lp(0.0)
  SArcShadow().step(sm, lp)
  assert int(lp.sArcStatus) == 1
  sc = unpack_scalars(list(lp.sArcIn))
  assert sc['sat'] is True
  assert sc['ll_st'] is True
  assert sc['ll_d'] == 12.5
  assert sc['ll_y'] == -0.5
  assert sc['ll_v'] == 1.5
  assert sc['lr_st'] is True
  assert sc['lr_d'] == 30.0
  assert sc['lr_y'] == 0.5
  assert sc['lr_v'] == -2.0
  assert sc['l1_st'] is False


def test_carcontrol_unseen_forces_lat_false():
  md = make_md(0.004)
  sm = make_sm(md, lat=True)
  sm.seen = {}  # carControl not yet seen: latActive expression evaluates False
  lp_ev, lp = _new_lp(0.0)
  SArcShadow().step(sm, lp)
  assert int(lp.sArcStatus) == 1
  assert float(lp.sArcAlpha) == 0.0
  assert int(lp.sArcBits) & (1 << BIT_NAMES.index('T0_lat'))
  assert unpack_scalars(list(lp.sArcIn))['lat'] is False


def test_skipped_resets_active_state():
  shadow = SArcShadow()
  reached = False
  for frame in range(400):
    k_road = 0.004 if (frame // 40) % 2 == 0 else 0.002
    md = make_md(k_road)
    sm = make_sm(md, lat=True)
    lp_ev, lp = _new_lp(k_road * 0.25)
    shadow.step(sm, lp)
    assert int(lp.sArcStatus) == 1, frame
    if float(lp.sArcAlpha) == 0.5:
      reached = True
      break
  assert reached

  md_bad = _reader(messaging.new_message('modelV2'), 'modelV2')
  sm_bad = make_sm(md_bad, lat=True)
  lp_bad_ev, lp_bad = _new_lp(0.0)
  shadow.step(sm_bad, lp_bad)
  assert int(lp_bad.sArcStatus) == 2
  assert float(shadow.sarc.alpha) == 0.0
  assert float(shadow.sarc.u_prev) == 0.0

  md_next = make_md(0.004)
  sm_next = make_sm(md_next, lat=True)
  lp_next_ev, lp_next = _new_lp(0.001)
  shadow.step(sm_next, lp_next)
  assert int(lp_next.sArcStatus) == 1
  fresh = SArcShadow()
  lp_fresh_ev, lp_fresh = _new_lp(0.001)
  fresh.step(sm_next, lp_fresh)
  fields = ('sArcAlpha', 'sArcU', 'sArcKArc', 'sArcKFf', 'sArcBeta', 'sArcKBarS', 'sArcAI',
            'sArcABar', 'sArcMaxDev', 'sArcBits', 'sArcEntryFail', 'sArcCok', 'sArcEntryOk', 'sArcIn')
  for field in fields:
    a = getattr(lp_next, field)
    b = getattr(lp_fresh, field)
    if field == 'sArcIn':
      assert list(a) == list(b), field
    else:
      assert a == b, field


def test_src_flags():
  md = make_md(0.004)
  sm = make_sm(md, lat=True, alive={'radarState': True, 'carState': True},
               valid={'radarState': True})
  lp_ev, lp = _new_lp(0.0)
  SArcShadow().step(sm, lp)
  assert int(lp.sArcStatus) == 1
  assert int(lp.sArcSrcFlags) == 0b10011
  assert int(lp.sArcRadarMonoTime) == int(sm.logMonoTime['radarState'])
  assert int(lp.sArcControlsMonoTime) == int(sm.logMonoTime['controlsState'])

  md2 = make_md(0.004)
  sm2 = make_sm(md2, lat=True)
  assert not hasattr(sm2, 'alive') and not hasattr(sm2, 'valid')
  lp2_ev, lp2 = _new_lp(0.0)
  shadow2 = SArcShadow()
  shadow2.step(sm2, lp2)
  assert int(lp2.sArcStatus) == 1
  assert int(lp2.sArcErrors) == 0
  assert int(lp2.sArcSrcFlags) == 0
  assert int(lp2.sArcRadarMonoTime) == int(sm2.logMonoTime['radarState'])
  assert int(lp2.sArcControlsMonoTime) == int(sm2.logMonoTime['controlsState'])
