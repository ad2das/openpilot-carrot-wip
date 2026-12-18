"""S-arc v2_final clean per-frame class (port of neon_cs1e/cs1e_lib.py run_sarc_v2 with V2_FINAL_KW baked in).

Input contract (one modelV2 frame; body frame +y right, +kappa right, radar yRel +left):
  f = exactly the per-frame fields build_data_from_dict(d, same_frame_lcb=True) produces:
    x        (33,) float64  lane line x grid [m, +forward]
    pos_t    (33,) float64  position sample times [s]
    yL,yR    (33,) float64  left/right lane line y [m, +right]
    pL,pR    float          left/right lane line probability
    sL,sR    float          left/right lane line std [m]
    eL,eR    (33,) float64  left/right road edge y [m, +right]
    seL,seR  float          left/right road edge std [m]
    pos_x,pos_y,pos_ystd (33,) float64  position samples x,y [m]
    k_plan   (33,) float64  planned curvature [1/m, +right]
    km       float          model desired curvature [1/m, +right]
    kb       float          kappa_base = km + same-frame lateralPlan laneCenterBlendCurvature [1/m, +right]
    desA_ct  float          controls torque desired lateral accel [m/s^2] (unused here)
    v        float          ego speed [m/s]
    lat,sp   bool           latActive, steeringPressed
    drv      float          steeringTorque
    blk,bsd  bool           blinker (either), blindspot (either)
    lc_state int            laneChangeState
    desire   int            desire
    hard_brk bool           hardBrakePredicted
    sat      bool           torque saturated
    atc      bool           imminent ATC veto
    l1_st,l1_d,l1_y         leadOne status, dRel [m], yRel [m, +left]
    ll_st,ll_d,ll_y,ll_v    leadLeft status, dRel [m], yRel [m, +left], vRel [m/s]
    lr_st,lr_d,lr_y,lr_v    leadRight status, dRel [m], yRel [m, +left], vRel [m/s]

Output dict per frame:
  alpha, u, kappa_cmd (= kb + u), k_cmd_ff, k_arc, k_ff, k_fb, k_bar_s, k_near, beta,
  y_err, psi_err, AI, a_bar, max_dev, cok, entry_ok, every Tier 0/1/2 bit by name
  (BIT_NAMES), every entry-fail bit by name (ENTRY_FAIL_NAMES; bool, True = failed).
  y_err/psi_err are 0.0 on frames where cok is False (undefined in the oracle).
"""
import math

import numpy as np

# ---- constants from neon_cs1e/cs1e_lib.py (line cited) ----
DT_MDL = 0.05                      # cs1e_lib.py:24
W_HALF = 0.99                      # cs1e_lib.py:25
PAINT_BUF = 0.25                   # cs1e_lib.py:26
EDGE_BUF = 0.45                    # cs1e_lib.py:27
SAFE_WN = 0.40                     # cs1e_lib.py:30
SAFE_ZETA = 1.00                   # cs1e_lib.py:31

ALPHA_MAX_DEFAULT = 0.50           # BRIEF-W-CS1S2 WIRING #1 (Trial 1)
D_MAX_DEFAULT = 0.25               # cs1e_lib.py:247
V2_FINAL_ALPHA = 0.50              # cs1e_lib.py:889-895 V2_FINAL_KW

T_SINGLE_MAX = 2.5                 # cs1e_lib.py:887,890
KBAR_EMA_TAU = 1.5                 # cs1e_lib.py:258
LPREV_MULT = 3.5                   # cs1e_lib.py:259
LPREV_LO = 55.0                    # cs1e_lib.py:259
LPREV_HI = 75.0                    # cs1e_lib.py:259
T1_STR_ABAR_MAX = 0.35             # cs1e_lib.py:892
T1_STR_AY_MAX = 0.38               # cs1e_lib.py:892
SINGLE_P_MIN = 0.70                # cs1e_lib.py:893
SINGLE_S_MAX = 0.25                # cs1e_lib.py:893
RING_TOLERATE_G8_S = 1.5           # cs1e_lib.py:893
G8_DEBOUNCE_FRAMES = 4             # cs1e_lib.py:894
RAMP_UP_RATE = 0.5                 # cs1e_lib.py:275
V_DUAL_S_MAX = 0.25                # cs1e_lib.py:276
G8_HOLDOFF_S = 1.0                 # cs1e_lib.py:281
G2_HOLDOFF_S = 1.0                 # cs1e_lib.py:282
ENTRY_FRAMES = 6                   # cs1e_lib.py:283
ENTRY_A_PAST_MIN = 0.20            # cs1e_lib.py:284
ENTRY_PTP_MIN = 0.55               # cs1e_lib.py:285
ENTRY_A_BAR_MIN = 0.60             # cs1e_lib.py:286
ENTRY_W_LO = 3.00                  # cs1e_lib.py:287
T2_AI_EXIT = 0.06                  # cs1e_lib.py:288

V_DUAL_P_MIN = 0.70                # cs1e_lib.py:401
V_DUAL_W_LO = 2.85                 # cs1e_lib.py:402
V_DUAL_W_HI = 4.20                 # cs1e_lib.py:402
TAPER_LOCK_MAX = 0.35              # cs1e_lib.py:404
W_LOCK_INIT = 3.5                  # cs1e_lib.py:377
W_LOCK_LO = 2.9                    # cs1e_lib.py:405
W_LOCK_HI = 4.0                    # cs1e_lib.py:405
W_LOCK_TAU = 3.0                   # cs1e_lib.py:405
SINGLE_DY_MAX = 0.20               # cs1e_lib.py:411,413
T_SINGLE_EPS = 1e-9                # cs1e_lib.py:414
TAPER_NAN_FALLBACK = 9.9           # cs1e_lib.py:400
N_QUAD_MIN = 3                     # cs1e_lib.py:100,102
IX_I_MIN = 8                       # cs1e_lib.py:427
WG_CENTER = 0.5                    # cs1e_lib.py:431
WG_WIDTH = 0.40                    # cs1e_lib.py:431
NEAR_X_MAX = 25.0                  # cs1e_lib.py:444
NEAR_X_MIN = 10.0                  # cs1e_lib.py:444
NEAR_V_MULT = 1.3                  # cs1e_lib.py:444
PROJ_X_MIN = 10.0                  # cs1e_lib.py:455
PROJ_V_MULT = 1.5                  # cs1e_lib.py:455
D_POS_EPS = 1e-4                   # cs1e_lib.py:481,482
V_E_MIN = 11.0                     # cs1e_lib.py:503
K_LIM_AY_MAX = 0.80                # cs1e_lib.py:504
DET_Z3_X_LO = 30.0                 # cs1e_lib.py:509
DET_Z3_X_HI_CAP = 65.0             # cs1e_lib.py:509
DET_Z3_X_HI_MIN = 35.0             # cs1e_lib.py:509
DET_Z3_V_MULT = 2.5                # cs1e_lib.py:509
A_BAR_TAU = 2.0                    # cs1e_lib.py:513
A1_F_TAU = 0.5                     # cs1e_lib.py:514
A_SP_TAU = 0.5                     # cs1e_lib.py:515
RING_SIGN_MIN = -0.05              # cs1e_lib.py:518
RING_ABAR_MIN = 0.25               # cs1e_lib.py:518
RING_LEN = 80                      # cs1e_lib.py:385
RING_FULL_MIN = 60                 # cs1e_lib.py:521,525
AI_SP_SCALE = 0.70                 # cs1e_lib.py:531
G2_CP_HI = 0.30                    # cs1e_lib.py:537,539
G2_CP_LO = 0.20                    # cs1e_lib.py:538,540
G2_CP_BAND = 0.10                  # cs1e_lib.py:538,540
G8_RING_TAU_FLOOR = 0.05           # cs1e_lib.py:551
T0_DRV_MAX = 120.0                 # cs1e_lib.py:587
A1_YM1_MAX = 0.45                  # cs1e_lib.py:601
A2_AY_MAX = 0.65                   # cs1e_lib.py:603
A2_YM1_MIN = 0.25                  # cs1e_lib.py:603
A5_YSTD_MAX = 0.25                 # cs1e_lib.py:607
B2_D_LO = -5.0                     # cs1e_lib.py:618
B2_D_HI = 25.0                     # cs1e_lib.py:618
B2_Y_ABS_MAX = 3.0                 # cs1e_lib.py:618
B2_EDGE_MARGIN = 0.5               # cs1e_lib.py:618
B2_VOBJ_MIN = 3.0                  # cs1e_lib.py:619
B2_ENCROACH = 0.30                 # cs1e_lib.py:630,635
B3_D_MIN = 15.0                    # cs1e_lib.py:640
B3_Y_MAX = 0.45                    # cs1e_lib.py:640
G1_ABAR_MIN = 0.1                  # cs1e_lib.py:642
G2_HARD_CP = 0.05                  # cs1e_lib.py:645
G3_EDGE_CP = 0.40                  # cs1e_lib.py:648
G5_TAPER_MAX = 0.45                # cs1e_lib.py:651
G6_YC_JUMP_MAX = 0.25              # cs1e_lib.py:655
T1_STR_ABAR_GUARD = 0.40           # cs1e_lib.py:666
T1_STR_AY_GUARD = 0.35             # cs1e_lib.py:667
T2_ABAR_MAX = 0.40                 # cs1e_lib.py:674
T2_V_MIN = 35.0 / 3.6              # cs1e_lib.py:676
ENTRY_AK_SIGN_MIN = 0.15           # cs1e_lib.py:693
ENTRY_MOD_AI_MIN = 0.11            # cs1e_lib.py:695
ENTRY_MOD_DA_MIN = 0.30            # cs1e_lib.py:695
ENTRY_V_MIN = 45.0 / 3.6           # cs1e_lib.py:696
ENTRY_W_HI = 4.00                  # cs1e_lib.py:697
ENTRY_TAPER_MAX = 0.35             # cs1e_lib.py:698
ENTRY_MMIN = 0.10                  # cs1e_lib.py:699
HOLDOFF_T0_LONG = 3.0              # cs1e_lib.py:725
HOLDOFF_T0_SHORT = 1.0             # cs1e_lib.py:725
T1_DECAY_RATE = 4.0                # cs1e_lib.py:732
HOLDOFF_T1_LONG = 3.0              # cs1e_lib.py:737
HOLDOFF_T1_STR = 0.5               # cs1e_lib.py:743
HOLDOFF_T1_SHORT = 1.0             # cs1e_lib.py:745
JERK_T1_MIN = 2.5                  # cs1e_lib.py:750
JERK_T1_DENOM = 0.25               # cs1e_lib.py:750
T2_DECAY_RATE = 1.2                # cs1e_lib.py:755
HOLDOFF_T2 = 0.5                   # cs1e_lib.py:757
JERK_T2 = 0.8                      # cs1e_lib.py:758
JERK_UP = 0.6                      # cs1e_lib.py:764
JERK_HOLD = 1.5                    # cs1e_lib.py:764
V2_IX_Z1_LO = 0.0                  # cs1e_lib.py:328
V2_IX_Z1_HI = 20.0                 # cs1e_lib.py:328
V2_IX_Z2_LO = 15.0                 # cs1e_lib.py:329
V2_IX_Z2_HI = 40.0                 # cs1e_lib.py:329
V2_IX_P2_LO = 0.3                  # cs1e_lib.py:330
V2_IX_P2_HI = 2.0                  # cs1e_lib.py:330
V2_IX_P3_LO = 0.3                  # cs1e_lib.py:331
V2_IX_P3_HI = 3.0                  # cs1e_lib.py:331
LW_X15 = 15.0                      # cs1e_lib.py:346
LW_X30 = 30.0                      # cs1e_lib.py:347
LW_X45 = 45.0                      # cs1e_lib.py:348
LW_POS1 = 1.0                      # cs1e_lib.py:349

BIT_NAMES = [
  'T0_lat', 'T0_sp', 'T0_drv', 'T0_blk', 'T0_lc', 'T0_des', 'T0_nan',
  'A1', 'A2', 'A3', 'A5', 'B1', 'B2', 'B3',
  'G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9', 'T1_str',
  'T2_abar', 'T2_AI', 'T2_v',
]  # cs1e_lib.py:361-365

ENTRY_FAIL_NAMES = [
  'E_vdual', 'E_t0', 'E_t1', 'E_abar', 'E_ak_sign', 'E_kplan3s',
  'E_mod', 'E_vmin', 'E_w0', 'E_taper', 'E_mmin', 'E_holdoff', 'E_cnt6',
]  # cs1e_lib.py:366-369


def _quad_fit_fast(x, y, w=None):
  # cs1e_lib.py:92-135 verbatim
  n = len(x)
  if n < 3:
    return 0.0, 0.0, 0.0
  x2 = x * x
  if w is None:
    s00 = float(n)
    s01 = float(x.sum())
    s02 = float(x2.sum())
    s12 = float(np.dot(x, x2))
    s22 = float(np.dot(x2, x2))
    b0 = float(y.sum())
    b1 = float(np.dot(x, y))
    b2 = float(np.dot(x2, y))
  else:
    s00 = float(w.sum())
    wx = w * x
    s01 = float(wx.sum())
    s02 = float(np.dot(wx, x))
    s12 = float(np.dot(wx, x2))
    s22 = float(np.dot(w * x2, x2))
    wy = w * y
    b0 = float(wy.sum())
    b1 = float(np.dot(x, wy))
    b2 = float(np.dot(x2, wy))
  m00 = s02 * s22 - s12 * s12
  m01 = s01 * s22 - s12 * s02
  m02 = s01 * s12 - s02 * s02
  det = s00 * m00 - s01 * m01 + s02 * m02
  if abs(det) < 1e-18:
    return 0.0, 0.0, 0.0
  m11 = s00 * s22 - s02 * s02
  m12 = s00 * s12 - s01 * s02
  m22 = s00 * s02 - s01 * s01
  inv_det = 1.0 / det
  return ((m00 * b0 - m01 * b1 + m02 * b2) * inv_det,
          (-m01 * b0 + m11 * b1 - m12 * b2) * inv_det,
          (m02 * b0 - m12 * b1 + m22 * b2) * inv_det)


def _lin_fit_fast(x, y, w=None):
  # cs1e_lib.py:138-156 verbatim
  n = len(x)
  if n < 2:
    return 0.0, 0.0
  if w is None:
    s00 = float(n)
    s01 = float(x.sum())
    s11 = float(np.dot(x, x))
    b0 = float(y.sum())
    b1 = float(np.dot(x, y))
  else:
    s00 = float(w.sum())
    wx = w * x
    s01 = float(wx.sum())
    s11 = float(np.dot(wx, x))
    wy = w * y
    b0 = float(wy.sum())
    b1 = float(np.dot(x, wy))
  det = s00 * s11 - s01 * s01
  if abs(det) < 1e-18:
    return float(b0 / max(s00, 1e-12)), 0.0
  return (s11 * b0 - s01 * b1) / det, (-s01 * b0 + s00 * b1) / det


def _lw(grid, val):
  # cs1e_lib.py:334-341 verbatim
  j = int(np.searchsorted(grid, val))
  if j <= 0:
    return 0, 0, 0.0
  if j >= len(grid):
    return len(grid) - 1, len(grid) - 1, 0.0
  return j - 1, j, float((val - grid[j - 1]) / (grid[j] - grid[j - 1]))


def iter_frames(data):
  """Yield the per-frame input contract dict from a build_data_from_dict() dict."""
  n = data['n']
  x = data['x']
  pos_t = data['pos_t']
  for k in range(n):
    yield {
      'x': x, 'pos_t': pos_t,
      'yL': data['yL'][k], 'yR': data['yR'][k],
      'pL': data['pL'][k], 'pR': data['pR'][k],
      'sL': data['sL'][k], 'sR': data['sR'][k],
      'eL': data['eL'][k], 'eR': data['eR'][k],
      'seL': data['seL'][k], 'seR': data['seR'][k],
      'pos_x': data['pos_x'][k], 'pos_y': data['pos_y'][k], 'pos_ystd': data['pos_ystd'][k],
      'k_plan': data['k_plan'][k],
      'km': float(data['km'][k]), 'kb': float(data['kb'][k]), 'desA_ct': float(data['desA_ct'][k]),
      'v': float(data['v'][k]), 'lat': bool(data['lat'][k]), 'sp': bool(data['sp'][k]),
      'drv': float(data['drv'][k]), 'blk': bool(data['blk'][k]), 'bsd': bool(data['bsd'][k]),
      'lc_state': int(data['lc_state'][k]), 'desire': int(data['desire'][k]),
      'hard_brk': bool(data['hard_brk'][k]), 'sat': bool(data['sat'][k]), 'atc': bool(data['atc'][k]),
      'l1_st': bool(data['l1_st'][k]), 'l1_d': float(data['l1_d'][k]), 'l1_y': float(data['l1_y'][k]),
      'll_st': bool(data['ll_st'][k]), 'll_d': float(data['ll_d'][k]),
      'll_y': float(data['ll_y'][k]), 'll_v': float(data['ll_v'][k]),
      'lr_st': bool(data['lr_st'][k]), 'lr_d': float(data['lr_d'][k]),
      'lr_y': float(data['lr_y'][k]), 'lr_v': float(data['lr_v'][k]),
    }


class SArc:
  """S-arc v2_final state machine: one call to update(f) per 20 Hz modelV2 frame."""

  def __init__(self, alpha_max=ALPHA_MAX_DEFAULT, d_max=D_MAX_DEFAULT):
    self.alpha_max = float(alpha_max)
    self.d_max = float(d_max)
    self.reset()

  def reset(self):
    self.alpha = 0.0
    self.u_prev = 0.0
    self.w_lock = W_LOCK_INIT
    self.t_single = 0.0
    self.g8_gap_s = 0.0
    self.g8_consec = 0
    self.yL0_p = float('nan')
    self.yR0_p = float('nan')
    self.yc0_p = float('nan')
    self.a_bar = 0.0
    self.A_sp = 0.0
    self.a1_f = 0.0
    self.k_bar_s = 0.0
    self.k_near_s = 0.0
    self.k_bar_init = False
    self.k_near_init = False
    self.ring = np.zeros(RING_LEN, dtype=np.float64)
    self.rcnt = 0
    self.rptr = 0
    self.entry_cnt = 0
    self.holdoff = 0.0
    self.t1_decaying = False
    # pure geometry memo (x, pos_t grids); cleared on reset so replay recomputes identically
    self._geom_key = None
    self._geom = None

  def _geometry(self, x, pos_t):
    key = (x.tobytes(), pos_t.tobytes())
    if self._geom_key == key:
      return self._geom
    ix_z1 = (x >= V2_IX_Z1_LO) & (x <= V2_IX_Z1_HI)
    ix_z2 = (x >= V2_IX_Z2_LO) & (x <= V2_IX_Z2_HI)
    ix_p2 = (pos_t >= V2_IX_P2_LO) & (pos_t <= V2_IX_P2_HI)
    ix_p3 = (pos_t >= V2_IX_P3_LO) & (pos_t <= V2_IX_P3_HI)
    i15a, i15b, f15 = _lw(x, LW_X15)
    i30a, i30b, f30 = _lw(x, LW_X30)
    i45a, i45b, f45 = _lw(x, LW_X45)
    ip1a, ip1b, fp1 = _lw(pos_t, LW_POS1)
    _V1 = np.column_stack([np.ones(int(ix_z1.sum())), x[ix_z1], x[ix_z1] ** 2])
    _V2 = np.column_stack([np.ones(int(ix_z2.sum())), x[ix_z2], x[ix_z2] ** 2])
    c2_z1 = np.linalg.pinv(_V1)[2]
    c2_z2 = np.linalg.pinv(_V2)[2]
    geom = (ix_z1, ix_z2, ix_p2, ix_p3, i15a, i15b, f15, i30a, i30b, f30,
            i45a, i45b, f45, ip1a, ip1b, fp1, c2_z1, c2_z2)
    self._geom_key = key
    self._geom = geom
    return geom

  def update(self, f):
    dt = DT_MDL
    x = np.asarray(f['x'], dtype=np.float64)
    pos_t = np.asarray(f['pos_t'], dtype=np.float64)
    (ix_z1, ix_z2, ix_p2, ix_p3, i15a, i15b, f15, i30a, i30b, f30,
     i45a, i45b, f45, ip1a, ip1b, fp1, c2_z1, c2_z2) = self._geometry(x, pos_t)

    yL, yR = np.asarray(f['yL'], dtype=np.float64), np.asarray(f['yR'], dtype=np.float64)
    pL, pR = f['pL'], f['pR']
    sL, sR = f['sL'], f['sR']
    eL, eR = np.asarray(f['eL'], dtype=np.float64), np.asarray(f['eR'], dtype=np.float64)
    seL, seR = f['seL'], f['seR']
    pos_x, pos_y, pos_ystd = f['pos_x'], f['pos_y'], f['pos_ystd']
    k_plan = np.asarray(f['k_plan'], dtype=np.float64)
    kmk = float(f['km'])
    kbk = float(f['kb'])
    vk = float(f['v'])
    lat, sp, drv = f['lat'], f['sp'], f['drv']
    blk, bsd = f['blk'], f['bsd']
    lc_state, desire, hard_brk = f['lc_state'], f['desire'], f['hard_brk']
    sat, atc = f['sat'], f['atc']
    l1_st, l1_d, l1_y = f['l1_st'], f['l1_d'], f['l1_y']
    ll_st, ll_d, ll_y, ll_v = f['ll_st'], f['ll_d'], f['ll_y'], f['ll_v']
    lr_st, lr_d, lr_y, lr_v = f['lr_st'], f['lr_d'], f['lr_y'], f['lr_v']

    # --- per-frame precompute (cs1e_lib.py:346-368) ---
    x1 = pos_x[ip1a] + fp1 * (pos_x[ip1b] - pos_x[ip1a])
    ym1 = pos_y[ip1a] + fp1 * (pos_y[ip1b] - pos_y[ip1a])
    ystd1 = pos_ystd[ip1a] + fp1 * (pos_ystd[ip1b] - pos_ystd[ip1a])
    w_all = yR - yL
    taper = np.maximum(
      np.maximum(np.abs(w_all[i15a] + f15 * (w_all[i15b] - w_all[i15a]) - w_all[0]),
                 np.abs(w_all[i30a] + f30 * (w_all[i30b] - w_all[i30a]) - w_all[0])),
      np.abs(w_all[i45a] + f45 * (w_all[i45b] - w_all[i45a]) - w_all[0]))
    fin_ok = bool(np.isfinite(vk) & np.isfinite(kmk) & np.isfinite(kbk)
                  & np.all(np.isfinite(yL)) & np.all(np.isfinite(yR))
                  & np.all(np.isfinite(eL)) & np.all(np.isfinite(eR)))

    w0 = float(w_all[0]) if fin_ok else 0.0
    taper = float(taper) if fin_ok else TAPER_NAN_FALLBACK
    v_dual = (fin_ok and (pL >= V_DUAL_P_MIN) and (pR >= V_DUAL_P_MIN)
              and (sL <= V_DUAL_S_MAX) and (sR <= V_DUAL_S_MAX) and (V_DUAL_W_LO <= w0 <= V_DUAL_W_HI))
    if v_dual:
      if taper <= TAPER_LOCK_MAX:
        self.w_lock = min(W_LOCK_HI, max(W_LOCK_LO, self.w_lock + (dt / (W_LOCK_TAU + dt)) * (w0 - self.w_lock)))
      yc = 0.5 * (yL + yR)
      self.t_single = 0.0
      cok = True
    else:
      vR = (fin_ok and (pR >= SINGLE_P_MIN) and (sR <= SINGLE_S_MAX)
            and math.isfinite(self.yR0_p) and abs(float(yR[0]) - self.yR0_p) <= SINGLE_DY_MAX)
      vL = (fin_ok and (pL >= SINGLE_P_MIN) and (sL <= SINGLE_S_MAX)
            and math.isfinite(self.yL0_p) and abs(float(yL[0]) - self.yL0_p) <= SINGLE_DY_MAX)
      if (self.t_single + dt <= T_SINGLE_MAX + T_SINGLE_EPS) and (vR or vL):
        self.t_single += dt
        yc = (yR - 0.5 * self.w_lock) if vR else (yL + 0.5 * self.w_lock)
        cok = True
      else:
        yc = None
        cok = False
        self.t_single += dt
    if fin_ok:
      self.yL0_p, self.yR0_p = float(yL[0]), float(yR[0])

    Lp = min(LPREV_HI, max(LPREV_LO, LPREV_MULT * vk))
    ix_I = (x >= 0.0) & (x <= Lp)
    if cok and int(ix_I.sum()) >= IX_I_MIN:
      self.g8_gap_s = 0.0
      self.g8_consec = 0
      xI, yI = x[ix_I], yc[ix_I]
      wg = np.exp(-0.5 * ((xI - WG_CENTER * Lp) / (WG_WIDTH * Lp)) ** 2)
      c0, c1, c2 = _quad_fit_fast(xI, yI, wg)
      k_bar = 2.0 * c2
      k_bar_now = k_bar
      if not self.k_bar_init:
        self.k_bar_s = k_bar
        self.k_bar_init = True
      else:
        self.k_bar_s += (dt / (KBAR_EMA_TAU + dt)) * (k_bar - self.k_bar_s)

      ix_n = (x >= 0.0) & (x <= min(NEAR_X_MAX, max(NEAR_X_MIN, NEAR_V_MULT * vk)))
      if int(ix_n.sum()) < N_QUAD_MIN:
        ix_n = ix_I
      _, c1n, c2n = _quad_fit_fast(x[ix_n], yc[ix_n])
      k_near = 2.0 * c2n
      # knear_smooth_tau == 0.0 (default, not in V2_FINAL_KW): k_near_s = k_near
      self.k_near_s = k_near
      self.k_near_init = True

      ix_e = (x >= 0.0) & (x <= max(PROJ_X_MIN, PROJ_V_MULT * vk))
      if not ix_e.any():
        ix_e = ix_n

      # beta_near_only=True, reanchor_c01=True, reanchor_full_L=False
      ix_proj = ix_e
      xP, yP = x[ix_proj], yc[ix_proj]
      resid_P = yP - 0.5 * self.k_bar_s * xP * xP
      c0_a, c1_a = _lin_fit_fast(xP, resid_P)
      y_arc_P = c0_a + c1_a * xP + 0.5 * self.k_bar_s * xP * xP

      # g45_vdual_only=True
      w_eff = w0 if v_dual else self.w_lock
      eRm = float(np.min(eR[ix_e] - yc[ix_e])) - 0.5 * float(seR) - W_HALF - EDGE_BUF
      eLm = float(np.min(yc[ix_e] - eL[ix_e])) - 0.5 * float(seL) - W_HALF - EDGE_BUF
      plim = 0.5 * w_eff - W_HALF - PAINT_BUF
      mR = max(0.0, min(self.d_max, plim, eRm))
      mL = max(0.0, min(self.d_max, plim, eLm))

      dP = y_arc_P - yP
      beta = 1.0
      pos_m = dP > D_POS_EPS
      neg_m = dP < -D_POS_EPS
      if pos_m.any():
        beta = min(beta, float(np.min(mR / dP[pos_m])))
      if neg_m.any():
        beta = min(beta, float(np.min(mL / np.abs(dP[neg_m]))))
      beta = min(1.0, max(0.0, beta))

      y_tgt_P = yP + beta * dP
      proj_viol = max(float(np.max(y_tgt_P - yP - mR)), float(np.max(yP - y_tgt_P - mL)), 0.0)
      max_dev = float(np.max(np.abs(y_tgt_P - yP)))

      # bumper_err=True
      y_err = float(yc[0])
      psi_err = float(c1n)
      # ff_use_kbars_directly=False -> k_near_eff = k_near
      k_ff = (1.0 - beta) * k_near + beta * self.k_bar_s
      ve = max(vk, V_E_MIN)
      k_lim = K_LIM_AY_MAX / max(vk * vk, 1.0)
      k_fb = float(np.clip((SAFE_WN * SAFE_WN / (ve * ve)) * y_err + (2.0 * SAFE_ZETA * SAFE_WN / ve) * psi_err,
                           -k_lim, k_lim))
      k_arc = k_ff + k_fb

      ix_z3 = (x >= DET_Z3_X_LO) & (x <= min(DET_Z3_X_HI_CAP, max(DET_Z3_X_HI_MIN, DET_Z3_V_MULT * vk)))
      a1 = 2.0 * float(np.dot(c2_z1, yc[ix_z1])) * vk * vk
      a2 = 2.0 * float(np.dot(c2_z2, yc[ix_z2])) * vk * vk
      a3 = 2.0 * _quad_fit_fast(x[ix_z3], yc[ix_z3])[2] * vk * vk if int(ix_z3.sum()) >= 3 else a2
      self.a_bar += (dt / (A_BAR_TAU + dt)) * (k_bar * vk * vk - self.a_bar)
      self.a1_f += (dt / (A1_F_TAU + dt)) * (a1 - self.a1_f)
      self.A_sp += (dt / (A_SP_TAU + dt)) * (float(np.std([a1, a2, a3])) - self.A_sp)
      da_sp = max(a1, a2, a3) - min(a1, a2, a3)
      sgn = 1.0 if self.a_bar >= 0.0 else -1.0
      # ring_sign_only=True
      ring_ok = (sgn * self.a1_f >= RING_SIGN_MIN) and (abs(self.a_bar) >= RING_ABAR_MIN)
      if ring_ok:
        self.ring[self.rptr] = self.a1_f
        self.rptr = (self.rptr + 1) % RING_LEN
        self.rcnt = min(RING_LEN, self.rcnt + 1)
      else:
        self.rcnt = 0
      if self.rcnt >= RING_FULL_MIN:
        rv = self.ring[:self.rcnt] if self.rcnt < RING_LEN else self.ring
        A_past = float(np.std(rv))
        ptp_p = float(np.ptp(rv))
      else:
        A_past = ptp_p = 0.0
      AI_sp = AI_SP_SCALE * self.A_sp
      cpR, cpL = float(yR[0]) - W_HALF, float(-yL[0]) - W_HALF
      ceR, ceL = float(eR[0]) - W_HALF, float(-eL[0]) - W_HALF
      spush_raw = k_arc - kbk
      w_g2 = 1.0
      # g2_taper_mode=True
      if spush_raw > 0.0 and cpR < G2_CP_HI:
        w_g2 = max(0.0, min(1.0, (cpR - G2_CP_LO) / G2_CP_BAND))
      elif spush_raw < 0.0 and cpL < G2_CP_HI:
        w_g2 = max(0.0, min(1.0, (cpL - G2_CP_LO) / G2_CP_BAND))
    else:
      cok = False
      self.g8_gap_s += dt
      self.g8_consec += 1
      # smooth_kbar_on_g8=True, hold_kbar_on_g8=False
      if self.k_bar_init:
        self.k_bar_s += (dt / (max(KBAR_EMA_TAU, G8_RING_TAU_FLOOR) + dt)) * (kbk - self.k_bar_s)
        k_ff = self.k_bar_s
        k_arc = self.k_bar_s
      else:
        k_ff = kbk
        k_arc = kbk
        self.k_bar_init = False
        self.k_near_init = False
      spush_raw = k_arc - kbk
      w_g2 = 1.0
      k_fb = 0.0
      k_near = kbk
      k_bar_now = kbk
      beta = 0.0
      mR = mL = a1 = a2 = a3 = da_sp = 0.0
      cpR = cpL = ceR = ceL = 9.9
      max_dev = 0.0
      proj_viol = 0.0
      y_err = 0.0
      psi_err = 0.0
      if self.g8_gap_s > RING_TOLERATE_G8_S:
        self.rcnt = 0
        A_past = ptp_p = 0.0
        AI_sp = 0.0
      else:
        if self.rcnt >= RING_FULL_MIN:
          rv = self.ring[:self.rcnt] if self.rcnt < RING_LEN else self.ring
          A_past = float(np.std(rv))
          ptp_p = float(np.ptp(rv))
        else:
          A_past = ptp_p = 0.0
        AI_sp = AI_SP_SCALE * self.A_sp

    # Tier 0 bits (NEVER loosen!)
    b_t0_lat = not bool(lat)
    b_t0_sp = bool(sp)
    b_t0_drv = abs(float(drv)) > T0_DRV_MAX
    b_t0_blk = bool(blk)
    b_t0_lc = int(lc_state) != 0
    b_t0_des = int(desire) != 0
    b_t0_nan = not fin_ok
    t0_any = b_t0_lat or b_t0_sp or b_t0_drv or b_t0_blk or b_t0_lc or b_t0_des or b_t0_nan
    t0_long = b_t0_sp or b_t0_drv or b_t0_blk or b_t0_lc or b_t0_des

    # Tier 1 bits
    if cok:
      ym1_off = float(ym1) - float(np.interp(float(x1), x, yc))
    else:
      ym1_off = 0.0
    b_a1 = cok and (abs(ym1_off) > A1_YM1_MAX)
    # a2_fix=True
    b_a2 = (abs(vk * vk * (kmk - k_arc)) > A2_AY_MAX) and (cok and abs(ym1_off) > A2_YM1_MIN) and (ym1_off * (kmk - k_arc) > 0.0)
    b_a3 = bool(hard_brk)
    b_a5 = (float(ystd1) > A5_YSTD_MAX) if fin_ok else True
    b_b1 = bool(bsd)
    eL_l = float(np.interp(max(0.0, float(ll_d)), x, eL)) if (fin_ok and ll_st) else -9.0
    eR_l = float(np.interp(max(0.0, float(ll_d)), x, eR)) if (fin_ok and ll_st) else 9.0
    eL_r = float(np.interp(max(0.0, float(lr_d)), x, eL)) if (fin_ok and lr_st) else -9.0
    eR_r = float(np.interp(max(0.0, float(lr_d)), x, eR)) if (fin_ok and lr_st) else 9.0
    # b2_vobj_filter=True
    b_b2_same = False
    b_b2_enc = False
    if bool(ll_st) and (B2_D_LO <= ll_d <= B2_D_HI) and (abs(ll_y) < B2_Y_ABS_MAX) and (eL_l - B2_EDGE_MARGIN <= -ll_y <= eR_l + B2_EDGE_MARGIN):
      if vk + float(ll_v) > B2_VOBJ_MIN:
        b_b2_same = True
      else:
        yl_d = float(np.interp(max(0.0, float(ll_d)), x, yL))
        yr_d = float(np.interp(max(0.0, float(ll_d)), x, yR))
        if (yl_d - B2_ENCROACH) <= -float(ll_y) <= (yr_d + B2_ENCROACH):
          b_b2_enc = True
    if bool(lr_st) and (B2_D_LO <= lr_d <= B2_D_HI) and (abs(lr_y) < B2_Y_ABS_MAX) and (eL_r - B2_EDGE_MARGIN <= -lr_y <= eR_r + B2_EDGE_MARGIN):
      if vk + float(lr_v) > B2_VOBJ_MIN:
        b_b2_same = True
      else:
        yl_d = float(np.interp(max(0.0, float(lr_d)), x, yL))
        yr_d = float(np.interp(max(0.0, float(lr_d)), x, yR))
        if (yl_d - B2_ENCROACH) <= -float(lr_y) <= (yr_d + B2_ENCROACH):
          b_b2_enc = True
    b_b2 = b_b2_same or b_b2_enc
    b_b2_long = b_b2_same
    b_b3 = cok and bool(l1_st) and (l1_d < max(B3_D_MIN, vk)) and (abs(-float(l1_y) - float(np.interp(float(l1_d), x, yc))) > B3_Y_MAX)
    sgn = 1.0 if self.a_bar >= 0.0 else -1.0
    b_g1 = bool(np.any(sgn * k_plan[ix_p2] < 0.0)) if abs(self.a_bar) > G1_ABAR_MIN else False
    # g2_taper_mode=True
    b_g2 = (spush_raw > 0.0 and cpR < G2_HARD_CP) or (spush_raw < 0.0 and cpL < G2_HARD_CP)
    b_g3 = (spush_raw > 0.0 and ceR < G3_EDGE_CP) or (spush_raw < 0.0 and ceL < G3_EDGE_CP)
    # g45_vdual_only=True
    b_g4 = v_dual and ((w0 < V_DUAL_W_LO) or (w0 > V_DUAL_W_HI))
    b_g5 = v_dual and (taper > G5_TAPER_MAX)
    b_g6 = cok and math.isfinite(self.yc0_p) and (abs(float(yc[0]) - self.yc0_p) > G6_YC_JUMP_MAX)
    if cok:
      self.yc0_p = float(yc[0])
    # use_atc=True
    b_g7 = bool(atc)
    b_g8 = (not cok) and (self.g8_consec >= G8_DEBOUNCE_FRAMES)
    b_g9 = bool(sat)
    # t1_straight_guard=True, t1_str_with_abar=True
    b_t1_str = bool((
      ((abs(k_bar_now) * vk * vk < T1_STR_ABAR_MAX) and (abs(kbk) * vk * vk < T1_STR_AY_MAX))
      or ((abs(self.a_bar) < T1_STR_ABAR_GUARD) and (abs(kbk) * vk * vk < T1_STR_AY_GUARD))))

    t1_any = (b_a1 or b_a2 or b_a3 or b_a5 or b_b1 or b_b2 or b_b3
              or b_g1 or b_g2 or b_g3 or b_g4 or b_g5 or b_g6 or b_g7 or b_g8 or b_g9 or b_t1_str)
    t1_long = b_a1 or b_a2 or b_a3 or b_a5 or b_b1 or b_b2_long or b_b3
    # Tier 2 bits
    b_t2_ab = abs(self.a_bar) < T2_ABAR_MAX
    b_t2_ai = max(AI_sp, A_past) < T2_AI_EXIT
    b_t2_v = vk < T2_V_MIN
    t2_any = b_t2_ab or b_t2_ai or b_t2_v

    # Entry sub-conditions
    e_vdual_ok = v_dual  # entry_allow_single=False
    e_abar_ok = abs(self.a_bar) >= ENTRY_A_BAR_MIN
    e_ak_ok = (sgn * a1 >= ENTRY_AK_SIGN_MIN) and (sgn * a2 >= ENTRY_AK_SIGN_MIN) and (sgn * a3 >= ENTRY_AK_SIGN_MIN)
    e_kp3_ok = bool(np.all(sgn * k_plan[ix_p3] >= 0.0))
    e_mod_ok = (AI_sp >= ENTRY_MOD_AI_MIN and da_sp >= ENTRY_MOD_DA_MIN) or (A_past >= ENTRY_A_PAST_MIN and ptp_p >= ENTRY_PTP_MIN)
    e_vmin_ok = vk >= ENTRY_V_MIN
    e_w0_ok = (ENTRY_W_LO <= w0 <= ENTRY_W_HI)
    e_tap_ok = taper <= ENTRY_TAPER_MAX
    e_mmin_ok = min(mL, mR) >= ENTRY_MMIN

    entry_ok = (e_vdual_ok and (not t0_any) and (not t1_any)
                and e_abar_ok and e_ak_ok and e_kp3_ok and e_mod_ok
                and e_vmin_ok and e_w0_ok and e_tap_ok and e_mmin_ok)
    self.entry_cnt = self.entry_cnt + 1 if entry_ok else 0

    self.holdoff = max(0.0, self.holdoff - dt)
    e_holdoff = self.holdoff > 0.0
    e_cnt6 = self.entry_cnt < ENTRY_FRAMES

    ap = self.alpha
    if t0_any:
      self.alpha = 0.0
      self.t1_decaying = False
      self.holdoff = max(self.holdoff, HOLDOFF_T0_LONG if t0_long else HOLDOFF_T0_SHORT)
      u = 0.0
    elif t1_any:
      if t1_any and ap > 0.0:
        self.t1_decaying = True
      self.alpha = max(0.0, self.alpha - T1_DECAY_RATE * dt)
      if self.alpha == 0.0:
        self.t1_decaying = False
      if t1_any:
        if t1_long:
          h_add = HOLDOFF_T1_LONG
        elif b_g8 and not (b_g1 or b_g3 or b_g4 or b_g5 or b_g6 or b_g7 or b_g9):
          h_add = G8_HOLDOFF_S
        elif b_g2 and not (b_g1 or b_g3 or b_g4 or b_g5 or b_g6 or b_g7 or b_g8 or b_g9):
          h_add = G2_HOLDOFF_S
        elif b_t1_str and not (b_g1 or b_g2 or b_g3 or b_g4 or b_g5 or b_g6 or b_g7 or b_g8 or b_g9):
          h_add = HOLDOFF_T1_STR
        else:
          h_add = HOLDOFF_T1_SHORT
        self.holdoff = max(self.holdoff, h_add)
      if self.alpha == 0.0:
        u = 0.0
      else:
        j_eff = max(JERK_T1_MIN, abs(self.u_prev) * vk * vk / JERK_T1_DENOM)
        dm = j_eff * dt / max(vk * vk, 1.0)
        u = self.u_prev + max(-dm, min(dm, self.alpha * w_g2 * (k_arc - kbk) - self.u_prev))
    elif t2_any:
      self.t1_decaying = False
      self.alpha = max(0.0, self.alpha - T2_DECAY_RATE * dt)
      if ap > 0.0:
        self.holdoff = max(self.holdoff, HOLDOFF_T2)
      dm = JERK_T2 * dt / max(vk * vk, 1.0)
      u = self.u_prev + max(-dm, min(dm, self.alpha * w_g2 * (k_arc - kbk) - self.u_prev))
    else:
      self.t1_decaying = False
      if self.alpha > 0.0 or (self.entry_cnt >= ENTRY_FRAMES and self.holdoff <= 0.0):
        self.alpha = min(self.alpha_max, self.alpha + RAMP_UP_RATE * dt)
      j = JERK_UP if self.alpha > ap else JERK_HOLD
      dm = j * dt / max(vk * vk, 1.0)
      u = self.u_prev + max(-dm, min(dm, self.alpha * w_g2 * (k_arc - kbk) - self.u_prev))

    self.u_prev = float(u)
    out = {
      'alpha': self.alpha,
      'u': self.u_prev,
      'kappa_cmd': kbk + self.u_prev,
      'k_cmd_ff': kbk + self.alpha * (k_ff - kbk),
      'k_arc': k_arc,
      'k_ff': k_ff,
      'k_fb': k_fb,
      'k_bar_s': self.k_bar_s,
      'k_near': k_near,
      'beta': beta,
      'y_err': y_err,
      'psi_err': psi_err,
      'AI': max(AI_sp, A_past),
      'a_bar': self.a_bar,
      'max_dev': max_dev,
      'proj_viol': proj_viol,
      'cok': cok,
      'entry_ok': entry_ok,
    }
    for nm, val in (
      ('T0_lat', b_t0_lat), ('T0_sp', b_t0_sp), ('T0_drv', b_t0_drv), ('T0_blk', b_t0_blk),
      ('T0_lc', b_t0_lc), ('T0_des', b_t0_des), ('T0_nan', b_t0_nan),
      ('A1', b_a1), ('A2', b_a2), ('A3', b_a3), ('A5', b_a5),
      ('B1', b_b1), ('B2', b_b2), ('B3', b_b3),
      ('G1', b_g1), ('G2', b_g2), ('G3', b_g3), ('G4', b_g4), ('G5', b_g5),
      ('G6', b_g6), ('G7', b_g7), ('G8', b_g8), ('G9', b_g9), ('T1_str', b_t1_str),
      ('T2_abar', b_t2_ab), ('T2_AI', b_t2_ai), ('T2_v', b_t2_v),
    ):
      out[nm] = bool(val)
    for nm, val in (
      ('E_vdual', not e_vdual_ok), ('E_t0', t0_any), ('E_t1', t1_any),
      ('E_abar', not e_abar_ok), ('E_ak_sign', not e_ak_ok), ('E_kplan3s', not e_kp3_ok),
      ('E_mod', not e_mod_ok), ('E_vmin', not e_vmin_ok), ('E_w0', not e_w0_ok),
      ('E_taper', not e_tap_ok), ('E_mmin', not e_mmin_ok),
      ('E_holdoff', e_holdoff), ('E_cnt6', e_cnt6),
    ):
      out[nm] = bool(val)
    return out
