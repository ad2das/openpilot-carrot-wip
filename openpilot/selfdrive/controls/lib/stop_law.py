"""ButterStop stop law for the Palisade and the K5 (K5_CFG): one continuous decel to the stop point behind a stopped lead.

TableLaw is the decel law in use: it reads the decel to aim at from a table over the speed and the needed decel.

StopLaw is the law before it, kept for its tests. From the speed, the measured accel and the metres left to the stop
point it steers the car to a steady A_H at the moment the ESC standstill timer fires: a soft
glide while the stop point is far (q < 1), then a latched hold that is never softer than the
kinematic need. A hold with room left eases on to A_SOFT, because the decel at rest follows the
commands of the last second and that decel is the jolt. The command is a model inverse of the
fitted brake response (gain G, offset C, lag TAU_B, delay ND) with a two-parameter RLS correction
and a small feedback on (r - a).

StopCtl decides when StopLaw owns the command, from signals LongControl has: it tracks the lead
position (the same filter as butter_stop.LeadPosFilter), corrects the radar range lag, starts
the law behind a lead that is stopped or nearly stopped, holds the command once the standstill
timer has fired, and keeps a lead guard and a plan floor that only ever add braking.

RollCatch looks after the held command until the car is at rest: a car that rolls on, speeds up or
comes too close gets more brake, never less. LongControl keeps using it after the hand-off to its
stopping state.

All classes are pure Python with no openpilot imports. test_stop_law.py replays recorded fixtures
of the reference validated on the Palisade stop twin.

Per 100 Hz tick, in this order:
  u = ctl.update(allow, v, a, lead_status, d_rel, v_lead, a_target, u_plan)   # None = the law is not in charge
      (or ctl.idle() on a tick where the caller is not in its pid state)
  ... the caller applies u (or its own command when u is None) and clips it ...
  ctl.commit(u_applied)                                                        # every tick, law or not
"""
import math

DT = 0.01             # s, one controls tick (test_stop_law.py checks it equals DT_CTRL)
A_H = -0.70          # hand-off decel the law steers to (m/s^2)
M_EARLY = 1.0        # glide exponent while q < 1
M_LATE = 1.75        # glide exponent while q >= 1
V_LOCK = 2.5         # m/s, the lock may latch at or below this speed
Q_LATCH = 0.85       # ... once q has reached this
V_FLOOR = 1.0        # m/s, the lock latches here whatever q is
A_MIN = 0.15         # softest glide decel (m/s^2)
J_EASE = 2.0         # m/s^3, reference easing rate
J_FIRM = 2.0         # m/s^3, reference firming rate
KP = 0.3             # feedback on (r - a)
LAM = 0.98           # RLS forgetting
G = 0.9335664129807782      # brake response gain (fit on 104 Palisade stops)
C = 0.0664617646816226      # brake response offset (m/s^2)
TAU_B = 0.5713120493245386  # brake response lag (s)
ND = 20              # brake response delay in steps (0.20 s)
BETA = DT / TAU_B
P0 = (0.04, 0.09)
TH_LO = (-0.25, -0.40)
TH_HI = (0.40, 1.0)
U_MIN = -2.0
U_MAX = -0.15        # keep a minimum brake while the law owns the stop; a full release let idle creep push the car
DU_LIM = 2.5         # m/s^3, command rate limit
TAU_S = 0.12         # s, the measured-accel smoothing lag (fb, fu, fw and u_f match it)
P_MAX = 0.60         # covariance ceiling; conditional forgetting keeps trace(p00+p11) <= P_MAX
GUARD = True         # asymmetric RLS vetoes (deadband + fast glide release)
SLEW = True          # slew-limit the parameter step per tick
U_DB = 0.40          # m/s^2, |command| below which the deadband guard may veto
FU_BUILD = 0.12      # m/s^2, band below u_f the build/refill-lag RLS guard keys on (mirror of FU_REL)
A_FLOOR = -0.55      # locked target when latched by V_FLOOR with q < Q_LATCH; never softer than a_kin
A_SOFT = -0.50       # m/s^2, the locked target eases on to this while the room allows ...
SOFT_M = 1.6         # ... which is while this times the decel needed to the stop point is softer still
D_SOFT_MIN = 0.0     # m, ... the stop point is still ahead and the lead does not come closer
U_LOCK_MAX = -0.35   # m/s^2, no softer command once the target is locked, and none at all from TableLaw
FU_REL = 0.12        # m/s^2, band above u_f the release-lag guard keys on
TH0_SLEW = 0.6       # 1/s, th0 slew limit (applied when SLEW)
TH1_SLEW = 1.2       # 1/s, th1 slew limit (applied when SLEW)
DEN_FLOOR = 0.05     # m
DEN_LOCK = 0.35      # m, den_l floor in the locked branch only
X_CORR = 0.1429370435473798   # m, travel after the standstill timer fires that the law leaves room for
W_V_HI = 2.0
W_V_LO = 0.45
A_EASE = -0.45          # m/s^2, decel the pre-freeze ease aims to hold at the freeze (RLS-compensated)
U_EASE_MAX = -0.55      # ease ceiling: stays outside the Palisade (-0.40, 0) deadband (U_DB)
U_EASE_MIN = -0.68      # floor on the RLS-inverted ceiling (noisy / saturated th1 cannot disable the ease)
DU_EASE = 1.8           # m/s^3, one-way upward ease rate inside T_FLAG
EASE_A_GATE = -0.50     # m/s^2, the ease arms only once the measured decel reached this
EASE_A_ABORT = -0.25    # m/s^2, an armed ease aborts if the decel collapses above this ...
EASE_V_ABORT = 0.12     # m/s, ... while still rolling faster than this
EASE_GAP_MARGIN = 0.50  # m, the ease needs the lead farther than max(D_MIN + 0.5, GAP - this)
EASE_VL_CLOSE = -0.20   # m/s, a lead closing faster than this vetoes / aborts the ease
T_LOST = 0.3            # s, near rest a lead lost for no longer than this does not end the hold of the command
EPS_KIN = 0.05          # an armed ease aborts once u_kin drops this far below the law command (NEON_BFC8 Q2: 1.4x the 0.036 noise floor)

# RollCatch, from the freeze of the command to rest
CATCH_A_ON = -0.5       # m/s^2, it starts once the car brakes softer than this
CATCH_T = 0.4           # s, it judges the decel this far ahead, about the lag of the brake
CATCH_K = 0.1           # per tick, smoothing of the decel rate it uses for that
CATCH_A = -0.16         # m/s^2, a car heading for less decel than this gets more brake ...
CATCH_J = 0.45          # m/s^3, ... this slowly ...
CATCH_U = -1.10         # m/s^2, ... down to this command
CATCH_U_LO = -0.35      # m/s^2, in the stopping state only a command this firm is held
CATCH_D_MIN = 4.0       # m, a lead closer than this or than the rest gap less CATCH_D_PASS ...
CATCH_D_PASS = 0.3      # m
CATCH_DV = 0.05         # m/s, ... or a car this much faster than its slowest gets brake at once ...
CATCH_J_HARD = 0.8      # m/s^3, ... at this rate ...
CATCH_U_HARD = -1.30    # m/s^2, ... down to this command

# TableLaw, the law in use. T_DECEL[speed][need]: the decel to aim at (m/s^2). Every row may only rise with the need.
TABLE_LAW = True                              # tests patch this to get StopLaw, the law before it
T_V = (0.35, 0.6, 0.9, 1.3, 1.8, 2.5)         # m/s
T_NEED = (0.0, 0.25, 0.5, 0.8, 1.3)           # m/s^2, decel needed to stop T_ROOM past the stop point
T_DECEL = ((0.25, 0.85, 0.90, 0.90, 1.00),
           (0.15, 0.70, 0.75, 0.75, 0.80),
           (0.25, 0.75, 1.00, 1.10, 1.15),
           (0.25, 0.55, 1.05, 1.20, 1.25),
           (0.05, 0.15, 1.00, 1.45, 1.95),
           (0.25, 0.30, 0.40, 1.20, 2.10))
T_K = (2.3, 1.0, 2.2, 1.6, 1.2, 0.3)          # feedback on the miss of the measured decel, by speed
T_FB = 0.45                                   # m/s^2, most brake the feedback adds; the brakes answer half a second late
T_FIRM = 3.0                                  # 1/s, the aim gets firmer by at most this much times the needed decel: gently with room, fast without
T_ROOM = 0.7                                  # m
T_DEN_MIN = 0.30                              # m
T_J_HELD = 1.0                                # m/s^3, how fast the law may still firm the command after the standstill timer
T_JERK = 1.0                                  # m/s^3, jerk LongControl reports while the law is not firming; the brakes ease in time

# The K5's own table (T_DECEL, T_K, T_FB) and softest command, fitted on 51 of its stops. Its brakes answer .2-.3 s later
# than the Palisade's, it has no standstill timer, and its lead is often still rolling when the stop begins. The fit
# also counts every ease that is braked again: more feedback at 1.3-2.5 m/s stops no softer and pumps the brakes.
K5_TABLE = (((0.25, 0.70, 0.75, 1.00, 1.40),
             (0.15, 0.60, 0.75, 0.85, 1.00),
             (0.05, 0.50, 0.90, 0.90, 1.00),
             (0.15, 0.35, 1.00, 1.10, 1.15),
             (0.10, 0.10, 0.85, 1.40, 1.45),
             (0.45, 0.45, 0.80, 1.15, 1.80)),
            (1.8, 0.6, 0.7, 0.5, 0.5, 0.6), 1.0, -0.1)
REST_J = 1.0                                  # m/s^3, below V_REST the wheels stand still already: firm up, so that the car stays ...
REST_U = -0.8                                 # m/s^2, ... down to this, as firm as the final window (butter_stop.PROBE_LOW_MAX)


def dw(v):
  x = (W_V_HI - v) / (W_V_HI - W_V_LO)
  return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


class StopLaw:
  def __init__(self, a0, u_hist, tol_lock=0.0):
    """a0: measured accel at entry. u_hist: the last applied commands, oldest first, len >= ND + 1.
    tol_lock: metres the locked hold may run past the stop point before it brakes firmer than A_H."""
    uh = [float(x) for x in u_hist]
    if len(uh) < ND + 1:
      raise ValueError("u_hist needs at least ND + 1 samples")
    self.uh = uh
    self.tol_lock = float(tol_lock)
    self.u_prev = uh[-1]
    self.r_prev = float(a0)
    self.locked = False
    self.floor_latched = False
    self.soft_ok = True       # StopCtl clears it while the lead comes closer
    self.q = float("nan")
    self.r = float("nan")
    self.fb = float(a0)
    self.fu = 0.0
    self.fw = 0.0
    self.th0 = 0.0
    self.th1 = 0.0
    self.p00 = P0[0]
    self.p01 = 0.0
    self.p11 = P0[1]
    self.fb_s = float(a0)
    self.fu_s = 0.0
    self.fw_s = 0.0
    self.u_f = G * uh[-1 - ND]
    self.v_prev = None

  def _adapt(self, a_m):
    if self.v_prev is None:
      return
    u_d = G * self.uh[-1 - ND]
    wk = dw(self.v_prev)
    self.fb += (u_d + C - self.fb) * BETA
    self.fu += (u_d - self.fu) * BETA
    self.fw += (wk - self.fw) * BETA
    self.u_f += (u_d - self.u_f) * BETA
    self.fb_s += (self.fb - self.fb_s) * (DT / TAU_S)
    self.fu_s += (self.fu - self.fu_s) * (DT / TAU_S)
    self.fw_s += (self.fw - self.fw_s) * (DT / TAU_S)
    p0, p1 = self.fu_s, self.fw_s
    t0 = self.p00 * p0 + self.p01 * p1
    t1 = self.p01 * p0 + self.p11 * p1
    den = LAM + p0 * t0 + p1 * t1
    if den != 0.0:
      k0 = t0 / den
      k1 = t1 / den
      res = (a_m - self.fb_s) - (p0 * self.th0 + p1 * self.th1)
      if GUARD:
        if abs(self.uh[-1 - ND]) < U_DB and (res < 0.0 or self.th1 >= 0.0):    # deadband: a weak brake fakes a -offset; a +res may only correct a negative th1
          return
        if u_d > self.u_f + FU_REL or u_d < self.u_f - FU_BUILD:    # fast release or build/refill lag: res is unreliable
          return
      th0 = self.th0 + k0 * res
      th1 = self.th1 + k1 * res
      q00 = self.p00 - k0 * t0
      q01 = self.p01 - k0 * t1
      q11 = self.p11 - k1 * t1
      lam = max(LAM, min(1.0, (q00 + q11) / P_MAX))                               # conditional forgetting: trace <= P_MAX
      self.p00 = q00 / lam
      self.p01 = q01 / lam
      self.p11 = q11 / lam
      if SLEW:
        s0 = TH0_SLEW * DT
        s1 = TH1_SLEW * DT
        e0 = th0 - self.th0
        e1 = th1 - self.th1
        th0 = self.th0 + (s0 if e0 > s0 else (-s0 if e0 < -s0 else e0))
        th1 = self.th1 + (s1 if e1 > s1 else (-s1 if e1 < -s1 else e1))
      self.th0 = min(max(th0, TH_LO[0]), TH_HI[0])
      self.th1 = min(max(th1, TH_LO[1]), TH_HI[1])

  def _ref(self, v, d_stop):
    den = d_stop - X_CORR
    if den < DEN_FLOOR:
      den = DEN_FLOOR
    a_kin = -v * v / (2.0 * den)
    q = a_kin / A_H
    self.q = q
    if not self.locked and (v > V_LOCK or (q < Q_LATCH and v > V_FLOOR)):
      r_t = A_H * (q ** (M_EARLY if q < 1.0 else M_LATE))
      if r_t < U_MIN:
        r_t = U_MIN
      elif r_t > -A_MIN:
        r_t = -A_MIN
    else:
      if not self.locked:
        self.locked = True
        self.floor_latched = q < Q_LATCH
      if self.tol_lock > 0.0:
        den_l = d_stop + self.tol_lock - X_CORR
        if den_l < DEN_LOCK:
          den_l = DEN_LOCK
        a_kin = -v * v / (2.0 * den_l)
      a_tgt = A_FLOOR if self.floor_latched else A_H
      if self.soft_ok and d_stop > D_SOFT_MIN:
        a_tgt = max(a_tgt, min(A_SOFT, -SOFT_M * v * v / (2.0 * max(d_stop - X_CORR, DEN_LOCK))))
      r_t = a_kin if a_kin < a_tgt else a_tgt      # never softer than a_kin once a_kin is firmer than a_tgt
    dr = r_t - self.r_prev
    if dr < 0.0:
      lim = -J_FIRM * DT
      r = self.r_prev + (dr if dr > lim else lim)
    else:
      lim = J_EASE * DT
      r = self.r_prev + (dr if dr < lim else lim)
    self.r_prev = r
    return r

  def step(self, v, a_m, d_stop):
    """One 100 Hz step. v: speed, a_m: measured accel (aEgo), d_stop: metres left to the stop point."""
    self._adapt(a_m)
    self.v_prev = v
    r = self._ref(v, d_stop)
    v_pred = v + a_m * ND * DT
    if v_pred < 0.0:
      v_pred = 0.0
    u_ff = (r - C - self.th1 * dw(v_pred)) / (G * (1.0 + self.th0))
    u_cmd = u_ff + KP * (r - a_m)
    u_max = U_LOCK_MAX if self.locked else U_MAX
    if u_cmd < U_MIN:
      u_cmd = U_MIN
    elif u_cmd > u_max:
      u_cmd = u_max
    lim = DU_LIM * DT
    du = u_cmd - self.u_prev
    u = self.u_prev + (lim if du > lim else (-lim if du < -lim else du))
    self.u_prev = u
    self.r = r
    self.uh.append(u)
    if len(self.uh) > 256:
      del self.uh[:-64]
    return u

  def ease_step(self, v, a_m, u_target, du_ease):
    """One 100 Hz pre-freeze ease tick: one-way upward toward u_target, keeping uh and the RLS in step."""
    self._adapt(a_m)
    self.v_prev = v
    du = min(du_ease * DT, max(0.0, u_target - self.u_prev))
    u = self.u_prev + du
    if u > U_MAX:
      u = U_MAX
    self.u_prev = u
    self.uh.append(u)
    if len(self.uh) > 256:
      del self.uh[:-64]
    return u

  def ease_blend(self, v, a_m, d_stop, u_target, du_ease):
    """One 100 Hz max-blend ease tick: never brakes deeper than step(), one RLS/uh update.

    Returns (u, u_law, eased) where eased is True iff the ease branch won (u_e >= u_law - 1e-12).
    """
    self._adapt(a_m)
    self.v_prev = v
    r = self._ref(v, d_stop)
    v_pred = v + a_m * ND * DT
    if v_pred < 0.0:
      v_pred = 0.0
    u_ff = (r - C - self.th1 * dw(v_pred)) / (G * (1.0 + self.th0))
    u_cmd = u_ff + KP * (r - a_m)
    u_max = U_LOCK_MAX if self.locked else U_MAX
    if u_cmd < U_MIN:
      u_cmd = U_MIN
    elif u_cmd > u_max:
      u_cmd = u_max
    lim = DU_LIM * DT
    du_l = u_cmd - self.u_prev
    u_law = self.u_prev + (lim if du_l > lim else (-lim if du_l < -lim else du_l))
    du_e = min(du_ease * DT, max(0.0, u_target - self.u_prev))
    u_e = self.u_prev + du_e
    if u_e > U_MAX:
      u_e = U_MAX
    eased = u_e >= u_law - 1e-12
    u = u_e if eased else u_law
    self.u_prev = u
    self.r = r
    self.uh.append(u)
    if len(self.uh) > 256:
      del self.uh[:-64]
    return u, u_law, eased

  def commit(self, u_applied):
    """Tell the law which command was actually applied this tick (after guards and clips)."""
    u = float(u_applied)
    self.uh[-1] = u
    self.u_prev = u


def table_decel(v, need, rows=T_DECEL, gains=T_K):
  """(decel to aim at, feedback gain) at speed v for the needed decel; bilinear, held at the edges."""
  i = 0
  while i < len(T_V) - 2 and v > T_V[i + 1]:
    i += 1
  g = min(1.0, max(0.0, (v - T_V[i]) / (T_V[i + 1] - T_V[i])))
  j = 0
  while j < len(T_NEED) - 2 and need > T_NEED[j + 1]:
    j += 1
  h = min(1.0, max(0.0, (need - T_NEED[j]) / (T_NEED[j + 1] - T_NEED[j])))
  lo = rows[i][j] + (rows[i][j + 1] - rows[i][j]) * h
  hi = rows[i + 1][j] + (rows[i + 1][j + 1] - rows[i + 1][j]) * h
  return lo + (hi - lo) * g, gains[i] + (gains[i + 1] - gains[i]) * g


class TableLaw:
  """Brakes early for about twice the needed decel, so the need shrinks and the brake can ease before rest. Near rest the
  measured decel leads: too firm a car gets less brake, too soft a car gets more. Same interface as StopLaw; it never locks,
  so StopCtl's ease stays off."""
  locked = False
  th0 = th1 = 0.0

  def __init__(self, a0, u_hist, tol_lock=0.0, table=None):
    self.rows, self.gains, self.fb, self.u_max = table or (T_DECEL, T_K, T_FB, U_LOCK_MAX)
    self.uh = [float(x) for x in u_hist]
    if len(self.uh) < ND + 1:
      raise ValueError("u_hist needs at least ND + 1 samples")
    self.u_prev = self.uh[-1]
    self.r = min(0.0, float(a0))
    self.soft_ok = True

  def step(self, v, a_m, d_stop):
    need = v * v / (2.0 * max(d_stop - X_CORR + T_ROOM, T_DEN_MIN))
    decel, k = table_decel(v, need, self.rows, self.gains)
    self.r = max(-decel, self.r - T_FIRM * max(need, 0.2) * DT)
    u_cmd = min(self.u_max, max(U_MIN, (self.r - C) / G + max(-self.fb, k * (self.r - a_m))))
    lim = DU_LIM * DT
    self.u_prev += min(lim, max(-lim, u_cmd - self.u_prev))
    self.uh.append(self.u_prev)
    if len(self.uh) > 256:
      del self.uh[:-64]
    return self.u_prev

  commit = StopLaw.commit


CFG = dict(
  GAP=4.8,             # m, final radar gap the law aims at
  T_RADAR=0.135,       # s, radar range lag against wheel odometry
  V_ENTER=3.5,         # m/s, the law may start at or below this speed
  V_ENTER_MIN=1.0,     # m/s, and only above this one
  V_EXIT=4.0,          # m/s, the law ends when the car is faster again
  Q_ENTER=0.4,         # needed decel / |A_H| at which the law may start
  VL_IN=0.5,           # m/s, the lead counts as stopping only once nearly at rest (< 1.8 km/h)
  VL_STILL=0.5,        # m/s, below this the lead counts as stopped regardless of closing speed
  DV_ENTER=0.6,        # m/s, when VL_IN > VL_STILL (caller override), require ego closing speed >= this
  VL_OUT=1.5,          # m/s, the law ends when the lead is faster
  VL_CREEP=0.75,       # m/s, creep exit: the lead is at least this fast ...
  DV_RISE=0.65,        # m/s, ... and this much faster than its slowest (>= 0) since the law started ...
  VL_CREEP_HYST=0.15,  # m/s, (the creep timer clears this far below that threshold and holds in between)
  T_CREEP=0.6,         # s, ... for this long ...
  DX_CREEP=0.8,        # m, ... and has moved this far past its nearest filtered position since that slowest point (lead_go)
  VL_REIN=0.5,         # m/s, after a lead_go the law starts again only once the lead is slower than this
  PG_V=0.25,           # m/s, once the command is held or the car is below this speed, ...
  PG_A=0.05,           # m/s^2, ... a plan asking for more than this ...
  PG_T=0.2,            # s, ... for this long ends the law (plan_go)
  D_MIN=3.0,           # m, hard minimum gap: no start below it, ...
  D_GUARD=3.0,         # m, ... and the guard stops the car short of this one
  NEED_PLAN_BRAKE=True,  # start only while the plan itself brakes (a_target < 0)
  Q_PLAN=float("inf"),   # above this q the command is never softer than u_plan
  V_FLAG=0.794,        # m/s, the ESC standstill timer starts below this
  T_FLAG=0.509,        # s, ... and fires after this long; the command is held from then on
  V_FLAG_RESET=1.0,    # m/s, the timer clears above this
  TAU_LEAD=0.3,        # s, lead position filter (butter_stop.TAU_LEAD)
  LEAD_JUMP_M=1.5,     # m (butter_stop.LEAD_JUMP_M)
  LEAD_RAW_ALLOW=0.5,  # m (butter_stop.LEAD_RAW_ALLOW)
  JUMP_VERIFY_S=0.5,   # s (butter_stop.LeadPosFilter.JUMP_VERIFY_S)
  TOL_LOCK=0.3,        # m, once locked the hold may run this far past the stop point before braking firmer than A_H
  # Late approach: at V_ENTER most over-braked stops already need 1.4-1.9 x |A_H|, too late to arrive at A_H. Such a stop
  # may start earlier. Above V_ENTER it only adds braking to the plan, and it aims GAP_LATE farther back.
  V_LATE=5.5,          # m/s, a late approach may start the law at or below this speed ...
  Q_LATE_LO=1.0,       # ... while the needed decel / |A_H| stays inside [Q_LATE_LO, Q_LATE_HI] ...
  Q_LATE_HI=2.0,       # ... (above it the plan and the driver own the approach) ...
  VL_LATE_MIN=-0.5,    # m/s, ... behind a lead that is not coming closer (oncoming and crossing radar tracks read below this) ...
  T_LATE=0.3,          # s, ... for this long
  V_LATE_EXIT=6.0,     # m/s, replaces V_EXIT until the car is down to V_ENTER
  GAP_LATE=0.1,        # m, extra rest gap of a stop started this way
  G_ROOM=0.05,         # m, the guard never counts on less room than this: with none left it would brake as hard as it can
  # Off here, on in K5_CFG: a start behind a lead that still rolls (VL_IN).
  LEAD_ROLL=0.0,       # s, a rolling lead is taken to roll on for this long times its speed
  A_ROLL=0.0,          # m/s^2, behind such a lead (>= VL_STILL) only a plan that brakes harder than this lets the law start
  DV_BACK=-math.inf,   # m/s, a lead above VL_REIN that the car closes in on slower than this ...
  T_BACK=0.4,          # s, ... for this long is not stopping: the law lets go until it is
  SLACK=0.0,           # m, a car at most this far past its stop point brakes as if it had just reached it
  V_REST=0.0,          # m/s, a speed reading below this means the wheels stand still
  PLAN_OVER=math.inf,  # m/s^2, above 1 m/s the command is never softer than the ordinary path by more than this
  GHOST=False,         # True: while the filter still holds the place of a nearer lead that just left, no start and no firming
  TABLE=None,          # TableLaw's numbers, None = the Palisade's
)
K5_CFG = {"V_ENTER": 4.0, "V_LATE": 4.0, "V_EXIT": 4.5, "VL_IN": 1.5, "DV_ENTER": 0.2, "VL_OUT": 1.9, "LEAD_ROLL": 1.1,
          "A_ROLL": -0.3, "DV_BACK": 0.2, "SLACK": 1.0, "V_REST": 0.10, "D_GUARD": 2.0, "G_ROOM": 0.5, "PLAN_OVER": 1.0,
          "GHOST": True, "T_FLAG": math.inf, "TABLE": K5_TABLE}
UH_KEEP = 64           # applied-command history kept for seeding the law (>= ND + 1)

GAP_OFFSET = 0.7      # m, law rest gap = StopDistanceCarrot - GAP_OFFSET; 550 cm keeps the field-tuned 4.8 m
SETTING_MIN_M = 4.0   # StopDistanceCarrot menu range 400-1000 cm (carrot_settings.json)
SETTING_MAX_M = 10.0


def stop_law_gap(stop_distance_m):
  """Law rest gap for StopDistanceCarrot in metres. Outside the menu range (unset Params read as 0, NaN, direct
  writes) -> CFG GAP, the old fixed value."""
  try:
    d = float(stop_distance_m)
  except (TypeError, ValueError):
    return CFG["GAP"]
  if not (math.isfinite(d) and SETTING_MIN_M <= d <= SETTING_MAX_M):
    return CFG["GAP"]
  return round(d - GAP_OFFSET, 3)


class LeadPos:
  """butter_stop.LeadPosFilter, verbatim logic: smoothed lead position in the ego-odometry frame."""

  def __init__(self, tau, jump_m, raw_allow, verify_s):
    self.tau, self.jump_m, self.raw_allow, self.verify_s = tau, jump_m, raw_allow, verify_s
    self.x_f = None
    self.far_t = 0.0

  def reset(self):
    self.x_f = None
    self.far_t = 0.0

  def update(self, d_rel, s_ego):
    x_raw = d_rel + s_ego
    if self.x_f is None:
      self.x_f = x_raw
      self.far_t = 0.0
    elif x_raw < self.x_f - self.jump_m:
      self.x_f = x_raw
      self.far_t = 0.0
    elif x_raw > self.x_f + self.jump_m:
      self.far_t += DT
      if self.far_t + 1e-9 >= self.verify_s:
        self.x_f = x_raw
        self.far_t = 0.0
    else:
      self.far_t = 0.0
      self.x_f += (DT / self.tau) * (x_raw - self.x_f)
    return min(self.x_f - s_ego, d_rel + self.raw_allow)


class RollCatch:
  """The held command from the freeze to rest. observe() runs on every tick, step() while it owns the command.
  It only ever adds brake."""

  def __init__(self, gap):
    self.d_min = max(CATCH_D_MIN, gap - CATCH_D_PASS)
    self.d_last = math.inf    # last range seen, stands in while the lead is lost
    self.on = False
    self.v_min = 0.0
    self.a_prev = None
    self.a_rate = 0.0

  def observe(self, a):
    if self.a_prev is not None:
      self.a_rate += ((a - self.a_prev) / DT - self.a_rate) * CATCH_K
    self.a_prev = a

  def step(self, v, a, d_rel, u):
    """The next command after u. d_rel: None while the lead is lost."""
    if d_rel is None:
      d_rel = self.d_last
    self.d_last = d_rel
    if not self.on and a > CATCH_A_ON:
      self.on = True
      self.v_min = v
    self.v_min = min(self.v_min, v)
    if d_rel < self.d_min or (self.on and v > self.v_min + CATCH_DV):
      return max(CATCH_U_HARD, u - CATCH_J_HARD * DT) if u > CATCH_U_HARD else u
    if self.on and a + self.a_rate * CATCH_T > CATCH_A:
      return max(CATCH_U, u - CATCH_J * DT) if u > CATCH_U else u
    return u


class StopCtl:
  def __init__(self, **over):
    for k in over:
      if k not in CFG:
        raise KeyError(k)
    self.c = dict(CFG)
    self.c.update(over)
    c = self.c
    self.filt = LeadPos(c["TAU_LEAD"], c["LEAD_JUMP_M"], c["LEAD_RAW_ALLOW"], c["JUMP_VERIFY_S"])
    self.uh = []            # applied commands, oldest first
    self.s_ego = 0.0
    self.law = None
    self.catch = RollCatch(c["GAP"])
    self.t_flag = 0.0
    self.t_lost = 0.0        # time the lead has been lost while the command was kept
    self.frozen = False
    self.u_out = 0.0
    self.ease_armed = False
    self.ease_aborted = False
    self.u_ease_cap = U_EASE_MAX
    self.ease_acted = False  # the ease branch won at least one tick of this stop (max-blend)
    self.vl_min = None       # slowest lead speed (>= 0) since the law started
    self.x_creep_ref = None  # nearest filtered lead position since that slowest point (odometry frame)
    self.t_creep = 0.0
    self.t_plan_go = 0.0
    self.t_back = 0.0        # time the lead has rolled on without the car closing in
    self.creep_lock = False  # set by a lead_go drop: no new start until idle, lead loss, v > V_EXIT or v_lead < VL_REIN
    self.t_late = 0.0        # time the late-approach gate has held
    self.late = False        # this stop started above V_ENTER ...
    self.late_fast = False   # ... and is still above it: the command is never softer than u_plan
    self.plan_won = False    # u_plan was the firmer one on the last tick
    # telemetry
    self.d_eff = None
    self.d_stop = float("nan")
    self.q = float("nan")
    self.why = ""           # reason of the last drop
    self.n_enter = 0
    self.n_guard = 0        # ticks the lead guard bound
    self.n_plan = 0         # ticks the plan floor bound
    self.n_ease = 0         # ticks eased

  def _drop(self, why):
    if self.law is not None:
      self.why = why
    self.law = None
    self.t_flag = 0.0
    self.t_lost = 0.0
    self.frozen = False
    self.ease_armed = False
    self.ease_aborted = False
    self.u_ease_cap = U_EASE_MAX
    self.ease_acted = False
    self.vl_min = None
    self.x_creep_ref = None
    self.t_creep = 0.0
    self.t_plan_go = 0.0
    self.t_back = 0.0
    self.t_late = 0.0
    self.late = False
    self.late_fast = False
    self.creep_lock = why == "lead_go"

  def idle(self):
    """A tick on which the law cannot run (not in pid, pedal, fcw, stale plan): drop it and forget the lead."""
    self._drop("allow")
    self.filt.reset()
    self.s_ego = 0.0
    self.d_eff = None

  def update(self, allow, v, a, lead_status, d_rel, v_lead, a_target, u_plan=float("inf")):
    c = self.c
    fin = math.isfinite
    if not (allow and fin(v) and fin(a)):
      self.idle()
      return None
    self.s_ego += v * DT
    if not (lead_status and d_rel is not None and fin(d_rel) and fin(v_lead)):
      # Below V_ENTER_MIN the law could not start again when the lead is back a moment later: the brake would let go
      # just before rest. Keep a command that does brake for T_LOST, and go on to a harder one of the ordinary path.
      if (self.law is not None and v <= c["V_ENTER_MIN"] and self.u_out <= getattr(self.law, "u_max", U_LOCK_MAX) + 1e-9
          and self.t_lost < T_LOST - 1e-9):
        self.t_lost += DT
        if v < c["V_FLAG"]:
          self.t_flag += DT
        self.catch.observe(a)
        if self.frozen:
          self.u_out = self.catch.step(v, a, None, self.u_out)
        self.u_out = max(min(self.u_out, u_plan), self.u_out - DU_LIM * DT)
        self.law.uh.append(self.u_out)
        return self.u_out
      self._drop("lead")
      self.filt.reset()
      self.d_eff = None
      return None
    self.t_lost = 0.0
    self.catch.observe(a)
    self.catch.d_last = d_rel
    d_eff = self.filt.update(d_rel, self.s_ego)
    self.d_eff = d_eff
    gap = c["GAP"] + (c["GAP_LATE"] if self.late else 0.0)
    d_stop = d_eff - v * c["T_RADAR"] - gap + c["LEAD_ROLL"] * max(v_lead, 0.0)
    d_stop = max(d_stop, min(0.0, d_stop + c["SLACK"]))
    den = d_stop - X_CORR
    if den < DEN_FLOOR:
      den = DEN_FLOOR
    q = (v * v / (2.0 * den)) / (-A_H)
    self.d_stop = d_stop
    self.q = q
    ghost = c["GHOST"] and self.filt.far_t > 0.0
    if self.law is None:
      if self.creep_lock and (v > c["V_EXIT"] or v_lead < c["VL_REIN"]):
        self.creep_lock = False
      lead_stopping = v_lead < c["VL_STILL"] or (v_lead < c["VL_IN"] and (v - v_lead) >= c["DV_ENTER"])
      if v <= c["V_LATE"] and lead_stopping and v_lead > c["VL_LATE_MIN"] and c["Q_LATE_LO"] <= q <= c["Q_LATE_HI"]:
        self.t_late += DT
      else:
        self.t_late = 0.0
      late = v > c["V_ENTER"] and self.t_late >= c["T_LATE"] - 1e-9
      if ghost:
        return None
      if not (c["V_ENTER_MIN"] < v and (v <= c["V_ENTER"] or late) and lead_stopping and min(d_rel, d_eff) >= c["D_MIN"]
              and q >= c["Q_ENTER"] and (a_target < (0.0 if v_lead < c["VL_STILL"] else c["A_ROLL"]) or not c["NEED_PLAN_BRAKE"])
              and len(self.uh) >= ND + 1 and not self.creep_lock):
        return None
      if TABLE_LAW:
        self.law = TableLaw(a, self.uh[-UH_KEEP:], c["TOL_LOCK"], c["TABLE"])
      else:
        self.law = StopLaw(a, self.uh[-UH_KEEP:], c["TOL_LOCK"])
      self.catch = RollCatch(c["GAP"])
      self.t_flag = 0.0
      self.frozen = False
      self.ease_armed = False
      self.ease_aborted = False
      self.u_ease_cap = U_EASE_MAX
      self.ease_acted = False
      self.n_enter += 1
      self.late = late
      self.late_fast = late
      self.vl_min = v_lead if v_lead > 0.0 else 0.0
      self.x_creep_ref = self.filt.x_f
      self.t_creep = 0.0
      self.t_plan_go = 0.0
    else:
      if v <= c["V_ENTER"]:
        self.late_fast = False
      if v_lead >= c["VL_OUT"]:
        self._drop("lead_go")
        return None
      # A lead creeping away below VL_OUT must not hold the car at rest behind it. Only a rise above the lead's
      # slowest speed since the law started counts, so a lead that is still slowing to its own stop never does.
      vl_pos = v_lead if v_lead > 0.0 else 0.0
      if vl_pos < self.vl_min:
        self.vl_min = vl_pos
        self.x_creep_ref = self.filt.x_f
        self.t_creep = 0.0
      elif self.filt.x_f < self.x_creep_ref:
        self.x_creep_ref = self.filt.x_f
      vl_thr = self.vl_min + c["DV_RISE"]
      if vl_thr < c["VL_CREEP"]:
        vl_thr = c["VL_CREEP"]
      if v_lead >= vl_thr:
        self.t_creep += DT
      elif v_lead < vl_thr - c["VL_CREEP_HYST"]:
        self.t_creep = 0.0
      if (v_lead >= vl_thr and self.t_creep >= c["T_CREEP"] - 1e-9
          and self.filt.x_f - self.x_creep_ref >= c["DX_CREEP"]):
        self._drop("lead_go")
        return None
      # Started behind a rolling lead that rolls on: a car no longer closing in has nothing to stop for.
      self.t_back = self.t_back + DT if v_lead > c["VL_REIN"] and v - v_lead < c["DV_BACK"] else 0.0
      if self.t_back >= c["T_BACK"] - 1e-9:
        self._drop("lead_go")
        return None
      if v > (c["V_LATE_EXIT"] if self.late_fast else c["V_EXIT"]):
        self._drop("fast")
        return None
    if v < c["V_FLAG"]:
      self.t_flag += DT
    elif v > c["V_FLAG_RESET"]:
      self.t_flag = 0.0
      self.frozen = False
      self.catch.on = False
      self.ease_armed = False
      self.ease_aborted = False
      self.u_ease_cap = U_EASE_MAX
      self.ease_acted = False
    if self.t_flag >= c["T_FLAG"] - 1e-9:
      self.frozen = True
      if self.ease_armed and not self.ease_acted:
        self.ease_armed = False   # armed but the law won every tick: not an eased stop (no ease_roll_hold)
    # The plan wants to move off while the law holds the car (held command or nearly at rest): hand back.
    if (self.frozen or v < c["PG_V"]) and a_target > c["PG_A"]:
      self.t_plan_go += DT
    else:
      self.t_plan_go = 0.0
    if self.t_plan_go >= c["PG_T"] - 1e-9:
      self._drop("plan_go")
      return None
    d_min_live = d_eff if d_eff < d_rel else d_rel
    d_ease_min = max(c["D_MIN"] + 0.5, gap - EASE_GAP_MARGIN)
    room_ease = d_eff - v * c["T_RADAR"] - d_ease_min   # filtered like d_stop (:377); a raw dip is the hard veto below
    ease_veto = d_min_live < d_ease_min or room_ease <= 0.05 or v_lead < EASE_VL_CLOSE
    self.law.soft_ok = v_lead >= EASE_VL_CLOSE
    u_kin = None
    if not self.frozen and not ease_veto and v < c["V_FLAG"]:
      a_req_ease = -v * v / (2.0 * room_ease)
      u_kin = (a_req_ease - C - self.law.th1 * dw(v)) / (G * (1.0 + self.law.th0))
    # Abort is judged only once armed: the glide before V_FLAG runs at -0.14..-0.27 and must not latch it.
    if (self.ease_armed and not self.ease_aborted and not self.frozen
        and (ease_veto or (v > EASE_V_ABORT and a > EASE_A_ABORT)
             or self.law.u_prev > self.u_ease_cap + 1e-9
             or (u_kin is not None and u_kin < self.law.u_prev - EPS_KIN))):
      self.ease_aborted = True
    if (not self.frozen and not self.ease_armed and not self.ease_aborted and not ease_veto
        and self.law.locked and self.t_flag > 0.0 and v < c["V_FLAG"] and a <= EASE_A_GATE):
      u_rls = (A_EASE - C - self.law.th1 * dw(v)) / (G * (1.0 + self.law.th0))
      u_cap = min(U_EASE_MAX, max(U_EASE_MIN, u_rls))
      if self.law.u_prev < min(u_cap, u_kin) - 1e-6:
        self.ease_armed = True
        self.u_ease_cap = u_cap
    if self.frozen:
      u = self.catch.step(v, a, d_rel, self.u_out)
      if TABLE_LAW:      # the brakes follow a firmer command after the timer, a softer one hardly: a bump must not add much
        u = min(u, max(self.law.step(v, a, d_stop), self.u_out - T_J_HELD * DT))
    elif self.ease_armed and not self.ease_aborted and v < c["V_FLAG"]:
      u, u_law, eased = self.law.ease_blend(v, a, d_stop, min(self.u_ease_cap, u_kin), DU_EASE)
      if u_law > self.u_ease_cap + 1e-9:
        self.ease_aborted = True   # same-tick hand-back: the law released above the cap, u == law.step's u
      elif eased:
        self.n_ease += 1
        self.ease_acted = True
    else:
      u = self.law.step(v, a, d_stop)
    if v < c["V_REST"]:
      u = max(REST_U, self.u_out - REST_J * DT) if self.u_out > REST_U else self.u_out
    # Lead guard: only when stopping short of D_GUARD needs more than |A_H|. It never eases. An early start inside its q
    # window is already firming toward more than g at DU_LIM, so the guard would only turn that ramp into a step.
    room = d_min_live - c["D_GUARD"] + c["LEAD_ROLL"] * max(v_lead, 0.0)
    g = -v * v / (2.0 * max(room, c["G_ROOM"]))
    if g < A_H and g < u and not (self.late_fast and q <= c["Q_LATE_HI"]):
      u = g
      self.ease_aborted = True
      self.n_guard += 1
    if ghost:
      u = max(u, self.u_out)
    # Plan floor: in a late approach (q above Q_PLAN, or started early and still above V_ENTER) the command is never
    # softer than the ordinary path.
    self.plan_won = (q > c["Q_PLAN"] or self.late_fast) and u_plan < u
    if self.plan_won:
      u = u_plan
      self.n_plan += 1
    elif v > 1.0 and u_plan + c["PLAN_OVER"] < u:   # a cut-in that the plan brakes hard for
      u = u_plan + c["PLAN_OVER"]
    self.u_out = u
    return u

  def jerk(self, j_plan):
    """Jerk to report to the car: with the plan's own small one the brakes take twice as long to ease."""
    if (TABLE_LAW and self.law is not None and self.t_lost == 0.0 and not self.plan_won
        and self.uh[-1] >= max(self.uh[-11:]) - 0.01):
      return max(j_plan, T_JERK)
    return j_plan

  def commit(self, u_applied):
    u = float(u_applied)
    self.uh.append(u)
    if len(self.uh) > 4 * UH_KEEP:
      del self.uh[:-UH_KEEP]
    if self.law is not None:
      self.law.commit(u)
      self.u_out = u
