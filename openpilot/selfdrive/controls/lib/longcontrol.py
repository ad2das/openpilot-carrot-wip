import math
import time
import numpy as np
from openpilot.cereal import car
from opendbc.car.hyundai.values import CAR as HYUNDAI_CAR, HyundaiFlags
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.common.pid import PIDController
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.cruise_coasting import (
  CruiseCoastingControl, MAX_PLAN_AGE, coasting_relief, no_coasting_lead,
)
from openpilot.selfdrive.controls.lib import butter_stop as butter_stop_module
from openpilot.selfdrive.controls.lib.butter_stop import (
  CREEP_ACCEL, CREEP_V, EARLY_REQ_ENABLED, EARLY_V, FINAL_A0_DIST, FINAL_A0_MAX, FINAL_A0_MIN,
  FINAL_ROLL_RESET_V, FINAL_ROLL_V, FINAL_ROLL_VLEAD, FINAL_U_MAX,
  FINAL_U_MIN, FINAL_WINDOW_ENABLED, HOLD_RAMP, LeadPosFilter, MIN_FINAL_GAP_ABS,
  PROBE_FIRM_JERK, PROBE_FIRM_MAX,
  PROBE_GUARD_T, PROBE_GUARD_V, PROBE_LOW_JERK, PROBE_LOW_MAX, PROBE_MAX_T, PROBE_V_MAX,
  PROBE_ZERO_T, PROBE_ZERO_V, STANDSTILL_T, STANDSTILL_V,
  STOP_DISTANCE_DEFAULT, butter_eligible, butter_floor, early_req_gap_ok,
  final_profile_travel, final_roll_limit, plan_stop_distance, probe_accel, probe_firm_scale, probe_weak,
  rest_ramp_floor, rest_speed,
)
from openpilot.selfdrive.controls.lib.stop_law import StopCtl, stop_law_gap, CATCH_U_LO, EASE_VL_CLOSE, K5_CFG, T_LOST

CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

HYUNDAI_LONGITUDINAL_KP = 1.0
HYUNDAI_LONGITUDINAL_KI = 0.0
HYUNDAI_LONGITUDINAL_KF = 1.0

# Departure guard: right after leaving a stop the car surges ahead of vTargetNow (the planner's
# v_desired_filter lags by ~2 s) and the speed-error term cut the command to ~0 while the plan
# still accelerated, so the K5 hesitated for ~1 s (route 6db). While the lead pulls away, the
# command stays >= aTarget + DEPART_P_FLOOR for DEPART_WINDOW_T after leaving rest.
DEPART_START_V = 0.3       # m/s, the stop -> pid transition must start from rest
DEPART_WINDOW_T = 4.0      # s
DEPART_P_FLOOR = -0.2      # m/s^2 below aTarget
DEPART_MIN_DREL = 4.0      # m
DEPART_RELEASE_JERK = 1.0  # m/s^3, floor relax when the window ends or the plan stops accelerating

# ButterStop final stop (classic-CAN Hyundai/Kia): hold at least FIRM_A of
# braking through the last metres of a planned stop so the car is nearly stopped
# when the Palisade ESC standstill timer (0.51 s after 0.794 m/s) releases the
# brakes. Part of ButterStop, so it is off whenever ButterStop is off.
# Inside the band the cap tracks the car's decel (firm_track_step below).
FIRM_V_HI = 2.0            # m/s, band top (car responds ~0.6 s late)
FIRM_V_LO = 0.3            # m/s, band bottom
FIRM_ATGT = -0.3           # m/s^2, plan must command real braking (P7)
FIRM_VPLAN_END = 0.3       # m/s, plan must end at a stop (P7)
FIRM_JERK = 2.0            # m/s^3, cap build rate
FIRM_RELEASE_JERK = 2.0    # m/s^3, cap relax rate on a soft exit
FIRM_A = 0.8               # m/s^2, ButterStop final-stop firm-finish decel on classic-CAN Hyundai/Kia
FINAL_STOP_ENABLED = True  # ButterStop's final stop (firm finish / K5 probe); tests patch this to get the plain-ButterStop arm

# ButterStop stop law (stop_law.py): owns the pid command for a stop behind a stopped or nearly stopped
# lead from 3.5 m/s down to the ESC standstill flag (K5: from 4 m/s until the wheels stop, inside the final
# window too) and steers one continuous decel to it. The taper floor, the firm finish and the K5 probe
# table stand aside while it runs. Each car has its own numbers, fitted on its own logged stops.
STOP_LAW_ENABLED = True                         # tests patch this to get the pre-law ButterStop arm
STOP_LAW_CARS = {HYUNDAI_CAR.HYUNDAI_PALISADE: {}, HYUNDAI_CAR.KIA_K5_DL3_24: K5_CFG}   # car -> StopCtl settings
STOP_LAW_GAP_ABS = 1.0  # m, a lead nearer than this ends the pid state of a running stop law (its guard aims at D_GUARD)
STOP_LAW_RELEASE_JERK = 2.0                     # m/s^3, relax rate back to the ordinary command after the law lets go
STOP_LAW_RELEASE_GO_JERK = 4.0                  # m/s^3, faster brake release when plan actively requests acceleration
STOP_LAW_GO_JERK = 3.0                          # m/s^3, positive accel slew after brake release finishes (no 1-tick surge)
STOP_LAW_LOG_RESET_V = 4.0                      # m/s, re-arms the once-per-stop log events

# Launch behind a lead: the brake controller of this car builds the engine torque up slowly, about 10 %/s for
# every m/s^2 it falls short of the request. Up to 14 km/h the car gets 60-80 % of what the plan asks for, and the
# torque stored meanwhile then surges near 23 km/h. Ask for more while that torque is still missing, but only as
# long as the lead gets away from us (181 starts from rest on the Palisade; nothing is known about rolling ones).
LAUNCH_BOOST_CARS = (HYUNDAI_CAR.HYUNDAI_PALISADE,)
LAUNCH_BOOST_GAIN = 0.6                         # share added to the part of the request above FREE_ACCEL
LAUNCH_BOOST_FREE_ACCEL = 0.3                   # m/s^2, creeping along in traffic does not change
LAUNCH_BOOST_MAX = 0.4                          # m/s^2, a lead that jumps away may stop again just as hard
LAUNCH_BOOST_FADE_V = [10.0 / 3.6, 14.0 / 3.6]  # m/s, full below, none above
LAUNCH_BOOST_LEAD_DV = [0.5, 2.0]               # m/s the lead is faster than us, none below, full above
LAUNCH_BOOST_MAX_STEER = 45.0                   # deg, the plan limits the acceleration in a turn on purpose
LAUNCH_BOOST_RATE = 2.0                         # 1/s, change of the weight (lead lost or swapped)
# The gearbox takes second gear near 16 km/h (the car surges) and third near 28 km/h (a third of the push is gone within
# half a second). The harder the car pulls in between, the harder that drop, so ask for a little less there.
LAUNCH_LIMIT_V = [12.0 / 3.6, 16.0 / 3.6, 26.0 / 3.6, 30.0 / 3.6]   # m/s
LAUNCH_LIMIT_ACCEL = [2.5, 2.0, 2.0, 2.5]       # m/s^2, 2.5 is the ordinary limit of the car

# The K5 answers an even request unevenly, all within first gear: half as much again as asked for right after the wheels
# move, little more than half of it two seconds later, and more than asked for after another second (59 starts, with and
# without a lead). The first surge also takes the car past its target speed, so our own control backs off just before the
# hole. Ask for less at first and for a little more in the hole; the request takes about half a second to act.
LAUNCH_SHAPE_CARS = (HYUNDAI_CAR.KIA_K5_DL3_24,)
LAUNCH_SHAPE_V = [0.0, 0.6, 1.2, 2.0, 3.0, 4.2]           # m/s
LAUNCH_SHAPE_ACCEL = [-0.4, -0.25, -0.05, 0.15, 0.05, 0.0]  # m/s^2, added to the request
# (asking for less, asking for more): more only when the plan wants a brisk start and the lead is clearly leaving
LAUNCH_SHAPE_PLAN = ([0.5, 0.9], [0.9, 1.3])    # m/s^2 the plan asks for, nothing below, full above
LAUNCH_SHAPE_LEAD_DV = ([0.5, 2.0], [1.5, 2.5]) # m/s the lead is faster than us, nothing below, full above
LAUNCH_SHAPE_MIN = 0.6                          # m/s^2, never take the request below this
LAUNCH_SHAPE_RATE = 3.0                         # 1/s, change of the weight

# On-road A/B probe for confirmed post-standstill hold (Arm H, Palisade StopLaw only).
# PROBE_H_PHASE_OVERRIDE: None = per-boot 0/1 parity, 0/1 = fixed.
# 0 = OFF (C55 identity), 1 = ALTERNATE A/H per direct StopLaw->stopping episode, 2 = FORCE_H, 3 = FORCE_A (tests/replay)
# Off: every stop gets the same hold, so the early start of the stop law (stop_law.py V_LATE) can be judged before/after.
PROBE_H_MODE = 0
PROBE_H_EXPIRY_UTC = 1803049200   # 2027-02-20 00:00 KST: the probe switches itself off
PROBE_H_PHASE_OVERRIDE = None
PROBE_H_STAGE1_U = -0.50       # m/s^2, fast ramp ceiling (matches C55 HOLD_RAMP)
PROBE_H_TARGET_U = -0.85       # m/s^2, Arm H steady hold target (never unwinds stronger braking)
PROBE_H_RATE1 = HOLD_RAMP      # 2.0 m/s^3 (0.020/tick) down to PROBE_H_STAGE1_U
PROBE_H_RATE2 = 1.0            # m/s^3 (0.010/tick) from PROBE_H_STAGE1_U down to PROBE_H_TARGET_U
PROBE_H_MIN_GAP_M = 3.50       # m, minimum stationary lead dRel to arm or keep Arm H
PROBE_H_MAX_VLEAD = 0.50       # m/s, |vLead| ceiling for stationary lead continuity
PROBE_H_HANG_V = 0.15          # m/s, launch-hang speed ceiling after stopping -> pid
PROBE_H_HANG_ATGT = 0.20       # m/s^2, positive plan acceleration needed to count launch hang
PROBE_H_HANG_T = 2.50          # s, sustained non-launch threshold that trips boot self-guard


def probe_h_lead_snapshot(radarState):
  """Return (ok, track_id, d_rel, v_lead) for a fresh stationary radar leadOne."""
  lead = getattr(radarState, "leadOne", None) if radarState is not None else None
  if lead is None or not bool(getattr(lead, "status", False)) or not bool(getattr(lead, "radar", False)):
    return False, -1, float("nan"), float("nan")
  try:
    tid = int(getattr(lead, "radarTrackId", -1))
    d_rel = float(lead.dRel)
    v_lead = float(lead.vLead)
  except (TypeError, ValueError, AttributeError):
    return False, -1, float("nan"), float("nan")
  ok = (tid >= 0 and math.isfinite(d_rel) and math.isfinite(v_lead) and abs(v_lead) < PROBE_H_MAX_VLEAD)
  return ok, tid, d_rel, v_lead


def probe_h_step(u_prev, stopping_accel):
  """Two-rate one-way post-confirm ramp: 2.0/s to -0.50, then 1.0/s to min(stopping_accel, -0.85)."""
  target = min(float(stopping_accel), PROBE_H_TARGET_U)
  u = min(float(u_prev), 0.0)
  if u <= target:
    return float(u_prev)
  if u > PROBE_H_STAGE1_U:
    u_next = u - PROBE_H_RATE1 * DT_CTRL
    if u_next < PROBE_H_STAGE1_U:
      rem = (PROBE_H_STAGE1_U - u_next) / PROBE_H_RATE1
      u_next = PROBE_H_STAGE1_U - PROBE_H_RATE2 * rem
    return max(target, u_next)
  return max(target, u - PROBE_H_RATE2 * DT_CTRL)


def probe_h_enabled():
  return PROBE_H_MODE != 0 and time.time() < PROBE_H_EXPIRY_UTC


def firm_plan_ok(firm_a, a_target, plan_speeds, t_since_plan, gas, brake, cruise_standstill):
  if firm_a <= 0.0 or gas or brake or cruise_standstill:
    return False
  if not (0.0 <= t_since_plan <= MAX_PLAN_AGE) or len(plan_speeds) == 0:
    return False
  v_end = float(plan_speeds[-1])
  if not (math.isfinite(a_target) and math.isfinite(v_end)):
    return False
  return a_target < FIRM_ATGT and v_end < FIRM_VPLAN_END


def firm_gate(firm_a, v_ego, a_target, plan_speeds, t_since_plan, gas, brake, cruise_standstill):
  if not firm_plan_ok(firm_a, a_target, plan_speeds, t_since_plan, gas, brake, cruise_standstill):
    return False
  return math.isfinite(v_ego) and FIRM_V_LO <= v_ego <= FIRM_V_HI


def firm_ease_gate(firm_a, v_ego, a_target, plan_speeds, t_since_plan, gas, brake, cruise_standstill):
  if not firm_plan_ok(firm_a, a_target, plan_speeds, t_since_plan, gas, brake, cruise_standstill):
    return False
  return math.isfinite(v_ego) and FIRM_V_HI < v_ego <= FIRM_EASE_V_HI


def firm_cap_step(cap, last_output, firm_a, gate, hard_exit):
  if gate:
    base = last_output if cap is None else cap
    return max(-firm_a, min(float(base), 0.0) - FIRM_JERK * DT_CTRL)
  if cap is None or hard_exit:
    return None
  cap += FIRM_RELEASE_JERK * DT_CTRL
  return None if cap >= 0.0 else cap


# Firm-finish decel tracker (Neon Q22, 11-21). Below FIRM_V_HI the Palisade ESC follows a release but does
# not build braking back (field 4ba seg 5: eased to -0.55, the ESC held -0.56..-0.66 under a -1.0 request;
# field 4db--2: eased -1.18 -> -0.79 at 2.0 m/s, arrived at 0.67 m/s^2 and crawled 5.4 s under StopReq).
# With no lead, no fcw and a plan no harder than FIRM_TRACK_ATGT:
# - in (FIRM_V_HI, FIRM_EASE_V_HI] the tracker may only ease a pid command that brakes harder than it
#   (firm_track_step from the last applied command), so a soft approach is untouched;
# - in [FIRM_V_LO, FIRM_V_HI] the cap owns the command and never lets it rise (firm_lock_step): a soft entry
#   ramps to -FIRM_TRACK_MIN, holds it FIRM_SETTLE_S for the car, then trims down at FIRM_TRIM_JERK.
# With a lead, fcw or a hard plan the cap only ever adds braking.
FIRM_TRACK_KP = 1.0        # m/s^2 of command per m/s^2 the car is off FIRM_A
FIRM_TRACK_MAX = 1.2       # m/s^2, most braking the tracker asks for
FIRM_TRACK_MIN = 0.80      # m/s^2, least braking it asks for (no lead only; Neon Q22, was 0.70)
FIRM_EASE_MIN = 0.95       # m/s^2, upper-band ease floor so Palisade (a ~ 0.934*u + 0.066) stays >= 0.8 m/s^2
FIRM_TRACK_ATGT = -1.2     # m/s^2, a plan harder than this is a real need: never ease
FIRM_EASE_V_HI = 3.2       # m/s, top of the ease-only band above the firm band
FIRM_SETTLE_S = 0.50       # s, a soft entry holds -FIRM_TRACK_MIN this long before trimming (plant delay)
FIRM_TRIM_JERK = 0.5       # m/s^3, most the owned command deepens per second once settled
FIRM_LOCK_RAMP = 0         # firm_lock_step phases
FIRM_LOCK_SETTLE = 1
FIRM_LOCK_TRIM = 2


def firm_track_target(firm_a, a_ego):
  u = -firm_a + FIRM_TRACK_KP * (-firm_a - a_ego)
  return max(-FIRM_TRACK_MAX, min(-FIRM_TRACK_MIN, u))


def firm_track_step(cap, last_output, firm_a, a_ego, ease_ok):
  if not math.isfinite(a_ego):
    a_ego = -firm_a
  base = min(float(last_output if cap is None else cap), 0.0)
  target = firm_track_target(firm_a, a_ego)
  if not ease_ok:
    target = min(target, -firm_a)
  return base + max(-FIRM_JERK * DT_CTRL, min(FIRM_RELEASE_JERK * DT_CTRL, target - base))


def firm_lock_step(phase, settle_t, last_output, firm_a, a_ego):
  """One owned firm-band tick with no lead: the command never rises. Returns (cap, phase, settle_t)."""
  base = min(float(last_output), 0.0)
  if phase == FIRM_LOCK_RAMP:
    cap = min(base, max(-FIRM_TRACK_MIN, base - FIRM_JERK * DT_CTRL))
    if cap <= -FIRM_TRACK_MIN + 1e-9:
      return cap, FIRM_LOCK_SETTLE, 0.0
    return cap, phase, settle_t
  if phase == FIRM_LOCK_SETTLE:
    settle_t += DT_CTRL
    return base, (FIRM_LOCK_TRIM if settle_t >= FIRM_SETTLE_S - 1e-9 else phase), settle_t
  if not math.isfinite(a_ego):
    a_ego = -firm_a
  target = firm_track_target(firm_a, a_ego)
  return base + max(-FIRM_TRIM_JERK * DT_CTRL, min(0.0, target - base)), phase, settle_t


STOPPING_ACCEL_DEFAULT = -50  # Params use hundredths of m/s^2
STOPPING_ACCEL_MIN = -100
STOPPING_ACCEL_MAX = -50

# Between the hand-off of the stop law and rest its RollCatch (stop_law.py) keeps or firms the command, only while the
# lead is there and not closing. After that, or after this long, the one-way ramp continues to EASE_EXIT_ACCEL.
EASE_HOLD_N = int(round(6.0 / DT_CTRL))   # ticks after the hand-off
EASE_EXIT_ACCEL = -1.00    # m/s^2, after an early hold exit the one-way ramp continues down to this

LongCtrlState = car.CarControl.Actuators.LongControlState


def launch_boost_weight(v_ego, steering_deg, lead, previous):
  """0..1: how much of the launch boost applies now, moving at most LAUNCH_BOOST_RATE from the previous weight."""
  weight = 0.0
  if getattr(lead, "status", False) and float(lead.dRel) >= DEPART_MIN_DREL and abs(steering_deg) <= LAUNCH_BOOST_MAX_STEER:
    away = float(lead.vLead) - float(v_ego)
    if math.isfinite(away):
      weight = float(np.interp(v_ego, LAUNCH_BOOST_FADE_V, [1.0, 0.0]) * np.interp(away, LAUNCH_BOOST_LEAD_DV, [0.0, 1.0]))
  step = LAUNCH_BOOST_RATE * DT_CTRL
  return min(max(weight, previous - step), previous + step)


def launch_shape_weight(v_ego, steering_deg, lead, a_target, more, previous):
  """0..1: how much of the launch shape applies now. Behind a lead only while it gets away and does not brake."""
  weight = 0.0
  if abs(steering_deg) <= LAUNCH_BOOST_MAX_STEER:
    weight = float(np.interp(a_target, LAUNCH_SHAPE_PLAN[more], [0.0, 1.0]))
    if getattr(lead, "status", False):
      if more and float(lead.dRel) < DEPART_MIN_DREL:
        weight = 0.0
      away = float(lead.vLead) - float(v_ego) + min(0.0, float(getattr(lead, "aLeadK", 0.0)))
      weight *= float(np.interp(away, LAUNCH_SHAPE_LEAD_DV[more], [0.0, 1.0])) if math.isfinite(away) else 0.0
  step = LAUNCH_SHAPE_RATE * DT_CTRL
  return min(max(weight, previous - step), previous + step)


def long_control_state_trans(CP, active, long_control_state, v_ego,
                             should_stop, brake_pressed, cruise_standstill, a_ego, stopping_accel, radarState,
                             final_hold=False, early_handoff=False):
  stopping_condition = should_stop
  stopping_accel = stopping_accel if stopping_accel < 0.0 else -0.5
  starting_condition = (not should_stop and
                        not cruise_standstill and
                        not brake_pressed)
  started_condition = v_ego > CP.vEgoStarting

  if not active:
    long_control_state = LongCtrlState.off

  else:
    if long_control_state == LongCtrlState.off:
      if not starting_condition:
        long_control_state = LongCtrlState.stopping
      else:
        if starting_condition and CP.startingState:
          long_control_state = LongCtrlState.starting
        else:
          long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.stopping:
      if starting_condition and CP.startingState:
        long_control_state = LongCtrlState.starting
      elif starting_condition:
        long_control_state = LongCtrlState.pid

    elif long_control_state in [LongCtrlState.starting, LongCtrlState.pid]:
      if stopping_condition:
        leadOne = radarState.leadOne
        fcw_stop = leadOne.status and leadOne.dRel < 4.0
        if (fcw_stop and not final_hold) or (a_ego > stopping_accel and not final_hold) or early_handoff:
          long_control_state = LongCtrlState.stopping
        elif long_control_state == LongCtrlState.starting:
          long_control_state = LongCtrlState.stopping
      elif started_condition:
        long_control_state = LongCtrlState.pid
  return long_control_state

class LongControl:
  def __init__(self, CP):
    self.CP = CP
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             k_f=CP.longitudinalTuning.kf, rate=1 / DT_CTRL)
    self.last_output_accel = 0.0
    self.coasting = CruiseCoastingControl()


    self.params = Params()
    self.readParamCount = 0
    self.final_stop = False
    self.final_window = False
    # Which final-stop behaviour the ButterStop final stop selects. The early hand-off is
    # for the classic-CAN Palisade ESC, which flags standstill while the wheels
    # still roll. A CAN-FD car (K5, ...) flags it only after the physical stop
    # (d_ass median +0.92 s), so an early hand-off there is a plain early StopReq
    # with no upside; those cars, and every other brand, get the final window.
    # Assigned before the first _refresh_butter_stop() call, which reads it.
    self._early_req_capable = CP.brand == "hyundai" and not (CP.flags & HyundaiFlags.CANFD)
    self._final_window_capable = CP.brand == "hyundai" and bool(CP.flags & HyundaiFlags.CANFD)
    self._stop_law_car = getattr(CP, "carFingerprint", None) in STOP_LAW_CARS
    self._launch_boost_car = getattr(CP, "carFingerprint", None) in LAUNCH_BOOST_CARS
    self._launch_shape_car = getattr(CP, "carFingerprint", None) in LAUNCH_SHAPE_CARS
    self._launch_shape = [0.0, 0.0]               # weights of asking for less and for more
    self._launch_boost = 0.0
    self._launch_from_rest = False
    self._stop_ctl = None
    self._stop_release = None
    self._stop_go_cap = None
    self._stop_logged = False
    self._stop_drop_logged = False
    self._ease_logged = False
    self._ease_abort_logged = False
    self.stop_law = False
    self.stop_law_last = False
    self._stop_law_eased = False
    self._probe_weak_t = 0.0
    self._probe_guard_logged = False
    self._probe_extra = 0.0
    self._probe_zero_t = 0.0
    self._probe_low_extra = 0.0
    # Arm H probe state (Palisade StopLaw only; zero effect when PROBE_H_MODE == 0 or non-Palisade).
    self._probe_phase = (
      int(PROBE_H_PHASE_OVERRIDE) & 1 if PROBE_H_PHASE_OVERRIDE is not None
      else ((int(time.monotonic_ns() // 1000) ^ int(time.time())) & 1)
    )
    self._probe_ep = 0
    self._probe_arm = None              # None | "A" | "H"
    self._probe_ep_id = -1              # active stopping episode index (>= 1 while in direct-law stopping)
    self._probe_direct_handoff = False
    self._probe_h_disabled = False      # boot-level one-way self-guard latch
    self._probe_h_disable_why = ""
    self._probe_h_active = False        # True while Arm H command law owns post-C ramp this stop
    self._probe_h_used = False          # True if Arm H actually altered u on this stop
    self._probe_h_lead_tid = -1         # radarTrackId locked during the 20-tick C confirmation window
    self._probe_h_lead_ok_ticks = 0     # consecutive <0.05 ticks with same stationary radar lead
    self._probe_confirm_logged = False
    self._probe_init_logged = False
    self._probe_hang_t = 0.0            # launch-hang monitor timer after an Arm H stop leaves stopping
    self._probe_hang_armed = False      # armed on stopping -> pid exit after an Arm H stop
    self._probe_hang_ep_id = -1
    self._probe_u_at_c = float("nan")
    self._probe_u_min = float("nan")
    self._refresh_stopping_accel()
    self._refresh_butter_stop()
    self._firm_cap = None
    self._firm_logged = False
    self._firm_lock_phase = None
    self._firm_settle_t = 0.0
    self._firm_eased = False
    self._firm_ease_logged = False
    self.firm_band_last = 0
    self.j_lead = 0.0

    # ButterStop stop-episode state. The standstill hold/release decision itself
    # stays in long_control_state_trans and is not touched here.
    self._butter_standstill_time = 0.0
    self._butter_standstill_confirmed = False
    self._butter_creep_latched = False
    self._butter_creep_logged = False
    self._butter_near_rest = False
    self._butter_rest_floor = None
    self._butter_no_taper_stop = False
    self._butter_ease_handoff = False
    self._roll_catch = None
    self._butter_ease_n = 0
    self._butter_lost_n = 0
    self._butter_ease_exit = False
    self._butter_v_min = float("inf")
    self._depart_t = None
    self._depart_floor = None
    self.depart_guard_last = False
    self.butter_floor_last = None
    self.butter_floor_raw_last = None
    self.butter_bound_last = None
    self.butter_a_end_last = None
    self._butter_floor_prev = None
    self._butter_s_ego = 0.0
    self._butter_lead_filter = LeadPosFilter()
    self._butter_roll_limit = None
    self._butter_diag = {}
    # ButterStop final-stop window state. One window per stop: _final_t is the
    # elapsed profile time (None = no window), _final_done blocks a second
    # window in the same stop and clears once the car is moving again.
    self._final_t = None
    self._final_v0 = 0.0
    self._final_a0 = 0.0
    self._final_s_target = 0.0
    self._final_s_trav = 0.0
    self._final_done = False

    # ButterStop final-stop early hand-off log latch: one event per stop, cleared
    # above 1 m/s.
    self._early_logged = False

    self.hyundai_fixed_longitudinal_tuning = CP.brand == "hyundai"
    if self.hyundai_fixed_longitudinal_tuning:
      self._apply_hyundai_longitudinal_tuning()
    elif CP.brand == "toyota":
      self._apply_toyota_longitudinal_tuning()

    self.use_accel_pid = False
    if CP.brand == "toyota":
      self.use_accel_pid = True

  def _refresh_stopping_accel(self):
    try:
      value = float(self.params.get_float("StoppingAccel"))
    except (TypeError, ValueError):
      value = STOPPING_ACCEL_DEFAULT
    if not math.isfinite(value):
      value = STOPPING_ACCEL_DEFAULT
    # Enforce the menu bounds even for stale Params or direct writes.
    self.stopping_accel = min(STOPPING_ACCEL_MAX, max(STOPPING_ACCEL_MIN, value)) * 0.01

  def _refresh_butter_stop(self):
    try:
      value = float(self.params.get_int("ButterStop"))
    except (TypeError, ValueError, AttributeError):
      value = 0.0
    self.butter_stop = math.isfinite(value) and value != 0.0
    self.final_stop = False
    self.final_window = False
    self.early_req = False
    self.firm_a = 0.0
    self.stop_law = False
    if not self.butter_stop:
      self._stop_ctl = None
      self._roll_catch = None
      self._butter_ease_handoff = False
      return
    self.final_stop = FINAL_STOP_ENABLED
    # One switch, two behaviours. Classic-CAN Hyundai/Kia get the firm finish:
    # at least FIRM_A of braking through the last 2.0 -> 0.3 m/s, so the car is
    # nearly stopped when the ESC standstill timer releases the brakes. The
    # early StopReq hand-off is held off by EARLY_REQ_ENABLED (W-SS1: a StopReq
    # sent before the flag did not stop the release). CAN-FD Hyundai/Kia
    # get the K5 final stop: the window holds pid below PROBE_V_MAX down to rest
    # and commands the decel the car's own stopping delivers there, adding
    # braking when the car answers weaker than that. Every other brand gets
    # nothing from this switch.
    self.early_req = self.final_stop and self._early_req_capable and EARLY_REQ_ENABLED
    self.firm_a = FIRM_A if (self.final_stop and self._early_req_capable) else 0.0
    self.stop_law = (self.final_stop and self._stop_law_car and STOP_LAW_ENABLED
                     and (self._early_req_capable or (self._final_window_capable and FINAL_WINDOW_ENABLED)))
    if not self.stop_law:
      self._stop_ctl = None
    elif self._stop_ctl is None:
      self._stop_ctl = StopCtl(**STOP_LAW_CARS[self.CP.carFingerprint])
      if not self._probe_init_logged and probe_h_enabled():
        cloudlog.event("butterStopProbeInit", mode=int(PROBE_H_MODE), phase=int(self._probe_phase),
                       uTarget=float(PROBE_H_TARGET_U), rate1=float(PROBE_H_RATE1),
                       rate2=float(PROBE_H_RATE2), minGap=float(PROBE_H_MIN_GAP_M))
        self._probe_init_logged = True
    self.final_window = self.final_stop and self._final_window_capable and FINAL_WINDOW_ENABLED
    try:
      dist = float(self.params.get_float("StopDistanceCarrot")) * 0.01
    except (TypeError, ValueError, AttributeError):
      dist = float("nan")
    self.stop_distance_orig = dist if math.isfinite(dist) and dist >= 0.0 else STOP_DISTANCE_DEFAULT
    # The law's rest gap follows the setting; a change waits until no stop is running.
    if self._stop_ctl is not None and self._stop_ctl.law is None:
      self._stop_ctl.c["GAP"] = stop_law_gap(self.stop_distance_orig)

  def _butter_floor(self, active, CS, long_plan, t_since_plan, radarState):
    if not self.butter_stop:
      return None
    self._butter_diag["bound"] = None
    self._butter_diag["a_end"] = None
    try:
      t_age = float(t_since_plan)
    except (TypeError, ValueError):
      return None
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return None
    lead = getattr(radarState, "leadOne", None) if radarState is not None else None
    if not butter_eligible(
        active=bool(active), v_ego=v_ego,
        brake_pressed=bool(getattr(CS, "brakePressed", False)),
        gas_pressed=bool(getattr(CS, "gasPressed", False)),
        fcw=bool(getattr(long_plan, "fcw", False)),
        t_since_plan=t_age, lead=lead):
      return None
    plan_speeds = getattr(long_plan, "speeds", None)
    if plan_speeds is None:
      return None
    # The lead bound uses the smoothed lead position (d_eff); every gate above
    # still uses the raw radar values. s_ego is maintained by update().
    d_eff = None
    v_lead = float("nan")
    if lead is not None and bool(getattr(lead, "status", False)):
      try:
        d_rel_raw = float(lead.dRel)
      except (TypeError, ValueError, AttributeError):
        return None
      d_eff = self._butter_lead_filter.update(True, d_rel_raw, self._butter_s_ego)
      if d_eff is None:
        return None
      try:
        v_lead = float(lead.vLead)
      except (TypeError, ValueError, AttributeError):
        v_lead = float("nan")
    else:
      self._butter_lead_filter.reset()
      # A latch taken with a lead in view is invalid without one.
      self._butter_roll_limit = None
    # Final-roll latch: taken once per stop, and only behind a stopped lead.
    lead_stopped = math.isfinite(v_lead) and v_lead < FINAL_ROLL_VLEAD
    roll_avail = None
    if self._butter_roll_limit is not None and (v_ego > FINAL_ROLL_RESET_V or not lead_stopped):
      self._butter_roll_limit = None
    if self._butter_roll_limit is None and d_eff is not None and lead_stopped and v_ego <= FINAL_ROLL_V:
      self._butter_roll_limit = final_roll_limit(v_ego, d_eff, self._butter_s_ego)
    if self._butter_roll_limit is not None:
      roll_avail = min(self._butter_roll_limit - self._butter_s_ego, d_eff - MIN_FINAL_GAP_ABS)
    return butter_floor(v_ego, CONTROL_N_T_IDX, plan_speeds, lead, self.stop_distance_orig,
                        d_rel_eff=d_eff, diag=self._butter_diag, roll_avail=roll_avail)

  def _apply_hyundai_longitudinal_tuning(self):
    # Hyundai, Kia, and Genesis all use the opendbc "hyundai" brand. Keep the
    # complete acceleration/deceleration feedforward path intact instead of
    # allowing a stale or unsafe persistent tuning value to override it.
    self.pid._k_p = ([0.0], [HYUNDAI_LONGITUDINAL_KP])
    self.pid._k_i = ([0.0], [HYUNDAI_LONGITUDINAL_KI])
    self.pid.k_f = HYUNDAI_LONGITUDINAL_KF

  def _refresh_longitudinal_tuning(self):
    if self.hyundai_fixed_longitudinal_tuning:
      self._apply_hyundai_longitudinal_tuning()
    elif self.CP.brand == "toyota":
      self._apply_toyota_longitudinal_tuning()
    elif len(self.CP.longitudinalTuning.kpBP) == 1 and len(self.CP.longitudinalTuning.kiBP) == 1:
      longitudinalTuningKpV = self.params.get_float("LongTuningKpV") * 0.01
      longitudinalTuningKiV = self.params.get_float("LongTuningKiV") * 0.001
      self.pid._k_p = (self.CP.longitudinalTuning.kpBP, [longitudinalTuningKpV])
      self.pid._k_i = (self.CP.longitudinalTuning.kiBP, [longitudinalTuningKiV])
      self.pid.k_f = self.params.get_float("LongTuningKf") * 0.01

  def _apply_toyota_longitudinal_tuning(self):
    # Toyota's CarController closes the acceleration loop at the PCM send rate.
    # Pass the planner target through; a second acceleration PID here feeds
    # measured-acceleration noise and duplicate correction into that loop.
    self.pid._k_p = ([0.0], [0.0])
    self.pid._k_i = ([0.0], [0.0])
    self.pid.k_f = 1.0

  def reset(self):
    self.pid.reset()
    self.coasting.reset()

  def _depart_guard(self, output_accel, a_target_ff, should_stop, CS, radarState, long_plan=None, t_since_plan=0.0):
    self.depart_guard_last = False
    if not self.butter_stop:
      self._depart_t = None
      self._depart_floor = None
      return output_accel
    if self._depart_t is None and self._depart_floor is None:
      return output_accel
    try:
      v_ego = float(CS.vEgo)
      a_ff = float(a_target_ff)
      brake_pressed = bool(getattr(CS, "brakePressed", False))
      fcw = bool(getattr(long_plan, "fcw", False)) if long_plan is not None else False
      plan_age = float(t_since_plan)
      plan_fresh = math.isfinite(plan_age) and 0.0 <= plan_age <= MAX_PLAN_AGE
      lead = radarState.leadOne
      lead_ok = (not lead.status) or (float(lead.vLead) >= v_ego and float(lead.dRel) >= DEPART_MIN_DREL)
    except (TypeError, ValueError, AttributeError):
      v_ego = a_ff = float("nan")
      brake_pressed = False
      fcw = False
      plan_fresh = False
      lead_ok = False
    hard_decel = math.isfinite(a_ff) and a_ff <= -0.8
    if not (lead_ok and not should_stop and not brake_pressed and not fcw and plan_fresh
            and not hard_decel and math.isfinite(v_ego) and math.isfinite(a_ff)):
      # Safety exits drop the guard at once and end it for this departure.
      self._depart_t = None
      self._depart_floor = None
      return output_accel
    if self._depart_t is not None and self._depart_t <= DEPART_WINDOW_T and a_ff > 0.0:
      self._depart_floor = a_ff + DEPART_P_FLOOR
    else:
      # Window over or the plan stopped accelerating: end the guard and relax its floor.
      self._depart_t = None
      if self._depart_floor is not None:
        self._depart_floor -= DEPART_RELEASE_JERK * DT_CTRL
    if self._depart_floor is None or output_accel >= self._depart_floor:
      if self._depart_t is None:
        self._depart_floor = None
      return output_accel
    self.depart_guard_last = True
    return self._depart_floor

  def _probe_firm_step(self, CS):
    """Advance the under-response counter; return False only on non-finite sensors (the window then ends).

    A car that brakes weaker than the weakest tenth of the stock K5 stops for PROBE_GUARD_T gets
    PROBE_FIRM_JERK more braking per second up to PROBE_FIRM_MAX. The extra is never given back
    inside the window; probe_firm_scale fades it out over the last 0.20 m/s.
    """
    try:
      v = float(CS.vEgo)
      a = float(CS.aEgo)
    except (TypeError, ValueError, AttributeError):
      return False
    if not (math.isfinite(v) and math.isfinite(a)):
      return False
    if v >= PROBE_GUARD_V and a > probe_weak(v):
      self._probe_weak_t += DT_CTRL
    else:
      self._probe_weak_t = 0.0
    if self._probe_weak_t >= PROBE_GUARD_T - 1e-9:
      self._probe_extra = max(self._probe_extra - PROBE_FIRM_JERK * DT_CTRL, -PROBE_FIRM_MAX)
      if not self._probe_guard_logged:
        cloudlog.event("butterStopProbeGuard", vEgo=v, aEgo=a, t=float(self._final_t), firm=True)
        self._probe_guard_logged = True
    return True

  def _probe_rest_step(self, CS):
    """Advance the wheels-stopped clock and the near-rest extra; return False on a non-finite speed (the window then ends)."""
    try:
      s = rest_speed(CS)
    except (TypeError, ValueError, AttributeError):
      return False
    if not math.isfinite(s):
      return False
    if s <= PROBE_ZERO_V:
      self._probe_zero_t += DT_CTRL
    else:
      self._probe_zero_t = 0.0
      if s < PROBE_GUARD_V:
        self._probe_low_extra = max(self._probe_low_extra - PROBE_LOW_JERK * DT_CTRL, -PROBE_LOW_MAX)
    return True

  def _final_window_accel(self, CS, long_plan, radarState):
    """One tick of the K5 final-stop window, then advance its clock.

    Commands the decel the K5's own stopping state delivers at this speed
    (probe_accel over the 44-stop table), plus the firm-up extra while the car
    answers weaker than the weakest decile. Below PROBE_GUARD_V the near-rest
    extra adds braking until the wheels read zero. The lead guard stays at
    full strength against the remaining gap: the gap is a hard safety budget
    and may brake harder than the probe. long_plan is no longer read. The PID
    integrator is reset because nothing in this window is a PID decision.
    """
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      v_ego = float("nan")
    u = probe_accel(v_ego) if math.isfinite(v_ego) else probe_accel(PROBE_V_MAX)
    if math.isfinite(v_ego):
      u += self._probe_extra * probe_firm_scale(v_ego)
      u += self._probe_low_extra
    # Lead guard: unchanged and at full strength. The gap is a hard safety
    # budget, so it is allowed to brake harder than the probe table.
    lead = getattr(radarState, "leadOne", None) if radarState is not None else None
    if lead is not None and bool(getattr(lead, "status", False)):
      try:
        gap = float(lead.dRel) - MIN_FINAL_GAP_ABS
      except (TypeError, ValueError, AttributeError):
        gap = None
      if gap is not None and math.isfinite(gap) and math.isfinite(v_ego):
        u = min(u, -(v_ego * v_ego) / (2.0 * max(gap, 0.05)))
    self.reset()
    if math.isfinite(v_ego):
      self._final_s_trav += max(v_ego, 0.0) * DT_CTRL
    self._final_t += DT_CTRL
    return float(np.clip(u, FINAL_U_MIN, FINAL_U_MAX))

  def _stop_law_accel(self, active, CS, long_plan, t_since_plan, radarState, u_plan):
    """ButterStop stop-law command for this pid tick, or None when the ordinary path keeps the command."""
    ctl = self._stop_ctl
    was_on = ctl.law is not None
    try:
      v_ego = float(CS.vEgo)
      allow = (bool(active) and not bool(CS.gasPressed) and not bool(CS.brakePressed)
               and not bool(CS.cruiseState.standstill) and not bool(getattr(long_plan, "fcw", False))
               and 0.0 <= float(t_since_plan) <= MAX_PLAN_AGE)
      lead = getattr(radarState, "leadOne", None) if radarState is not None else None
      lead_status = bool(getattr(lead, "status", False))
      d_rel = float(lead.dRel) if lead_status else None
      v_lead = float(lead.vLead) if lead_status else float("nan")
      u = ctl.update(allow, v_ego, float(CS.aEgo), lead_status, d_rel, v_lead,
                     float(long_plan.aTarget), float(u_plan))
    except (TypeError, ValueError, AttributeError):
      ctl.idle()
      return None
    if v_ego > STOP_LAW_LOG_RESET_V:
      self._stop_logged = False
      self._stop_drop_logged = False
    if u is not None and not was_on and not self._stop_logged:
      cloudlog.event("butterStopLaw", vEgo=v_ego, dStop=float(ctl.d_stop), q=float(ctl.q), late=bool(ctl.late))
      self._stop_logged = True
    elif u is None and was_on and not self._stop_drop_logged:
      cloudlog.event("butterStopLawDrop", why=str(ctl.why), vEgo=v_ego)
      self._stop_drop_logged = True
    if v_ego > STOP_LAW_LOG_RESET_V:
      self._ease_logged = False
      self._ease_abort_logged = False
    if ctl.ease_armed and not self._ease_logged:
      cloudlog.event("butterStopEase", vEgo=v_ego, aEgo=float(CS.aEgo), uCap=float(ctl.u_ease_cap), tFlag=float(ctl.t_flag))
      self._ease_logged = True
    if ctl.ease_armed and ctl.ease_aborted and not self._ease_abort_logged:
      cloudlog.event("butterStopEaseAbort", vEgo=v_ego, aEgo=float(CS.aEgo), tFlag=float(ctl.t_flag))
      self._ease_abort_logged = True
    return u

  def update(self, active, CS, long_plan, accel_limits, t_since_plan, radarState):

    soft_hold_active = CS.softHoldActive > 0
    a_target_ff = long_plan.aTarget
    v_target_now = long_plan.vTargetNow
    j_target_now = long_plan.jTargetNow
    should_stop = long_plan.shouldStop

    self.readParamCount += 1
    if self.readParamCount >= 100:
      self.readParamCount = 0
      self._refresh_stopping_accel()
      self._refresh_butter_stop()
    elif self.readParamCount == 10:
      self._refresh_longitudinal_tuning()


    """Update longitudinal control. This updates the state machine and runs a PID loop"""
    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    # ButterStop final-stop window, resolved before the state machine so final_hold
    # can suppress the ordinary hand-off this tick. The window keeps its own
    # lead threshold: the 4 m fcw radius would end it while the distance guard
    # is still able to stop the car inside the lead gap, and the ordinary
    # stopping state that follows is exactly the hard end this removes.
    # A running K5 stop law goes on inside that threshold: its own guard keeps the distance, and the
    # firm command it has there would go on to rest in the stopping state.
    # Partial stand-ins (no leadOne, or a lead without dRel) are never close.
    _lead = getattr(radarState, "leadOne", None)
    _d_rel = float(getattr(_lead, "dRel", float("inf")))
    _lead_on = bool(getattr(_lead, "status", False))
    law_on = self.stop_law_last and self._final_window_capable
    final_close = _lead_on and _d_rel < (STOP_LAW_GAP_ABS if law_on else MIN_FINAL_GAP_ABS)
    if self._final_t is not None:
      sensors_ok = self._probe_firm_step(CS) and self._probe_rest_step(CS)
      if not (active and should_stop and self.final_window):
        exit_reason = "inactive"
      elif self.long_control_state != LongCtrlState.pid:
        exit_reason = "left_pid"
      elif final_close:
        exit_reason = "lead_close"
      elif not sensors_ok:
        exit_reason = "sensor_invalid"
      elif self._probe_zero_t >= PROBE_ZERO_T - 1e-9:
        exit_reason = "wheels_stopped"
      elif self._final_t >= PROBE_MAX_T:
        exit_reason = "timeout"
      else:
        exit_reason = ""
      if exit_reason:
        try:
          v_log = float(CS.vEgo)
        except (TypeError, ValueError, AttributeError):
          v_log = float("nan")
        cloudlog.event("butterStopFinalEnd", reason=exit_reason, vEgo=v_log, t=float(self._final_t),
                       extra=float(self._probe_extra), low=float(self._probe_low_extra))
        self._final_t = None
        # A stop request that only flickers does not end the stop for a running law.
        self._final_done = not (law_on and active and exit_reason == "inactive")
    elif (not self._final_done and self.final_window and active and should_stop
          and self.long_control_state == LongCtrlState.pid
          and (CS.aEgo > self.stopping_accel or self.stop_law_last) and CS.vEgo <= PROBE_V_MAX
          and not final_close):
      self._final_t = 0.0
      self._final_v0 = max(float(CS.vEgo), 0.05)
      self._final_a0 = min(FINAL_A0_MAX, max(FINAL_A0_DIST, FINAL_A0_MIN, -float(self.last_output_accel)))
      self._probe_weak_t = 0.0
      self._probe_guard_logged = False
      self._probe_extra = 0.0
      self._probe_zero_t = 0.0
      self._probe_low_extra = 0.0
      # Freeze the plan target at entry. Once the plan's speeds reach zero the
      # live plan_stop_distance collapses to ~0; the frozen target stays
      # meaningful for the whole window, and the profile's own travel is the
      # floor, so a plan that has already stopped short cannot shorten it.
      s_plan0 = None
      plan_speeds = getattr(long_plan, "speeds", None)
      if plan_speeds is not None:
        s_plan0 = plan_stop_distance(CONTROL_N_T_IDX, plan_speeds)
      travel = final_profile_travel(self._final_v0, self._final_a0)
      self._final_s_target = max(
        s_plan0 if (s_plan0 is not None and math.isfinite(s_plan0)) else 0.0, travel)
      self._final_s_trav = 0.0
      cloudlog.event("butterStopFinal", vEgo=float(CS.vEgo), a0=float(self._final_a0),
                     sTarget=float(self._final_s_target))
    if CS.vEgo > 1.0:
      self._final_done = False
    # The K5 stop law keeps the pid state from its start on; the window takes over from it at PROBE_V_MAX.
    law_hold = law_on and not self._final_done and not final_close
    final_hold = self._final_t is not None or law_hold

    # ButterStop final stop on classic-CAN Hyundai/Kia: hand the stop to the car
    # before its ESC standstill timer runs out. Only with a lead whose gap
    # survives weak braking. final_hold wins, so a final-stop window is never
    # cut short; on those cars the window never opens at all.
    early_handoff = (self.early_req and self._early_req_capable and active and should_stop
                     and self.long_control_state == LongCtrlState.pid
                     and not final_hold and float(CS.vEgo) <= EARLY_V
                     and early_req_gap_ok(float(CS.vEgo), _lead_on, _d_rel))
    if early_handoff and not self._early_logged:
      cloudlog.event("butterStopEarlyReq", vEgo=float(CS.vEgo), dRel=float(_d_rel), aEgo=float(CS.aEgo))
      self._early_logged = True
    if CS.vEgo > 1.0:
      self._early_logged = False

    prev_long_control_state = self.long_control_state
    self.long_control_state = long_control_state_trans(self.CP, active, self.long_control_state, CS.vEgo,
                                                       should_stop, CS.brakePressed,
                                                       CS.cruiseState.standstill, CS.aEgo, self.stopping_accel, radarState,
                                                       final_hold=final_hold, early_handoff=early_handoff)
    if active and soft_hold_active:
      self.long_control_state = LongCtrlState.stopping

    if self.long_control_state == LongCtrlState.pid:
      if (prev_long_control_state in (LongCtrlState.stopping, LongCtrlState.starting)
          and float(CS.vEgo) < DEPART_START_V):
        self._depart_t = 0.0
        self._depart_floor = None
      elif self._depart_t is not None:
        self._depart_t += DT_CTRL
    else:
      self._depart_t = None
      self._depart_floor = None

    # Launch-hang self-guard after an Arm H stop transitions stopping -> pid.
    if self._probe_hang_armed:
      try:
        v_hang = float(CS.vEgo)
        a_tgt = float(a_target_ff)
      except (TypeError, ValueError):
        v_hang = a_tgt = float("nan")
      if (not active or self.long_control_state != LongCtrlState.pid
          or bool(CS.gasPressed) or bool(CS.brakePressed)
          or bool(should_stop) or (math.isfinite(v_hang) and v_hang >= PROBE_H_HANG_V)):
        self._probe_hang_armed = False
        self._probe_hang_t = 0.0
      elif math.isfinite(a_tgt) and a_tgt > PROBE_H_HANG_ATGT and 0.0 <= float(t_since_plan) <= MAX_PLAN_AGE:
        self._probe_hang_t += DT_CTRL
        if self._probe_hang_t > PROBE_H_HANG_T and not self._probe_h_disabled:
          self._probe_h_disabled = True
          self._probe_h_disable_why = "launch_hang"
          cloudlog.event("butterStopProbeDisable", ep=int(self._probe_hang_ep_id), why="launch_hang",
                         vEgo=v_hang, aTarget=a_tgt, hangT=float(self._probe_hang_t))
          self._probe_hang_armed = False
          self._probe_hang_t = 0.0
      else:
        self._probe_hang_t = 0.0

    if self._stop_ctl is not None and self.long_control_state != LongCtrlState.pid:
      if self._stop_ctl.law is not None and not self._stop_drop_logged:
        cloudlog.event("butterStopLawDrop", why="state", vEgo=float(CS.vEgo))
        self._stop_drop_logged = True
      self._stop_ctl.idle()

    # ButterStop episode bookkeeping. This only decides how much braking the
    # taper may remove while still rolling and how fast the confirmed hold
    # ramps; it never changes the state machine, hold or release conditions.
    butter_floor_value = None
    butter_floor_raw_value = None
    if self.butter_stop:
      if (not active) or self.long_control_state != LongCtrlState.stopping:
        self._butter_standstill_time = 0.0
        self._butter_standstill_confirmed = False
        self._butter_creep_latched = False
        self._butter_creep_logged = False
        self._butter_near_rest = False
        self._butter_rest_floor = None
        self._butter_no_taper_stop = False
        self._butter_ease_handoff = False
        self._butter_ease_n = 0
        self._butter_lost_n = 0
        self._butter_ease_exit = False
        self._butter_v_min = float("inf")
        if self._probe_arm is not None:
          exit_why = ("inactive" if not active
                      else ("brake" if bool(CS.brakePressed)
                            else ("gas" if bool(CS.gasPressed)
                                  else ("go" if self.long_control_state == LongCtrlState.pid else "state"))))
          cloudlog.event("butterStopProbeEnd", ep=int(self._probe_ep_id), arm=str(self._probe_arm),
                         hUsed=bool(self._probe_h_used), confirmed=bool(self._butter_standstill_confirmed),
                         exitWhy=exit_why, vEgo=float(CS.vEgo), uAtC=float(self._probe_u_at_c),
                         uMin=float(self._probe_u_min), uEnd=float(self.last_output_accel),
                         creep=bool(self._butter_creep_latched), disabled=bool(self._probe_h_disabled))
          if (self._probe_arm == "H" and self._probe_h_used and active
              and self.long_control_state == LongCtrlState.pid and not bool(CS.gasPressed)
              and not bool(CS.brakePressed)):
            self._probe_hang_armed = True
            self._probe_hang_t = 0.0
            self._probe_hang_ep_id = self._probe_ep_id
        self._probe_arm = None
        self._probe_ep_id = -1
        self._probe_direct_handoff = False
        self._probe_h_active = False
        self._probe_h_used = False
        self._probe_h_lead_tid = -1
        self._probe_h_lead_ok_ticks = 0
        self._probe_confirm_logged = False
        self._probe_u_at_c = float("nan")
        self._probe_u_min = float("nan")
      else:
        # A law / firm-cap / soft-release hand-off owns the first stopping tick. The
        # background-slewed taper floor must not re-limit that command.
        if self.stop_law_last or self._stop_release is not None or self._firm_cap is not None:
          self._butter_no_taper_stop = True
        if self.stop_law_last and self._roll_catch is not None and not soft_hold_active:
          self._butter_ease_handoff = True
          self._butter_ease_n = 0
          self._butter_ease_exit = False
        if (self.stop_law_last and self.stop_law and not soft_hold_active
            and prev_long_control_state == LongCtrlState.pid and not self._probe_direct_handoff):
          self._probe_direct_handoff = True
          if probe_h_enabled() and not self._probe_h_disabled:
            self._probe_ep += 1
            self._probe_ep_id = self._probe_ep
            self._probe_arm = "H" if PROBE_H_MODE == 2 else ("A" if PROBE_H_MODE == 3 else ("H" if ((self._probe_ep + self._probe_phase) & 1) == 1 else "A"))
            self._probe_u_min = float(self.last_output_accel)
            _l_ok, _l_tid, _l_d, _l_v = probe_h_lead_snapshot(radarState)
            cloudlog.event("butterStopProbeAssign", ep=int(self._probe_ep_id), arm=str(self._probe_arm),
                           phase=int(self._probe_phase), vEgo=float(CS.vEgo), u0=float(self.last_output_accel),
                           eased=bool(self._stop_law_eased), dRel=float(_l_d), vLead=float(_l_v),
                           tid=int(_l_tid), leadOk=bool(_l_ok))
        try:
          v_ego_now = float(CS.vEgo)
        except (TypeError, ValueError):
          v_ego_now = float("nan")
        # The hold is confirmed only after STANDSTILL_T below STANDSTILL_V. CS.standstill
        # (Hyundai: wheel speed <= 0.104 m/s) comes ~0.4 s before the car is at rest, and
        # confirming on it ramped to the hold decel while still rolling (K5 6d5/6d6).
        if v_ego_now < STANDSTILL_V:
          self._butter_standstill_time = min(STANDSTILL_T, self._butter_standstill_time + DT_CTRL)
          if self._probe_arm is not None and not self._butter_standstill_confirmed:
            _l_ok, _l_tid, _l_d, _l_v = probe_h_lead_snapshot(radarState)
            _plan_ok = (0.0 <= float(t_since_plan) <= MAX_PLAN_AGE and bool(should_stop)
                        and not bool(getattr(long_plan, "fcw", False))
                        and not bool(CS.gasPressed) and not bool(CS.brakePressed) and not soft_hold_active)
            if _l_ok and _plan_ok and _l_d >= PROBE_H_MIN_GAP_M:
              if self._probe_h_lead_ok_ticks == 0 or _l_tid == self._probe_h_lead_tid:
                self._probe_h_lead_tid = _l_tid
                self._probe_h_lead_ok_ticks += 1
              else:
                self._probe_h_lead_tid = _l_tid
                self._probe_h_lead_ok_ticks = 1
            else:
              self._probe_h_lead_tid = -1
              self._probe_h_lead_ok_ticks = 0
        else:
          self._butter_standstill_time = 0.0
          self._probe_h_lead_tid = -1
          self._probe_h_lead_ok_ticks = 0
        if v_ego_now < STANDSTILL_V or bool(getattr(CS, "standstill", False)):
          self._butter_near_rest = True
        if math.isfinite(v_ego_now):
          self._butter_v_min = min(self._butter_v_min, v_ego_now)
        if self._butter_standstill_time >= STANDSTILL_T:
          self._butter_standstill_confirmed = True
        if self._butter_standstill_confirmed and self._probe_arm is not None and not self._probe_confirm_logged:
          self._probe_confirm_logged = True
          self._probe_u_at_c = float(self.last_output_accel)
          _need_ticks = int(round(STANDSTILL_T / DT_CTRL))
          _l_ok, _l_tid, _l_d, _l_v = probe_h_lead_snapshot(radarState)
          _c_elig = (self._probe_direct_handoff and not self._probe_h_disabled
                     and self._probe_h_lead_ok_ticks >= _need_ticks
                     and _l_ok and _l_tid == self._probe_h_lead_tid and _l_d >= PROBE_H_MIN_GAP_M
                     and bool(should_stop) and not bool(getattr(long_plan, "fcw", False))
                     and not bool(CS.gasPressed) and not bool(CS.brakePressed) and not soft_hold_active
                     and 0.0 <= float(t_since_plan) <= MAX_PLAN_AGE)
          if self._probe_arm == "H" and _c_elig:
            self._probe_h_active = True
          cloudlog.event("butterStopProbeConfirm", ep=int(self._probe_ep_id), arm=str(self._probe_arm),
                         elig=bool(_c_elig), hActive=bool(self._probe_h_active),
                         uAtC=float(self._probe_u_at_c), dRel=float(_l_d), vLead=float(_l_v),
                         tid=int(_l_tid), leadTicks=int(self._probe_h_lead_ok_ticks),
                         vMin=float(self._butter_v_min))
      floor_live = (self.long_control_state == LongCtrlState.pid
                    or (self.long_control_state == LongCtrlState.stopping
                        and not self._butter_standstill_confirmed))
      if floor_live:
        # Ego odometry frame for the lead-position filter; it spans the whole
        # floor-active episode (pid and the rolling part of stopping).
        try:
          v_ego_odom = float(CS.vEgo)
        except (TypeError, ValueError):
          v_ego_odom = float("nan")
        if math.isfinite(v_ego_odom):
          self._butter_s_ego += v_ego_odom * DT_CTRL
        butter_floor_raw_value = self._butter_floor(active, CS, long_plan, t_since_plan, radarState)
      else:
        self._butter_s_ego = 0.0
        self._butter_lead_filter.reset()
        self._butter_roll_limit = None
      # One-way floor slew: tightening (more negative) is instant, relaxing
      # (rising toward 0) is rate-limited at FLOOR_RELAX_JERK so radar noise
      # cannot flap the applied braking; that constant is read at call time so
      # the tuning sweep can patch it. On first activation (prev None) the slew
      # is seeded with the previously applied accel, so the floor starts at or
      # below what the car was already doing and relaxes at the same rate.
      floor_prev = self._butter_floor_prev
      if floor_prev is None and butter_floor_raw_value is not None:
        try:
          applied = float(self.last_output_accel)
        except (TypeError, ValueError):
          applied = float("nan")
        floor_prev = min(applied, butter_floor_raw_value) if math.isfinite(applied) else butter_floor_raw_value
      butter_floor_value = butter_stop_module.slew_floor(floor_prev, butter_floor_raw_value)
      self._butter_floor_prev = butter_floor_value
    else:
      self._butter_floor_prev = None
      self._butter_lead_filter.reset()
      self._butter_roll_limit = None
      self._butter_s_ego = 0.0
    self.butter_floor_raw_last = butter_floor_raw_value
    self.butter_floor_last = butter_floor_value
    if butter_floor_raw_value is None:
      self.butter_bound_last = None
      self.butter_a_end_last = None
    else:
      self.butter_bound_last = self._butter_diag.get("bound")
      self.butter_a_end_last = self._butter_diag.get("a_end")

    if self.long_control_state == LongCtrlState.off:
      self.reset()
      output_accel = 0.

    elif self.long_control_state == LongCtrlState.stopping:
      output_accel = self.last_output_accel
      u_hold_prev = output_accel

      if soft_hold_active:
        output_accel = self.CP.stopAccel
      # ButterStop ramps to the standstill hold faster once standstill is
      # confirmed; the soft-hold path and every other case keep today's rate.
      ramp_rate = self.CP.stoppingDecelRate
      if self.butter_stop and self._butter_standstill_confirmed and not soft_hold_active:
        ramp_rate = HOLD_RAMP
      # After a law hand-off the RollCatch keeps or firms the command while the car still rolls, for at most EASE_HOLD_N
      # ticks and only while the lead is present (a drop-out of at most T_LOST does not count) and not closing, the plan is
      # fresh, no pedal is pressed and there is no fcw. The first exit is final (one-way) and the one-way ramp then
      # continues to EASE_EXIT_ACCEL instead of stopping_accel. Confirmed standstill is not an exit. A command softer than
      # CATCH_U_LO takes the ordinary ramp first.
      ease_roll_hold = False
      if self._butter_ease_handoff and soft_hold_active:
        self._butter_ease_handoff = False
      if self.butter_stop and self._butter_ease_handoff and not self._butter_standstill_confirmed:
        self._butter_ease_n += 1
        try:
          v_now, a_now = float(CS.vEgo), float(CS.aEgo)
          v_lead = float(_lead.vLead) if _lead_on else float("nan")
          plan_age = float(t_since_plan)
        except (TypeError, ValueError, AttributeError):
          v_now = a_now = v_lead = plan_age = float("nan")
        lead_ok = bool(_lead_on and math.isfinite(_d_rel))
        self._butter_lost_n = 0 if lead_ok else self._butter_lost_n + 1
        why = None
        if self._butter_ease_n > EASE_HOLD_N:
          why = "time"
        elif self._butter_lost_n > round(T_LOST / DT_CTRL):
          why = "lead_lost"
        elif bool(getattr(long_plan, "fcw", False)):
          why = "fcw"
        elif not (math.isfinite(v_now) and math.isfinite(a_now) and (math.isfinite(v_lead) or not lead_ok)):
          why = "sensor"
        elif bool(CS.brakePressed) or bool(CS.gasPressed):
          why = "driver"
        elif not 0.0 <= plan_age <= MAX_PLAN_AGE:
          why = "plan_old"
        elif lead_ok and not (v_lead >= EASE_VL_CLOSE):
          why = "lead_closing"
        if why is None:
          self._roll_catch.observe(a_now)
          if output_accel <= CATCH_U_LO + 1e-6:
            ease_roll_hold = True
            output_accel = self._roll_catch.step(v_now, a_now, _d_rel if lead_ok else None, float(output_accel))
        else:
          self._butter_ease_handoff = False
          self._butter_ease_exit = True
          cloudlog.event("butterStopEaseHoldEnd", why=why, vEgo=v_now, dRel=float(_d_rel),
                         n=int(self._butter_ease_n), u=float(output_accel))
      # Arm H per-tick continuity check (instant cancel to C55 on any guard break).
      if self._probe_h_active:
        _l_ok, _l_tid, _l_d, _l_v = probe_h_lead_snapshot(radarState)
        _fcw_now = bool(getattr(long_plan, "fcw", False))
        _brk_roll = bool(CS.brakePressed) and float(CS.vEgo) >= STANDSTILL_V
        _gap_bad = _l_ok and _l_d < PROBE_H_MIN_GAP_M
        if (_fcw_now or _brk_roll or _gap_bad) and not self._probe_h_disabled:
          _why = "fcw" if _fcw_now else ("brake_roll" if _brk_roll else "gap_lt_3p5")
          self._probe_h_disabled = True
          self._probe_h_disable_why = _why
          cloudlog.event("butterStopProbeDisable", ep=int(self._probe_ep_id), why=_why,
                         vEgo=float(CS.vEgo), dRel=float(_l_d), u=float(output_accel))
        _keep_h = (not self._probe_h_disabled and self._butter_standstill_confirmed
                   and not soft_hold_active and bool(should_stop)
                   and not bool(CS.gasPressed) and not bool(CS.brakePressed)
                   and 0.0 <= float(t_since_plan) <= MAX_PLAN_AGE
                   and _l_ok and _l_tid == self._probe_h_lead_tid and _l_d >= PROBE_H_MIN_GAP_M)
        if not _keep_h:
          self._probe_h_active = False

      ramp_floor = self.stopping_accel
      if self._butter_ease_exit and not self._butter_standstill_confirmed:
        ramp_floor = min(self.stopping_accel, EASE_EXIT_ACCEL)
      # Restore the original one-way ramp. Do not unwind stronger braking.
      if output_accel > ramp_floor and not ease_roll_hold:
        output_accel = min(output_accel, 0.0)
        output_accel -= ramp_rate * DT_CTRL
      # Arm H: never weaker than the C55 command computed above.
      if self._probe_h_active and not ease_roll_hold:
        u_h = probe_h_step(u_hold_prev, self.stopping_accel)
        if u_h < output_accel - 1e-9:
          self._probe_h_used = True
          output_accel = u_h
      if self.butter_stop and not self._butter_standstill_confirmed and not self._butter_no_taper_stop:
        floor = None
        if butter_floor_value is not None:
          # The taper only limits braking while the car is still rolling.
          floor = butter_floor_value
          self._butter_rest_floor = butter_floor_value
        elif self._butter_rest_floor is not None and float(CS.vEgo) < STANDSTILL_V:
          # Below STANDSTILL_V the taper is ineligible; keep its last value until the hold is confirmed.
          floor = self._butter_rest_floor
        if floor is not None:
          # Rest ramp: near rest the floor eases down to the stop decel, so the ESC does not let go
          # on the taper's soft end; the one-way ramp above still limits how fast braking grows.
          if math.isfinite(self._butter_v_min):
            floor = min(floor, rest_ramp_floor(self._butter_v_min, self.stopping_accel))
          output_accel = max(output_accel, floor)
      if self.butter_stop and (self._butter_standstill_confirmed or self._butter_near_rest):
        # Creep guard: once the car was near rest, never let it creep toward the lead.
        if float(CS.vEgo) > CREEP_V and not bool(getattr(CS, "gasPressed", False)):
          self._butter_creep_latched = True
        if self._butter_creep_latched:
          output_accel = min(output_accel, CREEP_ACCEL)
          if not self._butter_creep_logged:
            cloudlog.event("butterStopCreepGuard", vEgo=float(CS.vEgo))
            self._butter_creep_logged = True
            if self._probe_arm == "H" and self._butter_standstill_confirmed and not self._probe_h_disabled:
              self._probe_h_disabled = True
              self._probe_h_disable_why = "post_c_creep"
              self._probe_h_active = False
              cloudlog.event("butterStopProbeDisable", ep=int(self._probe_ep_id), why="post_c_creep",
                             vEgo=float(CS.vEgo), u=float(output_accel))
      if self._probe_arm is not None and math.isfinite(float(output_accel)):
        self._probe_u_min = (float(output_accel) if not math.isfinite(self._probe_u_min)
                             else min(self._probe_u_min, float(output_accel)))
      self.reset()

    elif self.long_control_state == LongCtrlState.starting:
      output_accel = self.CP.startAccel
      self.reset()

    else:  # LongCtrlState.pid
      if self._final_t is not None:
        # The ButterStop final stop owns the command for the whole window: no coasting
        # relief, no butter floor and no depart guard inside it.
        self.coasting.reset()
        self._launch_from_rest, self._launch_shape = False, [0.0, 0.0]
        output_accel = self._final_window_accel(CS, long_plan, radarState)
        stop_u = None
        if self._stop_ctl is not None:
          stop_u = self._stop_law_accel(active, CS, long_plan, t_since_plan, radarState, output_accel)
        self.stop_law_last = stop_u is not None
        if stop_u is not None:
          # A running stop law goes on to rest; the probe table and its extras wait in case it lets go.
          output_accel = stop_u
          self._probe_weak_t = self._probe_extra = self._probe_low_extra = 0.0
        elif self._stop_release is not None:
          # The law has let go: move from its last command to the probe table's, no step either way.
          step = STOP_LAW_RELEASE_JERK * DT_CTRL
          if abs(output_accel - self._stop_release) <= step:
            self._stop_release = None
          else:
            output_accel = self._stop_release = self._stop_release + math.copysign(step, output_accel - self._stop_release)
        self.last_output_accel = np.clip(output_accel, accel_limits[0], accel_limits[1])
        if self._stop_ctl is not None:
          self._stop_ctl.commit(float(self.last_output_accel))
          if self.stop_law_last:
            self._stop_release = float(self.last_output_accel)
            j_target_now = self._stop_ctl.jerk(j_target_now)
        return self.last_output_accel, a_target_ff, j_target_now
      target = getattr(long_plan, 'cruiseCoastingTarget', 0.0)
      percent = getattr(long_plan, 'cruiseCoastingPercent', 0)
      relief = 0.0
      if (target > 0.0 and percent > 0 and self.CP.openpilotLongitudinalControl and
          0.0 <= t_since_plan <= MAX_PLAN_AGE and
          long_plan.longitudinalPlanSource == 'cruise' and not long_plan.fcw and not should_stop and
          not CS.brakePressed and not CS.gasPressed and not CS.carrotCruise and
          abs(long_plan.cruiseTarget - CS.vCruise) < 0.001 and
          not CS.cruiseState.standstill and no_coasting_lead(radarState) and
          math.isfinite(CS.aEgo) and math.isfinite(a_target_ff) and math.isfinite(v_target_now) and
          accel_limits[1] >= 0.0):
        relief = coasting_relief(CS.vEgo, target, percent)
      if relief == 0.0:
        self.coasting.reset()
      if self.use_accel_pid:
        error = a_target_ff - CS.aEgo
      else:
        error = v_target_now - CS.vEgo
      previous_integral = self.pid.i
      output_accel = self.pid.update(error, speed=CS.vEgo, feedforward=a_target_ff)
      if relief > 0.0 and output_accel < 0.0:
        # Preserve the ordinary PID exactly for positive commands and at 0%.
        # Do not integrate a speed error whose braking output we are suppressing.
        self.pid.i = previous_integral
        output_accel = self.pid.update(error, speed=CS.vEgo, feedforward=a_target_ff, freeze_integrator=True)
        output_accel = self.coasting.apply(output_accel, relief, DT_CTRL)
      else:
        self.coasting.reset()
      stop_u = None
      if self._stop_ctl is not None:
        stop_u = self._stop_law_accel(active, CS, long_plan, t_since_plan, radarState, output_accel)
      self.stop_law_last = stop_u is not None
      self._roll_catch = self._stop_ctl.catch if stop_u is not None and self._early_req_capable else None
      self._butter_lost_n = int(round(self._stop_ctl.t_lost / DT_CTRL)) if stop_u is not None else 0   # goes on in stopping
      self._stop_law_eased = (stop_u is not None and self._stop_ctl.ease_armed
                              and self._stop_ctl.ease_acted and not self._stop_ctl.ease_aborted)
      if stop_u is not None:
        # The stop law owns the command: no taper floor, no firm finish. Do not integrate the speed
        # error it overrides.
        self.pid.i = previous_integral
        output_accel = stop_u
        self._firm_cap = None
        self._firm_lock_phase = None
        self._firm_settle_t = 0.0
        self._firm_eased = False
        self._stop_release = float(np.clip(stop_u, accel_limits[0], accel_limits[1]))
        self._stop_go_cap = None
        self._butter_floor_prev = None
      if stop_u is None and butter_floor_value is not None and output_accel < butter_floor_value:
        # ButterStop taper: only remove braking above the floor, never add any.
        # Freeze the integrator while limited, like the coasting relief.
        self.pid.i = previous_integral
        output_accel = self.pid.update(error, speed=CS.vEgo, feedforward=a_target_ff, freeze_integrator=True)
        output_accel = min(0.0, max(output_accel, butter_floor_value))
      self.firm_band_last = 0
      # Off-identity: with the param off and no cap in flight the block is not
      # entered at all, so it cannot even read CS. The _firm_cap half keeps the
      # soft release alive when the param is switched off mid-stop.
      if stop_u is None and (self.firm_a > 0.0 or self._firm_cap is not None):
        hard_exit = bool(CS.gasPressed) or bool(CS.brakePressed) or bool(CS.cruiseState.standstill)
        # getattr, not attribute access: several callers hand update() a partial plan
        # (no .speeds) and a bare read raises on every tick before the gate is even
        # entered. An absent plan is "no plan", which the gate rejects.
        plan_speeds = getattr(long_plan, "speeds", ())
        gate_args = (self.firm_a, float(CS.vEgo), float(a_target_ff), plan_speeds, t_since_plan,
                     bool(CS.gasPressed), bool(CS.brakePressed), bool(CS.cruiseState.standstill))
        gate = firm_gate(*gate_args)
        # Keep an active firm cap latched near rest while the plan is still stopping, so a slight
        # aTarget taper above FIRM_ATGT (-0.30) right before stopping cannot soft-release the brake.
        if (not gate and self._firm_cap is not None and not hard_exit
            and 0.0 <= t_since_plan <= MAX_PLAN_AGE and len(plan_speeds) > 0
            and math.isfinite(float(CS.vEgo)) and FIRM_V_LO <= float(CS.vEgo) <= FIRM_V_HI
            and math.isfinite(float(a_target_ff)) and float(a_target_ff) < 0.0
            and math.isfinite(float(plan_speeds[-1])) and float(plan_speeds[-1]) < FIRM_VPLAN_END
            and bool(should_stop)):
          gate = True
        ease_gate = (not gate) and firm_ease_gate(*gate_args)
        was_capped = self._firm_cap is not None
        ease_ok = False
        if gate or ease_gate:
          # A missing lead object counts as a lead: never ease without proof there is none.
          lead_one = getattr(radarState, "leadOne", None) if radarState is not None else None
          no_lead = lead_one is not None and not bool(getattr(lead_one, "status", True))
          ease_ok = (no_lead and not bool(getattr(long_plan, "fcw", False))
                     and float(a_target_ff) >= FIRM_TRACK_ATGT)
        owned = gate and ease_ok
        if owned:
          if self._firm_lock_phase is None:
            soft = min(float(self.last_output_accel), 0.0) > -FIRM_TRACK_MIN
            self._firm_lock_phase = FIRM_LOCK_RAMP if (soft and not self._firm_eased) else FIRM_LOCK_TRIM
            self._firm_settle_t = 0.0
          self._firm_cap, self._firm_lock_phase, self._firm_settle_t = firm_lock_step(
            self._firm_lock_phase, self._firm_settle_t, self.last_output_accel, self.firm_a, float(CS.aEgo))
        elif gate:
          self._firm_lock_phase = None
          self._firm_settle_t = 0.0
          self._firm_cap = firm_track_step(self._firm_cap, self.last_output_accel, self.firm_a,
                                           float(CS.aEgo), False)
        else:
          self._firm_lock_phase = None
          self._firm_settle_t = 0.0
          if hard_exit:
            self._firm_eased = False
          self._firm_cap = firm_cap_step(self._firm_cap, self.last_output_accel, self.firm_a, gate, hard_exit)
        if gate and not was_capped and not self._firm_logged:
          cloudlog.event("butterStopFirm", vEgo=float(CS.vEgo), aTarget=float(a_target_ff), firmA=self.firm_a,
                         ease=bool(ease_ok), eased=bool(self._firm_eased))
          self._firm_logged = True
        if float(CS.vEgo) > FIRM_EASE_V_HI + 1.0:
          self._firm_logged = False
          self._firm_ease_logged = False
          self._firm_eased = False
          self._firm_lock_phase = None
        if self._firm_cap is not None and (owned or output_accel > self._firm_cap):
          # Do not integrate the speed error the cap is overriding.
          self.pid.i = previous_integral
          output_accel = self._firm_cap
          self._butter_floor_prev = None
          if owned:
            self.firm_band_last = 2
        elif ease_gate and ease_ok:
          # Ease-only band: a pid command harder than the tracker is eased toward it, but never
          # above -FIRM_EASE_MIN so Palisade's brake response stays firm above the ESC no-rebuild cliff.
          ease_cap = min(firm_track_step(None, self.last_output_accel, self.firm_a, float(CS.aEgo), True),
                         -FIRM_EASE_MIN)
          if ease_cap > output_accel:
            if not self._firm_ease_logged:
              cloudlog.event("butterStopFirmEase", vEgo=float(CS.vEgo), aTarget=float(a_target_ff),
                             pid=float(output_accel), cap=float(ease_cap))
              self._firm_ease_logged = True
            self.pid.i = previous_integral
            output_accel = ease_cap
            self._butter_floor_prev = None
            self._firm_eased = True
            self.firm_band_last = 1
      if stop_u is None and self._stop_release is not None:
        # Soft hand-back after the law lets go: relax faster when the plan wants to accelerate
        # (a_target_ff > 0.05) so we do not brake to a dead stop behind a departing lead; a harder
        # ordinary command passes at once; pedals or cruise standstill end it at once.
        plan_wants_go = math.isfinite(float(a_target_ff)) and float(a_target_ff) > 0.05
        rel_jerk = STOP_LAW_RELEASE_GO_JERK if plan_wants_go else STOP_LAW_RELEASE_JERK
        self._stop_release = min(0.0, self._stop_release + rel_jerk * DT_CTRL)
        release_exit = bool(CS.gasPressed) or bool(CS.brakePressed) or bool(CS.cruiseState.standstill)
        if release_exit or output_accel <= self._stop_release:
          self._stop_release = None
        else:
          # The ramp owns this tick even at its 0.0 endpoint: handing the ordinary command control
          # there lets one tick step past STOP_LAW_RELEASE_JERK. It is released one tick later,
          # and if the plan is accelerating, _stop_go_cap slews positive accel smoothly from 0.0.
          self.pid.i = previous_integral
          output_accel = self._stop_release
          self._butter_floor_prev = None
          if self._stop_release >= 0.0:
            self._stop_release = None
            if plan_wants_go:
              self._stop_go_cap = 0.0
      elif stop_u is None and self._stop_go_cap is not None:
        go_exit = bool(CS.gasPressed) or bool(CS.brakePressed) or bool(CS.cruiseState.standstill)
        self._stop_go_cap += STOP_LAW_GO_JERK * DT_CTRL
        if go_exit or output_accel <= self._stop_go_cap:
          self._stop_go_cap = None
        else:
          self.pid.i = previous_integral
          output_accel = self._stop_go_cap
          self._butter_floor_prev = None
      guarded = self._depart_guard(output_accel, a_target_ff, should_stop, CS, radarState, long_plan, t_since_plan)
      if guarded > output_accel:
        # Do not integrate the speed error the guard is overriding.
        self.pid.i = previous_integral
        output_accel = guarded

      if self._launch_boost_car:
        if CS.vEgo < DEPART_START_V:
          self._launch_from_rest = True
        elif CS.vEgo > LAUNCH_BOOST_FADE_V[1]:
          self._launch_from_rest = False
        if not self._launch_from_rest or self._stop_release is not None or self._stop_go_cap is not None:
          self._launch_boost = 0.0                # the ramps after a stop limit the jerk, nothing goes on top of them
        else:
          self._launch_boost = launch_boost_weight(CS.vEgo, getattr(CS, "steeringAngleDeg", 0.0),
                                                   getattr(radarState, "leadOne", None), self._launch_boost)
        output_accel += self._launch_boost * float(np.clip(LAUNCH_BOOST_GAIN * (output_accel - LAUNCH_BOOST_FREE_ACCEL), 0.0, LAUNCH_BOOST_MAX))
        output_accel = min(output_accel, float(np.interp(CS.vEgo, LAUNCH_LIMIT_V, LAUNCH_LIMIT_ACCEL)))
      elif self._launch_shape_car:
        if CS.vEgo < DEPART_START_V:
          self._launch_from_rest = True
        elif CS.vEgo > LAUNCH_SHAPE_V[-1] or a_target_ff < 0.0:
          self._launch_from_rest = False          # speeding up again while rolling is not a start
        if not self._launch_from_rest or self._stop_release is not None or self._stop_go_cap is not None:
          self._launch_shape = [0.0, 0.0]         # the ramps after a stop limit the jerk, nothing goes on top of them
        else:
          self._launch_shape = [launch_shape_weight(CS.vEgo, getattr(CS, "steeringAngleDeg", 0.0), getattr(radarState, "leadOne", None),
                                                    a_target_ff, more, self._launch_shape[more]) for more in (0, 1)]
          extra = float(np.interp(CS.vEgo, LAUNCH_SHAPE_V, LAUNCH_SHAPE_ACCEL))
          extra = min(extra * self._launch_shape[extra > 0.0], max(output_accel, 0.0))    # adds nothing to braking
          output_accel = max(output_accel + extra, min(output_accel, LAUNCH_SHAPE_MIN))

    if self.long_control_state != LongCtrlState.pid:
      self._launch_boost = 0.0
      self._launch_shape = [0.0, 0.0]
      self._launch_from_rest = False
      self._firm_cap = None
      self._stop_release = None
      self._stop_go_cap = None
      self.stop_law_last = False
      self._stop_law_eased = False
      self._firm_lock_phase = None
      self._firm_eased = False
      self.firm_band_last = 0
    self.last_output_accel = np.clip(output_accel, accel_limits[0], accel_limits[1])
    if self._stop_ctl is not None:
      self._stop_ctl.commit(float(self.last_output_accel))
      if self.stop_law_last:
        j_target_now = self._stop_ctl.jerk(j_target_now)
    return self.last_output_accel, a_target_ff, j_target_now
