"""W-PRB1: Arm H post-confirm hold probe (Palisade StopLaw direct hand-off).

T1 algebra, T2 C55 identity (FORCE_A and arm A), T3 pre-C prefix identity, T4 entry and in-stop
guards, T5 launch-hang self-guard, T6 go-injection identity, T7 cloudlog events and arm parity,
T8 expiry.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.tests.test_butter_stop import make_control, stopping_inputs
from openpilot.selfdrive.controls.lib import longcontrol as lc
from openpilot.selfdrive.controls.lib.butter_stop import CREEP_ACCEL, STANDSTILL_T
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from opendbc.car.hyundai.values import CAR as HYUNDAI_CAR

ACCEL_LIMITS = (-3.5, 2.0)
T_PLAN = 0.05
C_TICK = int(round(STANDSTILL_T / lc.DT_CTRL))   # standstill ticks that confirm the hold (20)
# Documented sentinels: nan when the lead is missing / the stop was never confirmed.
_FLOAT_SENTINELS = ("dRel", "vLead", "uAtC", "uMin")


class EventRecorder:
  def __init__(self):
    self.events = []

  def event(self, name, **kwargs):
    self.events.append((name, dict(kwargs)))

  def names(self):
    return [n for n, _ in self.events]

  def of(self, name):
    return [e for n, e in self.events if n == name]


def install_recorder(monkeypatch):
  rec = EventRecorder()
  monkeypatch.setattr(lc, "cloudlog", rec)
  return rec


def palisade_control(monkeypatch, values=None):
  """make_control's Hyundai CP with the Palisade fingerprint, StopLaw enabled (and Init logged)."""
  control, params = make_control(monkeypatch, values=values)
  control.CP.carFingerprint = HYUNDAI_CAR.HYUNDAI_PALISADE
  control._stop_law_car = True
  control._refresh_butter_stop()
  assert control.stop_law and control._stop_ctl is not None
  return control, params


def probe_lead(d_rel=4.5, v_lead=0.0, tid=7, status=True, radar=True):
  return SimpleNamespace(status=status, radar=radar, radarTrackId=tid, dRel=d_rel, vLead=v_lead, aLeadK=0.0)


def probe_inputs(*, v_ego=0.0, standstill=True, a_ego=-0.5, gas=False, brake=False, should_stop=True,
                 fcw=False, a_target=-1.0, v_target=0.0, lead=None, cruise_standstill=False):
  cs, plan, radar = stopping_inputs(v_ego=v_ego, standstill=standstill)
  cs.aEgo = a_ego
  cs.gasPressed = gas
  cs.brakePressed = brake
  cs.cruiseState.standstill = cruise_standstill
  plan.shouldStop = should_stop
  plan.fcw = fcw
  plan.aTarget = a_target
  plan.vTargetNow = v_target
  radar.leadOne = probe_lead() if lead is None else lead
  return cs, plan, radar


def step(control, inputs, t_plan=T_PLAN):
  cs, plan, radar = inputs
  accel, _, _ = control.update(True, cs, plan, ACCEL_LIMITS, t_plan, radar)
  return float(accel)


def tick(control, t_plan=T_PLAN, **kw):
  return step(control, probe_inputs(**kw), t_plan)


def enter_direct_handoff(control, v=0.5, lead=None, expect_arm=None):
  """T0: one tick before a direct StopLaw -> stopping hand-off.

  The pid -> stopping gate is a_ego > stopping_accel (the car answers weaker than the stopping
  floor); a_ego = -0.2 clears every StoppingAccel menu value.
  """
  control.long_control_state = LongCtrlState.pid
  control.stop_law_last = True
  control._stop_law_eased = False
  accel = tick(control, v_ego=v, standstill=False, a_ego=-0.2, lead=lead)
  assert control.long_control_state == LongCtrlState.stopping
  if expect_arm is None:
    expect_arm = lc.probe_h_enabled() and not control._probe_h_disabled
  if expect_arm:
    assert control._probe_arm in ("A", "H")
  else:
    assert control._probe_arm is None
  return accel


# ---------------------------------------------------------------------------
# T1 algebra
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("floor", [-50, -56, -70, -85, -100])
@pytest.mark.parametrize("u_start", [-0.40, -0.49, -0.50, -0.55, -0.56, -0.845, -0.85, -1.20])
def test_t1_algebra(monkeypatch, floor, u_start):
  install_recorder(monkeypatch)
  stopping_accel = floor * 0.01
  runs = {}
  for mode in (2, 0):
    monkeypatch.setattr(lc, "PROBE_H_MODE", mode)
    control, _ = palisade_control(monkeypatch, {"StoppingAccel": floor})
    assert control.stopping_accel == pytest.approx(stopping_accel)
    enter_direct_handoff(control, v=0.5)
    crossed_c = False
    for _ in range(4 * C_TICK):
      tick(control, v_ego=0.0, standstill=True)
      if control._butter_standstill_confirmed:
        crossed_c = True
        break
    assert crossed_c, "direct hand-off never confirmed"
    if mode == 2:
      assert control._probe_h_active
    control.last_output_accel = u_start
    runs[mode] = [tick(control, v_ego=0.0, standstill=True) for _ in range(200)]
  u_h = np.asarray(runs[2])
  u_0 = np.asarray(runs[0])
  lower = min(stopping_accel - 0.020, lc.PROBE_H_TARGET_U, u_start)
  prev = u_start
  for t in range(200):
    assert u_h[t] <= u_0[t] + 1e-12, (t, u_h[t], u_0[t])
    assert abs(u_h[t] - prev) <= 0.020 + 1e-9, (t, u_h[t], prev)
    assert u_h[t] >= lower - 1e-9, (t, u_h[t], lower)
    prev = u_h[t]
  target = min(stopping_accel, lc.PROBE_H_TARGET_U)
  assert abs(u_h[-1] - min(u_0[-1], target)) <= 1e-9, (u_h[-1], u_0[-1], target)
  settled = 0
  prev = u_start
  for t in range(200):
    if abs(u_h[t] - prev) > 1e-12:
      settled = t + 1
    prev = u_h[t]
  print(f"T1 floor={stopping_accel:+.2f} u_start={u_start:+.3f} u0_end={u_0[-1]:+.4f} "
        f"uH_end={u_h[-1]:+.4f} settle={settled}")


# ---------------------------------------------------------------------------
# T2 identity / T3 prefix
# ---------------------------------------------------------------------------

_SCENARIOS = ("law_stop", "no_law", "gas_override")


def _run_scenario(monkeypatch, mode, phase, name):
  monkeypatch.setattr(lc, "PROBE_H_MODE", mode)
  monkeypatch.setattr(lc, "PROBE_H_PHASE_OVERRIDE", phase)
  install_recorder(monkeypatch)
  control, _ = palisade_control(monkeypatch)
  outs = []
  if name == "law_stop":
    outs.append(enter_direct_handoff(control, v=0.5))
    for i in range(1, 600):
      v = 0.2 if i < 100 else 0.0
      outs.append(tick(control, v_ego=v, standstill=(i >= 100)))
  elif name == "no_law":
    control.long_control_state = LongCtrlState.pid
    control.stop_law_last = False
    control._stop_law_eased = False
    outs.append(tick(control, v_ego=0.5, standstill=False, a_ego=-0.2))
    assert control.long_control_state == LongCtrlState.stopping
    for i in range(1, 600):
      v = 0.2 if i < 100 else 0.0
      outs.append(tick(control, v_ego=v, standstill=(i >= 100)))
  elif name == "gas_override":
    outs.append(enter_direct_handoff(control, v=0.5))
    for i in range(1, 600):
      outs.append(tick(control, v_ego=0.0, standstill=True, gas=(200 <= i < 250)))
  else:
    raise AssertionError(name)
  return np.asarray(outs), control


@pytest.mark.parametrize("name", _SCENARIOS)
def test_t2_identity(monkeypatch, name):
  out_0, ctl_0 = _run_scenario(monkeypatch, 0, None, name)
  out_3, ctl_3 = _run_scenario(monkeypatch, 3, None, name)
  out_1, ctl_1 = _run_scenario(monkeypatch, 1, 1, name)
  assert len(out_0) == 600
  assert np.array_equal(out_3, out_0), (name, "FORCE_A differs from MODE 0")
  assert np.array_equal(out_1, out_0), (name, "arm A differs from MODE 0")
  if name == "law_stop":
    assert ctl_1._probe_arm == "A"
    assert ctl_3._probe_arm == "A"
  if name == "no_law":
    assert ctl_0._probe_arm is None and ctl_1._probe_arm is None and ctl_3._probe_arm is None


def test_t3_prefix(monkeypatch):
  install_recorder(monkeypatch)
  results = {}
  for mode in (2, 0):
    monkeypatch.setattr(lc, "PROBE_H_MODE", mode)
    control, _ = palisade_control(monkeypatch)
    outs = [enter_direct_handoff(control, v=0.5)]
    confirmed_at = None
    for i in range(1, 400):
      v = 0.2 if i < 100 else 0.0
      outs.append(tick(control, v_ego=v, standstill=(i >= 100)))
      if confirmed_at is None and control._butter_standstill_confirmed:
        confirmed_at = len(outs) - 1
    results[mode] = (np.asarray(outs), confirmed_at)
  out_h, c_h = results[2]
  out_0, c_0 = results[0]
  assert c_h is not None and c_0 == c_h
  # Bit-identical through C-1; at C the bookkeeping confirms the hold before the output branch,
  # so C55 switches to the confirmed ramp there and H may already be stronger (but never weaker).
  assert np.array_equal(out_h[:c_h], out_0[:c_h])
  assert np.all(out_h[c_h:] <= out_0[c_h:] + 1e-12)
  assert out_h[c_h] < out_0[c_h]   # this law stop sits below the floor before C: H starts at C


# ---------------------------------------------------------------------------
# T4 guards
# ---------------------------------------------------------------------------

_C_NOT_ARMED_CASES = ("dRel_3p4999", "vLead_0p50", "tid_changes", "radar_false", "status_false",
                      "fcw", "shouldStop_false", "t_since_plan_0p6")


def _not_armed_tick(i, case):
  kw = dict(v_ego=0.0, standstill=True)
  t_plan = T_PLAN
  if case == "dRel_3p4999":
    kw["lead"] = probe_lead(d_rel=3.4999)
  elif case == "vLead_0p50":
    kw["lead"] = probe_lead(v_lead=0.50)
  elif case == "tid_changes":
    kw["lead"] = probe_lead(tid=7 if i < C_TICK // 2 else 8)
  elif case == "radar_false":
    kw["lead"] = probe_lead(radar=False)
  elif case == "status_false":
    kw["lead"] = probe_lead(status=False)
  elif case == "fcw":
    kw["fcw"] = True
  elif case == "shouldStop_false":
    # cruise standstill keeps the stopping state while the plan stops asking for a stop
    kw["should_stop"] = False
    kw["cruise_standstill"] = True
  elif case == "t_since_plan_0p6":
    t_plan = 0.6
  else:
    raise AssertionError(case)
  return t_plan, kw


def _run_not_armed_at_c(monkeypatch, mode, case):
  monkeypatch.setattr(lc, "PROBE_H_MODE", mode)
  install_recorder(monkeypatch)
  control, _ = palisade_control(monkeypatch)
  outs = [enter_direct_handoff(control, v=0.5)]
  crossed = False
  for i in range(4 * C_TICK):
    t_plan, kw = _not_armed_tick(i, case)
    outs.append(tick(control, t_plan=t_plan, **kw))
    if control._butter_standstill_confirmed:
      crossed = True
      break
  return control, np.asarray(outs), crossed


@pytest.mark.parametrize("case", _C_NOT_ARMED_CASES)
def test_t4_not_armed_at_c(monkeypatch, case):
  ctl_h, out_h, crossed_h = _run_not_armed_at_c(monkeypatch, 2, case)
  ctl_0, out_0, crossed_0 = _run_not_armed_at_c(monkeypatch, 0, case)
  assert crossed_h and crossed_0
  assert ctl_h._probe_arm == "H"
  assert not ctl_h._probe_h_active
  assert ctl_h.long_control_state == LongCtrlState.stopping
  assert np.array_equal(out_h, out_0), (case, "arm H output differs from MODE 0 before arming")


_GUARD_CASES = ("gap_3p4999", "post_c_creep", "fcw", "brake_roll", "lead_lost")


def _guard_break_args(case):
  if case == "gap_3p4999":
    return dict(v_ego=0.0, standstill=True, lead=probe_lead(d_rel=3.4999))
  if case == "post_c_creep":
    return dict(v_ego=0.16, standstill=False)
  if case == "fcw":
    return dict(v_ego=0.0, standstill=True, fcw=True)
  if case == "brake_roll":
    return dict(v_ego=0.06, standstill=False, brake=True)
  if case == "lead_lost":
    return dict(v_ego=0.0, standstill=True, lead=probe_lead(status=False))
  raise AssertionError(case)


def _run_guard_script(monkeypatch, mode, case):
  monkeypatch.setattr(lc, "PROBE_H_MODE", mode)
  rec = install_recorder(monkeypatch)
  control, _ = palisade_control(monkeypatch)
  outs = [enter_direct_handoff(control, v=0.5)]
  for _ in range(C_TICK + 30):
    outs.append(tick(control, v_ego=0.0, standstill=True))
  r = {
    "pre_c": bool(control._butter_standstill_confirmed),
    "h_active_before": bool(control._probe_h_active),
    "h_used_before": bool(control._probe_h_used),
    "prev": outs[-1],
  }
  rec_mark = len(rec.events)
  g_in = _guard_break_args(case)
  r["guard_out"] = tick(control, **g_in)
  r["state_after"] = control.long_control_state
  r["active_after"] = bool(control._probe_h_active)
  r["disabled_after"] = bool(control._probe_h_disabled)
  r["why_after"] = control._probe_h_disable_why
  r["post"] = []
  r["post_active"] = []
  r["post_states"] = []
  for _ in range(5):
    r["post"].append(tick(control, **g_in))
    r["post_active"].append(bool(control._probe_h_active))
    r["post_states"].append(control.long_control_state)
  # exit to pid, then the next T0 hand-off
  tail = [tick(control, v_ego=0.0, standstill=False, should_stop=False, a_target=0.0, v_target=0.0,
               lead=probe_lead())]
  r["exit_state"] = control.long_control_state
  tail.append(enter_direct_handoff(control, v=0.5))
  for _ in range(5):
    tail.append(tick(control, v_ego=0.0, standstill=True))
  r["tail_outs"] = np.asarray(tail)
  r["rehandoff_arm"] = control._probe_arm
  r["events_from_latch"] = [(n, e) for n, e in rec.events[rec_mark:]]
  return r


@pytest.mark.parametrize("case", _GUARD_CASES)
def test_t4_guards_while_active(monkeypatch, case):
  h = _run_guard_script(monkeypatch, 2, case)
  z = _run_guard_script(monkeypatch, 0, case)
  assert h["pre_c"] and h["h_active_before"] and h["h_used_before"]
  assert not h["active_after"]
  assert all(not a for a in h["post_active"])
  # never a release while the state stays stopping, and never weaker than MODE 0
  assert h["guard_out"] <= h["prev"] + 1e-12
  assert h["guard_out"] <= z["guard_out"] + 1e-12
  prev = h["guard_out"]
  for a, za, st in zip(h["post"], z["post"], h["post_states"], strict=True):
    assert st == LongCtrlState.stopping
    assert a <= prev + 1e-12
    assert a <= za + 1e-12
    prev = a
  disable_from_latch = [e for n, e in h["events_from_latch"] if n == "butterStopProbeDisable"]
  latched = h["disabled_after"]
  if case == "gap_3p4999":
    assert latched and h["why_after"] == "gap_lt_3p5"
    assert [e["why"] for e in disable_from_latch] == ["gap_lt_3p5"]
  elif case == "post_c_creep":
    assert latched and h["why_after"] == "post_c_creep"
    assert [e["why"] for e in disable_from_latch] == ["post_c_creep"]
    assert h["guard_out"] <= CREEP_ACCEL + 1e-12
  elif case == "fcw":
    if h["state_after"] == LongCtrlState.stopping:
      assert latched and h["why_after"] == "fcw"
      assert [e["why"] for e in disable_from_latch] == ["fcw"]
    else:
      assert any(n == "butterStopProbeEnd" for n, _ in h["events_from_latch"])
      latched = False
  elif case == "brake_roll":
    if h["state_after"] == LongCtrlState.stopping:
      assert latched and h["why_after"] == "brake_roll"
      assert [e["why"] for e in disable_from_latch] == ["brake_roll"]
    else:
      assert any(n == "butterStopProbeEnd" for n, _ in h["events_from_latch"])
      latched = False
  elif case == "lead_lost":
    assert not latched
    assert not disable_from_latch
  if latched:
    # after any latch the next T0 hand-off assigns nothing and runs MODE 0
    assert h["rehandoff_arm"] is None
    assert not [n for n, _ in h["events_from_latch"] if n == "butterStopProbeAssign"]
    assert h["exit_state"] == LongCtrlState.pid
    assert np.array_equal(h["tail_outs"], z["tail_outs"])


# ---------------------------------------------------------------------------
# T5 launch hang
# ---------------------------------------------------------------------------

def _run_launch_case(monkeypatch, *, v_after_240):
  monkeypatch.setattr(lc, "PROBE_H_MODE", 2)
  rec = install_recorder(monkeypatch)
  control, _ = palisade_control(monkeypatch)
  enter_direct_handoff(control, v=0.5)
  for _ in range(C_TICK + 30):
    tick(control, v_ego=0.0, standstill=True)
  assert control._probe_h_active and control._probe_h_used
  exit_out = tick(control, v_ego=0.10, standstill=False, should_stop=False, a_target=0.5, v_target=0.5)
  assert control.long_control_state == LongCtrlState.pid
  assert control._probe_hang_armed
  outs = [exit_out]
  for i in range(260):
    v = 0.10 if (v_after_240 is None or i < 240) else v_after_240
    outs.append(tick(control, v_ego=v, standstill=False, should_stop=False, a_target=0.5, v_target=0.5))
  return control, rec, np.asarray(outs)


def test_t5_launch_hang_trips(monkeypatch):
  control, rec, _ = _run_launch_case(monkeypatch, v_after_240=None)
  dis = rec.of("butterStopProbeDisable")
  assert [e["why"] for e in dis] == ["launch_hang"]
  assert control._probe_h_disabled and control._probe_h_disable_why == "launch_hang"
  assert not control._probe_hang_armed


def test_t5_launch_hang_resets_at_threshold(monkeypatch):
  control, rec, _ = _run_launch_case(monkeypatch, v_after_240=0.15)
  assert not rec.of("butterStopProbeDisable")
  assert not control._probe_h_disabled
  assert not control._probe_hang_armed


# ---------------------------------------------------------------------------
# T6 go-injection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("delay_s", [0.00, 0.10, 0.35, 1.00, 5.00])
def test_t6_go_injection(monkeypatch, delay_s):
  n_hold = int(round(delay_s / lc.DT_CTRL))
  inject_at = (C_TICK - 1) + n_hold
  res = {}
  for mode in (2, 0):
    monkeypatch.setattr(lc, "PROBE_H_MODE", mode)
    install_recorder(monkeypatch)
    control, _ = palisade_control(monkeypatch)
    outs = [enter_direct_handoff(control, v=0.5)]
    states = [int(control.long_control_state)]
    inject_index = None
    for i in range(inject_at + 1 + 300):
      if i < inject_at:
        cs, plan, radar = probe_inputs(v_ego=0.0, standstill=True)
      else:
        cs, plan, radar = probe_inputs(v_ego=0.0, standstill=True, should_stop=False, a_target=0.5,
                                       v_target=0.5, lead=probe_lead(v_lead=1.0))
      a = step(control, (cs, plan, radar))
      outs.append(a)
      states.append(int(control.long_control_state))
      if i == inject_at:
        inject_index = len(outs) - 1
    res[mode] = (np.asarray(outs), np.asarray(states), inject_index)
  out_h, st_h, idx = res[2]
  out_0, st_0, idx0 = res[0]
  assert idx == idx0
  assert st_h[idx - 1] == int(LongCtrlState.stopping) and st_0[idx - 1] == int(LongCtrlState.stopping)
  assert st_h[idx] == int(LongCtrlState.pid) and st_0[idx] == int(LongCtrlState.pid)
  assert np.array_equal(st_h, st_0)
  diff = np.flatnonzero(out_h[idx:] != out_0[idx:])
  assert diff.size == 0, f"go delay {delay_s}: first differing tick after injection: {int(diff[0])} (path pid)"
  print(f"T6 delay={delay_s:.2f} inject_tick={idx} stopping->pid identical, 300 post ticks identical")


# ---------------------------------------------------------------------------
# T7 events
# ---------------------------------------------------------------------------

def _assert_probe_fields(ev, name):
  assert isinstance(ev["ep"], int) and ev["ep"] >= 1, (name, ev)
  assert ev["arm"] in ("A", "H"), (name, ev)
  for k, v in ev.items():
    if isinstance(v, bool):
      continue
    if isinstance(v, float):
      if not math.isfinite(v):
        assert k in _FLOAT_SENTINELS, (name, k, v)
    elif isinstance(v, (int, np.integer)):
      assert math.isfinite(float(v)), (name, k, v)
  if name == "butterStopProbeEnd":
    assert ev["exitWhy"] in ("inactive", "brake", "gas", "go", "state"), ev


def _probe_stop_cycle(control, n_standstill=25):
  enter_direct_handoff(control, v=0.5)
  for _ in range(n_standstill):
    tick(control, v_ego=0.0, standstill=True)
  assert control._butter_standstill_confirmed
  tick(control, v_ego=0.0, standstill=False, should_stop=False, a_target=0.0, v_target=0.0)
  assert control.long_control_state == LongCtrlState.pid


@pytest.mark.parametrize("phase, expected", [(0, ["H", "A", "H", "A"]), (1, ["A", "H", "A", "H"])])
def test_t7_events(monkeypatch, phase, expected):
  monkeypatch.setattr(lc, "PROBE_H_MODE", 1)
  monkeypatch.setattr(lc, "PROBE_H_PHASE_OVERRIDE", phase)
  rec = install_recorder(monkeypatch)
  control, _ = palisade_control(monkeypatch)
  assert rec.names().count("butterStopProbeInit") == 1
  for _ in range(4):
    _probe_stop_cycle(control)
  assert control._probe_ep == 4
  assigns = rec.of("butterStopProbeAssign")
  confirms = rec.of("butterStopProbeConfirm")
  ends = rec.of("butterStopProbeEnd")
  assert [e["arm"] for e in assigns] == expected
  assert [e["ep"] for e in assigns] == [1, 2, 3, 4]
  assert [e["arm"] for e in confirms] == expected
  assert [e["ep"] for e in confirms] == [1, 2, 3, 4]
  assert [e["arm"] for e in ends] == expected
  assert [e["ep"] for e in ends] == [1, 2, 3, 4]
  assert rec.names().count("butterStopProbeInit") == 1
  for name in ("butterStopProbeAssign", "butterStopProbeConfirm", "butterStopProbeEnd"):
    assert len(rec.of(name)) == 4
    for e in rec.of(name):
      _assert_probe_fields(e, name)
  for e in confirms:
    assert e["elig"] is True
    assert e["hActive"] == (e["arm"] == "H")


def test_t7_no_law_no_assign(monkeypatch):
  monkeypatch.setattr(lc, "PROBE_H_MODE", 1)
  monkeypatch.setattr(lc, "PROBE_H_PHASE_OVERRIDE", 0)
  rec = install_recorder(monkeypatch)
  control, _ = palisade_control(monkeypatch)
  control.long_control_state = LongCtrlState.pid
  control.stop_law_last = False
  control._stop_law_eased = False
  tick(control, v_ego=0.5, standstill=False, a_ego=-0.2)
  assert control.long_control_state == LongCtrlState.stopping
  for _ in range(25):
    tick(control, v_ego=0.0, standstill=True)
  assert control._butter_standstill_confirmed
  assert control._probe_arm is None
  assert not rec.of("butterStopProbeAssign")
  tick(control, v_ego=0.0, standstill=False, should_stop=False, a_target=0.0, v_target=0.0)
  assert control.long_control_state == LongCtrlState.pid
  assert not rec.of("butterStopProbeEnd")


# ---------------------------------------------------------------------------
# T8 expiry
# ---------------------------------------------------------------------------

def _run_four_stops(monkeypatch, mode):
  monkeypatch.setattr(lc, "PROBE_H_MODE", mode)
  rec = install_recorder(monkeypatch)
  control, _ = palisade_control(monkeypatch)
  outs = []
  for _ in range(4):
    outs.append(enter_direct_handoff(control, v=0.5))
    for _ in range(25):
      outs.append(tick(control, v_ego=0.0, standstill=True))
    outs.append(tick(control, v_ego=0.0, standstill=False, should_stop=False, a_target=0.0, v_target=0.0))
  return control, rec, np.asarray(outs)


def test_t8_expiry(monkeypatch):
  monkeypatch.setattr(lc, "PROBE_H_PHASE_OVERRIDE", 0)
  monkeypatch.setattr(lc.time, "time", lambda: float(lc.PROBE_H_EXPIRY_UTC) + 1.0)
  ctl_h, rec_h, out_h = _run_four_stops(monkeypatch, 1)
  assert [n for n in rec_h.names() if n.startswith("butterStopProbe")] == []
  assert ctl_h._probe_ep == 0
  _ctl_0, _rec_0, out_0 = _run_four_stops(monkeypatch, 0)
  assert np.array_equal(out_h, out_0)
