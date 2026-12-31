"""ButterStop stop law (stop_law.py) wired into LongControl on the Palisade (the K5 at the end):
takeover equality against a reference StopCtl, off-identity for every other
car / ButterStop=0 / outside the window, the release slew, the fixture replays
and the module constants.
"""
import os
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

# Windows unit-test hosts need the same import shims as the other control
# tests; the tests below never construct the real Params backend.
if sys.platform == "win32":
  hardware_module = ModuleType("openpilot.system.hardware")
  hardware_module.PC = True
  sys.modules.setdefault("openpilot.system.hardware", hardware_module)

  # swaglog imports Paths from this submodule; the fake hardware package has
  # no __path__, so the real hw.py cannot be found through it.
  hw_module = ModuleType("openpilot.system.hardware.hw")

  class _WinPaths:
    @staticmethod
    def comma_home() -> str:
      return os.path.join(tempfile.gettempdir(), ".comma")

    @staticmethod
    def swaglog_root() -> str:
      return os.path.join(_WinPaths.comma_home(), "log")

    @staticmethod
    def log_root() -> str:
      return os.path.join(_WinPaths.comma_home(), "realdata")

    @staticmethod
    def persist_root() -> str:
      return os.path.join(_WinPaths.comma_home(), "persist")

    @staticmethod
    def stats_root() -> str:
      return os.path.join(_WinPaths.comma_home(), "stats")

    @staticmethod
    def swaglog_ipc() -> str:
      return "ipc:///tmp/logmessage"

    @staticmethod
    def download_cache_root() -> str:
      return os.path.join(tempfile.gettempdir(), "comma_download_cache") + "/"

  hw_module.Paths = _WinPaths
  sys.modules.setdefault("openpilot.system.hardware.hw", hw_module)

  params_module = ModuleType("openpilot.common.params")
  params_module.Params = object
  sys.modules.setdefault("openpilot.common.params", params_module)

# Stub casadi and the native solver for the long_mpc import; the tests only
# exercise the pure stop_distance shift, never the solver itself.
if "casadi" not in sys.modules:
  casadi_module = ModuleType("casadi")
  casadi_module.SX = lambda *a, **k: None
  casadi_module.vertcat = lambda *a, **k: None
  sys.modules.setdefault("casadi", casadi_module)

if "acados" not in sys.modules:
  acados_module = ModuleType("acados")
  acados_template_module = ModuleType("acados.acados_template")

  class _StubAcadosOcp:
    pass

  class _StubAcadosModel:
    pass

  acados_template_module.AcadosModel = _StubAcadosModel
  acados_template_module.AcadosOcp = _StubAcadosOcp
  acados_template_module.AcadosOcpSolver = None
  sys.modules.setdefault("acados", acados_module)
  sys.modules.setdefault("acados.acados_template", acados_template_module)

_generated_module = ModuleType("openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.c_generated_code")
_generated_module.__path__ = []
_solver_module = ModuleType("openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.c_generated_code.acados_ocp_solver_pyx")
_solver_module.AcadosOcpSolverCython = None
sys.modules.setdefault("openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.c_generated_code", _generated_module)
sys.modules.setdefault("openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.c_generated_code.acados_ocp_solver_pyx", _solver_module)

import json, math, os
from types import SimpleNamespace
import numpy as np
import pytest
import openpilot.selfdrive.controls.lib.longcontrol as lc
from openpilot.selfdrive.controls.lib import butter_stop
from openpilot.selfdrive.controls.lib import stop_law as SL
from openpilot.selfdrive.controls.lib.longcontrol import CONTROL_N_T_IDX, LongControl, LongCtrlState
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from openpilot.common.realtime import DT_CTRL
PLAN_T = np.asarray(CONTROL_N_T_IDX, dtype=float)
FIX = os.path.join(os.path.dirname(__file__), "stop_law_fixtures")
LIMITS = (-3.5, 2.0)
AGE = 0.05


class DictParams:
  def __init__(self, values):
    self.values = values

  def get_int(self, name):
    return int(self.values.get(name, 0))

  def get_float(self, name):
    return float(self.values.get(name, 0))

  def get_bool(self, name):
    return bool(self.values.get(name, False))

  def put_int(self, name, value):
    self.values[name] = value


def make_cp(fingerprint="HYUNDAI_PALISADE", flags=0):
  return SimpleNamespace(brand="hyundai", flags=flags, carFingerprint=fingerprint, openpilotLongitudinalControl=True,
                         longitudinalTuning=SimpleNamespace(kpBP=[0.0], kpV=[1.0], kiBP=[0.0], kiV=[0.2], kf=1.0),
                         startingState=False, vEgoStarting=0.5, stopAccel=-2.0, stoppingDecelRate=0.8, startAccel=1.0)


def make_control(monkeypatch, butter=1, stop_cm=550, **cp_kw):
  stored = {"StoppingAccel": -50, "StopDistanceCarrot": stop_cm, "ButterStop": butter,
            "LongTuningKpV": 100, "LongTuningKiV": 200, "LongTuningKf": 100}
  params = DictParams(stored)
  monkeypatch.setattr(lc, "Params", lambda: params)
  return LongControl(make_cp(**cp_kw)), params


class NominalPlant:
  """The brake response stop_law.py was designed on (G, C, TAU_B, ND): no creep, no ESC flag."""

  def __init__(self, v0, a0=-0.5):
    self.v, self.a, self.x = float(v0), float(a0), 0.0
    self.u_hist = [float(a0)] * (SL.ND + 1)

  def step(self, u):
    self.u_hist.append(float(u))
    self.a += (SL.G * self.u_hist[-1 - SL.ND] + SL.C - self.a) * (SL.DT / SL.TAU_B)
    self.v = max(0.0, self.v + self.a * SL.DT)
    self.x += self.v * SL.DT


def tick_inputs(plant, x_lead, v_lead=0.0, lead_status=True, a_target=-1.0, v_target_now=None,
                should_stop=None, gas=False, brake=False, a_ego=None):
  v = plant.v
  cs = SimpleNamespace(vEgo=v, aEgo=plant.a if a_ego is None else a_ego, brakePressed=brake, gasPressed=gas,
                       softHoldActive=0, standstill=v < 0.01, cruiseState=SimpleNamespace(standstill=False),
                       vCruise=0.0, carrotCruise=0)
  plan = SimpleNamespace(aTarget=a_target, vTargetNow=max(0.0, v - 0.1) if v_target_now is None else v_target_now,
                         jTargetNow=0.0, shouldStop=(v < 0.3) if should_stop is None else should_stop, fcw=False,
                         speeds=np.maximum(0.0, v - 1.0 * PLAN_T), longitudinalPlanSource="lead0", cruiseTarget=0.0,
                         cruiseCoastingTarget=0.0, cruiseCoastingPercent=0)
  lead = SimpleNamespace(status=lead_status, dRel=x_lead - plant.x, aLeadK=0.0, vLead=v_lead, radarTrackId=7)
  radar = SimpleNamespace(leadOne=lead, leadTwo=SimpleNamespace(status=False), leadCutInRisk=SimpleNamespace(status=False), leadFarClosing=SimpleNamespace(status=False))
  return cs, plan, radar


def run_stop(control, v0=3.4, gap0=4.8 + 12.0, n=1500, v_lead=0.0, script=None, ref=None):
  """Warm-up 30 ticks (plant frozen, a_target 0.0 so the law cannot start), then n closed-loop ticks.
  script(k, control, trace) -> dict of tick_inputs overrides (or None). ref: optional parallel StopCtl."""
  plant = NominalPlant(v0)
  x_lead = gap0
  trace = []
  for k in range(-30, n):
    kw = dict(v_lead=v_lead)
    if k < 0:
      kw["a_target"] = 0.0
    elif script is not None:
      kw.update(script(k, control, trace) or {})
    cs, plan, radar = tick_inputs(plant, x_lead, **kw)
    out = float(control.update(True, cs, plan, LIMITS, AGE, radar)[0])
    u_ref = None
    if ref is not None:
      if control.long_control_state == LongCtrlState.pid:
        u_ref = ref.update(not (cs.gasPressed or cs.brakePressed), cs.vEgo, cs.aEgo, radar.leadOne.status,
                           radar.leadOne.dRel if radar.leadOne.status else None,
                           radar.leadOne.vLead if radar.leadOne.status else float("nan"), plan.aTarget, float("inf"))
      else:
        ref.idle()
      ref.commit(float(control.last_output_accel))
    if k >= 0:
      trace.append(dict(k=k, v=plant.v, a=cs.aEgo, gap=x_lead - plant.x, out=out, lcs=control.long_control_state,
                        law=control.stop_law_last, u_ref=u_ref,
                        uh_ok=(control._stop_ctl is None or control._stop_ctl.uh[-1] == float(control.last_output_accel))))
    if k >= 0:
      plant.step(out)
      x_lead += kw.get("v_lead", v_lead) * DT_CTRL
  return trace, plant


def after_law50(make_kw):
  """Script factory. k50 = the first k at which the last 50 trace rows all had the law in charge.
  From k50 on it returns make_kw(k, control, trace). At the start of every tick k > k50 it records the
  controller state left by tick k-1 in state["post"] (so state["post"][0] is the state right after k50)."""
  state = {"k50": None, "post": []}

  def script(k, control, trace):
    if state["k50"] is None and len(trace) >= 50 and all(r["law"] for r in trace[-50:]):
      state["k50"] = k
    if state["k50"] is None:
      return None
    if k > state["k50"]:
      ctl = control._stop_ctl
      state["post"].append(dict(k=k - 1, why=None if ctl is None else ctl.why,
                                law_obj=None if ctl is None else ctl.law, ctl_none=ctl is None,
                                release=control._stop_release, lcs=control.long_control_state,
                                law_last=control.stop_law_last))
    return make_kw(k, control, trace)

  script.state = state
  return script


def silence_cloudlog(monkeypatch):
  events = []
  monkeypatch.setattr(lc, "cloudlog", SimpleNamespace(event=lambda name, **kw: events.append((name, kw))))
  return events


def sequences(trace):
  return ([r["out"] for r in trace], [r["lcs"] for r in trace], [r["v"] for r in trace], [r["gap"] for r in trace])


def stop_trace(monkeypatch, butter=1, **cp_kw):
  control, params = make_control(monkeypatch, butter=butter, **cp_kw)
  trace, plant = run_stop(control)
  return control, params, trace, plant


def test_t1_takeover_equals_reference(monkeypatch):
  events = silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch)
  ref = SL.StopCtl()
  trace, plant = run_stop(control, ref=ref)

  for row in trace:
    if row["u_ref"] is not None:
      assert row["law"] is True
      assert row["out"] == float(np.clip(row["u_ref"], *LIMITS))
    else:
      assert row["law"] is False
  assert all(r["uh_ok"] for r in trace)
  n_law = sum(r["law"] for r in trace)
  assert n_law >= 100
  assert control._stop_ctl.n_enter >= 1
  assert len([e for e in events if e[0] == "butterStopLaw"]) == 1
  min_gap = min(r["gap"] for r in trace)
  assert min_gap >= 3.0
  assert plant.v == 0.0
  first_law_v = next((r["v"] for r in trace if r["law"]), float("nan"))
  msg = "T1 final_gap=%.3f law_ticks=%d n_enter=%d min_gap=%.3f first_law_v=%.3f" % (
    trace[-1]["gap"], n_law, control._stop_ctl.n_enter, min_gap, first_law_v)
  print(msg)
  assert 4.3 <= trace[-1]["gap"] <= 5.6, msg


def test_t2_palisade_law_off_arm_differs(monkeypatch):
  silence_cloudlog(monkeypatch)
  on_control, params, on_trace, on_plant = stop_trace(monkeypatch)
  monkeypatch.setattr(lc, "STOP_LAW_ENABLED", False)
  try:
    off_control, off_params = make_control(monkeypatch)
    off_trace, off_plant = run_stop(off_control)
  finally:
    monkeypatch.setattr(lc, "STOP_LAW_ENABLED", True)
  assert off_control._stop_ctl is None
  assert any(a != b for a, b in zip([r["out"] for r in on_trace], [r["out"] for r in off_trace]))


def test_t3_non_palisade_identity(monkeypatch):
  silence_cloudlog(monkeypatch)
  ctrl_on, _ = make_control(monkeypatch, fingerprint="HYUNDAI_SONATA")
  trace_on, _ = run_stop(ctrl_on)
  monkeypatch.setattr(lc, "STOP_LAW_ENABLED", False)
  try:
    ctrl_off, _ = make_control(monkeypatch, fingerprint="HYUNDAI_SONATA")
    trace_off, _ = run_stop(ctrl_off)
  finally:
    monkeypatch.setattr(lc, "STOP_LAW_ENABLED", True)
  assert ctrl_on._stop_ctl is None
  assert ctrl_off._stop_ctl is None
  assert sequences(trace_on) == sequences(trace_off)


def test_t4_canfd_identity(monkeypatch):
  silence_cloudlog(monkeypatch)
  ctrl_on, _ = make_control(monkeypatch, fingerprint=CAR.KIA_SPORTAGE_5TH_GEN, flags=int(HyundaiFlags.CANFD))
  trace_on, _ = run_stop(ctrl_on)
  monkeypatch.setattr(lc, "STOP_LAW_ENABLED", False)
  try:
    ctrl_off, _ = make_control(monkeypatch, fingerprint=CAR.KIA_SPORTAGE_5TH_GEN, flags=int(HyundaiFlags.CANFD))
    trace_off, _ = run_stop(ctrl_off)
  finally:
    monkeypatch.setattr(lc, "STOP_LAW_ENABLED", True)
  assert ctrl_on._stop_ctl is None
  assert ctrl_off._stop_ctl is None
  assert sequences(trace_on) == sequences(trace_off)


def test_t5_butter_stop_off_identity(monkeypatch):
  silence_cloudlog(monkeypatch)
  ctrl_on, _ = make_control(monkeypatch, butter=0)
  trace_on, _ = run_stop(ctrl_on)
  monkeypatch.setattr(lc, "STOP_LAW_ENABLED", False)
  try:
    ctrl_off, _ = make_control(monkeypatch, butter=0)
    trace_off, _ = run_stop(ctrl_off)
  finally:
    monkeypatch.setattr(lc, "STOP_LAW_ENABLED", True)
  assert ctrl_on._stop_ctl is None
  assert ctrl_off._stop_ctl is None
  assert ctrl_on.stop_law is False
  assert sequences(trace_on) == sequences(trace_off)


def test_t6_moving_lead_never_enters(monkeypatch):
  silence_cloudlog(monkeypatch)
  ctrl_on, _ = make_control(monkeypatch)
  trace_on, _ = run_stop(ctrl_on, gap0=20.0, n=600, v_lead=3.0)
  monkeypatch.setattr(lc, "STOP_LAW_ENABLED", False)
  try:
    ctrl_off, _ = make_control(monkeypatch)
    trace_off, _ = run_stop(ctrl_off, gap0=20.0, n=600, v_lead=3.0)
  finally:
    monkeypatch.setattr(lc, "STOP_LAW_ENABLED", True)
  assert ctrl_on._stop_ctl.n_enter == 0
  assert sequences(trace_on) == sequences(trace_off)


def test_t7_release_slew_after_lead_go(monkeypatch):
  silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch)
  script = after_law50(lambda k, c, tr: dict(v_lead=2.0, a_target=0.0, v_target_now=tr[-1]["v"]))
  trace, plant = run_stop(control, script=script)
  out = [r["out"] for r in trace]
  k50 = script.state["k50"]
  assert k50 is not None
  post0 = script.state["post"][0]
  assert post0["k"] == k50
  assert trace[k50]["law"] is False
  assert post0["why"] == "lead_go"
  assert out[k50] > out[k50 - 1]
  for k in range(k50, k50 + 60):
    assert out[k] - out[k - 1] <= lc.STOP_LAW_RELEASE_JERK * DT_CTRL + 1e-12
  assert any(p["release"] is None and p["k"] <= k50 + 200 for p in script.state["post"])


def test_t8_harder_ordinary_command_passes_at_once(monkeypatch):
  silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch)
  script = after_law50(lambda k, c, tr: dict(v_lead=2.0, a_target=-3.0, v_target_now=0.0))
  trace, plant = run_stop(control, script=script)
  out = [r["out"] for r in trace]
  k50 = script.state["k50"]
  assert k50 is not None
  post0 = script.state["post"][0]
  assert post0["k"] == k50
  assert out[k50] < out[k50 - 1] - 0.5
  assert post0["release"] is None


def test_t9a_pid_to_stopping_ends_law(monkeypatch):
  events = silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch)
  script = after_law50(lambda k, c, tr: dict(should_stop=True, a_ego=-0.3) if k == script.state["k50"] else None)
  trace, plant = run_stop(control, script=script)
  k50 = script.state["k50"]
  assert k50 is not None
  post0 = script.state["post"][0]
  assert post0["k"] == k50
  assert post0["lcs"] == LongCtrlState.stopping
  assert post0["law_obj"] is None
  assert post0["release"] is None
  assert post0["law_last"] is False
  assert any(n == "butterStopLawDrop" and kw.get("why") == "state" for n, kw in events)


def test_t9b_brake_ends_law(monkeypatch):
  silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch)
  script = after_law50(lambda k, c, tr: dict(brake=True) if k == script.state["k50"] else None)
  trace, plant = run_stop(control, script=script)
  k50 = script.state["k50"]
  assert k50 is not None
  post0 = script.state["post"][0]
  assert post0["k"] == k50
  assert post0["why"] == "allow"
  assert post0["release"] is None
  assert post0["law_last"] is False


def test_t9c_butter_stop_off_mid_law(monkeypatch):
  silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch)

  def make_kw(k, c, tr):
    if k == script.state["k50"]:
      params.values["ButterStop"] = 0
      c._refresh_butter_stop()
    return dict(a_target=0.0, v_target_now=tr[-1]["v"])

  script = after_law50(make_kw)
  trace, plant = run_stop(control, script=script)
  out = [r["out"] for r in trace]
  k50 = script.state["k50"]
  assert k50 is not None
  post0 = script.state["post"][0]
  assert post0["k"] == k50
  assert post0["ctl_none"] is True
  for k in range(k50, k50 + 40):
    assert out[k] - out[k - 1] <= lc.STOP_LAW_RELEASE_JERK * DT_CTRL + 1e-12
  assert out[k50] > out[k50 - 1]


@pytest.fixture
def _c0_config(monkeypatch):
  """The deployed (c0) law's settings: no smoothing lag, no covariance cap, no guards, old th box.
  The recorded fixtures were taken from that law, so the replay tests pin it bit for bit."""
  for name, value in (("TAU_S", SL.DT), ("P_MAX", 1e9), ("GUARD", False), ("SLEW", False),
                      ("P0", (0.04, 0.09)), ("TH_LO", (-0.5, -1.0)), ("TH_HI", (0.8, 1.0))):
    monkeypatch.setattr(SL, name, value)
  # The L7 constants, the lock latches, the soft locked target, the pre-freeze ease and the RollCatch
  # change the command these fixtures recorded; the replays pin the deployed (c0) law, so they are pinned back to it.
  for name, value in (("U_MAX", 0.0), ("DEN_LOCK", 0.05), ("Q_LATCH", 0.85), ("V_FLOOR", 1.0),
                      ("X_CORR", 0.1429370435473798), ("EASE_A_GATE", -1e9), ("CATCH_A_ON", 1e9),
                      ("A_SOFT", -1e9), ("M_EARLY", 2.0), ("M_LATE", 1.5), ("V_LOCK", 2.0)):
    monkeypatch.setattr(SL, name, value)
  monkeypatch.setattr(SL, "TABLE_LAW", False)
  monkeypatch.setitem(SL.CFG, "VL_IN", 1.0)


@pytest.fixture
def _old_law(monkeypatch):
  """StopLaw, the law before TableLaw."""
  monkeypatch.setattr(SL, "TABLE_LAW", False)


@pytest.fixture
def _hard_target(monkeypatch, _old_law):
  """The locked target without the soft end (A_SOFT): what the lock and the pre-freeze ease do on their own."""
  monkeypatch.setattr(SL, "A_SOFT", -1e9)


def test_t10_stoplaw_fixture(_c0_config):
  z = np.load(os.path.join(FIX, "stoplaw_fixture.npz"), allow_pickle=False)
  worst_u = worst_r = 0.0
  n_cases = int(z["n"])
  for i in range(n_cases):
    a0, x_t = (float(x) for x in z["c%d_meta" % i])
    law = SL.StopLaw(a0, [float(x) for x in z["c%d_uhist" % i]])
    io = z["c%d_io" % i]
    for k in range(io.shape[1]):
      v, a_m, x, u_exp, r_exp = (float(x) for x in io[:, k])
      u = law.step(v, a_m, x_t - x)
      worst_u = max(worst_u, abs(u - u_exp))
      worst_r = max(worst_r, abs(law.r - r_exp))
      law.commit(u)
  assert worst_u <= 1e-9
  assert worst_r <= 1e-9


_STOPCTL_N = int(np.load(os.path.join(FIX, "stopctl_fixture.npz"), allow_pickle=False)["n"])


@pytest.mark.parametrize("i", range(_STOPCTL_N))
def test_t11_stopctl_fixture(_c0_config, i):
  z = np.load(os.path.join(FIX, "stopctl_fixture.npz"), allow_pickle=False)
  ctl = SL.StopCtl(**dict(json.loads(str(z["c%d_cfg" % i])), TOL_LOCK=0.0))  # recorded with the D7 law at TOL_LOCK 0
  for u0 in z["c%d_warm" % i]:
    ctl.commit(float(u0))
  mism = 0
  worst = 0.0
  for row in z["c%d_io" % i]:
    allow, v, a, ls, d_rel, v_lead, a_tgt, u_plan, u_exp, u_app = (float(x) for x in row)
    u = ctl.update(bool(allow), v, a, bool(ls), d_rel, v_lead, a_tgt, u_plan)
    if math.isnan(u_exp):
      mism += u is not None
    elif u is None:
      mism += 1
    else:
      worst = max(worst, abs(u - u_exp))
    ctl.commit(u_app)
  assert mism == 0
  assert worst <= 1e-9


_STOPCTL_TOL_N = int(np.load(os.path.join(FIX, "stopctl_tol_fixture.npz"), allow_pickle=False)["n"])


def _replay_ctl(path, i, extra):
  z = np.load(path, allow_pickle=False)
  ctl = SL.StopCtl(**dict(json.loads(str(z["c%d_cfg" % i])), **extra))
  for u0 in z["c%d_warm" % i]:
    ctl.commit(float(u0))
  mism = 0
  worst = 0.0
  for row in z["c%d_io" % i]:
    allow, v, a, ls, d_rel, v_lead, a_tgt, u_plan, u_exp, u_app = (float(x) for x in row)
    u = ctl.update(bool(allow), v, a, bool(ls), d_rel, v_lead, a_tgt, u_plan)
    if math.isnan(u_exp):
      mism += u is not None
    elif u is None:
      mism += 1
    else:
      worst = max(worst, abs(u - u_exp))
    ctl.commit(u_app)
  return mism, worst


@pytest.mark.parametrize("i", range(_STOPCTL_TOL_N))
def test_t13a_stopctl_tol_fixture_at_default(_c0_config, i):
  # recorded with TWIN/PORT2/stop_law2.py at TOL_LOCK 0.3 (the law the sweep ran); stored cfg omits TOL_LOCK
  mism, worst = _replay_ctl(os.path.join(FIX, "stopctl_tol_fixture.npz"), i, {})
  assert mism == 0
  assert worst <= 1e-9


def test_t13b_tol_lock_default_and_teeth(_c0_config):
  assert SL.CFG["TOL_LOCK"] == 0.3
  worst = max(_replay_ctl(os.path.join(FIX, "stopctl_tol_fixture.npz"), i, {"TOL_LOCK": 0.0})[1] for i in range(_STOPCTL_TOL_N))
  assert worst > 1e-3


def test_t13c_locked_hold_is_softer_with_tol():
  law0 = SL.StopLaw(-0.7, [-0.7] * 64, 0.0)
  law3 = SL.StopLaw(-0.7, [-0.7] * 64, 0.3)
  for _ in range(40):
    u0 = law0.step(0.6, -0.7, 0.15)
    u3 = law3.step(0.6, -0.7, 0.15)
    assert law3.r >= law0.r - 1e-12
    law0.commit(u0)
    law3.commit(u3)
  assert law0.locked and law3.locked
  assert law3.r - law0.r > 0.5


def test_t12a_dt_matches_controls_tick():
  assert SL.DT == DT_CTRL


def test_t12b_lead_filter_constants_match_butter_stop():
  assert SL.CFG["TAU_LEAD"] == butter_stop.TAU_LEAD
  assert SL.CFG["LEAD_JUMP_M"] == butter_stop.LEAD_JUMP_M
  assert SL.CFG["LEAD_RAW_ALLOW"] == butter_stop.LEAD_RAW_ALLOW
  assert SL.CFG["JUMP_VERIFY_S"] == butter_stop.LeadPosFilter.JUMP_VERIFY_S


def test_t12c_lead_pos_filter_matches_butter_stop():
  lead_pos = SL.LeadPos(SL.CFG["TAU_LEAD"], SL.CFG["LEAD_JUMP_M"], SL.CFG["LEAD_RAW_ALLOW"], SL.CFG["JUMP_VERIFY_S"])
  lead_filter = butter_stop.LeadPosFilter()
  for k in range(400):
    s = 0.02 * k
    d = 20.0 - s + 0.05 * np.random.default_rng(3).standard_normal()
    if 100 <= k < 400:
      d -= 3.0
    if 200 <= k < 230:
      d += 3.0
    if 300 <= k < 400:
      d += 3.0
    a = lead_pos.update(d, s)
    b = lead_filter.update(True, d, s)
    assert abs(a - b) <= 1e-12


# --- spec_check_port.py P1-P9, one pytest function each (S = K = SL) ---
S = SL
K = SL
C = K.CFG
INF = float("inf")


def _warm(ctl, u=-0.8, n=30):
  for _ in range(n):
    ctl.commit(u)


def _base(**kw):
  d = dict(allow=True, v=3.0, a=-0.8, lead_status=True, d_rel=4.8 + 8.0, v_lead=0.0, a_target=-0.8, u_plan=INF)
  d.update(kw)
  return d


def _tick(ctl, **kw):
  return ctl.update(**_base(**kw))


def test_p1_entry_on_base_tick():
  c = K.StopCtl()
  _warm(c)
  u = _tick(c)
  assert u is not None


def test_p2_each_gate_alone_blocks_entry():
  for name, kw in [("v_lead>=VL_IN", dict(v_lead=C["VL_IN"])), ("v>V_ENTER", dict(v=C["V_ENTER"] + 0.01)),
                   ("v<=V_ENTER_MIN", dict(v=C["V_ENTER_MIN"], d_rel=4.8 + 0.6)),
                   ("d_rel<D_MIN", dict(d_rel=C["D_MIN"] - 0.01)), ("q<Q_ENTER", dict(d_rel=4.8 + 40.0)),
                   ("a_target>=0", dict(a_target=0.0)), ("allow False", dict(allow=False)),
                   ("lead_status False", dict(lead_status=False)), ("d_rel nan", dict(d_rel=float("nan")))]:
    c = K.StopCtl()
    _warm(c)
    r = _tick(c, **kw)
    assert r is None and c.law is None
  c = K.StopCtl()
  _warm(c, n=S.ND)
  r = _tick(c)
  assert r is None
  c = K.StopCtl()
  _warm(c, n=S.ND + 1)
  r = _tick(c)
  assert r is not None


def test_p3_drops_and_reasons():
  for name, kw, why in [("lead lost", dict(lead_status=False), "lead"), ("lead faster", dict(v_lead=C["VL_OUT"]), "lead_go"),
                        ("ego faster", dict(v=C["V_EXIT"] + 0.01), "fast"), ("allow False", dict(allow=False), "allow")]:
    c = K.StopCtl()
    _warm(c)
    _tick(c)
    c.commit(c.u_out)
    r = _tick(c, **kw)
    assert r is None and c.law is None and c.why == why
  c = K.StopCtl()
  _warm(c)
  _tick(c)
  c.commit(c.u_out)
  r = _tick(c, v_lead=C["VL_IN"] + 0.2)
  assert r is not None


@pytest.mark.usefixtures("_old_law")
def test_p4_flag_hold_freezes_command():
  c = K.StopCtl()
  _warm(c)
  _tick(c)
  c.commit(c.u_out)
  n_hold = 0
  r_at = None
  for k in range(80):
    u = _tick(c, v=0.7, a=-0.7, d_rel=4.8 + 0.4)
    c.commit(u)
    if c.frozen and r_at is None:
      r_at = (k, c.law.r, u)
    elif c.frozen:
      assert c.law.r == r_at[1] and u == r_at[2]
      n_hold += 1
  assert r_at[0] == 50


def test_p5_lead_guard():
  c = K.StopCtl()
  _warm(c)
  _tick(c)
  c.commit(c.u_out)
  u = _tick(c, v=2.0, d_rel=C["D_MIN"] + 0.2)
  g = -2.0 * 2.0 / (2 * 0.2)
  assert abs(u - g) < 1e-12 and c.n_guard == 1
  c = K.StopCtl()
  _warm(c)
  _tick(c)
  assert c.n_guard == 0


def test_p6_plan_floor():
  c = K.StopCtl(Q_PLAN=1.0)
  _warm(c)
  u = _tick(c, d_rel=4.8 + 5.0, u_plan=-3.0)
  assert u == -3.0 and c.n_plan == 1
  c = K.StopCtl(Q_PLAN=1.0)
  _warm(c)
  u = _tick(c, d_rel=4.8 + 5.0, u_plan=INF)
  assert c.n_plan == 0
  c = K.StopCtl(Q_PLAN=1.0)
  _warm(c)
  u = _tick(c, d_rel=4.8 + 12.0, u_plan=-3.0)
  assert u > -3.0 and c.n_plan == 0
  c = K.StopCtl()
  _warm(c)
  u = _tick(c, d_rel=4.8 + 5.0, u_plan=-3.0)
  assert u > -3.0


# --- late approach: a stop that already needs 1-2 x |A_H| may start the law between V_ENTER and V_LATE ---
def _late_d(v, q, gap=C["GAP"]):
  """Radar range at which the needed decel is q * |A_H| at speed v."""
  return gap + v * C["T_RADAR"] + S.X_CORR + v * v / (2.0 * q * -S.A_H)


def _late_ctl(**kw):
  """StopCtl without the lead position filter lag, so a frozen range is a frozen q."""
  return K.StopCtl(TAU_LEAD=S.DT, **kw)


def _late_run(ctl, n, v=5.0, q=1.5, **kw):
  """n ticks at a frozen speed and range; returns the first tick (1-based) that owned the command."""
  _warm(ctl)
  for k in range(n):
    u = _tick(ctl, v=v, d_rel=_late_d(v, q), **kw)
    if u is not None:
      return k + 1, u
    ctl.commit(-0.8)
  return None, None


def test_late_starts_after_its_gate_held():
  n_gate = round(C["T_LATE"] / S.DT)
  for v in (C["V_ENTER"] + 0.01, 5.0, C["V_LATE"]):
    for q in (1.01, 1.5, 1.99):
      c = _late_ctl()
      k, u = _late_run(c, 3 * n_gate, v=v, q=q)
      assert k == n_gate and c.late and c.late_fast and c.n_enter == 1
      assert abs(u + 0.8) <= S.DU_LIM * S.DT + 1e-12


@pytest.mark.parametrize("kw", [dict(q=0.98), dict(q=2.02), dict(v=C["V_LATE"] + 0.01), dict(v_lead=C["VL_IN"]),
                                dict(v_lead=C["VL_LATE_MIN"]), dict(v_lead=-4.2),
                                dict(a_target=0.0), dict(allow=False), dict(lead_status=False)])
def test_late_gate_blocks(kw):
  c = _late_ctl()
  assert _late_run(c, 100, **kw) == (None, None) and c.law is None and not c.late


def test_late_gate_accepts_a_stopped_lead_with_radar_noise():
  for v_lead in (C["VL_LATE_MIN"] + 0.01, 0.0, C["VL_IN"] - 0.01):
    c = _late_ctl()
    assert _late_run(c, 100, v_lead=v_lead)[0] == round(C["T_LATE"] / S.DT)


def test_late_closing_lead_does_not_release_a_running_stop():
  c = _late_ctl()
  _, u = _late_run(c, 100)
  for _ in range(20):
    c.commit(u)
    u_prev, u = u, _tick(c, v=5.0, d_rel=_late_d(5.0, 1.5), v_lead=-1.0)
    assert u is not None and u <= u_prev + 1e-12 and c.late


def test_late_gate_must_hold_without_a_break():
  c = _late_ctl()
  _warm(c)
  n_gate = round(C["T_LATE"] / S.DT)
  for k in range(4 * n_gate):
    q = 0.98 if k % (n_gate - 1) == n_gate - 2 else 1.02   # < LEAD_JUMP_M apart, so the lead filter follows
    assert _tick(c, v=5.0, d_rel=_late_d(5.0, q)) is None
    c.commit(-0.8)
  # A lost lead clears it too.
  c = _late_ctl()
  _warm(c)
  for k in range(4 * n_gate):
    assert _tick(c, v=5.0, d_rel=_late_d(5.0, 1.5), lead_status=k % (n_gate - 1) != n_gate - 2) is None
    c.commit(-0.8)


def test_late_only_adds_braking_above_v_enter():
  c = _late_ctl()
  _, u = _late_run(c, 40, u_plan=-1.9)
  assert u == -1.9 and c.n_plan == 1                     # the plan brakes harder: the plan stays
  c.commit(u)
  u = _tick(c, v=5.0, d_rel=_late_d(5.0, 1.5), u_plan=-0.2)
  assert u < -0.2 and c.n_plan == 1                      # the law brakes harder: the law
  c.commit(u)
  u = _tick(c, v=C["V_ENTER"], d_rel=_late_d(C["V_ENTER"], 1.5), u_plan=-3.0)
  assert u > -3.0 and c.late and not c.late_fast         # from V_ENTER down the law owns the command, as before


def test_late_lead_guard():
  # Inside the q window the start ramps at DU_LIM; a lead that jumps closer still gets the guard at once.
  c = _late_ctl()
  _, u = _late_run(c, 40, v=C["V_LATE"], q=1.95)
  for _ in range(20):
    u_prev = u
    c.commit(u)
    u = _tick(c, v=C["V_LATE"], d_rel=_late_d(C["V_LATE"], 1.95))
    assert u_prev - u <= S.DU_LIM * S.DT + 1e-12
  assert c.n_guard == 0
  c.commit(u)
  u = _tick(c, v=C["V_LATE"], d_rel=8.0)
  assert c.n_guard == 1 and u == pytest.approx(-C["V_LATE"] ** 2 / (2.0 * (8.0 - C["D_MIN"])))


def test_late_exit_speed_and_reset():
  c = _late_ctl()
  _late_run(c, 40)
  assert _tick(c, v=C["V_LATE_EXIT"], d_rel=_late_d(5.0, 1.5)) is not None
  assert _tick(c, v=C["V_LATE_EXIT"] + 0.01, d_rel=_late_d(5.0, 1.5)) is None and c.why == "fast"
  assert not c.late and not c.late_fast and c.t_late == 0.0
  c = _late_ctl()
  _late_run(c, 40)
  assert _tick(c, v=C["V_ENTER"], d_rel=_late_d(C["V_ENTER"], 1.5)) is not None
  assert _tick(c, v=C["V_EXIT"] + 0.01, d_rel=_late_d(4.0, 1.5)) is None and c.why == "fast"


def test_late_stop_aims_farther_back():
  c = _late_ctl()
  _late_run(c, 40)
  _tick(c, v=5.0, d_rel=_late_d(5.0, 1.5))
  assert c.d_stop == pytest.approx(c.d_eff - 5.0 * C["T_RADAR"] - C["GAP"] - C["GAP_LATE"], abs=1e-12)
  c.idle()
  _warm(c)
  _tick(c)                                               # an ordinary stop right after it aims at GAP again
  assert not c.late and c.d_stop == pytest.approx(c.d_eff - 3.0 * C["T_RADAR"] - C["GAP"], abs=1e-12)


def _closed_loop(ctl, v, gap, u0, a0=None, n=1500, plan=lambda v, d: -0.8):
  """First-order brake plant behind a parked lead; returns [(v, u, u_plan, law owned)], final gap."""
  a, hist, out = u0 if a0 is None else a0, [u0] * (S.ND + 1), []
  _warm(ctl, u=u0)
  for _ in range(n):
    up = plan(v, gap)
    u = ctl.update(True, v, a, True, gap + v * C["T_RADAR"], 0.0, min(up, -0.01), up)
    out.append((v, up if u is None else u, up, u is not None))
    ctl.commit(out[-1][1])
    hist.append(out[-1][1])
    a += (S.G * hist[-1 - S.ND] + S.C - a) * S.BETA
    v = max(0.0, v + min(a, 0.0) * S.DT)
    gap -= v * S.DT
    if v <= 0.0:
      break
  return out, gap


def test_late_off_and_ordinary_stops_are_unchanged():
  # An ordinary approach (q < 1 all the way down to V_ENTER) must not see the new gate at all.
  plan = lambda v, d: -v * v / (2.0 * max(0.5, d - 5.6))
  a = _closed_loop(K.StopCtl(), 6.0, 40.0, -0.4, plan=plan)
  b = _closed_loop(K.StopCtl(T_LATE=INF), 6.0, 40.0, -0.4, plan=plan)
  assert a == b and any(x[3] for x in a[0])


@pytest.mark.parametrize("q0", [1.2, 1.5, 1.8])
def test_late_stop_arrives_softer_and_no_closer(q0):
  # The plan brakes too little until V_ENTER: today's start arrives over-braked.
  run = lambda **kw: _closed_loop(K.StopCtl(**kw), 5.4, _late_d(5.4, q0) - 5.4 * C["T_RADAR"], -0.7, plan=lambda v, d: -0.7)
  new, gap_new = run()
  old, gap_old = run(T_LATE=INF)
  hard = lambda tr: min(u for v, u, _, _ in tr if v < C["V_ENTER"])
  assert hard(new) > hard(old) and gap_new >= gap_old - 0.02
  assert all(u <= up + 1e-12 for v, u, up, own in new if own and v > C["V_ENTER"])


def test_p7_commit_feeds_applied_command_back():
  c = K.StopCtl()
  _warm(c)
  u = _tick(c)
  c.commit(-1.5)
  assert c.law.u_prev == -1.5 and c.law.uh[-1] == -1.5 and c.uh[-1] == -1.5 and c.u_out == -1.5
  u2 = _tick(c)
  assert abs(u2 - (-1.5)) <= S.DU_LIM * S.DT + 1e-12


def test_p8_first_command_is_continuous():
  c = K.StopCtl()
  _warm(c, u=-0.8)
  u = _tick(c)
  assert abs(u + 0.8) <= S.DU_LIM * S.DT + 1e-12


def test_p9_unknown_keyword_raises():
  with pytest.raises(KeyError):
    K.StopCtl(NOPE=1)


def test_gap_setting_map():
  assert SL.stop_law_gap(5.5) == 4.8 == SL.CFG["GAP"]
  assert SL.stop_law_gap(4.0) == 3.3
  assert SL.stop_law_gap(4.5) == 3.8
  assert SL.stop_law_gap(5.0) == 4.3
  assert SL.stop_law_gap(7.0) == 6.3
  assert SL.stop_law_gap(10.0) == 9.3
  for bad in (0.0, 3.99, 10.01, float("nan"), None, "x"):
    assert SL.stop_law_gap(bad) == SL.CFG["GAP"]
  assert SL.stop_law_gap(butter_stop.STOP_DISTANCE_DEFAULT) == SL.CFG["GAP"]


@pytest.mark.parametrize("stop_cm,expected", [(450, 3.8), (500, 4.3), (550, 4.8), (700, 6.3), (0, 4.8)])
def test_gap_wired_from_setting(monkeypatch, stop_cm, expected):
  control, _ = make_control(monkeypatch, stop_cm=stop_cm)
  assert control._stop_ctl.c["GAP"] == expected


def test_gap_change_waits_for_idle(monkeypatch):
  control, params = make_control(monkeypatch)
  ctl = control._stop_ctl
  sentinel = object()
  ctl.law = sentinel
  params.values["StopDistanceCarrot"] = 700
  control._refresh_butter_stop()
  assert control._stop_ctl is ctl
  assert ctl.law is sentinel
  assert ctl.c["GAP"] == 4.8
  ctl.law = None
  control._refresh_butter_stop()
  assert ctl.c["GAP"] == 6.3


@pytest.mark.parametrize("stop_cm", [450, 550, 700])
def test_t1_gap_tracks_setting(monkeypatch, stop_cm):
  events = silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch, stop_cm=stop_cm)
  gap = SL.stop_law_gap(stop_cm * 0.01)
  ref = SL.StopCtl(GAP=gap)
  trace, plant = run_stop(control, gap0=gap + 12.0, ref=ref)

  for row in trace:
    if row["u_ref"] is not None:
      assert row["law"] is True
      assert row["out"] == float(np.clip(row["u_ref"], *LIMITS))
    else:
      assert row["law"] is False
  assert all(r["uh_ok"] for r in trace)
  n_law = sum(r["law"] for r in trace)
  assert n_law >= 100
  assert control._stop_ctl.n_enter >= 1
  assert len([e for e in events if e[0] == "butterStopLaw"]) == 1
  min_gap = min(r["gap"] for r in trace)
  assert min_gap >= 3.0
  assert plant.v == 0.0
  first_law_v = next((r["v"] for r in trace if r["law"]), float("nan"))
  msg = "T1 cm=%d final_gap=%.3f law_ticks=%d n_enter=%d min_gap=%.3f first_law_v=%.3f" % (
    stop_cm, trace[-1]["gap"], n_law, control._stop_ctl.n_enter, min_gap, first_law_v)
  print(msg)
  assert gap - 0.5 <= trace[-1]["gap"] <= gap + 0.8, msg


# --- L6: the smoothing-lag regressors, the covariance cap, the two guard vetoes and the slew ---

def test_l6_s_frs_identity(monkeypatch):
  # S_frs: a linear plant built from the law's own filters. a_true = fb + (s-1)*fu + d*fw, and a_m is
  # a first-order lag of a_true with tau TAU_S starting at a0. With GUARD off the law must carry that
  # plant exactly: at the start of every tick a_m == fb_s + (s-1)*fu_s + d*fw_s, i.e. the regressors
  # the RLS solves with are the TAU_S-smoothed filters rather than the raw ones.
  monkeypatch.setattr(SL, "GUARD", False)
  worst = 0.0
  for s, d in ((1.1, -0.2), (0.9, 0.3)):
    a0 = -0.2
    law = SL.StopLaw(a0, [-0.3] * (SL.ND + 1))
    assert law.fu == 0.0 and law.fu_s == 0.0
    assert law.u_f == SL.G * law.uh[-1 - SL.ND]
    fb, fu, fw = a0, 0.0, 0.0                 # the raw regressors _adapt filters
    fb_s, fu_s, fw_s = a0, 0.0, 0.0           # their TAU_S smoothing
    a_m = a0
    for k in range(2000):
      # This tick's _adapt inputs, read from the state the law is about to see.
      u_d = SL.G * law.uh[-1 - SL.ND]
      wk = SL.dw(law.v_prev) if law.v_prev is not None else None
      v = max(0.0, 3.0 - 0.0005 * k)
      u = law.step(v, a_m, max(0.2, 12.0 - 0.005 * k))
      law.commit(u)
      if wk is None:
        continue                            # _adapt returns before touching a filter on tick 0
      fb += (u_d + SL.C - fb) * SL.BETA
      fu += (u_d - fu) * SL.BETA
      fw += (wk - fw) * SL.BETA
      fb_s += (fb - fb_s) * (SL.DT / SL.TAU_S)
      fu_s += (fu - fu_s) * (SL.DT / SL.TAU_S)
      fw_s += (fw - fw_s) * (SL.DT / SL.TAU_S)
      assert abs(law.fb - fb) <= 1e-12 and abs(law.fu - fu) <= 1e-12 and abs(law.fw - fw) <= 1e-12
      assert abs(law.fb_s - fb_s) <= 1e-12 and abs(law.fu_s - fu_s) <= 1e-12
      assert abs(law.fw_s - fw_s) <= 1e-12
      a_true = fb + (s - 1.0) * fu + d * fw
      a_m += (a_true - a_m) * (SL.DT / SL.TAU_S)
      worst = max(worst, abs(a_m - (law.fb_s + (s - 1.0) * law.fu_s + d * law.fw_s)))
  assert worst <= 1e-12


def _l6_cov_run(commands, v=1.0):
  law = SL.StopLaw(-0.1, [0.0] * (SL.ND + 1))
  bad = []
  for k, cmd in enumerate(commands):
    law.step(v, -0.1 + 0.05 * math.sin(0.1 * k), 8.0)
    law.commit(cmd)
    det = law.p00 * law.p11 - law.p01 ** 2
    if not (law.p00 >= 0.0 and law.p11 >= 0.0 and det >= -1e-15 and law.p00 + law.p11 <= SL.P_MAX + 1e-9):
      bad.append((k, law.p00, law.p11, det))
  return bad


@pytest.mark.parametrize("name,commands", [
  ("glide", [0.0] * 1000),
  ("impulse", [(-2.0 if (k // 30) % 2 == 0 else 0.0) for k in range(1000)]),
])
def test_l6_covariance_invariants(name, commands):
  bad = _l6_cov_run(commands)
  assert bad == [], "%s: %d violations, first %s" % (name, len(bad), bad[:3])


def _l6_adapt_state(kind, sign, locked=False):
  """One _adapt call on a prepared state; returns (before, after) tuples of th0/th1/p00/p01/p11."""
  law = SL.StopLaw(-0.5, [(-0.2 if kind == "db" else -1.0)] * (SL.ND + 1))
  law.v_prev = 1.0
  law.locked = locked
  if kind == "rel":
    # Command history is flat 0.0, so u_d == G*0.0 == 0.0 > u_f + FU_REL once u_f is negative.
    law.uh = [0.0] * (2 * SL.ND + 2)
    law.u_f = SL.G * -1.0
  law._adapt(-0.5)
  before = (law.th0, law.th1, law.p00, law.p01, law.p11)
  law._adapt(-0.5 + (0.5 if sign > 0 else -0.5))
  return before, (law.th0, law.th1, law.p00, law.p01, law.p11)


def test_l6_deadband_veto():
  # L7 A2: inside the deadband both res signs are vetoed while th1 >= 0 (a weak brake fakes a
  # -offset), and a +res may only correct a negative th1.
  assert abs(SL.G * -0.2) < SL.U_DB
  for sign in (+1, -1):
    before, after = _l6_adapt_state("db", sign)
    assert after == before
  law = SL.StopLaw(-0.5, [-0.2] * (SL.ND + 1))
  law.v_prev = 1.0
  law.th1 = -0.20
  law._adapt(-0.5)
  before = law.th1
  law._adapt(-0.0)                     # res > 0
  assert law.th1 > before


def test_l6_release_veto():
  # Inside the deadband the A2 guard vetoes both signs while th1 >= 0; the release guard outside
  # the deadband is test_l7_a4a.
  for locked in (False, True):
    for sign in (+1, -1):
      before, after = _l6_adapt_state("rel", sign, locked=locked)
      assert after == before


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_l6_box_slew_rate(seed):
  rnd = np.random.default_rng(seed)
  law = SL.StopLaw(-0.3, [-0.3] * (SL.ND + 1))
  up = law.u_prev
  t0, t1 = law.th0, law.th1
  viol = []
  for k in range(1500):
    u = law.step(max(0.0, 3.0 - 0.002 * k), float(rnd.uniform(-1.5, 0.5)), max(0.2, 15.0 - 0.01 * k))
    law.commit(u)
    if not (SL.TH_LO[0] <= law.th0 <= SL.TH_HI[0] and SL.TH_LO[1] <= law.th1 <= SL.TH_HI[1]):
      viol.append(("box", k, law.th0, law.th1))
    if abs(law.th0 - t0) > SL.TH0_SLEW * SL.DT + 1e-12 or abs(law.th1 - t1) > SL.TH1_SLEW * SL.DT + 1e-12:
      viol.append(("slew", k, law.th0 - t0, law.th1 - t1))
    if abs(u - up) > SL.DU_LIM * SL.DT + 1e-12:
      viol.append(("rate", k, u - up))
    t0, t1, up = law.th0, law.th1, u
  assert viol == [], "seed %d: %d violations, first %s" % (seed, len(viol), viol[:3])


def test_l6_constants():
  assert SL.TAU_S == 0.12
  assert SL.P_MAX == 0.60
  assert SL.GUARD is True
  assert SL.SLEW is True
  assert SL.U_DB == 0.40
  assert SL.FU_REL == 0.12
  assert SL.TH0_SLEW == 0.6
  assert SL.TH1_SLEW == 1.2
  assert SL.TH_LO == (-0.25, -0.40)
  assert SL.TH_HI == (0.40, 1.0)
  assert SL.U_MAX == -0.15
  assert SL.DEN_LOCK == 0.35
  assert SL.DEN_FLOOR == 0.05
  assert SL.P0 == (0.04, 0.09)
  assert SL.LAM == 0.98


def test_release_ramp_ends_at_zero_before_handover(monkeypatch):
  # The hand-back ramp owns the tick on which it reaches 0.0; the ordinary command takes over on the next tick.
  # Law off (no StopCtl), so only the hand-back block acts; the ordinary command here asks for +0.5 m/s^2.
  silence_cloudlog(monkeypatch)
  control, params = make_control(monkeypatch)
  control._stop_ctl = None
  plant = NominalPlant(1.0, a0=0.0)
  for _ in range(30):
    cs, plan, radar = tick_inputs(plant, 80.0, lead_status=False, a_target=0.0, v_target_now=plant.v, should_stop=False)
    control.update(True, cs, plan, LIMITS, AGE, radar)
  assert control.long_control_state == LongCtrlState.pid
  control._stop_release = -0.0197
  outs = []
  for _ in range(2):
    cs, plan, radar = tick_inputs(plant, 80.0, lead_status=False, a_target=0.5, v_target_now=plant.v + 0.5,
                                  should_stop=False)
    outs.append(float(control.update(True, cs, plan, LIMITS, AGE, radar)[0]))
    if len(outs) == 1:
      assert control._stop_release is None
  assert outs[0] == 0.0
  assert outs[0] - (-0.0197) <= lc.STOP_LAW_RELEASE_JERK * DT_CTRL + 1e-12
  assert outs[1] > 0.0


# --- creeping-lead and plan-go exits (Neon rulings 1120d + 1120e; field 000004d2--14bfd535b3--4) ---
def _kin_run(ctl, n, lead_x, v_lead_f, a_target_f, v0=3.0, a_cmd=-0.7):
  # Kinematic ego (constant decel), not closed loop: only the StopCtl gates are under test here.
  _warm(ctl)
  s, v, out = 0.0, v0, []
  for k in range(n):
    t = k * SL.DT
    u = ctl.update(True, v, a_cmd if v > 0.0 else 0.0, True, lead_x(t) - s, v_lead_f(t), a_target_f(t), INF)
    out.append((t, v, u, ctl.why if u is None else ""))
    ctl.commit(u if u is not None else -0.5)
    v = max(0.0, v + a_cmd * SL.DT)
    s += v * SL.DT
    if u is None and k > 0:
      break
  return out


def _prof(pts, n, x0=12.8):
  # Lead speed piecewise-linear through (t, v) points (held after the last), position integrated at DT.
  vl, xs, x = [], [], x0
  for k in range(n):
    t = k * SL.DT
    v = pts[-1][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
      if t0 <= t < t1:
        v = v0 + (v1 - v0) * (t - t0) / (t1 - t0)
        break
    vl.append(v)
    xs.append(x)
    x += v * SL.DT
  idx = lambda t: min(int(round(t / SL.DT)), n - 1)
  return (lambda t: xs[idx(t)]), (lambda t: vl[idx(t)])


def _old_ctl():
  # 6833e0170 behaviour: neither new exit can fire and the re-entry lock releases on the next tick
  return SL.StopCtl(VL_CREEP=INF, PG_A=INF, VL_REIN=INF)


def test_p10_creeping_lead_ends_law_before_lock():
  for vl, t_max in ((1.0, 1.45), (0.8, 1.65)):
    lead_x = lambda t, vl=vl: 12.8 + max(0.0, t - 0.3) * vl
    v_lead = lambda t, vl=vl: 0.0 if t < 0.3 else vl
    tr = _kin_run(SL.StopCtl(), 400, lead_x, v_lead, lambda t: -0.5)
    t, v, u, why = tr[-1]
    assert u is None and why == "lead_go" and t <= t_max and v > SL.V_FLOOR
    old = _kin_run(_old_ctl(), 400, lead_x, v_lead, lambda t: -0.5)
    assert len(old) == 400 and all(r[2] is not None for r in old[1:])


def test_p11_vlead_noise_on_stopped_lead_changes_nothing():
  v_lead = lambda t: 1.2 if abs(t - 0.5) < 0.005 else (0.8 if 1.0 <= t < 1.5 else 0.0)
  new = _kin_run(SL.StopCtl(), 380, lambda t: 12.8, v_lead, lambda t: -0.5)
  old = _kin_run(_old_ctl(), 380, lambda t: 12.8, v_lead, lambda t: -0.5)
  assert len(new) == len(old) == 380
  assert all(a[2] == b[2] for a, b in zip(new, old))


def test_p12_plan_go_releases_the_held_command():
  for n_pos, on in ((19, True), (20, False)):
    c = SL.StopCtl()
    _warm(c)
    _tick(c)
    c.commit(c.u_out)
    for _ in range(80):
      c.commit(_tick(c, v=0.7, a=-0.7, d_rel=4.8 + 0.4))
    assert c.frozen
    for _ in range(n_pos):
      u = _tick(c, v=0.7, a=-0.7, d_rel=4.8 + 0.4, a_target=0.1)
      if u is not None:
        c.commit(u)
    assert (c.law is not None) == on
    if not on:
      assert c.why == "plan_go" and not c.creep_lock
  c = SL.StopCtl()
  _warm(c)
  _tick(c)
  c.commit(c.u_out)
  for _ in range(20):
    u = _tick(c, v=0.2, a=-0.5, d_rel=4.8 + 0.2, a_target=0.1)
    if u is not None:
      c.commit(u)
  assert c.law is None and c.why == "plan_go" and not c.frozen


def test_p13_stopped_lead_stop_unchanged():
  new = _kin_run(SL.StopCtl(), 500, lambda t: 9.0, lambda t: 0.0, lambda t: -0.6)
  old = _kin_run(_old_ctl(), 500, lambda t: 9.0, lambda t: 0.0, lambda t: -0.6)
  assert len(new) == len(old) == 500
  assert all(a[2] == b[2] for a, b in zip(new, old))


def test_p14_lead_still_slowing_never_creep_exits():
  # fleet 42a--7 / 479--3 / 4a6--6 / 4b7--1: entry just under VL_IN=1.0, the lead slows to ~0.65, lingers, then stops
  n = 450
  lead_x, v_lead = _prof([(0.0, 0.99), (1.2, 0.65), (1.8, 0.70), (2.4, 0.65), (3.0, 0.70), (3.2, 0.65), (4.5, 0.0)], n)
  new = _kin_run(SL.StopCtl(VL_IN=1.0), n, lead_x, v_lead, lambda t: -0.5)
  old = _kin_run(SL.StopCtl(VL_IN=1.0, VL_CREEP=INF, PG_A=INF, VL_REIN=INF), n, lead_x, v_lead, lambda t: -0.5)
  assert len(new) == len(old) == n
  assert all(a[2] == b[2] for a, b in zip(new, old))


def test_p15_lead_go_locks_reentry_until_the_lead_slows():
  c, o = SL.StopCtl(VL_IN=1.0), SL.StopCtl(VL_IN=1.0, VL_CREEP=INF, PG_A=INF, VL_REIN=INF)
  for ctl in (c, o):
    _warm(ctl)
    u = _tick(ctl)
    assert u is not None
    ctl.commit(u)
    assert _tick(ctl, v_lead=1.6) is None and ctl.why == "lead_go"
    ctl.commit(-0.5)
  assert c.creep_lock
  assert _tick(o, v_lead=0.8) is not None          # 6833e0170: re-enters on the next tick
  for _ in range(50):
    assert _tick(c, v_lead=0.8) is None           # locked while the lead stays above VL_REIN
    c.commit(-0.5)
  assert c.creep_lock
  assert _tick(c, v_lead=0.4) is not None and not c.creep_lock
  for release in ("idle", "fast", "lead"):
    c = SL.StopCtl()
    _warm(c)
    c.commit(_tick(c))
    assert _tick(c, v_lead=1.6) is None and c.creep_lock
    c.commit(-0.5)
    if release == "idle":
      c.idle()
    elif release == "fast":
      assert _tick(c, v=4.5, v_lead=0.8) is None
    else:
      assert _tick(c, lead_status=False, v_lead=0.8) is None
    assert not c.creep_lock


def test_p16_bounce_below_the_rise_never_creep_exits():
  # fleet 4a5--39: the lead slows 0.80 -> 0.58, bounces to 1.15 (rise 0.57 < DV_RISE) for 1 s, then stops
  n = 450
  lead_x, v_lead = _prof([(0.0, 0.80), (0.6, 0.58), (1.4, 1.15), (2.4, 1.15), (3.9, 0.0)], n)
  new = _kin_run(SL.StopCtl(VL_IN=1.0), n, lead_x, v_lead, lambda t: -0.5)
  old = _kin_run(SL.StopCtl(VL_IN=1.0, VL_CREEP=INF, PG_A=INF, VL_REIN=INF), n, lead_x, v_lead, lambda t: -0.5)
  assert len(new) == len(old) == n
  assert all(a[2] == b[2] for a, b in zip(new, old))


def test_p17_rise_from_a_slow_lead_ends_law():
  # field 4d1--9: the lead slows to 0.3 and pulls away at 1.3 (below VL_OUT): lead_go once, no re-entry
  n = 400
  lead_x, v_lead = _prof([(0.0, 0.9), (0.5, 0.3), (1.0, 1.3)], n)
  c = SL.StopCtl(VL_IN=1.0)
  tr = _kin_run(c, n, lead_x, v_lead, lambda t: -0.5)
  t, v, u, why = tr[-1]
  assert u is None and why == "lead_go" and 1.0 < t <= 2.5 and c.creep_lock
  old = _kin_run(SL.StopCtl(VL_IN=1.0, VL_CREEP=INF, PG_A=INF, VL_REIN=INF), n, lead_x, v_lead, lambda t: -0.5)
  assert len(old) == n and all(r[2] is not None for r in old[1:])


# --- L7: minimum brake, deadband/release guard polarity, one-axis forgetting, locked den floor ---

def test_l7_a1_law_never_releases_fully():
  # A1. The clip was U_MAX 0.0, so once the car reached the stop point with a released command and
  # the measured decel led the model, u_out clamped at exactly 0.000 and idle creep pushed the car
  # (W-LAWQ1 A-1 table: u_out 0.000 on 4d7--16, 991.0-991.7). The clip is now U_MAX = -0.15.
  assert SL.U_MAX == -0.15
  law = SL.StopLaw(0.0, [0.0] * (SL.ND + 1))       # entry with the brake released
  law.th0 = 0.0
  law.th1 = 0.0
  us = []
  for _ in range(60):
    u = law.step(0.02, -0.35, 0.02)                # at the stop point, measured decel ahead of the model
    law.commit(u)
    us.append(u)
  assert all(u < 0.0 for u in us), max(us)          # base's first tick is exactly 0.000
  # U_MAX is the clamp the rate limiter walks to, and it does get there
  assert us[-1] <= SL.U_MAX + 1e-12, us[-1]
  clamped = [k for k, u in enumerate(us) if abs(u - SL.U_MAX) < 1e-12]
  assert clamped, "U_MAX never bound"
  assert max(us) - min(us) <= SL.DU_LIM * SL.DT * (len(us) + 1) + 1e-9


def test_l7_a2_deadband_guard_polarity():
  # A2. The guard vetoed only res > 0, so a res < 0 at small |u| walked th1 to -0.479 (W-LAWQ1
  # 991.499). Now res < 0 is vetoed too, and a +res may only correct a negative th1.
  def run(res, th1_0, u_db=-0.2):
    law = SL.StopLaw(-0.5, [u_db] * (SL.ND + 1))
    law.v_prev = 1.0
    law.th1 = th1_0
    law._adapt(-0.5)
    before = law.th1
    law._adapt(-0.5 + res)
    return before, law.th1

  assert abs(SL.G * -0.2) < SL.U_DB
  # a res < 0 no longer moves th1 inside the deadband
  assert run(-0.5, 0.0) == (0.0, 0.0)
  # disconfirm the old polarity on the state that used to move it
  assert run(+0.5, 0.0) == (0.0, 0.0)
  # a negative th1 is still correctable by a +res
  b, a = run(+0.5, -0.20)
  assert a > b
  # the new floor holds
  assert SL.TH_LO == (-0.25, -0.40)
  law = SL.StopLaw(-1.0, [-0.2] * (SL.ND + 1))
  law.v_prev = 1.0
  for _ in range(600):
    law._adapt(-1.5)
  assert law.th1 >= -0.40 - 1e-12, law.th1


def _rel_prep(locked):
  """A law with the th1 axis excited, a command outside the deadband, and a fast release pending
  (u_d > u_f + FU_REL), so the release guard is the only thing deciding the update."""
  law = SL.StopLaw(-0.5, [-0.5] * (SL.ND + 1))
  law.v_prev = 1.0
  for k in range(40):                      # excite fw_s below W_V_HI
    u = law.step(max(0.2, 1.6 - 0.01 * k), -0.5, 6.0)
    law.commit(u)
  law.uh = [-0.5] * (2 * SL.ND + 2)        # u_d = G*-0.5, |u_d| > U_DB
  law.u_f = SL.G * -1.0                    # u_d > u_f + FU_REL
  law.locked = locked
  return law


def _rel_step(law, res):
  """One _adapt whose residual is exactly `res`, built from this law's own prediction."""
  p0, p1 = law.fu_s, law.fw_s
  return law._adapt(law.fb_s + p0 * law.th0 + p1 * law.th1 + res)


def test_l7_a4a_release_guard_runs_on_locked_ticks():
  # A4a. The guard skipped every locked tick, so a locked fast release with res > 0 moved th1
  # (-0.043 -> +0.231 on 4d6--6). The guard now runs while locked and vetoes that false +res; with the
  # build-lag veto added it is unconditional, so a locked fast release is frozen for both res signs.
  law = _rel_prep(True)
  before = law.th1
  _rel_step(law, +0.30)
  assert law.th1 == before, (before, law.th1)     # base moves th1 up here
  law = _rel_prep(True)
  before = law.th1
  _rel_step(law, -0.30)
  assert law.th1 == before                        # BFE14: the fast-release veto no longer spares a locked -res
  law = _rel_prep(False)
  before = law.th1
  _rel_step(law, +0.30)
  assert law.th1 == before
  law = _rel_prep(False)
  before = law.th1
  _rel_step(law, -0.30)
  assert law.th1 == before                        # unlocked res < 0 keeps today's veto


@pytest.mark.usefixtures("_hard_target")
def test_l7_a3_locked_den_floor():
  # A3. The locked branch floored den_l at DEN_FLOOR 0.05, so a_kin blew up once d_stop went
  # negative (-0.4^2/(2*0.05) = -1.6, and -1.40 after the J_FIRM slew). It floors at DEN_LOCK 0.35
  # now, so the locked hold stays at A_H; the pre-lock q path and the lead guard keep DEN_FLOOR.
  assert SL.DEN_LOCK == 0.35
  assert SL.DEN_FLOOR == 0.05
  assert -0.4 ** 2 / (2.0 * SL.DEN_LOCK) > SL.A_H
  assert -0.4 ** 2 / (2.0 * SL.DEN_FLOOR) < SL.A_H

  law = SL.StopLaw(-0.7, [-0.7] * (SL.ND + 1), 0.3)
  law.locked = True
  law.r_prev = SL.A_H
  r = None
  for _ in range(300):
    r = law._ref(0.4, -0.1)
  assert r == pytest.approx(SL.A_H), r            # base reached -1.40 here

  # the lead guard still floors at DEN_FLOOR through its own 0.05 clip and still binds
  ctl = SL.StopCtl(V_ENTER_MIN=0.0, NEED_PLAN_BRAKE=False)
  for _ in range(30):
    ctl.commit(-0.8)
  ctl.update(True, 1.5, -0.5, True, 6.0, 0.0, -1.0, INF)   # enter the law normally
  ctl.law = SL.StopLaw(-0.5, [-0.5] * 64)                  # fresh law: the guard is what binds
  u = ctl.update(True, 1.5, -0.5, True, 3.1, 0.0, -1.0, INF)
  assert ctl.n_guard == 1
  assert u is not None and u < SL.A_H, u


def test_p18_creeping_lead_matching_ego_speed_never_enters():
  """Regression for 000004e3 seg 7: a rolling lead matched closely by ego speed must not trigger StopLaw."""
  ctl = SL.StopCtl(GAP=4.3)
  _warm(ctl, u=-0.4)
  # Ego creeping at 1.22 -> 1.02 behind lead rolling at 0.92 -> 0.65 (closing speed 0.30..0.47 < DV_ENTER).
  for k in range(100):
    v = 1.22 - 0.002 * k
    vl = 0.92 if k < 20 else 0.68
    u = ctl.update(True, v, -0.3, True, 5.7 - 0.004 * k, vl, -0.45, INF)
    assert u is None, (k, v, vl, u)
    ctl.commit(-0.4)
  assert ctl.n_enter == 0

  # Behind a genuinely stopped lead (v_lead < VL_STILL), slow ego approach still enters normally.
  ctl2 = SL.StopCtl(GAP=4.3)
  _warm(ctl2, u=-0.4)
  u2 = ctl2.update(True, 1.15, -0.3, True, 5.5, 0.30, -0.45, INF)
  assert u2 is not None and ctl2.n_enter == 1


def test_p19_rolling_lead_at_high_closing_speed_never_slams():
  """Regression for 000004e5 seg 7: a lead still rolling at 0.6..0.95 m/s must not trigger stationary StopLaw."""
  ctl = SL.StopCtl(GAP=4.3)
  _warm(ctl, u=-1.06)
  # Ego approaching at 2.52 -> 1.70 m/s behind lead rolling at 0.95 -> 0.62 m/s (d=7.02 -> 5.98 m).
  for k in range(150):
    v = max(1.1, 2.52 - 0.008 * k)
    vl = max(0.55, 0.95 - 0.0025 * k)
    d = max(5.6, 7.02 - 0.009 * k)
    u = ctl.update(True, v, -1.1, True, d, vl, -0.90, INF)
    assert u is None, (k, v, vl, u)
    ctl.commit(-0.90)
  assert ctl.n_enter == 0

  # Once the lead genuinely slows below VL_IN (0.5 m/s), StopLaw still takes over immediately.
  u_stop = ctl.update(True, 2.1, -1.0, True, 6.8, 0.45, -0.90, INF)
  assert u_stop is not None and ctl.n_enter == 1


def test_release_after_lead_go_clears_faster_and_ramps_positive_accel(monkeypatch):
  """Regression for 000004e3 seg 7: departing lead release avoids dead-stop hold and 1-tick accel surge."""
  silence_cloudlog(monkeypatch)
  control, _ = make_control(monkeypatch)
  control._stop_ctl = None
  plant = NominalPlant(0.30, a0=-0.45)
  for _ in range(25):
    cs, plan, radar = tick_inputs(plant, 10.0, lead_status=True, v_lead=2.0, a_target=0.0,
                                  v_target_now=plant.v, should_stop=False)
    control.update(True, cs, plan, LIMITS, AGE, radar)
  assert control.long_control_state == LongCtrlState.pid
  control._stop_release = -1.62
  outs = [-1.62]
  for _ in range(120):
    cs, plan, radar = tick_inputs(plant, 8.0, lead_status=True, v_lead=3.0, a_target=1.40,
                                  v_target_now=plant.v + 0.8, should_stop=False)
    outs.append(float(control.update(True, cs, plan, LIMITS, AGE, radar)[0]))
  t_zero = next((i * DT_CTRL for i, u in enumerate(outs) if u >= 0.0), 99.0)
  assert t_zero <= 0.45, f"brake release too slow: {t_zero:.2f}s"
  diffs = np.diff(outs)
  max_jerk = float(np.max(diffs)) / DT_CTRL
  assert max_jerk <= lc.STOP_LAW_RELEASE_GO_JERK + 1e-6, f"1-tick accel surge: {max_jerk:.1f} m/s^3"
  # Positive ramp obeys STOP_LAW_GO_JERK once above zero.
  pos_idx = next(i for i, u in enumerate(outs) if u >= 0.0)
  pos_diffs = np.diff(outs[pos_idx:])
  assert float(np.max(pos_diffs)) <= lc.STOP_LAW_GO_JERK * DT_CTRL + 1e-9
  assert outs[-1] > 1.0, f"did not smoothly hand over to positive accel: {outs[-1]}"


# --- BFE1: the pre-freeze ease on law-owned lead stops ---

def _kin_ticks(v0, d0, a, n):
  """Kinematic ticks at a constant decel: one update-kwargs dict per tick, (v, d_rel) integrated at DT."""
  out, v, d = [], float(v0), float(d0)
  for _ in range(n):
    out.append(dict(v=v, d_rel=d, a=a))
    v = max(0.0, v + a * SL.DT)
    d = max(0.0, d - v * SL.DT)
  return out


def _law_run(ctl, ticks, stop_on_frozen=False):
  """Drive a StopCtl that is in charge on every tick; one row of observed state per tick."""
  rows = []
  for kw in ticks:
    args = dict(d_rel=6.0, a=-0.7, v_lead=0.0, a_target=-0.7)
    args.update(kw)
    n_prev = ctl.n_ease
    u = ctl.update(True, args["v"], args["a"], True, args["d_rel"], args["v_lead"], args["a_target"], INF)
    assert u is not None, args
    rows.append(dict(args=args, u=u, eased=ctl.n_ease > n_prev, armed=ctl.ease_armed,
                     aborted=ctl.ease_aborted, frozen=ctl.frozen, t_flag=ctl.t_flag,
                     u_cap=ctl.u_ease_cap, u_out=ctl.u_out, uh=len(ctl.law.uh), n_guard=ctl.n_guard))
    ctl.commit(u)
    if stop_on_frozen and ctl.frozen:
      break
  return rows


def _armed_ctl(monkeypatch):
  """A StopCtl whose law is locked and inside T_FLAG with the ease armed and not aborted.
  The RLS is held flat (th0 = th1 = 0) by pinning SL.P0 to (0.0, 0.0), so the ease cap is (A_EASE - C)/G."""
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  _warm(c)
  ticks = _kin_ticks(1.5, 8.8, -0.7, 115)          # v 1.5 -> 0.695, T_FLAG entered near the end
  rows = _law_run(c, ticks)
  assert c.ease_armed and not c.ease_aborted and not c.frozen
  assert sum(r["eased"] for r in rows) > 5
  return c, rows


@pytest.mark.usefixtures("_hard_target")
def test_e1_ease_arms_and_ramps_to_the_flat_cap(monkeypatch):
  # Flat RLS forced by pinning SL.P0 = (0.0, 0.0): k0 = k1 = 0, th0 = th1 = 0 for the whole run.
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  _warm(c)
  rows = _law_run(c, _kin_ticks(1.5, 8.8, -0.7, 400), stop_on_frozen=True)
  armed_at = next(i for i, r in enumerate(rows) if r["armed"])
  assert all(not r["aborted"] for r in rows)
  assert c.n_ease == sum(r["eased"] for r in rows) > 5
  # One-way, rate-limited, all the way from the arming tick to the freeze.
  for prev, cur in zip(rows[armed_at:], rows[armed_at + 1:]):
    assert -1e-12 <= cur["u"] - prev["u"] <= SL.DU_EASE * SL.DT + 1e-12, (prev, cur)
  # The freeze holds the eased value, at the flat (A_EASE - C)/G cap.
  frozen = rows[-1]
  assert frozen["frozen"] and frozen["t_flag"] >= SL.CFG["T_FLAG"] - 1e-9
  # The freeze holds the eased value at the flat (A_EASE - C)/G cap: (-0.45 - 0.0664618)/0.9335664 = -0.5532.
  assert -0.5534 <= frozen["u"] <= -0.5530, frozen["u"]
  assert frozen["u"] == pytest.approx(frozen["u_cap"], abs=1e-12)
  # Frozen ticks are the held command, bit-exact.
  more = _law_run(c, [dict(v=0.6, d_rel=7.0, a=-0.7)] * 20)
  assert all(r["u"] == frozen["u"] and r["u"] == r["u_out"] for r in more)


@pytest.mark.parametrize("th1, expected", [(0.20, -0.68)])
@pytest.mark.usefixtures("_hard_target")
def test_e2_rls_cap_at_arm(monkeypatch, th1, expected):
  # The ease is armed only at v = 0.60 (a = -0.49 keeps it above EASE_A_GATE until then), so the cap
  # is inverted from dw(0.60) = 0.9032 and the pinned th1, then clamped to [U_EASE_MIN, U_EASE_MAX].
  # At A_EASE = -0.45 th1 +0.20 -> -0.7466 -> U_EASE_MIN -0.68.
  # (th1 = -0.30 clamps the other way and never arms: see test_e2b.)
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  _warm(c)
  # v 1.5 -> 0.60, t_flag 0.38 at the last tick
  ticks = [dict(k, a=-0.49) for k in _kin_ticks(1.5, 7.49, -0.50, 181)]
  _law_run(c, ticks[:1])
  c.law.th1 = th1
  mid = _law_run(c, ticks[1:180])
  assert not c.ease_armed and not c.frozen and abs(c.law.th1 - th1) < 1e-12
  rows = _law_run(c, [dict(ticks[180], a=-0.62)])
  assert rows[0]["armed"] and not rows[0]["aborted"]
  assert c.u_ease_cap == pytest.approx(expected, abs=1e-3)
  # Max-blend: the law releases at its full DU_LIM rate, outrunning the DU_EASE ramp, so u is the law step, under the cap.
  assert rows[0]["u"] == pytest.approx(mid[-1]["u"] + SL.DU_LIM * SL.DT, abs=1e-12)
  assert rows[0]["u"] <= c.u_ease_cap + 1e-9


@pytest.mark.usefixtures("_hard_target")
def test_e2b_ease_needs_a_law_command_firmer_than_the_cap(monkeypatch):
  # th1 = -0.30 inverts the cap to u_rls -0.263, which clamps to U_EASE_MAX -0.55; the law command on the
  # arm tick is already softer (-0.365), so there is nothing to ease and the ease does not arm.
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  _warm(c)
  ticks = _kin_ticks(1.5, 7.49, -0.50, 181)        # v 1.5 -> 0.60, t_flag 0.38 at the last tick
  _law_run(c, ticks[:1])
  c.law.th1 = -0.30
  _law_run(c, ticks[1:180])
  assert not c.ease_armed and not c.frozen and abs(c.law.th1 + 0.30) < 1e-12
  u_before = c.law.u_prev
  rows = _law_run(c, [dict(ticks[180], a=-0.62)])
  assert not rows[0]["armed"]
  assert u_before >= SL.U_EASE_MAX - 1e-6
  assert u_before == pytest.approx(-0.365384, abs=1e-5)


@pytest.mark.usefixtures("_old_law")
def test_e3_glide_does_not_latch_the_abort(monkeypatch):
  # The A1 bug: the glide before V_FLAG runs at -0.14..-0.27 (above EASE_A_ABORT) and latched the abort
  # before the ease could arm. The abort is judged only once armed.
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  _warm(c)
  ticks = [dict(v=1.05 - 0.01 * k, d_rel=6.0, a=-0.20) for k in range(11)]      # 1.05 -> 0.95
  ticks += [dict(v=0.94 - 0.01 * k, d_rel=6.0, a=-0.20) for k in range(18)]     # 0.94 -> 0.77, crosses V_FLAG
  rows = _law_run(c, ticks)
  assert not any(r["armed"] for r in rows)
  assert not c.ease_aborted
  rows = _law_run(c, [dict(v=0.70, d_rel=6.0, a=-0.62)])
  assert rows[0]["armed"] and not rows[0]["aborted"]


@pytest.mark.usefixtures("_hard_target")
def test_e4_aborts_after_arming(monkeypatch):
  # (a) the decel collapses while still rolling, (b) the lead closes, (c) the lead is inside the ease floor,
  # (d) the lead guard binds. Each aborts; the next tick is the ordinary law step, not the ease.
  cases = {
    "a_collapse": dict(v=0.50, d_rel=6.5, a=-0.20),
    "lead_closing": dict(v=0.60, d_rel=6.5, a=-0.70, v_lead=-0.30),
    "lead_close": dict(v=0.50, d_rel=4.20, a=-0.70),
    "guard": dict(v=0.70, d_rel=3.30, a=-0.70),
  }
  for name, kw in cases.items():
    c, _ = _armed_ctl(monkeypatch)
    uh0 = len(c.law.uh)
    stim = _law_run(c, [kw])
    assert stim[0]["aborted"], name
    assert not stim[0]["eased"], name
    if name == "guard":
      assert stim[0]["n_guard"] == 1
      g = -(kw["v"] ** 2) / (2.0 * (3.30 - SL.CFG["D_MIN"]))
      assert stim[0]["u"] == pytest.approx(g, abs=1e-12)
    nxt = _law_run(c, [dict(v=kw["v"], d_rel=kw["d_rel"], a=-0.70)])
    assert not nxt[0]["eased"] and nxt[0]["armed"], name
    assert len(c.law.uh) == uh0 + 2, name          # exactly one history sample per tick


@pytest.mark.usefixtures("_old_law")
def test_e6_freeze_holds_the_eased_command(monkeypatch):
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  _warm(c)
  rows = _law_run(c, _kin_ticks(1.5, 8.8, -0.7, 400), stop_on_frozen=True)
  assert rows[-1]["frozen"] and c.t_flag >= SL.CFG["T_FLAG"] - 1e-9
  u_f = rows[-1]["u"]
  assert u_f == rows[-1]["u_out"] and c.u_out == u_f
  # The freeze outranks the ease: the ease is never re-entered once frozen.
  more = _law_run(c, [dict(v=0.5, d_rel=7.0, a=-0.7)] * 10)
  assert all(r["u"] == u_f and not r["eased"] for r in more)
  assert c.n_ease == sum(r["eased"] for r in rows)


@pytest.mark.usefixtures("_hard_target")
def test_e7_small_raw_dip_no_veto_kin_abort(monkeypatch):
  # room_ease is filtered like d_stop; only the raw d_min_live dip vetoes. A 4.36 m trough (0.14 m below the
  # filtered 4.50 m position) must not close a window whose filtered room is 0.114 m.
  c, _ = _armed_ctl(monkeypatch)
  eps0 = SL.EPS_KIN
  monkeypatch.setattr(SL, "EPS_KIN", 99.0)
  v = 0.60
  c.filt.x_f = c.s_ego + v * SL.DT + 4.50
  r = _law_run(c, [dict(v=v, d_rel=4.36, a=-0.7)])[0]
  assert not r["aborted"]
  assert c.d_eff == pytest.approx(4.495, abs=2e-3)
  # Filtered room 0.114 m at 0.60 m/s needs -1.58 m/s^2 (u_kin -1.76), so the BFC8 u_kin abort hands back to the law.
  monkeypatch.setattr(SL, "EPS_KIN", eps0)
  c, _ = _armed_ctl(monkeypatch)
  c.filt.x_f = c.s_ego + v * SL.DT + 4.50
  r = _law_run(c, [dict(v=v, d_rel=4.36, a=-0.7)])[0]
  assert r["aborted"] and not r["eased"]
  assert c.d_eff == pytest.approx(4.495, abs=2e-3)
  # The raw distance itself below d_ease_min (4.3 m) is the hard veto.
  c, _ = _armed_ctl(monkeypatch)
  c.filt.x_f = c.s_ego + v * SL.DT + 4.50
  r = _law_run(c, [dict(v=v, d_rel=4.25, a=-0.7)])[0]
  assert r["aborted"] and not r["eased"]


@pytest.mark.usefixtures("_hard_target")
def test_e8_freeze_blocks_a_late_abort(monkeypatch):
  # The frozen ticks hold u_out, so a veto that arrives after the freeze only decides the roll-hold hand-off
  # flag; it must not latch the abort (which would clear that flag).
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  _warm(c)
  rows = _law_run(c, _kin_ticks(1.5, 8.8, -0.7, 400), stop_on_frozen=True)
  assert c.frozen and c.ease_armed and not c.ease_aborted
  r = _law_run(c, [dict(v=0.5, d_rel=7.0, a=-0.7, v_lead=-0.30)])[0]
  assert not r["aborted"] and r["frozen"] and r["u"] == rows[-1]["u"]


# --- BFE2: the max-blend ease (E0m) never brakes deeper than the step-only BASE law ---

import copy
import importlib.util


def _load_stop_law_module(tag, gate=None):
  """A second, independent import of the same stop_law.py source file; optional EASE_A_GATE override."""
  path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "lib", "stop_law.py"))
  spec = importlib.util.spec_from_file_location(tag, path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  if gate is not None:
    mod.EASE_A_GATE = gate
  mod.P0 = (0.0, 0.0)
  return mod


def _mb_run(SLM, ticks, force=None):
  """Drive one StopCtl on every tick, observing the ease state per tick (spec_m.py run())."""
  c = SLM.StopCtl()
  for _ in range(30):
    c.commit(-0.8)
  rows, forced = [], False
  for kw in ticks:
    if force and not forced and c.law is not None and kw["v"] < SLM.CFG["V_FLAG"]:
      force(c)
      forced = True
    n0 = c.n_ease
    u = c.update(True, kw["v"], kw["a"], True, kw["d_rel"], 0.0, -0.7, INF)
    rows.append(dict(u=u, eased=c.n_ease > n0, armed=c.ease_armed, ab=c.ease_aborted, fr=c.frozen,
                     acted=c.ease_acted, cap=c.u_ease_cap))
    c.commit(u if u is not None else kw["a"])
    if c.frozen and len(rows) > 5 and rows[-2]["fr"]:
      break
  return c, rows


def _force_rel(c):
  c.law.u_prev = -0.383            # S2: the law is already above the cap when the window opens


def _force_deep(c):
  c.law.u_prev = -1.30             # S5: the law is deep but its reference is soft, so it releases fast
  c.law.r_prev = -0.40


@pytest.mark.parametrize("name, v0, d0, a, force", [
  ("S1 flat a-0.7", 1.5, 8.8, -0.7, None),
  ("S1b a-0.9", 1.6, 8.0, -0.9, None),
  ("S1c a-0.6", 1.4, 7.2, -0.6, None),
  ("S2 u_prev -0.383", 1.5, 8.8, -0.7, _force_rel),
  ("S5 deep+soft ref", 1.5, 8.8, -0.7, _force_deep),
])
@pytest.mark.usefixtures("_hard_target")
def test_ease_max_blend_never_deeper_than_base(monkeypatch, name, v0, d0, a, force):
  # BASE is the same module with EASE_A_GATE = -99.0, so the ease never arms and the step-only law
  # owns the command: the max-blend command must never be below that reference.
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  base = _load_stop_law_module("stop_law_base_bfe2", gate=-99.0)
  monkeypatch.setattr(base, "P0", (0.0, 0.0))
  monkeypatch.setattr(base, "A_SOFT", SL.A_SOFT)
  monkeypatch.setattr(base, "TABLE_LAW", SL.TABLE_LAW)
  ticks = _kin_ticks(v0, d0, a, 600)
  _, ob = _mb_run(base, ticks, force)
  cm, om = _mb_run(SL, ticks, force)
  n = min(len(ob), len(om))
  # Law-on ticks only: the ease never brakes deeper than BASE anywhere.
  idx = [i for i in range(n) if ob[i]["u"] is not None and om[i]["u"] is not None]
  assert idx, name
  deeper = [i for i in idx if om[i]["u"] < ob[i]["u"] - 1e-9]
  assert not deeper, (name, deeper)
  # Every eased tick steps up by at most DU_EASE * DT and never above the cap.
  ez = [i for i in range(1, n) if om[i]["eased"]]
  bad_step = [i for i in ez if not (-1e-12 <= om[i]["u"] - om[i - 1]["u"] <= SL.DU_EASE * SL.DT + 1e-12)]
  assert not bad_step, (name, bad_step)
  over_cap = [i for i in ez if om[i]["u"] > om[i]["cap"] + 1e-9]
  assert not over_cap, (name, over_cap)
  # No ghost arm (frozen with an armed ease that never acted), and the ease actually won a tick.
  assert not (cm.frozen and cm.ease_armed and not cm.ease_aborted and cm.n_ease == 0), name
  assert cm.ease_acted, name


@pytest.mark.usefixtures("_hard_target")
def test_ease_same_tick_cap_abort_equals_law_step(monkeypatch):
  # spec_m.py S6: on the tick the cap abort latches, the max-blend command must equal a plain law step
  # from the same state, and the abort must not consume an ease tick.
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  c = SL.StopCtl()
  for _ in range(30):
    c.commit(-0.8)
  hit = None
  for kw in _kin_ticks(1.5, 8.8, -0.7, 600):
    if c.law is not None and c.ease_armed and not c.ease_aborted and not c.frozen and kw["v"] < SL.CFG["V_FLAG"]:
      c.law.u_prev = c.u_ease_cap - 0.01        # law sits 0.01 under the cap and releases hard
      c.law.uh[-1] = c.law.u_prev
      c.law.r_prev = 0.5
      n_before = c.n_ease
      sh = copy.deepcopy(c)
      u = c.update(True, kw["v"], kw["a"], True, kw["d_rel"], 0.0, -0.7, INF)
      sh.ease_aborted = True
      us = sh.update(True, kw["v"], kw["a"], True, kw["d_rel"], 0.0, -0.7, INF)
      hit = (u, us, c.ease_aborted, c.n_ease, n_before)
      break
    u = c.update(True, kw["v"], kw["a"], True, kw["d_rel"], 0.0, -0.7, INF)
    c.commit(u if u is not None else kw["a"])
  assert hit is not None
  u, us, aborted, n_ease, n_before = hit
  assert abs(u - us) < 1e-12, (u, us)
  assert aborted
  assert n_ease == n_before


# --- W-BFE14: CAND_C_U55_SYM (NEON_BFE13 Q2) — floor soften, RLS lag vetoes, ease retune ---

def _bfe14_warm(law, n, u, a_m):
  for _ in range(n):
    law.uh.append(u)
    law._adapt(a_m)


@pytest.mark.usefixtures("_hard_target")
def test_bfe14_t1_floor_latch_targets_a_floor():
  # Floor latch (v <= V_FLOOR, q < Q_LATCH): the locked target softens to A_FLOOR, not A_H.
  law = SL.StopLaw(-0.15, [-0.15] * (SL.ND + 1))
  for _ in range(300):
    r = law._ref(0.99, 5.0)
  assert law.locked
  assert law.floor_latched
  assert abs(r - SL.A_FLOOR) < 1e-9, r


def test_bfe14_t2_q_lock_still_targets_a_h():
  # The q-lock (q >= Q_LATCH at v > V_LOCK) is not a floor latch: A_H is kept.
  law = SL.StopLaw(-0.15, [-0.15] * (SL.ND + 1))
  for _ in range(300):
    r = law._ref(1.5, 1.8)
  assert law.locked
  assert not law.floor_latched
  assert abs(r - SL.A_H) < 1e-9, r


def test_bfe14_t3_kinematics_win_over_floor():
  # A floor-latched hold never runs softer than a_kin: a close stop point firms past A_FLOOR.
  law = SL.StopLaw(-0.15, [-0.15] * (SL.ND + 1))
  for _ in range(300):
    law._ref(0.99, 5.0)
  assert law.floor_latched
  for _ in range(300):
    r = law._ref(0.9, 0.6)
  assert abs(r - (-0.886)) < 1e-3, r


@pytest.mark.parametrize("locked", [False, True])
def test_bfe14_t4_build_lag_veto(locked):
  # A build/refill lag (u_d well below u_f) freezes th0/th1 whatever the lock state.
  law = SL.StopLaw(-0.4, [-0.5] * (SL.ND + 1))
  law.v_prev = 1.5
  law.locked = locked
  _bfe14_warm(law, 300, -0.5, -0.4)
  ref = None
  for k in range(60):
    law.uh.append(-1.2)
    law._adapt(-0.4)
    if k == SL.ND - 1:
      ref = (law.th0, law.th1)
  assert abs(law.th0 - ref[0]) < 1e-12 and abs(law.th1 - ref[1]) < 1e-12, (ref, law.th0, law.th1)


def test_bfe14_t4b_build_veto_ends():
  # The veto is transient, not permanent: the first th change comes once u_f has fallen into the band.
  law = SL.StopLaw(-0.4, [-0.5] * (SL.ND + 1))
  law.v_prev = 1.5
  _bfe14_warm(law, 300, -0.5, -0.4)
  prev = (law.th0, law.th1)
  first = None
  for k in range(200):
    law.uh.append(-1.2)
    law._adapt(-0.4)
    cur = (law.th0, law.th1)
    if first is None and k >= SL.ND and cur != prev:
      first = k
    prev = cur
  assert first == 115, first


@pytest.mark.parametrize("locked", [False, True])
def test_bfe14_t5_release_lag_veto(locked):
  # A fast release (u_d well above u_f) freezes th0/th1 on locked ticks too (the old loophole).
  law = SL.StopLaw(-1.1, [-1.2] * (SL.ND + 1))
  law.v_prev = 1.5
  law.locked = locked
  _bfe14_warm(law, 300, -1.2, -1.1)
  ref = None
  for k in range(60):
    law.uh.append(-0.45)
    law._adapt(-1.1)
    if k == SL.ND - 1:
      ref = (law.th0, law.th1)
  assert abs(law.th0 - ref[0]) < 1e-12 and abs(law.th1 - ref[1]) < 1e-12, (ref, law.th0, law.th1)
  assert abs(ref[0] - 0.034375) < 1e-6, ref
  assert abs(ref[1] - (-0.022271)) < 1e-6, ref


def test_bfe14_t6_constants():
  assert SL.A_FLOOR == -0.55
  assert SL.FU_BUILD == 0.12
  assert SL.A_EASE == -0.45
  assert SL.U_EASE_MAX == -0.55
  assert SL.U_EASE_MIN == -0.68


# --- the soft end: the locked target eases on to A_SOFT, RollCatch looks after the held command ---
def _settled_ref(v, d_stop, soft_ok=True):
  law = SL.StopLaw(-0.6, [-0.6] * 64, SL.CFG["TOL_LOCK"])
  law.locked, law.soft_ok = True, soft_ok
  for _ in range(300):
    r = law._ref(v, d_stop)
  return r


def _near_rest(v_end):
  """A law that has brought the car from 1.5 m/s down to v_end, 6 m behind a lead at rest."""
  c = SL.StopCtl()
  _warm(c)
  rows = _law_run(c, _kin_ticks(1.5, 7.49, -0.70, int(round((1.5 - v_end) / 0.70 / SL.DT))))
  return c, rows[-1]["u"]


@pytest.mark.parametrize("v", [0.9, 0.5, 0.25])
def test_a_short_lead_drop_out_near_rest_keeps_the_brake(v):
  c, u0 = _near_rest(v)
  law, d_eff = c.law, c.d_eff
  n = int(round(SL.T_LOST / SL.DT))
  for _ in range(n):
    u = c.update(True, v, -0.6, False, None, float("nan"), -0.7, INF)
    assert u == pytest.approx(u0) and c.law is law
    c.commit(u)
  # Back again: the same stop goes on, and the next drop-out has its own time.
  u = c.update(True, v, -0.6, True, d_eff, 0.0, -0.7, INF)
  assert c.law is law and abs(u - u0) <= SL.DU_LIM * SL.DT + 1e-9
  c.commit(u)
  assert c.update(True, v, -0.6, False, None, float("nan"), -0.7, INF) is not None


def test_a_longer_drop_out_or_a_faster_car_ends_the_law():
  c, _ = _near_rest(0.5)
  n = int(round(SL.T_LOST / SL.DT))
  us = [c.update(True, 0.5, -0.6, False, None, float("nan"), -0.7, INF) for _ in range(n + 1)]
  assert all(u is not None for u in us[:n]) and us[n] is None
  assert c.law is None and c.why == "lead"
  c, _ = _near_rest(1.1)
  assert c.update(True, 1.1, -0.6, False, None, float("nan"), -0.7, INF) is None and c.why == "lead"


@pytest.mark.parametrize("u0", [0.275, 0.0, -0.3])
def test_a_drop_out_does_not_keep_a_command_that_does_not_brake(u0):
  # Just started at 1.02 m/s the command still walks down from the plan's own: +0.275 was kept for 0.3 s.
  c, _ = _near_rest(0.9)
  c.commit(u0)
  assert c.update(True, 0.9, -0.4, False, None, float("nan"), -0.7, INF) is None and c.law is None


def test_a_drop_out_goes_on_to_a_harder_ordinary_command():
  c, u0 = _near_rest(0.5)
  for k in range(20):
    u = c.update(True, 0.5, -0.6, False, None, float("nan"), -0.7, u0 - 0.3)
    assert u == pytest.approx(max(u0 - 0.3, u0 - SL.DU_LIM * SL.DT * (k + 1)))
    c.commit(u)
  assert c.update(True, 0.5, -0.6, False, None, float("nan"), -0.7, 0.2) == pytest.approx(u0 - 0.3)


def test_a_drop_out_of_the_held_command_still_adds_brake_for_a_car_that_rolls_on():
  c, _ = _near_rest(0.2)
  assert c.frozen
  u0 = c.u_out
  for _ in range(20):
    u = c.update(True, 0.2, -0.05, False, None, float("nan"), -0.7, INF)
    c.commit(u)
  assert u0 - SL.CATCH_J * 0.2 - 1e-9 <= u < u0 - 0.02


def test_locked_target_is_soft_only_while_there_is_room():
  def need(v, d):
    return -v * v / (2.0 * (d - SL.X_CORR))

  assert _settled_ref(1.0, 2.5) == pytest.approx(SL.A_SOFT)                            # lots of room
  assert need(1.0, 1.6) * SL.SOFT_M == pytest.approx(-0.549, abs=1e-3)
  assert _settled_ref(1.0, 1.6) == pytest.approx(need(1.0, 1.6) * SL.SOFT_M)            # in between
  assert _settled_ref(1.0, 1.0) == pytest.approx(SL.A_H)                                # no room: the old target
  assert _settled_ref(1.5, 1.0) == pytest.approx(-1.5 ** 2 / (2.0 * (1.0 + SL.CFG["TOL_LOCK"] - SL.X_CORR)))
  # Never softer than what the car needs to stop in time.
  for v in (0.3, 0.6, 1.0, 1.5, 2.0):
    for d in (0.2, 0.5, 1.0, 2.0, 4.0):
      assert _settled_ref(v, d) <= -v * v / (2.0 * max(d + SL.CFG["TOL_LOCK"] - SL.X_CORR, SL.DEN_LOCK)) + 1e-9


def test_locked_target_is_not_soft_past_the_stop_point_or_with_the_lead_coming_closer():
  # The lead rolls back: v 0.44 m/s with d_stop -0.19 m released the brake from -0.83 to -0.55.
  assert _settled_ref(0.2, 0.01) == pytest.approx(SL.A_SOFT)
  for d_stop in (0.0, -0.1, -0.29, -1.0):
    assert _settled_ref(0.2, d_stop) == pytest.approx(SL.A_H)
  assert _settled_ref(1.0, 2.5, soft_ok=False) == pytest.approx(SL.A_H)


def test_a_lead_that_comes_closer_ends_the_soft_target_at_once():
  c = SL.StopCtl()
  _warm(c)
  for v_lead, ok in ((0.0, True), (SL.EASE_VL_CLOSE + 0.01, True), (SL.EASE_VL_CLOSE - 0.01, False), (0.0, True)):
    _law_run(c, [dict(k, v_lead=v_lead) for k in _kin_ticks(1.5, 7.49, -0.50, 1)])
    assert c.law.soft_ok is ok


@pytest.mark.parametrize("step", ["step", "ease_blend"])
def test_locked_command_keeps_a_firmer_floor(monkeypatch, step):
  # A car that already brakes much harder than its target asks for a release. Locked, it stops at U_LOCK_MAX.
  monkeypatch.setattr(SL, "P0", (0.0, 0.0))
  law = SL.StopLaw(-0.6, [-0.6] * 64, SL.CFG["TOL_LOCK"])
  law.locked = True
  for _ in range(100):
    u = law.step(0.3, -3.0, 4.0) if step == "step" else law.ease_blend(0.3, -3.0, 4.0, SL.U_EASE_MAX, SL.DU_EASE)[0]
  assert u == pytest.approx(SL.U_LOCK_MAX) and u < SL.U_MAX
  # Before the lock the glide may still go down to U_MAX.
  law = SL.StopLaw(-0.6, [-0.6] * 64, SL.CFG["TOL_LOCK"])
  for _ in range(100):
    u = law.step(1.5, -3.0, 40.0)
  assert not law.locked and u == pytest.approx(SL.U_MAX)


def _catch(rows, u=-0.55, gap=4.8):
  """rows: (v, a, d_rel, n) held for n ticks each. Returns the commands."""
  c, out = SL.RollCatch(gap), []
  for v, a, d_rel, n in rows:
    for _ in range(n):
      c.observe(a)
      u = c.step(v, a, d_rel, u)
      out.append(u)
  return out


def test_catch_waits_until_the_brake_has_eased():
  assert _catch([(0.6, -0.8, 6.0, 50)], u=-0.8) == [-0.8] * 50
  # Just easing on to a soft decel is no reason to brake more, letting go is.
  assert _catch([(0.6, -0.8, 6.0, 5), (0.5, -0.45, 6.0, 1), (0.4, -0.1, 6.0, 200)], u=-0.8)[-1] == SL.CATCH_U


def test_catch_holds_a_car_that_slows_down_softly():
  assert _catch([(0.6, -0.3, 6.0, 100)]) == [-0.55] * 100
  assert _catch([(0.6, -0.49, 6.0, 100)], u=-0.8) == [-0.8] * 100       # never less brake


def test_catch_looks_ahead_at_the_decel():
  # Same decel now, but the brake is letting go: more brake before the decel is gone.
  rows = [(0.6 - 0.003 * k, -0.45 + 0.004 * k, 6.0, 1) for k in range(40)]       # -0.45 -> -0.29, +0.4 m/s^3
  out = _catch(rows)
  assert out[-1] < -0.55 and rows[-1][1] < SL.CATCH_A
  # ... and it is building up: nothing more is needed, although the decel now is small.
  out = _catch([(0.6 - 0.003 * k, -0.1 - 0.006 * k, 6.0, 1) for k in range(40)])
  assert out[-1] == out[20] and rows[20][1] < SL.CATCH_A


def test_catch_range_check_works_before_the_brake_has_eased():
  # The larger of the two limits counts, also while the car still brakes firmly.
  assert _catch([(0.8, -0.8, 4.45, 5)], u=-0.8) == pytest.approx([-0.8 - SL.CATCH_J_HARD * SL.DT * (k + 1) for k in range(5)])
  assert _catch([(0.8, -0.8, 4.55, 5)], u=-0.8) == [-0.8] * 5
  assert _catch([(0.8, -0.8, 3.95, 5)], u=-0.8, gap=3.3)[-1] < -0.8
  assert _catch([(0.8, -0.8, 4.05, 5)], u=-0.8, gap=3.3) == [-0.8] * 5


def test_catch_only_adds_brake_and_limits_every_step():
  rng = np.random.default_rng(1)
  for _ in range(50):
    rows = [(float(rng.uniform(0, 1)), float(rng.uniform(-1.5, 0.5)), float(rng.uniform(3, 7)), 1) for _ in range(200)]
    u0 = float(rng.uniform(-2.0, -0.1))
    out = [u0] + _catch(rows, u=u0)
    assert float(np.max(np.diff(out))) <= 0.0
    assert float(np.min(np.diff(out))) >= -SL.CATCH_J_HARD * SL.DT - 1e-12
    assert min(out) >= min(u0, SL.CATCH_U_HARD)


def test_catch_runs_on_through_the_hand_off(monkeypatch):
  """The object that watched the brake in the pid state is the one that keeps the command in the stopping state."""
  silence_cloudlog(monkeypatch)
  control, _ = make_control(monkeypatch)
  seen = []

  def script(k, c, trace):
    seen.append((c.long_control_state, c._roll_catch, c._butter_ease_handoff, c._butter_standstill_confirmed))
    return None

  trace, plant = run_stop(control, script=script)
  pid = [s for s in seen if s[0] == LongCtrlState.pid and s[1] is not None]
  stopping = [s for s in seen if s[0] == LongCtrlState.stopping]
  assert pid and stopping and all(s[1] is pid[-1][1] for s in stopping)
  assert all(s[2] for s in stopping) and pid[-1][1].on
  # No step in the command where the state changes, and a soft end.
  k = next(i for i, r in enumerate(trace) if r["lcs"] == LongCtrlState.stopping)
  assert abs(trace[k]["out"] - trace[k - 1]["out"]) <= SL.CATCH_J_HARD * DT_CTRL + 1e-12
  assert plant.v == 0.0 and trace[-1]["gap"] >= 4.3


def test_catch_remembers_a_near_lead_while_it_is_lost():
  c = SL.RollCatch(4.8)
  u = c.step(0.8, -0.8, 4.3, -0.8)
  assert c.step(0.8, -0.8, None, u) == pytest.approx(u - SL.CATCH_J_HARD * SL.DT)
  c = SL.RollCatch(4.8)
  assert c.step(0.8, -0.8, None, -0.8) == -0.8 and c.step(0.8, -0.8, 6.0, -0.8) == -0.8


@pytest.mark.parametrize("before", [0, 10, 25])
def test_a_drop_out_across_the_hand_over_has_one_time(monkeypatch, before):
  """The lead is lost `before` ticks ahead of the hand-over and stays lost: RollCatch ends T_LOST after the loss."""
  silence_cloudlog(monkeypatch)
  control, _ = make_control(monkeypatch)
  trace, _ = run_stop(control)
  k_stop = next(r["k"] for r in trace if r["lcs"] == LongCtrlState.stopping)

  k0, held = k_stop - before, []
  control, _ = make_control(monkeypatch)

  def script(k, c, trace):
    if k > k0:
      held.append((c.stop_law_last or c._butter_ease_handoff, c._butter_ease_exit))
    return {"lead_status": k < k0}

  run_stop(control, script=script, n=k0 + 60)
  n = int(round(SL.T_LOST / DT_CTRL))
  assert [h for h, _ in held[:n]] == [True] * n and held[n] == (False, True)


def test_a_second_stop_gets_a_fresh_catch():
  c = K.StopCtl()
  _warm(c)
  first = c.catch
  _tick(c)
  assert c.catch is not first
  second = c.catch
  c.idle()
  assert c.catch is second            # LongControl may still be using it
  _warm(c)
  _tick(c)
  assert c.catch is not second and not c.catch.on


# --- TableLaw, the law in use ---
def _table_law(u=-0.8, a=-0.8):
  return SL.TableLaw(a, [u] * SL.UH_KEEP)


def test_table_shape():
  assert SL.TABLE_LAW
  assert len(SL.T_DECEL) == len(SL.T_K) == len(SL.T_V) and all(len(row) == len(SL.T_NEED) for row in SL.T_DECEL)
  assert list(SL.T_V) == sorted(set(SL.T_V)) and list(SL.T_NEED) == sorted(set(SL.T_NEED)) and SL.T_NEED[0] == 0.0
  for row in SL.T_DECEL:
    assert row[0] > 0.0 and all(a <= b for a, b in zip(row, row[1:], strict=False))          # needs more: never aims at less
  assert min(SL.T_K) >= 0.0 and SL.U_MIN < SL.U_LOCK_MAX < 0.0
  assert SL.U_LOCK_MAX <= SL.CATCH_U_LO                                        # the hand-off to the stopping state is no step


def test_table_decel_reads_the_table_and_holds_its_edges():
  for i, v in enumerate(SL.T_V):
    for j, need in enumerate(SL.T_NEED):
      assert SL.table_decel(v, need) == pytest.approx((SL.T_DECEL[i][j], SL.T_K[i]))
  assert SL.table_decel(0.0, 9.0) == pytest.approx((SL.T_DECEL[0][-1], SL.T_K[0]))
  assert SL.table_decel(5.5, 0.0) == pytest.approx((SL.T_DECEL[-1][0], SL.T_K[-1]))
  mid = SL.table_decel(0.5 * (SL.T_V[2] + SL.T_V[3]), 0.5 * (SL.T_NEED[1] + SL.T_NEED[2]))
  assert mid[0] == pytest.approx(np.mean([SL.T_DECEL[i][j] for i in (2, 3) for j in (1, 2)]))


@pytest.mark.parametrize("v", [0.2, 0.7, 1.5, 3.0, 5.0])
def test_table_law_bounds_rate_and_feedback(v):
  for d_stop in (-1.0, 0.0, 0.5, 3.0, 50.0):
    settled = []
    for a in (-2.5, -0.8, 0.0):
      law, u0 = _table_law(), -0.8
      for _ in range(200):
        u = law.step(v, a, d_stop)
        assert SL.U_MIN <= u <= SL.U_LOCK_MAX and abs(u - u0) <= SL.DU_LIM * SL.DT + 1e-9
        u0 = u
      settled.append(u)
    assert settled[0] >= settled[1] >= settled[2]                              # a car that brakes less gets more brake
  assert max(_settled_table(v, d) for d in (-1.0, 0.0)) <= min(_settled_table(v, d) for d in (5.0, 50.0))


def _settled_table(v, d_stop, a=-0.8):
  law = _table_law()
  return [law.step(v, a, d_stop) for _ in range(200)][-1]


def test_table_law_firms_gently_with_room_and_fast_without():
  """Creeping in a queue without any decel yet: the aim and the feedback build up with the needed decel, easing is free."""
  def aims(v, d_stop, a0, a, n=20):
    law, out = _table_law(0.0, a0), []
    for _ in range(n):
      law.step(v, a, d_stop)
      out.append(law.r)
    return np.diff([a0, *out])

  room, tight = aims(1.5, 3.0, 0.0, 0.0), aims(1.5, 0.2, 0.0, 0.0)
  need = [1.5 ** 2 / (2.0 * (d - SL.X_CORR + SL.T_ROOM)) for d in (3.0, 0.2)]
  assert room[:10] == pytest.approx(-SL.T_FIRM * need[0] * SL.DT) and tight[:10] == pytest.approx(-SL.T_FIRM * need[1] * SL.DT)
  assert room.min() >= -0.012 and tight.min() < 3.0 * room.min()
  assert aims(0.7, 3.0, -1.5, -1.5)[0] > 0.3                                   # easing is not held back
  law = _table_law()
  for _ in range(300):
    u = law.step(1.5, 0.3, 3.0)
  assert u == pytest.approx((law.r - SL.C) / SL.G - SL.T_FB)                   # a car that does not answer at all


def test_table_law_starts_from_no_decel_when_the_car_still_speeds_up():
  runs = [_table_law(0.0, a0) for a0 in (0.0, 0.3)]
  assert [law.step(2.0, 0.0, 4.5) for law in runs][0] == runs[1].u_prev and runs[0].r == runs[1].r


def test_table_law_only_adds_brake_after_the_timer():
  """Frozen, the command holds while the law wants less brake and follows it while it wants more."""
  c = SL.StopCtl()
  _warm(c)
  _law_run(c, _kin_ticks(1.5, 8.8, -0.7, 400), stop_on_frozen=True)
  u0 = c.u_out
  soft = _law_run(c, [{"v": 0.5, "d_rel": 7.0, "a": -1.2}] * 30)
  assert all(r["u"] == u0 for r in soft)
  firm = [r["u"] for r in _law_run(c, [{"v": 0.5, "d_rel": 5.4, "a": -0.45}] * 30)]
  steps = np.diff([u0, *firm])
  assert firm[-1] < u0 - 0.1 and steps.max() <= 1e-9 and steps.min() >= -SL.T_J_HELD * SL.DT - 1e-9
  back = _law_run(c, [{"v": 0.4, "d_rel": 5.3, "a": -1.2}] * 30)
  assert back[-1]["u"] == pytest.approx(firm[-1])


def test_a_bump_after_the_timer_adds_little_brake():
  """The held command never eases again, so a short bump in the measured accel must not firm it much."""
  c = SL.StopCtl()
  _warm(c)
  _law_run(c, _kin_ticks(1.5, 8.8, -0.7, 400), stop_on_frozen=True)
  calm = {"v": 0.4, "d_rel": 6.5, "a": -0.6}
  u0 = _law_run(c, [calm] * 30)[-1]["u"]
  bump = _law_run(c, [dict(calm, a=0.2)] * 5 + [calm] * 20)
  assert u0 - 0.1 <= bump[-1]["u"] <= u0


def test_the_softest_table_command_survives_a_short_drop_out():
  c = SL.StopCtl()
  _warm(c, u=SL.U_LOCK_MAX)
  c.commit(SL.U_LOCK_MAX)
  assert _tick(c, v=1.2, a=-1.5, d_rel=6.0) is not None
  c.commit(SL.U_LOCK_MAX)
  assert c.update(True, 0.9, -0.5, False, None, float("nan"), -0.7, INF) == pytest.approx(SL.U_LOCK_MAX)


@pytest.mark.parametrize("v0, room", [(1.5, 1.6), (2.4, 4.0), (3.4, 9.0), (3.4, 6.0), (3.4, 14.0)])
def test_table_law_stops_softly_with_the_gap(monkeypatch, v0, room):
  silence_cloudlog(monkeypatch)
  control, _ = make_control(monkeypatch)
  trace, plant = run_stop(control, v0=v0, gap0=4.8 + room)
  rolling = [r for r in trace if r["v"] > 0.0]
  assert plant.v == 0.0 and 4.2 <= trace[-1]["gap"] <= 6.0
  assert -0.75 <= np.median([r["a"] for r in rolling[-20:]]) < 0.0


def test_reported_jerk_lets_the_brakes_ease(monkeypatch):
  """At least T_JERK while the law holds or eases, the plan's own while it firms and wherever the law is not in charge."""
  silence_cloudlog(monkeypatch)
  control, _ = make_control(monkeypatch)
  seen, update = [], control.update

  def record(*args, **kw):
    out = update(*args, **kw)
    seen.append((control.stop_law_last, float(out[0]), float(out[2])))
    return out

  control.update = record
  run_stop(control)
  law = [i for i, s in enumerate(seen) if s[0] and i > 10]
  easing = [i for i in law if seen[i][1] >= seen[i - 10][1]]
  firming = [i for i in law if seen[i][1] < seen[i - 10][1] - 0.011]
  assert easing and firming
  assert all(seen[i][2] == SL.T_JERK for i in easing) and all(seen[i][2] == 0.0 for i in firming)
  assert all(j == 0.0 for on, _, j in seen if not on)


def test_reported_jerk_is_the_plans_from_the_first_firmer_command():
  c = SL.StopCtl()
  _warm(c)
  _tick(c)
  for k in range(20):
    c.commit(-1.0 + 0.02 * k)                                                   # easing
  assert c.jerk(-1.0) == SL.T_JERK
  c.commit(c.uh[-1] - 0.025)
  assert c.jerk(-1.0) == -1.0


def test_reported_jerk_never_lowers_the_plan():
  c = SL.StopCtl()
  assert c.jerk(0.3) == 0.3                                                     # no law
  _warm(c)
  _tick(c)
  assert c.jerk(1.7) == 1.7 and c.jerk(-0.4) == SL.T_JERK


def test_reported_jerk_is_the_plans_while_the_lead_is_lost_or_the_plan_brakes_harder():
  c = SL.StopCtl()
  _warm(c)
  _tick(c, v=1.2, d_rel=6.0)
  assert c.jerk(0.0) == SL.T_JERK
  c.commit(-0.8)
  assert _tick(c, v=0.9, lead_status=False) is not None and c.jerk(0.0) == 0.0
  c.commit(-0.8)
  assert _tick(c, v=0.9, d_rel=6.0) is not None and c.jerk(0.0) == SL.T_JERK    # the lead is back

  c = SL.StopCtl(TAU_LEAD=SL.DT)
  _, u = _late_run(c, 40, u_plan=-1.0)
  assert u == -1.0 and c.late_fast and c.jerk(-0.8) == -0.8
  c.commit(-0.8)
  _tick(c, v=5.0, d_rel=_late_d(5.0, 1.5), u_plan=-0.2)
  assert c.jerk(-0.8) == SL.T_JERK


# --- the K5: its own table, a start behind a rolling lead, pid up to wheels stopped ---
class K5Plant(NominalPlant):
  """Brakes that answer a quarter second late."""
  LAG = 25

  def __init__(self, v0, a0):
    super().__init__(v0, a0)
    self.u_hist = [float(a0)] * (self.LAG + 1)

  def step(self, u):
    self.u_hist.append(float(u))
    self.a += (self.u_hist[-1 - self.LAG] - self.a) * (SL.DT / 0.15)
    self.v = max(0.0, self.v + self.a * SL.DT)
    self.x += self.v * SL.DT


def k5_control(monkeypatch, fingerprint=CAR.KIA_K5_DL3_24, **kw):
  return make_control(monkeypatch, stop_cm=500, fingerprint=fingerprint, flags=int(HyundaiFlags.CANFD), **kw)[0]


def run_k5(control, v0=3.0, room=6.0, lead=lambda t: 0.0, n=1200, a0=-0.8, lead_on=lambda t: True, **kw):
  """The K5's stop with the lead at speed lead(t); room is counted from the 4.3 m rest gap. 0.3 s of ordinary braking first."""
  plant, x_lead, out = K5Plant(v0, a0), 4.3 + room, []
  for k in range(-30, n):
    t = max(k, 0) * DT_CTRL
    cs, plan, radar = tick_inputs(plant, x_lead, v_lead=lead(t), lead_status=lead_on(t), should_stop=plant.v < 0.5,
                                  **{"a_target": 0.0 if k < 0 else -0.8, **kw})
    cs.vEgoRaw, cs.wheelSpeeds = plant.v, SimpleNamespace(fl=plant.v, fr=plant.v, rl=plant.v, rr=plant.v)
    if k == 0:
      control.last_output_accel = a0
      if control._stop_ctl is not None:
        control._stop_ctl.uh = [a0] * SL.UH_KEEP
    u, _, jerk = control.update(True, cs, plan, LIMITS, AGE, radar)
    if k >= 0:
      out.append(SimpleNamespace(t=t, v=plant.v, a=plant.a, gap=x_lead - plant.x, u=float(u), jerk=float(jerk), law=control.stop_law_last,
                                 state=control.long_control_state, window=control._final_t is not None))
      plant.step(float(u))
      x_lead += lead(t) * DT_CTRL
  return out


def test_k5_has_its_own_table_and_the_palisade_keeps_its_own():
  rows, gains, fb, u_max = SL.K5_TABLE
  assert len(rows) == len(gains) == len(SL.T_V) and all(len(row) == len(SL.T_NEED) for row in rows)
  for row in rows:
    assert row[0] > 0.0 and all(a <= b for a, b in zip(row, row[1:], strict=False))
  assert min(gains) > 0.0 and fb > 0.0 and SL.U_MIN < u_max < 0.0
  k5, pali = SL.TableLaw(-0.5, [-0.5] * SL.UH_KEEP, table=SL.K5_TABLE), SL.TableLaw(-0.5, [-0.5] * SL.UH_KEEP)
  assert (k5.rows, k5.gains, k5.fb, k5.u_max) == SL.K5_TABLE
  assert (pali.rows, pali.gains, pali.fb, pali.u_max) == (SL.T_DECEL, SL.T_K, SL.T_FB, SL.U_LOCK_MAX)
  c = SL.StopCtl().c
  assert (c["LEAD_ROLL"], c["SLACK"], c["V_REST"], c["DV_BACK"], c["TABLE"]) == (0.0, 0.0, 0.0, -math.inf, None)
  assert set(SL.K5_CFG) <= set(SL.CFG) and lc.STOP_LAW_CARS[CAR.HYUNDAI_PALISADE] == {}
  assert SL.REST_U == pytest.approx(lc.probe_accel(0.0) - lc.PROBE_LOW_MAX) == -0.8   # the same firm hold with and without the law


@pytest.mark.parametrize("v0, room", [(1.5, 1.5), (2.0, 3.0), (3.0, 6.0), (3.8, 9.0)])
def test_k5_law_stays_in_pid_until_the_wheels_stand_still(monkeypatch, v0, room):
  silence_cloudlog(monkeypatch)
  rows = run_k5(k5_control(monkeypatch), v0, room)
  first, rest = next(i for i, r in enumerate(rows) if r.law), next(i for i, r in enumerate(rows) if r.v == 0.0)
  hand = next(i for i, r in enumerate(rows) if r.state == LongCtrlState.stopping)
  assert all(r.law and r.state == LongCtrlState.pid for r in rows[first:hand])
  assert rest < hand <= rest + 20                                                 # the wheels first, then the hold
  assert rows[hand - 1].u <= -0.2 and any(r.window for r in rows[:hand]) and all(r.v == 0.0 for r in rows[rest:])
  assert 3.8 <= rows[-1].gap <= 5.2 and np.median([r.a for r in rows[rest - 10:rest]]) >= -0.6
  assert max(abs(b.u - a.u) for a, b in zip(rows[first:hand], rows[first + 1:hand], strict=False)) <= 0.15
  assert rows[hand].u >= rows[hand - 1].u - 0.05                                   # no step into the hold


def test_k5_law_starts_while_the_lead_still_rolls(monkeypatch):
  silence_cloudlog(monkeypatch)
  lead = lambda t: max(0.0, 1.4 - 0.6 * t)  # noqa: E731
  rows = run_k5(k5_control(monkeypatch), 2.6, 3.0, lead)
  first = next(r for r in rows if r.law)
  assert first.t < 0.2 and lead(first.t) > 1.2
  rest = next(i for i, r in enumerate(rows) if r.v == 0.0)
  assert all(r.law for r in rows[20:rest]) and 3.5 <= rows[-1].gap <= 5.6
  c = SL.StopCtl()
  assert c.c["VL_IN"] < 1.2                                                      # the Palisade waits for a slower lead


def test_k5_law_lets_go_when_the_lead_rolls_on(monkeypatch):
  events = silence_cloudlog(monkeypatch)
  control = k5_control(monkeypatch)
  rows = run_k5(control, 2.0, 3.0, lambda t: max(0.8, 1.4 - 0.6 * t) if t < 2.0 else min(3.0, 0.8 + t - 2.0), n=400)
  on = [i for i, r in enumerate(rows) if r.law]
  assert on and on[-1] < 330 and on == list(range(on[0], on[-1] + 1))             # one start only
  assert [kw["why"] for name, kw in events if name == "butterStopLawDrop"] == ["lead_go"]
  assert min(r.v for r in rows[:on[-1]]) > 0.3 and min(r.gap for r in rows) > 3.5


def _k5_ctl():
  c = SL.StopCtl(**SL.K5_CFG)
  _warm(c, u=-0.6)
  return c


def test_k5_law_lets_go_only_after_a_while_and_not_near_a_stopping_lead():
  def ticks(vl, v=0.9):
    c = _k5_ctl()
    c.update(True, 1.5, -0.6, True, 7.0, 0.6, -0.7, INF)
    assert c.law is not None
    for i in range(200):
      c.commit(-0.6)
      if c.update(True, v, -0.3, True, 6.0, vl, -0.7, INF) is None:
        return i, c.why
    return None

  n, why = ticks(0.8)
  assert why == "lead_go" and 0.3 <= n * SL.DT <= 0.9                              # T_BACK and the lead filter
  assert ticks(0.6) is None and ticks(0.3, v=0.4) is None                         # still closing in / a lead that stands


def test_k5_counts_on_a_rolling_lead_and_forgives_a_small_overshoot():
  def d_stop(d_rel, vl):
    c = _k5_ctl()
    c.update(True, 1.5, -0.6, True, d_rel, vl, -0.7, INF)
    return c.d_stop

  gap = SL.K5_CFG.get("GAP", SL.CFG["GAP"])
  base = 9.0 - 1.5 * SL.CFG["T_RADAR"] - gap
  assert d_stop(9.0, 0.0) == pytest.approx(base) and d_stop(9.0, 1.0) == pytest.approx(base + 1.1)
  zero = gap + 1.5 * SL.CFG["T_RADAR"]
  assert d_stop(zero - 0.6, 0.0) == pytest.approx(0.0) and d_stop(zero - 1.4, 0.0) == pytest.approx(-0.4)


def test_k5_command_firms_up_slowly_once_the_wheels_stand_still():
  c = _k5_ctl()
  c.update(True, 1.2, -0.6, True, 6.0, 0.0, -0.7, INF)
  c.commit(-0.2)
  c.u_out = -0.2
  us = []
  for _ in range(150):
    us.append(c.update(True, 0.05, 0.0, True, 5.0, 0.0, -0.7, INF))
    c.commit(us[-1])
  n = round((SL.REST_U + 0.2) / (-SL.REST_J * SL.DT))
  assert np.diff([-0.2, *us]) == pytest.approx(np.where(np.arange(150) < n, -SL.REST_J * SL.DT, 0.0), abs=1e-6)
  assert us[-1] == pytest.approx(SL.REST_U)


def test_k5_without_a_lead_keeps_the_probe_table(monkeypatch):
  silence_cloudlog(monkeypatch)
  with_law = run_k5(k5_control(monkeypatch), 1.5, 1.5, lead_on=lambda t: False)
  monkeypatch.setattr(lc, "STOP_LAW_ENABLED", False)
  without = run_k5(k5_control(monkeypatch), 1.5, 1.5, lead_on=lambda t: False)
  assert any(r.window for r in without) and not any(r.law for r in with_law)
  assert [(r.u, r.state, r.window) for r in with_law] == [(r.u, r.state, r.window) for r in without]


def test_k5_law_that_loses_its_lead_in_the_window_leaves_the_probe_table_in_charge(monkeypatch):
  silence_cloudlog(monkeypatch)
  control = k5_control(monkeypatch)
  gone = []
  rows = run_k5(control, 1.5, 1.5, lead_on=lambda t: not gone and not (control._final_t is not None and control._final_t > 0.1 and not gone.append(t)))
  lost = next(i for i, r in enumerate(rows) if r.t >= gone[0])
  end = next(i for i, r in enumerate(rows) if i > lost and not r.law)
  assert (end - lost) * DT_CTRL <= SL.T_LOST + 0.05 and rows[end].window and rows[end].state == LongCtrlState.pid
  assert rows[-1].v == 0.0 and rows[-1].state == LongCtrlState.stopping and all(r.u < 0.0 for r in rows[lost:])


def _steps(rows):
  return max(abs(a.u - b.u) for a, b in zip(rows[1:], rows, strict=False))


def test_k5_hand_over_from_the_law_to_the_probe_table_has_no_step(monkeypatch):
  silence_cloudlog(monkeypatch)
  control = k5_control(monkeypatch)
  rows = run_k5(control, 1.5, 1.5, lead_on=lambda t: control._final_t is None or control._final_t < 0.1)
  drop = next(i for i in range(1, len(rows)) if rows[i - 1].law and not rows[i].law and rows[i].window)
  assert _steps(rows[drop - 1:drop + 60]) <= lc.STOP_LAW_RELEASE_JERK * DT_CTRL + 1e-9


def test_k5_lead_that_leaves_from_close_up_gets_no_jab(monkeypatch):
  """Between 2 and 3 m the probe table's own lead guard would brake 1.5 for one tick and the stopping state would keep it."""
  silence_cloudlog(monkeypatch)
  rows = run_k5(k5_control(monkeypatch), 1.6, -0.9, lead=lambda t: 0.0 if t < 0.8 else min(3.0, 2.0 * (t - 0.8)))
  drop = next(i for i in range(1, len(rows)) if rows[i - 1].law and not rows[i].law)
  assert 2.0 < rows[drop].gap < 3.0 and rows[drop].v > 0.1
  assert min(r.u for r in rows[drop:drop + 20]) > -0.6


def test_k5_window_leaves_no_old_law_command_behind(monkeypatch):
  """Lead lost, probe table in charge, then the plan goes: the release starts from the command of that moment."""
  silence_cloudlog(monkeypatch)
  control = k5_control(monkeypatch)
  rows = run_k5(control, 1.5, 1.5, lead_on=lambda t: control._final_t is None or control._final_t < 0.1, n=165)
  assert rows[-1].window and not rows[-1].law and control._stop_release is None


def test_k5_stop_request_that_flickers_does_not_end_the_law(monkeypatch):
  silence_cloudlog(monkeypatch)
  control = k5_control(monkeypatch)
  update, seen = control.update, []

  def flicker(active, cs, plan, *args):
    if control._final_t is not None and control._final_t > 0.1 and not seen:
      seen.append(True)
      plan.shouldStop = False
    return update(active, cs, plan, *args)

  monkeypatch.setattr(control, "update", flicker)
  rows = run_k5(control, 1.6, 1.0)
  first, rest = next(i for i, r in enumerate(rows) if r.law), next(i for i, r in enumerate(rows) if r.v == 0.0)
  assert seen and all(r.law and r.state == LongCtrlState.pid for r in rows[first:rest])
  assert _steps(rows[first + 1:rest]) <= SL.DU_LIM * SL.DT + 1e-6 and rows[-1].state == LongCtrlState.stopping


def test_k5_does_not_brake_for_a_lead_that_just_left():
  def run(cfg, near, start=True):
    c = SL.StopCtl(**cfg)
    _warm(c, u=-0.6)
    us = []
    for i in range(60):                                                          # near for .1 s, then only a car 8 m farther on
      out = c.update(True, 2.0 if start or i >= 10 else 5.0, -0.6, True, near if i < 10 else near + 8.0, 0.0, -0.7, INF)
      us.append(-0.6 if out is None else out)
      c.commit(us[-1])
    return c, us

  c, us = run(SL.K5_CFG, 5.0)
  held = us[10:58]
  assert c.law is not None and min(held) >= us[9] - 1e-9                          # it never gets firmer on the old place
  assert min(run({**SL.K5_CFG, "GHOST": False}, 5.0)[1][10:58]) < us[9] - 0.1
  c = SL.StopCtl(**SL.K5_CFG)
  _warm(c, u=-0.6)
  starts = []
  for i in range(80):                                                             # too fast for a start until the near lead is gone
    c.update(True, 5.0 if i < 10 else 3.0, -0.6, True, 5.0 if i < 10 else 11.0, 0.0, -0.7, INF)
    c.commit(-0.6)
    starts.append(c.law is not None)
  assert 10 + round(SL.CFG["JUMP_VERIFY_S"] / SL.DT) - 2 <= starts.index(True) <= 62


def test_k5_law_stays_near_a_plan_that_brakes_hard():
  """A car that cuts in at 2.6 m and rolls on: the law's own guard counts on it rolling, the plan does not."""
  def cut_in(**cfg):
    c = SL.StopCtl(**{**SL.K5_CFG, **cfg})
    _warm(c, u=-0.4)
    for _ in range(20):
      c.update(True, 2.0, -0.5, True, 7.0, 1.2, -0.7, INF)
    return c.update(True, 2.0, -0.5, True, 2.6, 1.2, -3.0, -3.0)

  assert cut_in() == pytest.approx(-2.0) and cut_in(PLAN_OVER=INF) > -1.6


def test_k5_law_goes_on_to_rest_inside_the_window_threshold(monkeypatch):
  """Handed over at 3 m, the firm command the law has there would go on to rest: the hardest ends of the replay."""
  silence_cloudlog(monkeypatch)
  rows = run_k5(k5_control(monkeypatch), 1.6, -0.9)
  first, rest = next(i for i, r in enumerate(rows) if r.law), next(i for i, r in enumerate(rows) if r.v == 0.0)
  assert SL.K5_CFG["D_GUARD"] - SL.K5_CFG["G_ROOM"] < rows[rest].gap < lc.MIN_FINAL_GAP_ABS
  assert all(r.law and r.state == LongCtrlState.pid for r in rows[first:rest]) and rows[-1].state == LongCtrlState.stopping
  assert np.median([r.a for r in rows[rest - 10:rest]]) >= -0.8


def test_k5_law_ends_right_behind_the_lead(monkeypatch):
  silence_cloudlog(monkeypatch)
  control = k5_control(monkeypatch)
  rows = run_k5(control, 1.6, -0.6, lead=lambda t: -1.8 if 0.5 < t < 1.8 else 0.0)
  near = next(i for i, r in enumerate(rows) if r.gap < lc.STOP_LAW_GAP_ABS and r.v < 0.5)
  assert rows[near + 1].state == LongCtrlState.stopping and rows[-1].v == 0.0


def test_k5_guard_does_not_slam_the_last_half_metre(monkeypatch):
  """Next to its guard distance the K5 used to brake as hard as it can, for a decimetre of gap and a jolt at rest."""
  silence_cloudlog(monkeypatch)

  def stop(g_room):
    monkeypatch.setitem(SL.K5_CFG, "G_ROOM", g_room)
    rows = run_k5(k5_control(monkeypatch), 2.2, -0.5)
    rest = next(i for i, r in enumerate(rows) if r.v == 0.0)
    return np.median([r.a for r in rows[rest - 10:rest]]), rows[rest].gap

  (a, gap), (a_old, gap_old) = stop(SL.K5_CFG["G_ROOM"]), stop(0.05)
  assert a > -0.45 and a_old < -0.9 and gap > gap_old - 0.1


def test_k5_guard_counts_on_a_rolling_lead():
  """Queueing at walking pace 3.1 m behind a lead that rolls as fast: no jab at the brakes."""
  def first(vl, **cfg):
    c = SL.StopCtl(**{**SL.K5_CFG, **cfg})
    _warm(c, u=-0.3)
    return min(c.update(True, 1.2, -0.2, True, 3.1, vl, -0.4, INF) for _ in range(5))

  assert first(0.9) >= -0.6
  assert first(0.9, D_GUARD=3.0, LEAD_ROLL=0.0, G_ROOM=0.05) < -2.0


@pytest.mark.parametrize("vl, plan, starts", [(0.8, -0.2, False), (0.8, -0.4, True), (0.0, -0.2, True)])
def test_k5_start_behind_a_rolling_lead_needs_a_braking_plan(vl, plan, starts):
  """A plan that hardly brakes behind a lead that still rolls is a queue moving up, not a stop."""
  c = SL.StopCtl(**SL.K5_CFG)
  _warm(c, u=-0.3)
  assert any(c.update(True, 1.5, -0.3, True, 5.5, vl, plan, INF) is not None for _ in range(20)) is starts


@pytest.mark.parametrize("cfg, near", [({}, 2.9), (SL.K5_CFG, 2.9), ({}, 1.5)])
def test_no_start_while_the_filter_still_holds_a_nearer_lead(cfg, near):
  """A near lead that turns off uncovers a far one; the filter keeps the near one for half a second."""
  c = SL.StopCtl(**cfg)
  _warm(c, u=-0.4)
  for _ in range(30):
    assert c.update(True, 1.3, 0.3, True, near, 0.05, -0.4, INF) is None
  out = [c.update(True, 1.3, 0.3, True, 15.0, 0.1, -0.4, INF) for _ in range(120)]
  assert all(u is None or u > -1.0 for u in out)


@pytest.mark.parametrize("butter, window", [(0, True), (1, False)])
def test_k5_law_is_off_with_butter_stop_or_the_window(monkeypatch, butter, window):
  monkeypatch.setattr(lc, "FINAL_WINDOW_ENABLED", window)
  assert k5_control(monkeypatch, butter=butter)._stop_ctl is None
  monkeypatch.undo()
  assert k5_control(monkeypatch).stop_law
