"""Exercise the production publishers with real capnp messages, without IPC or a vehicle."""

import ast
from pathlib import Path
import time
from types import SimpleNamespace as NS

import pytest

from openpilot.cereal import car, log
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.tests.test_lane_recenter_planner import inputs, make_planner


class Capture:
  def __init__(self):
    self.sent = {}
    self.clock = 2_000_000_000

  def new_message(self, name):
    self.clock += 500_000
    event = log.Event.new_message(valid=True, logMonoTime=self.clock)
    event.init(name)
    return event

  def send(self, name, msg):
    if name != 'sendcan':
      self.sent[name] = msg.to_bytes()


def method(path, cls, name, **env):
  src = Path(__file__).parents[2] / path
  tree = ast.parse(src.read_text(encoding='utf8'))
  body = next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
  node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
  context = dict(car=car, log=log, CV=CV, DT_CTRL=0.01, time=time, **env)
  exec(compile(ast.Module(body=[node], type_ignores=[]), str(src), 'exec'), context)
  return context[name]


def test_starting_table_and_source_are_captured_at_the_plan_boundary():
  pm, sm = Capture(), inputs(lane_speed=0)
  planner = make_planner(param_value=1)
  planner.publish.__globals__['messaging'] = pm
  planner.lane_center_blend.table[:] = 0.1  # table at publication is not the seed
  planner.lane_center_blend.recenter_checks = 256 | 512
  for i in range(1, 3):
    sm.logMonoTime['modelV2'] += 1
    planner.update(sm, NS(atc_active=i == 2))
    planner.publish(sm, pm, NS())
    with log.Event.from_bytes(pm.sent['lateralPlan']) as evt:
      p = evt.lateralPlan
      assert p.modelMonoTime == sm.logMonoTime['modelV2']
      assert (p.carStateMonoTime, p.carControlMonoTime, p.modelReceivedMonoTime) == (122, 121, 1_000_000)
      assert p.laneCenterFrame == i
      assert p.laneCenterChangeActive == (i == 2)
      assert p.laneRecenterEnabled and p.laneCenterBlendEnabled and p.laneRecenterLatched
      assert p.laneRecenterChecks == 256 | 512
      assert list(p.laneCenterStartTable) == ([0.0] * 7 if i == 1 else [])
      assert p.laneCenterBlendCurvature == pytest.approx(0.014)


def test_model_and_plan_remain_distinct_and_command_refers_to_its_decision():
  pm, sm = Capture(), inputs()
  for service in ['carState', 'longitudinalPlan', 'carrotMan', 'selfdriveState', 'modelV2', 'radarState', 'carOutput']:
    sm[service] = getattr(pm.new_message(service), service)
  sm['carState'].canValid = True
  sm['valid'] = {'driverAssistance': False}
  sm['frame'] = 100
  sm.logMonoTime.update(longitudinalPlan=100, lateralPlan=99, carOutput=98, liveParameters=97, livePose=96)
  sm.recv_time['lateralPlan'] = 0.0005
  cp = car.CarParams.new_message(steerControlType='torque')
  cp.lateralTuning.init('torque')
  controller = NS(
    pm=pm,
    sm=sm,
    CP=cp,
    LoC=NS(long_control_state='off', pid=NS(p=0, i=0, f=0)),
    is_vw_meb=False,
    curvature=0.002,
    desired_curvature=0.001,
    disable_dm=1,
    blend_used=True,
    steer_limited_by_safety=False,
    curvature_before_limits=0.004,
    roll_used=0.02,
    lanefull_mode_enabled=False,
  )
  publish = method('controls/controlsd.py', 'Controls', 'publish', messaging=pm, get_carrot_man=lambda sm: None, driver_monitoring_hud_alert=lambda sm: 0)
  cc = car.CarControl.new_message(latActive=True)
  cc.actuators.torque = 0.5
  publish(controller, cc, log.ControlsState.LateralTorqueState.new_message())
  with log.Event.from_bytes(pm.sent['controlsState']) as ctrl, log.Event.from_bytes(pm.sent['carControl']) as req:
    state = ctrl.controlsState
    assert state._has('lateralInputs') and state.lateralPlanMonoTime == 123
    trace = state.lateralInputs
    assert trace.planMonoTime == 99
    assert (trace.carStateMonoTime, trace.carOutputMonoTime, trace.liveParametersMonoTime) == (122, 98, 97)
    assert (trace.modelReceivedMonoTime, trace.planReceivedMonoTime) == (1_000_000, 500_000)
    assert trace.blendUsed and not trace.steerLimited and trace.steerLimitedNext and trace.frame == sm.frame
    assert trace.curvatureBeforeLimits == pytest.approx(0.004)
    assert trace.livePoseMonoTime == 96 and trace.rollUsed == pytest.approx(0.02)
    assert req.carControl.controlsStateMonoTime == ctrl.logMonoTime
    assert req.carControl.actuators.to_dict() == cc.actuators.to_dict()
    assert cc.controlsStateMonoTime == 0
  sm['carOutput'].actuatorsOutput.torque = cc.actuators.torque
  publish(controller, cc, log.ControlsState.LateralTorqueState.new_message())
  with log.Event.from_bytes(pm.sent['controlsState']) as ctrl:
    trace = ctrl.controlsState.lateralInputs
    assert trace.steerLimited and not trace.steerLimitedNext


def test_output_preserves_the_applied_request_across_a_skipped_cycle():
  pm, sm = Capture(), inputs()
  sm.update(frame=1, valid={'modelV2': False, 'radarState': False}, all_alive=lambda services: True)
  env = {'messaging': pm, 'XIAOGE_SOURCE_HEARTBEAT_NS': 10**12, 'REPLAY': False, 'can_list_to_can_capnp': lambda *a, **kw: None}
  publish = method('car/card.py', 'Car', 'state_publish', **env)
  update = method('car/card.py', 'Car', 'controls_update', **env)
  cs, cc = car.CarState.new_message(canValid=True), car.CarControl.new_message(latActive=True)
  output = car.CarControl.Actuators.new_message(torque=0.25)
  node = NS(
    sm=sm,
    pm=pm,
    rk=NS(remaining=0.002),
    can_rcv_cum_timeout_counter=0,
    xiaoge_blindspot_sources=(),
    xiaoge_blindspot_sources_published=(),
    xiaoge_blindspot_sources_published_ns=time.monotonic_ns(),
    CI=NS(apply=lambda *args: (output, [])),
    params=NS(get_bool=lambda _: False),
    lateral_startup=NS(update=lambda *args: True),
    initialized_prev=True,
    last_actuators_output=car.CarControl.Actuators.new_message(),
    last_car_control_mono_time=0,
    last_apply_mono_time=0,
    card_diag_recv_ns=time.monotonic_ns(),
    card_diag_stage_names=(),
    card_diag_stage_current={},
    card_diag_process_max_us=0,
    card_diag_slow_process=0,
    card_diag_frames=0,
  )
  publish(node, cs)
  with log.Event.from_bytes(pm.sent['carOutput']) as evt:
    assert evt.carOutput.carControlMonoTime == evt.carOutput.applyMonoTime == 0
  before = time.monotonic_ns()
  update(node, cs, cc)
  after = time.monotonic_ns()
  sm.logMonoTime['carControl'] = 888
  sm['all_alive'] = lambda services: False
  update(node, cs, cc)
  publish(node, cs)
  with log.Event.from_bytes(pm.sent['carOutput']) as evt:
    assert evt.carOutput.carControlMonoTime == 121
    assert before <= evt.carOutput.applyMonoTime <= after
    assert evt.carOutput.actuatorsOutput.torque == 0.25
