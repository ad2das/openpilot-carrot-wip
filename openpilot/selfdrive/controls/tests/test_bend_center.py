from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib import bend_center as bc
from openpilot.selfdrive.controls.lib.bend_center import BendCenter, side_taken
from openpilot.selfdrive.controls.tests.test_lane_recenter_planner import RecordingPm, inputs, make_planner

X = np.array([192.0 * (i / 32) ** 2 for i in range(33)])
T = np.array([10.0 * (i / 32) ** 2 for i in range(33)])


def scene(side=1, clear=0.0, radius=150.0, v=20.0, width=3.4, plan_in=0.9):
  """A steady bend; the car's inner side is `clear` m from the inner line, the plan `plan_in` m inside the centre at 2 s."""
  inner = clear + bc.HALF_WIDTH
  road = side * X ** 2 / (2 * radius)
  r0, l0 = (inner, inner - width) if side > 0 else (width - inner, -inner)
  path_x = v * T
  centre = np.interp(path_x, X, road + (l0 + r0) / 2)
  return dict(v_ego=v, ll_x=X, lll_y=road + l0, rll_y=road + r0, l_prob=0.9, r_prob=0.9,
              path_t=T, path_x=path_x, path_y=centre + side * plan_in)


def settle(g, frames=60, **kw):
  s = scene(**{k: kw.pop(k) for k in list(kw) if k in ('side', 'clear', 'radius', 'v', 'width', 'plan_in')})
  s.update(kw)
  for _ in range(frames):
    k = g.update(True, **s)
  return k * s['v_ego'] ** 2


@pytest.mark.parametrize('side', [1, -1])
def test_pushes_outward_in_proportion_to_the_lean(side):
  centred = 3.4 / 2 - bc.HALF_WIDTH
  a = settle(BendCenter(), side=side, clear=centred - 0.2)
  assert a * side == pytest.approx(-bc.KP * 0.2, abs=0.02)


@pytest.mark.parametrize('side', [1, -1])
def test_push_is_capped_when_far_over_the_line(side):
  assert settle(BendCenter(), side=side, clear=-0.6) * side == pytest.approx(-bc.ACC_MAX, abs=0.01)


@pytest.mark.parametrize('kw', [
  dict(clear=0.74),                 # in the lane centre
  dict(clear=0.95),                 # outside the centre, the model already comes back in
  dict(radius=2000.0),              # straight or gentle bend
  dict(plan_in=0.05),               # inside the centre, the model already comes back
  dict(l_prob=0.3), dict(r_prob=0.4),
  dict(width=5.0), dict(width=2.6),
  dict(v=7.0, radius=30.0),
  dict(blocked=True),
  dict(blind_left=True),            # a car on the outer side of a right bend
  dict(objects=[(8.0, 3.2, 0.0)]),
])
def test_no_push(kw):
  assert settle(BendCenter(), **kw) == 0.0


@pytest.mark.parametrize('side', [1, -1])
def test_comes_back_in_when_the_car_runs_wide(side):
  centred = 3.4 / 2 - bc.HALF_WIDTH
  assert settle(BendCenter(), side=side, clear=centred + 0.1, plan_in=-0.9) * side == pytest.approx(bc.KP * 0.1, abs=0.02)
  assert settle(BendCenter(), side=side, clear=centred + 0.6, plan_in=-0.9) * side == pytest.approx(bc.ACC_MAX, abs=0.01)


@pytest.mark.parametrize('scene_kw,sign,cap,lo,hi', [
  (dict(clear=3.4 / 2 - bc.HALF_WIDTH + 0.6, plan_in=-0.9), 1, bc.ACC_MAX, bc.TORQUE_LO, bc.TORQUE_HI),
  (dict(clear=0.0), -1, bc.ACC_MAX, bc.ROOM_LO, bc.ROOM_HI)])
def test_fades_out_as_the_bend_takes_all_the_steering(scene_kw, sign, cap, lo, hi):
  """`bend` = the steering the bend itself takes; the command the car shows also carries the push."""
  s = scene(**scene_kw)
  for bend, part in ((lo, 1.0), ((lo + hi) / 2, 0.5), (hi, 0.0)):
    g = BendCenter()
    for _ in range(80):
      g.update(True, **s, torque=-(bend + bc.TORQUE_PER_ACC * g.acc))
    assert g.acc == pytest.approx(sign * cap * part, abs=0.01)


def test_a_line_that_leaves_at_a_fork_does_not_pull_the_car_along():
  """Lane 4.4 m wide: no push 1.8 m or more from the line behind it, though the middle is 2.2 m away."""
  half = bc.HALF_LANE_MAX - bc.HALF_WIDTH
  assert settle(BendCenter(), width=4.4, clear=half, plan_in=0.9) == 0.0
  assert settle(BendCenter(), width=4.4, clear=half - 0.2, plan_in=1.4) < 0.0
  assert settle(BendCenter(), width=4.4, clear=4.4 - 2 * bc.HALF_WIDTH - half - 0.05, plan_in=-0.9) == 0.0


def test_no_push_toward_a_line_that_is_close(monkeypatch):
  free = settle(BendCenter(), width=2.8, clear=0.35)         # 0.53 m to the outer line
  monkeypatch.setattr(bc, 'CLEAR_HI', 0.76)
  assert settle(BendCenter(), width=2.8, clear=0.35) == pytest.approx(free / 2, abs=0.01)


def test_a_car_on_the_inner_side_does_not_block():
  assert settle(BendCenter(), blind_right=True, objects=[(8.0, -4.0, 0.0)]) < 0.0


def test_neighbour_keeps_it_off_for_a_second():
  g = BendCenter()
  settle(g, frames=5, blind_left=True)
  assert settle(g, frames=15) == 0.0
  assert settle(g, frames=40) < 0.0


def test_slew_limits_and_hand_over_to_the_driver():
  g = BendCenter()
  acc = []
  for i in range(120):
    s = scene(clear=-0.6)
    g.update(True, **s, blocked=i >= 60)
    acc.append(g.acc)
  step = np.diff([0.0] + acc) / bc.DT_MDL
  assert np.abs(step[:60]).max() <= bc.JERK + 1e-6 and np.abs(step).max() <= bc.JERK_OFF + 1e-6
  assert min(acc) == pytest.approx(-bc.ACC_MAX) and abs(acc[60 + 3]) < 1e-9       # gone within 0.2 s of the driver's hand
  assert all(b >= a for a, b in zip(acc[60:], acc[61:], strict=False))


def test_a_neighbour_who_was_there_before_the_push_was_due():
  g, car = BendCenter(), [(8.0, 3.8, 0.0)]
  settle(g, frames=10, clear=3.4 / 2 - bc.HALF_WIDTH, plan_in=0.0, objects=car)
  assert settle(g, frames=1, objects=car) == 0.0


def test_changes_over_smoothly_when_the_bend_turns_over():
  g = BendCenter()
  settle(g, side=1, clear=-0.5)
  acc = [g.acc]
  for _ in range(100):
    g.update(True, **scene(side=-1, clear=-0.5))
    acc.append(g.acc)
  assert np.abs(np.diff(acc)).max() <= bc.JERK * bc.DT_MDL + 1e-9
  assert acc[0] < 0.0 and acc[-1] == pytest.approx(bc.ACC_MAX, abs=0.01)


def test_lane_jump_and_bad_input():
  g = BendCenter()
  before = settle(g, clear=0.5)
  assert before < 0.0
  assert before < settle(g, frames=1, clear=-0.8) <= 0.0    # a jump of the lines may only let the push fade
  assert settle(g, frames=15, clear=-0.8) == pytest.approx(0.0, abs=0.01)
  s = scene()
  s['lll_y'] = np.full(33, np.nan)
  assert np.isfinite(g.update(True, **s))
  s = scene()
  s['path_y'] = s['path_y'][:5]
  assert np.isfinite(g.update(True, **s))
  assert np.isfinite(g.update(True, **{**scene(), 'v_ego': float('nan')}))


@pytest.mark.parametrize('line', ['lll_y', 'rll_y'])
def test_one_line_that_jumps_is_no_drift(line):
  g = BendCenter()
  s = scene(clear=3.4 / 2 - bc.HALF_WIDTH, plan_in=0.9)
  s['objects'] = ()
  for i in range(30):
    if i == 20:
      s[line] = s[line] + (-0.5 if line == 'lll_y' else -0.45)
    g.update(True, **s)
    if i >= 20:
      assert g.acc == 0.0


def test_off_is_exactly_zero():
  g = BendCenter()
  settle(g, clear=-0.5)
  assert g.update(False, **scene(clear=-0.5)) == 0.0 and g.acc == 0.0


@pytest.mark.parametrize('side', [1, -1])
@pytest.mark.parametrize('gap, d_rel, v_rel, taken', [
  (1.0, 8.0, 0.0, True),            # a car beside us in the next lane
  (1.0, 8.0, -20.0, False),         # guard rail
  (-1.0, 28.0, -20.0, True),        # stands well inside our lane
  (-0.65, 28.0, -20.0, True),       # leaves a centred car 14 cm
  (-1.0, 40.0, -20.0, False),       # still too far away to say where it stands
  (-0.5, 28.0, -20.0, False),       # a rail, read too far in
  (-0.6, 40.0, -14.0, True),        # a bicycle at the edge of our lane
  (1.0, 60.0, -38.0, True),         # oncoming
  (1.0, 60.0, 0.0, False),          # next lane, far ahead at our speed
  (-1.7, 20.0, 0.0, False),         # the car we follow
  (4.0, 8.0, 0.0, False),           # two lanes away
])
def test_what_counts_as_something_on_the_outer_side(side, gap, d_rel, v_rel, taken):
  line = side * 1.75 + X ** 2 / 600.0                    # the line bends away, the object with it
  y = np.interp(d_rel + bc.RADAR_TO_CAMERA, X, line) + side * gap
  assert side_taken([(100.0, 0.0, 0.0), (d_rel, -y, v_rel)], 20.0, X, line, side, 1.75 - bc.HALF_WIDTH) is taken
  assert not side_taken([], 20.0, X, line, side, 1.75 - bc.HALF_WIDTH)


@pytest.mark.parametrize('v,other', [(20.0, 8.0), (10.0, 4.5)])
def test_a_slow_car_in_the_next_lane_keeps_it_off_until_we_are_past(v, other):
  g, s = BendCenter(), scene(clear=0.0, v=v, radius=v * v / 2.6)
  for d in np.arange(3 * bc.REACH_S * (v - other) / 2, 0.0, -(v - other) * bc.DT_MDL):
    y = np.interp(d + bc.RADAR_TO_CAMERA, X, s['lll_y']) - 0.5
    g.update(True, **s, objects=[(d, -y, other - v)])
    assert d > (bc.REACH_S - 0.6) * (v - other) or g.acc == 0.0


def test_push_follows_how_far_inside_the_plan_stays():
  deep = settle(BendCenter(), clear=0.6, plan_in=0.9)
  assert settle(BendCenter(), clear=0.6, plan_in=0.45) == pytest.approx(deep / 2, abs=0.01)


def drive_planner(param=1, lane_speed=0, frames=60, neighbours=(), radar_alive=True, radar_valid=True, stds=(0.1,) * 4, off=0.8, torque=0.0, **car):
  """The production LateralPlanner in a right bend, `off` m inside the lane centre, the plan staying there."""
  planner = make_planner(param_value=param)
  pm = RecordingPm()
  for _ in range(frames):
    sm = inputs(lane_speed=lane_speed)
    road = planner.LP.ll_x ** 2 / (2 * 400.0)
    planner.LP.lll_y, planner.LP.rll_y = road - 1.75 - off, road + 1.75 - off
    x = sm['modelV2'].position.x
    sm['modelV2'].position.y = np.interp(x, planner.LP.ll_x, road)
    sm['carControl'].latActive = car.get('latActive', True)
    sm['carControl'].actuators.torque = torque
    for k, val in car.items():
      if k != 'latActive':
        setattr(sm['carState'], k, val)
    sm['alive'], sm['valid'] = {'liveTracks': radar_alive}, {'liveTracks': radar_valid}
    sm['modelV2'].laneLineStds = list(stds)
    sm['liveTracks'] = SimpleNamespace(points=list(neighbours))
    planner.update(sm, SimpleNamespace(atc_active=False))
    planner.publish(sm, pm, SimpleNamespace())
  assert planner.bend_center_errors == 0
  return planner, pm.sent[-1][1].lateralPlan


def test_planner_adds_the_push_once():
  planner, lp = drive_planner()
  blend = planner.lane_center_blend
  assert not planner.lanelines_active
  assert lp.bendCenterCurvature == pytest.approx(-bc.ACC_MAX / 30.0 ** 2, rel=0.01)
  assert lp.laneCenterBlendCurvature == pytest.approx(blend.curvature + lp.laneRecenterCurvature + planner.hybrid_curvature +
                                                      lp.bendCenterCurvature)


@pytest.mark.parametrize('kw', [
  dict(param=0),                    # LaneCenterBlend off
  dict(lane_speed=1),               # lane mode
  dict(latActive=False), dict(steeringPressed=True), dict(leftBlinker=True), dict(rightBlinker=True),
  dict(leftBlindspot=True),
  dict(neighbours=[SimpleNamespace(dRel=6.0, yRel=3.6, vRel=0.0)]),
])
def test_planner_leaves_the_push_out(kw):
  assert drive_planner(**kw)[1].bendCenterCurvature == 0.0


def test_planner_knows_when_the_steering_is_at_its_limit():
  assert drive_planner(off=-0.8, torque=0.5)[1].bendCenterCurvature == pytest.approx(bc.ACC_MAX / 30.0 ** 2, rel=0.01)
  assert drive_planner(off=-0.8, torque=1.0)[1].bendCenterCurvature == 0.0


def test_planner_sees_the_car_behind_a_rail():
  rail = SimpleNamespace(dRel=6.0, yRel=3.6, vRel=-30.0)
  oncoming = SimpleNamespace(dRel=60.0, yRel=0.0, vRel=-50.0)
  road_y = (60.0 + bc.RADAR_TO_CAMERA) ** 2 / (2 * 400.0) - 2.55
  oncoming.yRel = -(road_y - 1.0)
  assert drive_planner(neighbours=[rail])[1].bendCenterCurvature < 0.0
  assert drive_planner(neighbours=[rail, oncoming])[1].bendCenterCurvature == 0.0


@pytest.mark.parametrize('radar', [dict(radar_alive=False), dict(radar_valid=False)])
def test_planner_does_not_push_without_a_radar(radar):
  assert drive_planner(**radar)[1].bendCenterCurvature == 0.0


def test_planner_does_not_trust_a_line_it_cannot_place():
  assert drive_planner(stds=(0.1, 0.1, 0.4, 0.1))[1].bendCenterCurvature < 0.0
  assert drive_planner(stds=(0.1, 0.1, 0.5, 0.1))[1].bendCenterCurvature == 0.0
  assert drive_planner(stds=())[1].bendCenterCurvature == 0.0


def test_a_fault_in_the_guard_never_reaches_the_plan(monkeypatch):
  def fault(self, *args, **kwargs):
    raise ValueError('broken')
  planner = make_planner(param_value=1)
  planner.update.__func__.__globals__['cloudlog'] = SimpleNamespace(exception=lambda *a: None)
  monkeypatch.setattr(BendCenter, 'update', fault)
  planner.update(inputs(lane_speed=0), SimpleNamespace(atc_active=False))
  assert planner.bend_center_errors == 1 and planner.bend_center.curvature == 0.0
