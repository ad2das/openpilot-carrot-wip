"""LaneCenterBlend holds against the driving model's lean into a bend."""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib import lane_center_blend as lcb
from openpilot.selfdrive.controls.lib.lane_center_blend import GATE_AVOID, GATE_JUMP, GATE_PROB, KNOTS, LEAN_PUSH, LaneCenterBlend, nearest_beyond
from openpilot.selfdrive.controls.tests.test_lane_recenter_planner import inputs, make_planner
from openpilot.selfdrive.modeld.constants import ModelConstants

T = np.array(ModelConstants.T_IDXS)
V = 25.0
HALF = 1.75
NARROW = 1.49               # 0.5 m on either side of a centred car: the push leads to the centre
FRAMES = int(4.0 / DT_MDL)
HOLD = round(lcb.OUTER_HOLD_S / DT_MDL)    # frames, the one in which something was seen included
# Learned aim: 0.2 m toward the outside, in right and left bends alike
OUTWARD = -0.2 * np.sign(KNOTS)
LEARNED = 2 * 0.2 / 50.0 ** 2 * V ** 2     # ... which is 0.1 m/s^2


def scene(side, v=V, ay=1.5, car=0.6, lean=None, lean_s=1.0, half=HALF, turn=0.0, start_s=0.0):
  """A bend to `side` (+1 right) from start_s on; the car is `car` m and its path, from lean_s on, `lean` m inside of the
  lane centre (None: it stays where it is). turn: side force of the path relative to the lane, + inside."""
  x = v * T
  centre = side * (ay / v ** 2 * np.maximum(x - v * start_s, 0.0) ** 2 / 2 - car)
  lean = car if lean is None else lean
  path = centre + side * (np.interp(T, [0.0, lean_s], [car, lean]) + turn * T ** 2 / 2)
  return x, centre - half, centre + half, T, x, path


def road(x, parts, v=V):
  """Centre line along x with a side force of parts = [(ay, until s), ...], + right"""
  grid = np.linspace(0.0, max(x[-1], 1.0), 6001)
  ay, last = np.zeros_like(grid), -1.0
  for a, until in parts:
    ay[(grid > last * v) & (grid <= until * v)] = a
    last = until
  step = grid[1]
  return np.interp(x, grid, np.cumsum(np.cumsum(ay / v ** 2) * step) * step)


def on_road(parts, car=0.0, lean=None, lean_s=1.0, half=HALF, v=V):
  """Like scene() on any road; car and lean are + right here."""
  x = v * T
  centre = road(x, parts, v) - car
  return x, centre - half, centre + half, T, x, centre + np.interp(T, [0.0, lean_s], [car, car if lean is None else lean])


def near_side_force(geom, v=V):
  """of the road within a second, + right"""
  k = geom[0] <= max(v, 15.0)
  return 2.0 * np.polyfit(geom[0][k], (geom[1] + geom[2])[k] / 2.0, 2)[0] * v ** 2


def drive(geom, v=V, frames=FRAMES, blend=None, objects=(), blind=(False, False), probs=(0.9, 0.9), change=False,
          pressed=False, lane_mode=False, **kw):
  blend = blend or LaneCenterBlend()
  for _ in range(frames):
    blend.update(True, lane_mode, v, *probs, *geom, change, pressed, blind=blind, objects=objects, **kw)
  return blend


def acc(blend, v=V):
  return blend.curvature * v ** 2


def pair(side, outer, inner):
  """(left, right)"""
  return (outer, inner) if side > 0 else (inner, outer)


def push(inside, half=HALF, bend=True):
  """What a car `inside` m inside of the lane centre gets; more near the inner line, once it is in the bend"""
  room = half - lcb.HALF_WIDTH - inside
  near = lcb.LEAN_NEAR_KP * max(0.0, lcb.LEAN_NEAR - room) if bend else 0.0
  return min(lcb.LEAN_ACC, max(0.0, lcb.LEAN_KP * (min(half - lcb.HALF_WIDTH, lcb.LEAN_ROOM) - room) + near))


def near_once(side, table=None):
  """A car that has been near the inner line in this bend (LEAN_ARM), so that the push may come. How it gets there: test_arms_*"""
  b = LaneCenterBlend(table)
  b.armed[side] = True
  return b


def wanted(b, geom, side, v=V, now=None, objects=(), probs=(0.9, 0.9)):
  """What _lean_push itself says: push away from the inner line on `side` (+), and its rate. now: the 2 s fit, if it is not the geometry's"""
  x, left, right, t, px, path = geom
  k = x <= 2.0 * v
  b.kappa_road = side * now / v ** 2 if now is not None else 2.0 * np.polyfit(x[k], (left + right)[k] / 2.0, 2)[0]
  lean, jerk = b._lean_push(v, *probs, (left + right) / 2.0, x, left, right, t, px, path, (False, False), objects, 0.0)
  return -side * lean, jerk


@pytest.fixture
def no_calm(monkeypatch):
  monkeypatch.setattr(lcb, 'LEAN_CALM', 0.0)


@pytest.fixture
def no_learning(monkeypatch):
  monkeypatch.setattr(lcb, 'T_I_KNOTS', np.inf)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('half', [1.35, 1.75, 2.05])
@pytest.mark.parametrize('inside', [-0.3, -0.02, 0.02, 0.12, 0.3, 0.6, 0.9])
def test_pushes_away_from_the_inner_line(side, half, inside, no_learning):
  """In proportion to what is missing of LEAN_ROOM, or of the middle in a narrow lane, and never beyond it."""
  b = drive(scene(side, half=half, car=inside), blend=near_once(side))
  want = push(inside, half)
  assert (want > 0.0) == (inside > max(0.0, half - lcb.HALF_WIDTH - lcb.LEAN_ROOM))
  assert acc(b) == pytest.approx(-side * want, abs=1e-6)
  assert bool(b.gates & LEAN_PUSH) == (want > 0.0)
  if want == 0.0:
    assert drive(scene(side, half=half, car=inside), blend=near_once(side), frames=1).lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_limit(side):
  for inside in (0.9, 0.96, 0.98, 1.3, 1.4):
    assert acc(drive(scene(side, car=inside))) == pytest.approx(-side * push(inside), rel=0.01)
  assert push(1.3) == lcb.LEAN_ACC


@pytest.mark.parametrize('side', [-1, 1])
def test_more_near_the_inner_line_but_only_inside_the_bend(side, no_learning):
  """10 cm of room left. The same before the bend would take the car past the middle."""
  inside = 1.35 - lcb.HALF_WIDTH - 0.1
  for ay, more in ((0.71, 0.01), (1.5, 0.01), (0.69, 0.0)):
    assert abs(acc(drive(scene(side, ay=ay, car=inside, half=1.35)))) == pytest.approx(lcb.LEAN_KP * (min(0.36, lcb.LEAN_ROOM) - 0.1) + more, abs=1e-6)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('car, lean', [(0.3, 0.7), (0.7, 0.3), (0.0, 0.5)])
def test_carries_the_cars_motion_on(side, car, lean, no_calm, no_learning):
  """Where it will be in a second, by the first 0.75 s of the path; what the path does later does not matter."""
  geom = scene(side, car=car, lean=lean)
  assert acc(drive(geom, blend=near_once(side))) == pytest.approx(-side * push(lean), abs=0.002)
  later = side * 0.3 * np.interp(T, [1.0, 2.5], [0.0, 1.0])
  for sign in (-1, 1):
    assert acc(drive((*geom[:5], geom[5] + sign * later), blend=near_once(side))) == pytest.approx(-side * push(lean), abs=0.002)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('ay', [1.5, 0.95, 0.7001])
@pytest.mark.parametrize('turn', [-0.08, 0.2])
def test_takes_back_a_share_of_the_models_steering(side, ay, turn, no_learning):
  """Steers in: more push. Steers out again: less. It comes in with the side force of the road or of the car's own path, the
  larger of the two: the exit of a bend is not calmed less than the bend."""
  ahead = lcb.LEAN_T * lcb.LEAN_T_READ / 2 * turn
  b = drive(scene(side, ay=ay, car=0.49, turn=turn), blend=near_once(side))
  share = np.interp(ay + max(turn, 0.0), lcb.LEAN_CALM_AY, [0.0, 1.0])
  top = lcb.LEAN_ACC * np.interp(ay + max(turn, 0.0), lcb.LEAN_BEND, [0.0, 1.0])
  assert acc(b) == pytest.approx(-side * min(top, max(0.0, push(0.49 + ahead) + share * lcb.LEAN_CALM * turn)), abs=0.003)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('more', [-0.25, -0.1, 0.0, 0.05, 0.1, 0.19, 0.21])
def test_steering_in_is_taken_back_a_little_past_the_room_wanted(side, more, no_learning):
  """`more` m of room than wanted, a second ahead, in a lane so wide that its middle is farther: it fades out over LEAN_CALM_PAST."""
  turn, half = 0.3, 2.05
  ahead = lcb.LEAN_T * lcb.LEAN_T_READ / 2 * turn
  b = drive(scene(side, half=half, car=half - lcb.HALF_WIDTH - lcb.LEAN_ROOM - more - ahead, turn=turn), blend=near_once(side))
  share = np.interp(-more, [-lcb.LEAN_CALM_PAST, 0.0], [0.0, 1.0])
  assert abs(acc(b)) == pytest.approx(min(lcb.LEAN_ACC, max(0.0, -lcb.LEAN_KP * more + share * lcb.LEAN_CALM * turn)), abs=0.004)
  assert (b.lean_extra != 0.0) == (more < 0.15)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('half, past', [(2.05, 0.21), (2.05, 0.3), (HALF, 0.17), (1.45, 0.005), (1.45, 0.05), (1.45, 0.12), (1.45, 0.3), (1.55, 0.005)])
@pytest.mark.parametrize('turn', [0.3, 0.6])
def test_nothing_past_the_calm_band_or_the_middle(side, half, past, turn, no_learning):
  """`past` m more room than wanted a second ahead: past the calm band of a wide lane, or past the middle of a narrow one. No push,
  however hard the model steers in."""
  ahead = lcb.LEAN_T * lcb.LEAN_T_READ / 2 * turn
  room = min(half - lcb.HALF_WIDTH, lcb.LEAN_ROOM) + past
  geom, b = scene(side, half=half, car=half - lcb.HALF_WIDTH - room - ahead, turn=turn), near_once(side)
  for _ in range(40):
    drive(geom, blend=b, frames=1)
    assert b.lean_extra == 0.0 and (b.armed[side] or b.lean_off_t)
  # ... and one that is on goes: as in the bend, or at once where the body is too near to the outer line
  b = drive(scene(side, half=half, car=half - lcb.HALF_WIDTH - min(half - lcb.HALF_WIDTH, lcb.LEAN_ROOM) + 0.3), blend=near_once(side))
  low, gap = abs(b.lean_extra), 2 * (half - lcb.HALF_WIDTH) - room - ahead
  drive(geom, blend=b, frames=1)
  jerk = lcb.LEAN_JERK if gap > lcb.LEAN_GAP and not b.lean_off_t else lcb.LEAN_JERK_OFF
  assert low > 0.0 and abs(b.lean_extra) == pytest.approx(low - jerk * DT_MDL)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('half', [1.5, 1.55, 1.59])
def test_stops_at_the_middle_of_the_lane(side, half):
  """A model that steers in is still held a hand short of the middle; from the middle on there is nothing."""
  middle, turn = half - lcb.HALF_WIDTH, 0.2
  ahead = lcb.LEAN_T * lcb.LEAN_T_READ / 2 * turn
  for room, on in ((middle - 0.01, True), (middle + 1e-3, False), (middle + 0.1, False)):
    geom = scene(side, half=half, car=middle - room - ahead, turn=turn)
    want, _ = wanted(near_once(side), geom, side)
    assert (want > 0.05) == on and (want == 0.0) != on


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('past', [0.005, 0.05])
def test_nothing_past_the_middle_of_a_lane_that_ends(side, past):
  """GATE_WIDTH sees 3 m here; the lane is 1.8 m wide in 1.6 s, and its middle is nearer to the line than LEAN_NEAR."""
  x = V * T
  half = np.interp(x, [0.0, 1.6 * V], [1.5, 0.9])
  centre = side * 1.5 / V ** 2 * x ** 2 / 2
  inside = half - 0.9 - past                              # everywhere `past` m more room than the middle has where it ends
  centre = centre - side * inside[0]
  geom = x, centre - half, centre + half, T, x, centre + side * inside
  assert drive(geom, blend=near_once(side)).lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_near_the_line_of_a_lane_that_ends_it_aims_at_its_middle(side, no_calm, no_learning):
  """5 cm beside a centred car where it ends: what LEAN_NEAR adds stops there too, and not 15 cm from the line."""
  x, left, right, t, px, path = scene(side, car=HALF - lcb.HALF_WIDTH)   # on the line
  less = np.interp(x, [1.1 * V, 1.6 * V], [0.0, HALF - lcb.HALF_WIDTH - 0.05])
  outer = pair(side, 2.0, 0.0)                                # only the outer line comes nearer
  want, _ = wanted(LaneCenterBlend(), (x, left + outer[0] * less, right - outer[1] * less, t, px, path), side, now=1.5)
  assert want == pytest.approx((lcb.LEAN_KP + lcb.LEAN_NEAR_KP) * 0.05, abs=0.001)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('inside, share', [(0.76, 0.0), (0.61, 0.5), (0.46, 1.0)])
def test_a_plan_back_to_the_middle_takes_nothing_away_near_the_line(side, inside, share, no_learning):
  """The model plans it all the time there, and the car does not follow. The room is the one a second ahead."""
  turn = -0.08
  ahead = lcb.LEAN_T * lcb.LEAN_T_READ / 2 * turn
  b = drive(scene(side, car=inside - ahead, turn=turn), blend=near_once(side))
  assert acc(b) == pytest.approx(-side * max(0.0, push(inside) + share * lcb.LEAN_CALM * turn), abs=0.003)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('ay', [0.99 * lcb.LEAN_BEND[0], np.mean(lcb.LEAN_BEND), 1.01 * lcb.LEAN_BEND[1], 3.1])
def test_comes_in_with_the_bend(side, ay):
  v = 30.0
  share = np.interp(ay, lcb.LEAN_BEND, [0.0, 1.0])
  assert acc(drive(scene(side, v=v, ay=ay, car=1.3), v=v), v) == pytest.approx(-side * share * lcb.LEAN_ACC, abs=1e-6)


@pytest.mark.parametrize('side', [-1, 1])
def test_starts_before_the_bend(side):
  """The road is next to straight for another 1.9 s. On a road that stays straight there is nothing."""
  for start, on in ((1.9, True), (3.2, False), (1.0, True), (0.7, True)):    # from 1-3 s ahead on
    b = drive(on_road([(side * 0.05, start), (side * 2.5, 99.0)], car=side * 0.65, v=30.0), v=30.0, frames=10)
    assert (abs(b.kappa_road) * 30.0 ** 2 < 0.3) == (start > 1.5) and (b.lean_extra * side < 0.0) == on
  assert drive(scene(side, v=30.0, ay=0.0, car=0.65), v=30.0, blend=near_once(side)).lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_own_path_the_other_way_before_a_bend(side):
  """A straight road with a bend ahead: it counts while the car's own path of the next second does not turn the other way."""
  for ay, on in ((0.05, True), (1e-3, True), (-1e-3, False), (-0.3, False)):
    assert (drive(on_road([(side * ay, 1.9), (side * 2.5, 99.0)], car=side * 0.65, v=30.0), v=30.0, frames=10).lean_extra * side < 0.0) == on


@pytest.mark.parametrize('side', [-1, 1])
def test_plan_beyond_a_second_does_not_count(side, no_calm, no_learning):
  """The path comes 0.5 m nearer to the line between 1 and 1.75 s ahead, or goes away from it. Before the bend as in it: there is no
  ENTRY_T any more, and it takes no push that the first 0.75 s do not ask for."""
  for ay in (0.69, 0.71):
    for way in (1, -1):
      x, left, right, t, px, path = scene(side, ay=ay, car=0.3)
      path = path + way * side * np.interp(T, [1.0, 1.75, 1.76, 2.0, 2.5], [0.0, 0.5, 0.5, 0.5, 0.0])
      b = drive((x, left, right, t, px, path), blend=near_once(side))
      assert abs(acc(b)) == pytest.approx(push(0.3), abs=0.003) and drive((x, left, right, t, px, path)).lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('v, ay, jerk', [(V, 0.69, lcb.ENTRY_JERK), (V, 0.71, lcb.LEAN_JERK)])
def test_how_fast_it_comes(side, v, ay, jerk):
  b = drive(scene(side, v=v, ay=ay, car=1.2), v=v, frames=5)
  assert b.lean_extra == pytest.approx(-side * 5 * jerk * DT_MDL)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('v, radius', [(60 / 3.6, 125.0), (60 / 3.6, 300.0), (80 / 3.6, 199.0)])
def test_nothing_in_ramps_and_slow_bends(side, v, radius):
  """Not near the inner line, not against the model's steering, not for a single frame."""
  for inside in (0.4, 0.7, 1.1):
    for turn in (-0.2, 0.0, 0.3):
      geom, b = scene(side, v=v, ay=v ** 2 / radius, car=inside, turn=turn), LaneCenterBlend()
      for _ in range(60):
        drive(geom, v=v, blend=b, frames=1)
        assert b.lean_extra == 0.0 and not b.gates & LEAN_PUSH


@pytest.mark.parametrize('side', [-1, 1])
def test_ramp_that_opens_stays_one_for_a_while(side):
  """R 226 m, in the middle between 200 and 260, then 300 m"""
  v = 72 / 3.6
  ramp, wide = (scene(side, v=v, ay=v ** 2 / r, car=1.1) for r in (2.0 / (1.0 / 200.0 + 1.0 / 260.0), 300.0))
  low = 0.5 * push(1.1)
  b = drive(ramp, v=v)
  assert abs(acc(b, v)) == pytest.approx(low, rel=0.01)
  drive(wide, blend=b, v=v, frames=20)
  assert abs(acc(b, v)) == pytest.approx(low + 0.2 * push(1.1), abs=0.01)
  drive(wide, blend=b, v=v, frames=100)
  assert abs(acc(b, v)) == pytest.approx(push(1.1))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('radius, frames', [(100.0, 40), (15.0, 40), (5.0, 1)])
def test_ramp_is_forgotten_after_five_seconds(side, radius, frames):
  """... however tight it was: a bend under 50 m (GATE_CURVE) is one as well, but does not weaken the bends of the next minutes"""
  v, slow = 72 / 3.6, 12.0
  wide = scene(side, v=v, ay=v ** 2 / 300.0, car=1.1)
  b = drive(scene(side, v=slow, ay=slow ** 2 / radius), v=slow, frames=frames)
  assert b.tight_k == pytest.approx(lcb.TIGHT_K[1])
  drive(wide, blend=b, v=v, frames=40)
  assert abs(acc(b, v)) < 0.5 * lcb.LEAN_ACC
  drive(wide, blend=b, v=v, frames=100)
  assert abs(acc(b, v)) == pytest.approx(push(1.1))


def tight_bend(side, v, half=HALF, shift=0.0):
  """R 100 m"""
  x, left, right, t, px, path = scene(side, v=v, ay=v ** 2 / 100.0, half=half)
  return x, left + shift, right + shift, t, px, path + shift


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('why', ['slow', 'not active', 'jump', 'narrow', 'wide', 'lane change', 'no lines', 'under 50 m', 'no path'])
def test_ramp_is_remembered_whatever_the_gates_say(side, why):
  """A ramp is one even when its outer line is faint (GATE_PROB) or it is tighter than 50 m (GATE_CURVE). To keep it only while
  nothing is gated lost 29 % of the recorded ramps (H6), so it is not gated. Only a frame that cannot be read says nothing."""
  v = 0.95 * lcb.V_ON if why == 'slow' else 60 / 3.6
  geom = tight_bend(side, v, half={'narrow': 1.25, 'wide': 2.15}.get(why, HALF), shift=0.5 if why == 'jump' else 0.0)
  if why == 'no path':
    geom = (*geom[:5], geom[5] * np.nan)
  if why == 'under 50 m':
    geom = scene(side, v=v, ay=v ** 2 / 40.0)
  kw = {'not active': {'lat_active': False}, 'lane change': {'change': True}, 'no lines': {'probs': (0.1, 0.1)}}.get(why, {})
  b = drive(scene(side, v=v, ay=0.0), v=v, frames=5)
  assert b.tight_k < 1e-6
  drive(geom, v=v, blend=b, frames=3, **kw)
  gate = {
    'jump': GATE_JUMP, 'no lines': GATE_PROB, 'under 50 m': lcb.GATE_CURVE,
    'slow': 0, 'not active': 0, 'lane change': lcb.GATE_LANE_CHANGE, 'no path': lcb.GATE_INVALID,
  }.get(why, lcb.GATE_WIDTH)
  assert not gate or b.gates & gate
  assert b.tight_k == pytest.approx(0.0 if why == 'no path' else lcb.TIGHT_K[1], abs=1e-6)


@pytest.mark.parametrize('side', [-1, 1])
def test_ramp_memory_weakens_the_next_bend(side):
  """Out of a ramp read with a faint outer line, and into R 300 m: half a push 2.5 s later, all of it after five."""
  v = 72 / 3.6
  b = drive(scene(side, v=v, ay=v ** 2 / 180.0, car=1.1), v=v, probs=pair(side, 0.1, 0.9))
  assert b.gates & GATE_PROB and b.lean_extra == 0.0 and b.tight_k == pytest.approx(lcb.TIGHT_K[1])
  wide = scene(side, v=v, ay=v ** 2 / 300.0, car=1.1)
  drive(wide, v=v, blend=b, frames=50)
  assert b.tight_k == pytest.approx(np.mean(lcb.TIGHT_K)) and 0.02 < abs(b.lean_extra) < 0.55 * push(1.1)
  drive(wide, v=v, blend=b, frames=100)
  assert abs(b.lean_extra) == pytest.approx(push(1.1))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('kmh', [41.0, 50.0, 63.0])
def test_slow_ramp_is_kept_for_five_seconds(side, kmh):
  """Nothing is pushed at this speed, but it is a ramp all the same. Hands on the wheel and AVOID do not change that."""
  v = kmh / 3.6
  b = drive(tight_bend(side, v), v=v, frames=45)
  assert b.tight_k == pytest.approx(lcb.TIGHT_K[1]) and b.lean_extra == 0.0
  straight = scene(side, v=v, ay=0.0)
  for n in range(1, 5):
    drive(straight, v=v, blend=b, frames=int(1.0 / DT_MDL))
    assert b.tight_k == pytest.approx(lcb.TIGHT_K[1] - n * lcb.TIGHT_FORGET)
  b = drive(tight_bend(side, v), v=v, frames=45)           # a gate that closes afterwards does not take it away at once
  drive(straight, v=v, blend=b, frames=1, lat_active=False)
  assert b.tight_k == pytest.approx(lcb.TIGHT_K[1] - lcb.TIGHT_FORGET * DT_MDL)
  assert drive(tight_bend(side, v), v=v, frames=45, pressed=True).tight_k == pytest.approx(lcb.TIGHT_K[1])


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('kmh, share', [(63.0, 1.0), (67.5, 0.5), (72.0, 0.0)])
def test_slow_bend_is_taken_like_a_ramp(side, kmh, share):
  """R 280-360 m"""
  v = kmh / 3.6
  top = min(push(1.1), lcb.LEAN_ACC * np.interp(1.1, lcb.LEAN_BEND, [0.0, 1.0]))
  assert abs(acc(drive(scene(side, v=v, ay=1.1, car=1.1), v=v), v)) == pytest.approx((1.0 - share) * top, rel=0.01)
  b = drive(scene(side, v=v, ay=1.1, car=0.5), v=v, blend=near_once(side))
  assert (b.lean_extra == 0.0) == (share == 1.0)


@pytest.mark.parametrize('side', [-1, 1])
def test_slowing_down_lets_it_fade(side):
  """... and not faster than in the bend, also before it."""
  b = drive(scene(side, v=72 / 3.6, ay=0.6, car=1.2), v=72 / 3.6)
  before = b.lean_extra
  drive(scene(side, v=63 / 3.6, ay=0.6, car=1.2), v=63 / 3.6, blend=b, frames=3)
  assert before - b.lean_extra == pytest.approx(-side * 3 * lcb.LEAN_JERK * DT_MDL)


@pytest.mark.parametrize('side', [-1, 1])
def test_ramp_ahead(side):
  """The road is next to straight here, and a ramp of R 200 m begins soon."""
  v, start = 72 / 3.6, 1.2
  ramp, wide = (abs(drive(on_road([(side * 0.05, start), (side * v ** 2 / r, 99.0)], car=side * 1.6, v=v), v=v).lean_extra) for r in (200.0, 300.0))
  assert wide == pytest.approx(lcb.LEAN_ACC, rel=0.05) and 0.0 <= ramp < 0.6 * wide


@pytest.mark.parametrize('side', [-1, 1])
def test_fades_out_near_the_outer_line_with_the_line_read(side, no_calm):
  """LEAN_GAP itself: not past it, and the last of it goes slowly"""
  geom = scene(side, car=-(HALF - lcb.HALF_WIDTH - lcb.LEAN_GAP - 1e-6), lean=1.5)
  assert abs(acc(drive(geom))) < 1e-4


@pytest.mark.parametrize('side', [-1, 1])
def test_lane_that_gets_narrow(side, no_learning):
  """There is no room on either side: the aim is the middle and not more."""
  for inside in (0.05, 0.3):
    x, left, right, t, px, path = scene(side, car=inside)
    less = np.interp(x, [0.0, V], [0.0, 0.6])
    b = drive((x, left + less, right - less, t, px, path))
    assert abs(acc(b)) == pytest.approx(push(inside, HALF - 0.6), abs=0.002)
  # ... and the narrowest place from 1.5 to 2 s ahead counts
  x, left, right, t, px, path = scene(side, car=0.6)
  less = np.interp(x, [1.5 * V, 1.9 * V], [0.0, 0.5])
  b = drive((x, left + less, right - less, t, px, path))
  assert abs(acc(b)) == pytest.approx(lcb.LEAN_KP * 0.1, abs=0.002)
  # ... or the place where the car is now: in the middle of a lane that gets wider it gets nothing
  x, left, right, t, px, path = scene(side, car=0.0, half=1.4)
  more = np.interp(x, [0.8 * V, 1.4 * V], [0.0, 0.5])
  assert drive((x, left - more, right + more, t, px, path), blend=near_once(side)).lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_is_not_added_to_the_learned_correction(side):
  """The two are not summed up: the stronger one counts."""
  geom = scene(side, car=0.25, half=NARROW)
  plain, b = drive(geom, blend=LaneCenterBlend(OUTWARD), objects=None), drive(geom, blend=near_once(side, OUTWARD))
  assert not plain.gates and plain.w == 1.0 and abs(acc(plain)) > push(0.25, NARROW)
  assert acc(b) == acc(plain)
  weak = drive(geom, blend=near_once(side, 0.2 * OUTWARD), frames=40)
  assert acc(weak) == pytest.approx(-side * push(0.25, NARROW)) and weak.lean_extra != 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_without_a_radar_nothing_changes(side):
  b = drive(scene(side), blend=near_once(side), objects=None)
  assert b.gates & GATE_AVOID and not b.gates & LEAN_PUSH
  assert b.curvature == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_learned_correction_toward_the_inside(side):
  b = drive(scene(side), blend=LaneCenterBlend(-OUTWARD))
  assert acc(b) == pytest.approx(-side * push(0.6))


@pytest.mark.parametrize('side', [-1, 1])
def test_faint_line(side):
  geom, nan = scene(side), float('nan')
  b = drive(geom, probs=pair(side, 0.1, 0.9))
  assert b.gates & GATE_PROB and acc(b) == pytest.approx(-side * push(0.6))
  for probs in (pair(side, 0.9, 0.69), pair(side, 0.9, nan), (nan, nan)):
    assert drive(geom, probs=probs).curvature == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_speed_and_side_force_limits(side):
  for v, on in ((63 / 3.6, False), (66 / 3.6, True)):
    assert bool(drive(scene(side, v=v, ay=1.0), v=v).gates & LEAN_PUSH) == on
  for v, ay, on in ((30.0, 3.2, True), (30.0, 3.4, False)):
    assert bool(drive(scene(side, v=v, ay=ay, car=0.8), v=v).gates & LEAN_PUSH) == on


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('gap, share', [(0.34, 0.0), (0.45, 0.5), (0.56, 1.0)])
def test_fades_out_near_the_outer_line(side, gap, share, no_calm):
  """The car is on the outer side still and comes in."""
  geom = scene(side, car=-(HALF - lcb.HALF_WIDTH - gap), lean=1.3)
  assert acc(drive(geom)) == pytest.approx(-side * share * lcb.LEAN_ACC)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('prob, share', [(0.7, 1.0), (0.5, 1.0), (0.4, 0.875), (0.3, 0.5), (0.0, 0.5), (float('nan'), 0.0)])
def test_faint_outer_line_counts_nearer(side, prob, share, no_calm):
  geom = scene(side, car=-(HALF - lcb.HALF_WIDTH - 0.75), lean=1.3)
  assert acc(drive(geom, probs=pair(side, prob, 0.9))) == pytest.approx(-side * share * lcb.LEAN_ACC)


@pytest.mark.parametrize('side', [-1, 1])
def test_car_that_comes_near_the_outer_line(side, no_calm):
  """Less than 35 cm of room: it has to go."""
  b = drive(scene(side, car=-(HALF - lcb.HALF_WIDTH - 0.56), lean=1.3))
  assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC)
  drive(scene(side, car=-(HALF - lcb.HALF_WIDTH - 0.34), lean=1.3), blend=b, frames=4)
  assert not b.gates & GATE_JUMP
  assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC - 4 * lcb.LEAN_JERK_OFF * DT_MDL)


@pytest.mark.parametrize('side', [-1, 1])
def test_outer_line_that_flickers_around_a_limit(side, no_calm):
  """Neither its probability nor its place takes the push out in one go."""
  rng = np.random.default_rng(7)
  for gap, probs in ((0.75, (0.29, 0.31)), (0.64, (0.25, 0.75))):
    geom = scene(side, car=-(HALF - lcb.HALF_WIDTH - gap), lean=1.3)
    b, last = drive(geom), None
    for _ in range(400):
      drive(geom, blend=b, probs=pair(side, rng.choice(probs), 0.9), frames=1)
      assert last is None or abs(b.lean_extra - last) <= lcb.LEAN_JERK * DT_MDL + 1e-12
      last = b.lean_extra
    assert last != 0.0


def tighter(side, ay, from_s, v=V):
  """The scene with a path that turns in with `ay` from from_s on."""
  x, left, right, t, px, path = scene(side, v=v, car=1.1)
  return x, left, right, t, px, path + side * (ay - 1.5) * np.maximum(T - from_s, 0.0) ** 2 / 2


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('ay, from_s, on', [(3.9, 2.0, False), (3.0, 2.0, True), (3.9, 3.6, True)])
def test_nothing_before_a_bend_gets_too_tight(side, ay, from_s, on):
  """Palisade, 61 km/h ramp: the motor ran out of torque 1.5 s after the push began, and the car went wide."""
  b = drive(tighter(side, ay, from_s))
  assert acc(b) == pytest.approx(-side * push(1.1) if on else 0.0, abs=0.003)
  b = drive(scene(side, car=1.1))
  drive(tighter(side, ay, from_s), blend=b, frames=4)      # a push that is on goes slowly
  assert abs(acc(b)) == pytest.approx(push(1.1) - (0.0 if on else 4 * lcb.LEAN_JERK * DT_MDL), abs=0.003)


@pytest.mark.parametrize('side', [-1, 1])
def test_lane_that_turns_more_than_the_path(side):
  for ay, on in ((3.2, True), (3.4, False)):
    x, left, right, t, px, path = scene(side, v=30.0, ay=ay, car=1.1)
    b = drive((x, left, right, t, px, path - side * 0.4 * T ** 2 / 2), v=30.0)
    assert (b.lean_extra != 0.0) == on


@pytest.mark.parametrize('v', [0.0, 0.05, 0.5, 3.0])
def test_standing_and_crawling(v):
  """The lines come at fixed distances: none of them is a second ahead here."""
  x = np.array(ModelConstants.X_IDXS)
  b = drive((x, np.full(33, -1.7), np.full(33, 1.7), T, v * T, np.zeros(33)), v=v, frames=5)
  assert b.lean_extra == 0.0 and np.isfinite(b.curvature)


@pytest.mark.parametrize('side', [-1, 1])
def test_stays_to_the_end_of_the_bend(side):
  """The road is straight again from 1.2 s on."""
  b = drive(on_road([(side * 1.9, 1.2), (0.0, 99.0)], car=side * 0.7), frames=40)
  assert side * b.kappa_road * V ** 2 > lcb.LEAN_BEND[1]
  assert b.lean_extra * side < -0.05


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('now, near, ahead, on', [
  (1.5, 1.5, 1.5, True),
  (1.5, 1.5, -1.5, True),                                  # this bend counts to its end
  (0.6, 0.3, 2.0, True),                                   # in the next one
  (0.6, -0.2, 2.0, False),                                 # the 2 s fit is, the road and the path here still turn the other way
  (0.6, -0.09, 2.0, False),
  (1.5, -0.8, 2.5, False),
  (-0.2, -0.2, 2.0, False),
  (-0.45, -1.2, 2.0, False),                               # NEON_R5, 5a3@1150
  (-1.5, -1.5, 2.0, False),
  (0.3, 0.3, 2.0, True),                                   # the road ahead counts
  (0.3, -0.2, 2.0, False),
  (0.3, 0.3, 0.3, False),
])
def test_s_bend(side, now, near, ahead, on):
  """Side forces toward `side` of the road: over 2 s, within 1 s (the path follows it there) and 1-3 s ahead. The next bend counts as soon as the last one
  is over, and not before: in the turn of an S-bend the wheel is late anyway, and a push makes it overshoot (Palisade, 86 km/h)."""
  b = LaneCenterBlend()
  b.kappa_road = side * now / V ** 2
  x, left, right, t, px, path = on_road([(side * near, 1.0), (side * ahead, 99.0)], car=side * 0.6)
  assert side * near_side_force((x, left, right)) == pytest.approx(near, abs=0.03)
  lean, jerk = b._lean_push(V, 0.9, 0.9, left + HALF, x, left, right, t, px, path, (False, False), (), 0.0)
  assert (lean * side < 0.0) == on
  assert not on or jerk == (lcb.ENTRY_JERK if max(now, near) < lcb.ENTRY_AY else lcb.LEAN_JERK)


@pytest.mark.parametrize('side', [-1, 1])
def test_s_bend_while_the_near_road_turns_the_other_way(side):
  """The 2 s fit is in the next bend already, the next second of the road is not: nothing yet, through the whole class."""
  geom = on_road([(-side * 1.0, 0.8), (side * 3.0, 99.0)], car=side * 0.6)
  b = drive(geom, frames=30)
  assert side * b.kappa_road * V ** 2 > lcb.LEAN_BEND[0] and side * near_side_force(geom) < -0.1
  assert b.lean_extra == 0.0
  # ... and as long as the 2 s fit is in the last one
  geom = on_road([(-side * 1.5, 1.2), (side * 2.5, 99.0)], car=side * 0.6)
  b = drive(geom, frames=30)
  assert -lcb.LEAN_BEND[0] < side * b.kappa_road * V ** 2 < -0.1 and b.lean_extra == 0.0
  assert drive(on_road([(side * 1.5, 99.0)], car=side * 0.6), frames=3).lean_extra * side < 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_s_bend_driven_through(side):
  """A bend to -side, then one to `side`, each with the car inside. The push of the first one goes first; the one for the second
  starts when the road here has turned, and nothing ever changes faster than ENTRY_JERK."""
  b, last, grew, seen = LaneCenterBlend(), 0.0, [], []
  for i in range(200):
    until = 5.0 - i * DT_MDL
    inside = side * float(np.interp(until, [-0.5, 1.0], [0.39, -0.39]))
    geom = on_road([(-side * 1.5, until), (side * 1.5, 99.0)] if until > 0.0 else [(side * 1.5, 99.0)], car=inside, half=1.56)
    drive(geom, blend=b, frames=1)
    toward = -side * b.lean_extra                           # + the push for the second bend
    if b.lean_extra * last >= 0.0 and abs(b.lean_extra) > abs(last) + 1e-12 and toward > 0.0:
      grew.append((side * near_side_force(geom), side * b.kappa_road * V ** 2))
    assert abs(b.lean_extra - last) <= lcb.ENTRY_JERK * DT_MDL + 1e-12 and not b.lean_off_t
    last = b.lean_extra
    seen.append(toward)
  assert min(seen) < -0.02 and seen[-1] == pytest.approx(push(0.39, 1.56), abs=0.002)
  assert min(n for n, _ in grew) > -0.06 and min(k for _, k in grew) > -0.06
  assert np.count_nonzero(np.diff(np.sign([s for s in seen if s]))) == 1


@pytest.mark.parametrize('side', [-1, 1])
def test_own_path_is_a_whole_second(side):
  """An S-bend that turns back once more within the second: half a second of it is no proof that the car is through the last bend."""
  geom = on_road([(side * 1.0, 0.45), (-side * 2.5, 1.0), (side * 3.0, 99.0)], car=side * 0.65)
  assert wanted(near_once(side), geom, side, now=0.6)[0] == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_path_that_says_nothing_about_the_next_second(side, no_calm):
  """Points of the path less than half a metre apart: then the 2 s fit counts for it. What they say here is the other way."""
  x, left, right, t, _, _ = scene(side, ay=1.0, car=1.0)
  for near, on in ((1.0, True), (V, False)):                # px moves with 1 m/s for the first third of a second
    px = np.where(T < 0.36, near * T, V * T)
    want, _ = wanted(near_once(side), (x, left, right, t, px, -side * 0.05 / V ** 2 * px ** 2 / 2), side)
    assert (want > 0.0) == on


@pytest.mark.parametrize('side', [-1, 1])
def test_path_that_does_not_go_forward(side):
  x, left, right, t, px, path = scene(side)
  for bad in (np.zeros_like(px), np.minimum(px, 2.0 * V), -px):
    assert drive((x, left, right, t, bad, path)).lean_extra == 0.0


@pytest.mark.parametrize('motor', [0.91, -0.91, float('nan')])
def test_motor_at_its_limit(motor):
  geom = scene(1)
  b = drive(geom, motor=0.89)
  assert acc(b) == pytest.approx(-push(0.6))
  drive(geom, blend=b, motor=motor, frames=2)
  assert acc(b) == pytest.approx(-push(0.6) + 2 * lcb.LEAN_JERK_OFF * DT_MDL)


@pytest.mark.parametrize('side', [-1, 1])
def test_blind_spot(side, no_calm, no_learning):
  """A car beside us: no push toward it at all, also with 1.3 m of room to the line of a 3.8 m wide lane."""
  for half, gap in ((1.9, 1.3), (HALF, 1.2), (2.05, 1.9), (NARROW, 0.9)):
    geom = scene(side, half=half, car=gap - (half - lcb.HALF_WIDTH), lean=1.5)
    assert abs(acc(drive(geom))) > 0.2
    b = LaneCenterBlend()
    for _ in range(60):
      drive(geom, blend=b, blind=pair(side, True, False), frames=1)
      assert b.lean_extra == 0.0 and not b.gates & LEAN_PUSH
    # on the inner side it does not matter
    assert acc(drive(geom, blind=pair(side, False, True))) == acc(drive(geom))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('seen', [1, 3, 50])
def test_blind_spot_counts_for_two_seconds(side, seen, no_calm):
  """40 frames, the last one with the car in it included: a car that hangs there flickers. Radar that drops out does not shorten it."""
  geom = scene(side, half=1.9, car=0.39, lean=1.5)
  for dropout in (False, True):
    b = drive(geom, blind=pair(side, True, False), frames=seen)
    for i in range(HOLD - 1):
      drive(geom, blend=b, objects=None if dropout and i % 3 == 1 else (), frames=1)
      assert b.lean_extra == 0.0, i
    drive(geom, blend=b, frames=1)
    assert abs(b.lean_extra) == pytest.approx(lcb.LEAN_JERK * DT_MDL)
  for _ in range(5):                                       # seen again in the last frame: from the start
    drive(geom, blend=b, blind=pair(side, True, False), frames=1)
    drive(geom, blend=b, frames=HOLD - 1)
    assert b.lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('half, gap, jerk', [
  (1.9, 1.30, lcb.LEAN_JERK), (1.9, 0.92, lcb.LEAN_JERK),           # short of the middle of the lane: as in the bend
  (1.9, 0.90, lcb.LEAN_JERK_OFF), (1.9, 0.62, lcb.LEAN_JERK_OFF),   # past it: as fast as it can
  (1.45, 0.61, lcb.LEAN_JERK), (1.45, 0.59, lcb.LEAN_JERK_OFF),     # narrow lane: 0.6 m to the outer line
])
def test_blind_spot_takes_a_push_out_in_two_ways(side, half, gap, jerk, no_calm):
  """Never any growth, and off for the whole 2 s."""
  geom = scene(side, half=half, car=gap - (half - lcb.HALF_WIDTH), lean=1.5)
  for frames in (1, 4, 11):
    b = drive(geom)
    assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC)
    for n in range(1, frames + 1):
      drive(geom, blend=b, blind=pair(side, True, False), frames=1)
      assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC - n * jerk * DT_MDL)
  # seen for one frame only: it goes on going, and does not come back before the 40th frame
  b, last = drive(geom), lcb.LEAN_ACC
  for n in range(HOLD):
    drive(geom, blend=b, blind=pair(side, n == 0, False), frames=1)
    assert abs(acc(b)) == pytest.approx(max(0.0, last - jerk * DT_MDL), abs=1e-12)
    last = abs(acc(b))
  drive(geom, blend=b, frames=1)
  assert abs(acc(b)) == pytest.approx(last + lcb.LEAN_JERK * DT_MDL)
  # ... and off for as long as it is there
  drive(geom, blend=b, blind=pair(side, True, False), frames=70)
  assert b.lean_extra == 0.0
  drive(geom, blend=b, frames=HOLD - 1)
  assert b.lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('gap, jerk', [(0.9, lcb.LEAN_JERK), (0.8, lcb.LEAN_JERK_OFF), (0.7, lcb.LEAN_JERK_OFF), (0.59, lcb.LEAN_JERK_OFF)])
def test_how_fast_it_goes_when_a_car_comes(side, gap, jerk, no_calm):
  """3.6 m lane, half of it is 0.81 m beside the body: past the middle it goes as fast as it can, short of it as in the bend."""
  geom = scene(side, half=1.8, car=gap - 0.81, lean=1.5)
  b = drive(geom)
  car = radar(-side, 1.2, 12.0, V, geom)
  drive(geom, blend=b, objects=car, frames=4)
  assert b.outer_need[-side] == pytest.approx(lcb.TAKEN_GAP)
  assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC - 4 * jerk * DT_MDL)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('what', ['radar', 'blind spot'])
@pytest.mark.parametrize('speed', [0.0, 0.1])
def test_car_that_comes_while_past_the_middle(side, what, speed, no_calm):
  """The car is past the middle of a 3.6 m lane, drifts out with `speed` m/s and gets nothing but the push. What the push still
  adds to the way once there is a car is a third of its size, m, for it is gone in a second; at LEAN_JERK it was 0.8 m."""
  gap, v_out, way, b = 0.70, speed, 0.0, LaneCenterBlend()
  start = scene(side, half=1.8, car=gap - 0.81, lean=1.5)
  drive(start, blend=b)
  assert abs(b.lean_extra) == pytest.approx(lcb.LEAN_ACC)
  for i in range(60):
    geom = scene(side, half=1.8, car=gap - way - i * DT_MDL * speed - 0.81, lean=1.5)
    kw = {'objects': radar(-side, 1.2, 12.0, V, geom)} if what == 'radar' else {'blind': pair(side, True, False)}
    drive(geom, blend=b, frames=1, **kw)
    assert i < int(1.0 / DT_MDL) - 1 or b.lean_extra == pytest.approx(0.0, abs=1e-12)
    if b.lean_extra == 0.0:
      break
    v_out += abs(b.lean_extra) * DT_MDL
    way += (v_out - speed) * DT_MDL
  assert way < lcb.LEAN_ACC / 3 + 0.01


@pytest.mark.parametrize('side', [-1, 1])
def test_radar_that_drops_out(side):
  """One or two frames let the push fade a little. From the third on it counts as a car beside us."""
  geom = scene(side, car=0.9)
  b = drive(geom)
  drive(geom, blend=b, objects=None, frames=2)
  assert abs(acc(b)) == pytest.approx(push(0.9) - 2 * lcb.LEAN_JERK * DT_MDL)
  assert b.outer_need == {-1: 0.0, 1: 0.0}
  drive(geom, blend=b, frames=3)
  assert abs(acc(b)) == pytest.approx(push(0.9))
  drive(geom, blend=b, objects=None, frames=3)
  assert b.outer_need == {-1: lcb.TAKEN_GAP, 1: lcb.TAKEN_GAP}
  drive(geom, blend=b, objects=None, frames=60)
  assert acc(b) == 0.0
  b = drive(geom)
  for _ in range(20):                                      # every third frame: never two in a row
    drive(geom, blend=b, objects=None, frames=1)
    drive(geom, blend=b, frames=2)
  assert b.outer_need == {-1: 0.0, 1: 0.0} and abs(acc(b)) == pytest.approx(push(0.9))


@pytest.mark.parametrize('side', [-1, 1])
def test_bend_to_the_other_side(side):
  """The push of the last bend goes first."""
  first, then = scene(side, car=0.39), scene(-side, car=0.39)   # more would be a line that jumps
  low = push(0.39)
  b = drive(first, blend=near_once(side))
  b.armed[-side] = True
  drive(then, blend=b, frames=1)
  assert b.armed == {side: False, -side: True}
  assert b.lean_extra == pytest.approx(-side * max(0.0, low - lcb.ENTRY_JERK * DT_MDL))
  seen = []
  for _ in range(60):
    drive(then, blend=b, frames=1)
    seen.append(b.lean_extra * side)
  assert b.lean_extra == pytest.approx(side * low)
  assert np.max(np.diff(seen)) <= lcb.ENTRY_JERK * DT_MDL + 1e-9
  b = drive(first, blend=near_once(side))
  drive(scene(-side, ay=3.5, car=0.39), blend=b, frames=1)  # no push there, but the last one goes as fast
  assert b.lean_extra == pytest.approx(-side * max(0.0, low - lcb.ENTRY_JERK * DT_MDL))


def test_limits():
  """What the bends were driven with, in the simulation: the frozen lcb_v60. Stiffer or quicker lets the wheel slip (K5, 2026-12-26)."""
  assert (lcb.LEAN_ACC, lcb.LEAN_JERK, lcb.ENTRY_JERK, lcb.LEAN_JERK_OFF) == (0.25, 0.08, 0.2, 0.25)
  assert (lcb.LEAN_ROOM, lcb.LEAN_KP, lcb.LEAN_ARM, lcb.LEAN_NEAR, lcb.LEAN_NEAR_KP) == (0.6, 0.22, 0.20, 0.15, 0.2)
  assert (lcb.LEAN_CALM, lcb.LEAN_CALM_PAST, lcb.LEAN_CALM_AY, lcb.LEAN_CALM_ROOM) == (0.45, 0.2, (0.7, 1.2), (0.0, 0.3))
  assert (lcb.LEAN_BEND, lcb.ENTRY_AY, lcb.LEAN_AY_MAX, lcb.LEAN_MOTOR) == ((0.5, 1.0), 0.7, 3.3, 0.9)
  assert np.round([*np.divide(1.0, lcb.TIGHT_K), *np.multiply(3.6, lcb.TIGHT_V)], 6).tolist() == [260.0, 200.0, 64.0, 71.0]
  assert (lcb.LEAN_GAP, lcb.LEAN_GAP_FADE, lcb.TAKEN_GAP, lcb.TAKEN_CLEAR, lcb.CAR_HALF, lcb.HALF_WIDTH) == (0.35, 0.2, 0.6, 0.85, 0.9, 0.99)
  assert (lcb.OUTER_HOLD_S, lcb.STAND_FRAMES, lcb.STAND_HOLD_S, lcb.RADAR_MISS_MAX, HOLD) == (2.0, 3, 0.5, 3, 40)
  assert (lcb.LEAN_T, lcb.LEAN_T_READ, lcb.LEAN_CALM_T[-1], lcb.RADAR_TO_CAMERA) == (1.0, 0.75, 2.0, 1.52)
  assert not any(hasattr(lcb, x) for x in ('ENTRY_T', 'ENTRY_BIAS', 'NEAR_TOL', 'CAR_SIDE_M'))


def radar(side, gap, d, v_obj, geom, v=V):
  """One radar point `gap` m beyond the line on `side`, yRel + left."""
  line = geom[2] if side > 0 else geom[1]
  return [(d, -(np.interp(d + lcb.RADAR_TO_CAMERA, geom[0], line) + side * gap), v_obj - v)]


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('gap, d, v_obj, there', [
  (1.2, 5.1, V, True),             # a car ahead of us
  (1.2, 2.5, V, True),             # ... and beside us
  (1.2, 0.0, V, True),
  (1.2, 24.0, V, True),
  (1.2, 26.0, V, False),           # as fast as we are, farther ahead
  (1.2, 5.1, 0.35 * V, False),     # a rail read with an along-track speed
  (1.2, 5.1, 0.45 * V, True),
  (1.2, 40.0, V - 15.0, True),     # we are on it in 2.7 s
  (1.2, 40.0, V - 10.0, False),
  (1.2, 80.0, -V, True),           # oncoming
  (2.6, 5.1, V, False),            # two lanes away
  (0.3, 20.0, 0.0, False),         # a rail or a post behind the line
  (-0.9, 20.0, 0.0, True),         # a cone in our lane
  (-0.9, 4.0, 0.0, True),
  (-0.9, -1.0, 0.0, False),        # passed already
  (-0.9, 60.0, 0.0, False),        # too far to place it
  (-0.9, 8.0, 4.0, True),          # one that creeps into our lane is a car
  (-0.9, 8.0, 2.0, True),          # slower it is standing
])
def test_radar_objects(side, gap, d, v_obj, there):
  geom = scene(side, car=0.3)
  found = nearest_beyond(radar(-side, gap, d, v_obj, geom), V, geom[0], geom[1 if side > 0 else 2], -side, HALF - lcb.HALF_WIDTH)
  edge = gap - lcb.CAR_HALF if there else np.inf
  assert found == pytest.approx((np.inf, edge) if abs(v_obj) < lcb.MOVING_V else (edge, np.inf))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('d', [0.5, 1.0, 2.0, 3.0, 4.0, 4.9, 12.0])
def test_car_half_close_range(side, d, no_calm):
  """Beside us the radar point may still be the middle of the car (5a3@1176: 0.7 m ahead, 4 cm beyond the line)."""
  geom = scene(side, car=0.3)
  line, half = geom[1 if side > 0 else 2], HALF - lcb.HALF_WIDTH
  for gap in (0.036, 0.5, 1.2):
    car, thing = nearest_beyond(radar(-side, gap, d, V, geom), V, geom[0], line, -side, half)
    assert (car, thing) == (pytest.approx(gap - 0.9), np.inf)
    b = drive(geom, objects=radar(-side, gap, d, V, geom), frames=1)
    assert b.outer_need[-side] == pytest.approx(max(lcb.TAKEN_GAP, lcb.TAKEN_CLEAR - gap + 0.9))
  for gap in (-0.8, -0.5):
    car, thing = nearest_beyond(radar(-side, gap, d, 0.0, geom), V, geom[0], line, -side, half)
    assert (car, thing) == (np.inf, pytest.approx(gap - 0.9))
  # the car of 5a3@1176 takes the push out
  b = drive(scene(side, car=0.3, lean=1.5))
  drive(scene(side, car=0.3, lean=1.5), blend=b, objects=radar(-side, 0.036, d, V, geom), frames=2)
  assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC - 2 * lcb.LEAN_JERK_OFF * DT_MDL)


def test_nearest_radar_object_counts():
  geom = scene(1)
  points = [p for gap in (1.8, 1.1, 2.3) for p in radar(-1, gap, 12.0, V, geom)] + [(float('nan'), 1.0, 0.0), (9.0, float('nan'), 0.0)]
  assert nearest_beyond(points, V, geom[0], geom[1], -1, 0.76) == pytest.approx((0.2, np.inf))
  assert nearest_beyond([], V, geom[0], geom[1], -1, 0.76) == (np.inf, np.inf)


@pytest.mark.parametrize('side', [-1, 1])
def test_standing_thing_in_the_lane(side):
  """It counts from the third frame on, or from the fifth if one is missing, and half a second longer than it is seen; single
  points of a rail and two in a row do not."""
  geom = scene(side, car=0.9)
  cone, rail = radar(-side, -0.9, 30.0, 0.0, geom), radar(-side, 0.3, 30.0, 0.0, geom)
  need = lcb.TAKEN_CLEAR + 0.9 + lcb.CAR_HALF
  b = drive(geom)
  for seen, gone in ((1, 1), (2, 2), (1, 2), (1, 1)):
    for _ in range(15):
      drive(geom, blend=b, objects=cone, frames=seen)
      assert b.outer_need[-side] == 0.0
      drive(geom, blend=b, objects=rail, frames=gone)
      assert b.outer_need[-side] == 0.0
  assert abs(acc(b)) == pytest.approx(push(0.9))
  drive(geom, blend=b, objects=cone, frames=2)
  assert b.outer_need[-side] == 0.0
  drive(geom, blend=b, objects=cone, frames=1)
  assert b.outer_need == pytest.approx({-side: need, side: 0.0})
  assert abs(acc(b)) == pytest.approx(push(0.9) - lcb.LEAN_JERK_OFF * DT_MDL)
  drive(geom, blend=b, objects=rail, frames=int(lcb.STAND_HOLD_S / DT_MDL) - 1)
  assert b.outer_need[-side] == pytest.approx(need)
  drive(geom, blend=b, objects=rail, frames=1)
  assert b.outer_need[-side] == 0.0
  drive(geom, blend=b, objects=cone)
  assert acc(b) == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_standing_thing_that_flickers(side):
  """Two frames with it, one without (252 times in the recorded drives), and a frame without radar."""
  geom = scene(side, car=0.9)
  cone, rail = radar(-side, -0.9, 30.0, 0.0, geom), radar(-side, 0.3, 30.0, 0.0, geom)
  for frames in ((cone, cone, rail, cone, cone), (cone, cone, (), cone, cone), (cone, cone, None, cone), (cone, None, cone, None, cone)):
    b = drive(geom)
    for objects in frames:
      assert b.outer_need == {-side: 0.0, side: 0.0}
      drive(geom, blend=b, objects=objects, frames=1)
    assert b.outer_need[-side] == pytest.approx(lcb.TAKEN_CLEAR + 0.9 + lcb.CAR_HALF) and b.outer_need[side] == 0.0
  # however long it was there: two frames without it, and it takes more than one point to bring it back
  drive(geom, blend=b, objects=cone, frames=50)
  drive(geom, blend=b, objects=rail, frames=int(lcb.STAND_HOLD_S / DT_MDL))
  assert b.outer_need[-side] == 0.0
  drive(geom, blend=b, objects=cone, frames=2)
  assert b.outer_need[-side] == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_keeps_away_from_a_car_near_the_line(side, no_calm):
  """0.85 m stays between the two sides; a push that is on does not take the body past the middle of the lane in any case, and
  none begins."""
  room = HALF - lcb.HALF_WIDTH
  for gap, need in ((1.7, 0.6), (0.9, 0.85), (0.5, 1.25), (0.2, 1.55)):
    least = max(need, room)
    cases = ((least - 0.01, 0.0, lcb.LEAN_JERK_OFF), (least + 0.01, 0.05, lcb.LEAN_JERK),
             (least + 0.1, 0.5, lcb.LEAN_JERK), (least + 0.21, 1.0, 0.0))
    for body, share, jerk in cases:
      geom = scene(side, car=body - room, lean=1.5)
      car = radar(-side, gap, 12.0, V, geom)
      b = drive(geom)
      assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC)
      drive(geom, blend=b, objects=car, frames=1)
      assert b.outer_need == pytest.approx({-side: need, side: 0.0})
      assert abs(acc(b)) == pytest.approx(lcb.LEAN_ACC - jerk * DT_MDL)
      drive(geom, blend=b, objects=car)
      assert abs(acc(b)) == pytest.approx(share * lcb.LEAN_ACC, abs=1e-6)
      assert drive(geom, blend=near_once(side), objects=car).lean_extra == 0.0
  # the same on the inside does not matter
  assert abs(acc(drive(geom, objects=radar(side, 0.2, 12.0, V, geom)))) == pytest.approx(lcb.LEAN_ACC)


@pytest.mark.parametrize('side', [-1, 1])
def test_car_beside_us_counts_for_two_seconds(side):
  """The nearest it has been, then what is there now."""
  geom = scene(side, car=0.9)
  near, far = radar(-side, 0.5, 12.0, V, geom), radar(-side, 1.6, 12.0, V, geom)
  b = drive(geom, objects=near, frames=5)
  drive(geom, blend=b, objects=far, frames=int(2.0 / DT_MDL) - 1)
  assert b.outer_need[-side] == pytest.approx(1.25)
  drive(geom, blend=b, objects=far, frames=2)
  assert b.outer_need[-side] == pytest.approx(0.6)
  drive(geom, blend=b, frames=int(2.0 / DT_MDL) - 2)
  assert b.outer_need[-side] == pytest.approx(0.6)
  drive(geom, blend=b, frames=3)
  assert b.outer_need[-side] == 0.0


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('far_frames', [1, 20, 38, 39, 40, 60])
def test_two_seconds_from_when_it_was_last_seen(side, far_frames):
  """... also if it had been nearer before"""
  geom = scene(side, car=0.9)
  b = drive(geom, objects=radar(-side, 0.5, 12.0, V, geom), frames=1)
  drive(geom, blend=b, objects=radar(-side, 1.6, 12.0, V, geom), frames=far_frames)
  for _ in range(int(2.0 / DT_MDL) - 1):
    drive(geom, blend=b, frames=1)
    assert b.outer_need[-side] >= 0.6
  drive(geom, blend=b, frames=1)
  assert b.outer_need[-side] == 0.0


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('half, gap, taken', [(2.05, -0.3, False), (2.05, -0.4, True), (1.4, -0.1, False), (1.4, -0.25, True)])
def test_standing_thing_over_the_outer_line(side, half, gap, taken):
  """Wide lane: the push keeps 35 cm to the line, whatever reaches farther over it counts. Narrow lane: 20 cm beside a
  centred car have to stay free."""
  geom = scene(side, half=half, car=max(0.3, half - 1.37, half - lcb.HALF_WIDTH - lcb.LEAN_ROOM + 0.02))
  assert drive(geom, blend=near_once(side)).curvature != 0.0
  assert (drive(geom, blend=near_once(side), objects=radar(-side, gap, 20.0, 0.0, geom)).curvature == 0.0) == taken


def test_push_comes_and_goes_slowly():
  """No jump when AVOID trips, when the lean ends and when the side is taken."""
  rng = np.random.default_rng(3)
  b = LaneCenterBlend(1.5 * OUTWARD)
  centred, lean = scene(1, car=0.0), scene(1, car=0.25, lean=0.9)
  last, jumps, seen = None, [], set()
  for i in range(6000):
    if i % 80 == 0:
      geom = (centred, lean)[rng.integers(2)]
      objects = [(8.0, 1.6, 0.0)] if rng.random() < 0.2 else ()
    b.update(True, False, V, 0.9, 0.9, *geom, False, False, objects=objects)
    seen.add((bool(b.gates & GATE_AVOID), bool(b.gates & LEAN_PUSH)))
    if last is not None:
      jumps.append(acc(b) - last)
    last = acc(b)
  assert seen >= {(False, False), (True, True), (True, False)}
  # the learned correction itself still comes at W_UP and goes at W_DOWN
  assert max(jumps) <= (lcb.LEAN_JERK_OFF + lcb.W_DOWN * 1.5 * LEARNED) * DT_MDL + 1e-9
  assert -min(jumps) <= max(lcb.LEAN_JERK, lcb.W_UP * 1.5 * LEARNED) * DT_MDL + 1e-9


@pytest.mark.parametrize('kw', [{'change': True}, {'blinker': True}, {'pressed': True}, {'lat_active': False}, {'lane_mode': True}])
def test_driver_lane_change_and_lane_mode_take_it_out(kw):
  geom = scene(1)
  b = drive(geom)
  drive(geom, blend=b, frames=int((lcb.STEER_BLOCK_MIN_S + lcb.LEAN_ACC / lcb.LEAN_JERK_OFF) / DT_MDL) + 1, **kw)
  assert b.curvature == 0.0 and not b.gates & LEAN_PUSH
  assert drive(geom, **kw).curvature == 0.0


@pytest.mark.parametrize('kw', [{'change': True}, {'blinker': True}])
def test_comes_back_a_second_after_a_lane_change(kw):
  geom = scene(1)
  b = drive(geom, **kw)
  drive(geom, blend=b, frames=int(1.0 / DT_MDL) - 1)
  assert b.lean_extra == 0.0
  drive(geom, blend=b, frames=3)
  assert b.lean_extra < 0.0


def test_does_not_grow_in_the_drivers_hands():
  """A touch takes it out."""
  geom = scene(1)
  b = drive(geom, frames=10)
  low = abs(acc(b))
  assert 0.0 < low < push(0.6)
  drive(geom, blend=b, frames=3, pressed=True)
  assert abs(acc(b)) == pytest.approx(max(0.0, low - 3 * lcb.LEAN_JERK_OFF * DT_MDL))


def test_stays_away_after_the_driver_steered():
  geom = scene(1)
  b = drive(geom, pressed=True, frames=40)
  drive(geom, blend=b, frames=int(lcb.STEER_BLOCK_HOLD_S / DT_MDL) - 1)
  assert b.lean_extra == 0.0
  drive(geom, blend=b, frames=3)
  assert b.lean_extra < 0.0


@pytest.mark.parametrize('jerk', [lcb.LEAN_JERK, lcb.LEAN_JERK_OFF])
def test_sum_of_push_and_learned_correction(jerk):
  """Any course of the two, S-bends and a learned correction that vanishes in one frame included."""
  rng = np.random.default_rng(5)
  b = LaneCenterBlend()
  want = now = last = last_sum = 0.0
  opposite = vanished = 0
  for _ in range(20000):
    before = now
    if rng.random() < 0.03:
      want = rng.choice([-1, 0, 1]) * rng.uniform(0.0, lcb.LEAN_ACC)
    if rng.random() < 0.05:
      now = rng.choice([0.0, rng.uniform(-0.5, 0.5)])
    b.curvature = now / V ** 2
    b._add_lean(want, V, jerk)
    push, total = b.lean_extra, acc(b)
    assert total == pytest.approx(now + push, abs=1e-12)
    assert abs(push) <= lcb.LEAN_ACC + 1e-12
    assert abs(total) <= max(abs(now), lcb.LEAN_ACC) + 1e-12
    if now == before:
      assert abs(push - last) <= jerk * DT_MDL + 1e-12
    assert push * last >= 0.0 or abs(push) <= jerk * DT_MDL + 1e-12
    if push * last < 0.0 or abs(push) > abs(last) + 1e-12:     # it grows slowly and only up to what is wanted
      assert push * want > 0.0 and abs(push) <= min(abs(want), abs(last) + jerk * DT_MDL) + 1e-12
    # it only fills in for the learned correction: the sum moves no faster than the two would
    assert abs(total - last_sum) <= abs(now - before) + jerk * DT_MDL + 1e-12
    opposite += last * want < 0.0
    vanished += now == 0.0 and abs(before) > lcb.LEAN_ACC
    last, last_sum = push, total
  assert opposite > 100 and vanished > 50


@pytest.mark.parametrize('side', [-1, 1])
def test_learned_correction_moves_as_before(side):
  """The push does not change it, and goes while it comes."""
  lean = scene(side, car=0.25, half=NARROW)
  a, b = LaneCenterBlend(1.5 * OUTWARD), near_once(side, 1.5 * OUTWARD)
  for i in range(200):
    probs = (0.9, 0.9) if i < 100 else pair(side, 0.65, 0.9)     # the outer line fades
    drive(lean, blend=a, objects=None, probs=probs, frames=1)
    drive(lean, blend=b, probs=probs, frames=1)
    assert a.w == b.w and acc(b) == pytest.approx(acc(a) + b.lean_extra, abs=1e-12)
    assert abs(acc(a)) - 1e-12 <= abs(acc(b)) <= max(abs(acc(a)), push(0.25, NARROW)) + 0.01
    if 60 <= i <= 100:
      assert b.curvature == a.curvature
  assert a.curvature == 0.0 and abs(acc(b)) == pytest.approx(push(0.25, NARROW))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('strong', [1.2, 3.5])
def test_rest_of_the_push_does_not_add_up(side, strong):
  """The car is centred again and the learned correction comes back before the push is gone."""
  b = drive(scene(side, car=0.83, half=1.6), blend=LaneCenterBlend(strong * OUTWARD))
  assert abs(acc(b)) == pytest.approx(push(0.83, 1.6)) and push(0.83, 1.6) > 0.7 * lcb.LEAN_ACC
  centred, both, most = scene(side, car=0.05, half=1.6), 0, 0.0
  for _ in range(140):
    drive(centred, blend=b, frames=1)
    both += b.lean_extra != 0.0 and b.w > 0.3
    most = max(most, abs(acc(b)))
  assert both > 3 and b.w == 1.0 and b.lean_extra == 0.0
  assert most <= max(abs(acc(b)), lcb.LEAN_ACC) + 1e-9


def returning(side, ay=1.2, car=0.78, back=0.4):
  """The model plans the way back to the middle: `car` m inside now, `back` m after 3 s. That is what the recenter assist waits for."""
  return scene(side, ay=ay, car=car, lean=back, lean_s=3.0)


def together(b):
  """push + learned correction, and the recenter assist, m/s^2"""
  return acc(b), b.recenter_curvature * V ** 2


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('learned', [0.0, 1.0])
def test_makes_room_for_the_recenter_assist(side, learned, no_learning):
  """The real assist, from the frame it latches on: it comes with 0.6 m/s^3 and takes the place of the push. Together they are no
  more than the limit, or the assist alone."""
  geom = returning(side)
  b = drive(geom, blend=LaneCenterBlend(learned * OUTWARD))
  low = -side * b.lean_extra
  assert low > 0.05 and b.recenter_curvature == 0.0 and not b.recenter_latched
  wait = 0
  while not b.recenter_latched:
    drive(geom, blend=b, frames=1, recenter_enabled=True)
    wait += 1
    assert wait <= 5 and (b.recenter_latched or -side * b.lean_extra == pytest.approx(low))
  assert wait == round(lcb.ENTER_HOLD_S / DT_MDL)
  step, last, sums = lcb.LRA_JERK * DT_MDL, 0.0, []
  for _ in range(20):
    own, assist = together(b)
    own, assist, learned_part = -side * own, -side * assist, -side * (own + 0.0) - -side * b.lean_extra
    assert 0.0 <= assist <= lcb.LRA_ACC_MAX + 1e-9 and assist - last <= step + 1e-9
    assert -side * b.lean_extra >= 0.0
    assert own + assist <= max(lcb.LEAN_ACC, learned_part + assist) + 1e-9
    assert -side * b.lean_extra <= low + 1e-9
    sums.append(own + assist)
    last = assist
    drive(geom, blend=b, frames=1, recenter_enabled=True)
  assert last > lcb.LEAN_ACC and b.recenter_active and b.lean_extra == 0.0
  assert sums[0] == pytest.approx(min(lcb.LEAN_ACC, sums[0])) and max(np.diff(sums)) <= step + 1e-9
  # it comes back slowly when the assist is switched off
  drive(geom, blend=b, frames=1)
  assert b.recenter_curvature == 0.0 and 0.0 < -side * b.lean_extra <= lcb.ENTRY_JERK * DT_MDL + 1e-9
  drive(geom, blend=b)
  assert -side * b.lean_extra == pytest.approx(low)


@pytest.mark.parametrize('side', [-1, 1])
def test_makes_room_in_the_same_frame(side, no_learning, no_calm):
  """A push at its limit: each frame of the assist's 0.6 m/s^3 comes out of it at once, and the sum does not move."""
  geom = returning(side, ay=1.4, car=0.79, back=0.74)       # hardly a way back: most of the push is there
  b = drive(scene(side, ay=1.4, car=1.3))
  assert abs(b.lean_extra) == pytest.approx(lcb.LEAN_ACC)
  seen = 0
  for _ in range(40):                                      # the push fades with LEAN_JERK meanwhile
    before = abs(b.lean_extra)
    drive(geom, blend=b, frames=1, recenter_enabled=True)
    own, assist = together(b)
    assert abs(own + assist) <= lcb.LEAN_ACC + 1e-9
    if assist:
      seen += 1
      assert assist * own >= 0.0 and abs(b.lean_extra) == pytest.approx(min(before - lcb.LEAN_JERK * DT_MDL, lcb.LEAN_ACC - abs(assist)), abs=0.003)
  geom = returning(side, ay=1.4)
  for _ in range(20):
    drive(geom, blend=b, frames=1, recenter_enabled=True)
    assert abs(sum(together(b))) <= max(lcb.LEAN_ACC, abs(together(b)[1])) + 1e-9
  assert b.recenter_latched and abs(together(b)[1]) > lcb.LEAN_ACC and b.lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_assist_drops_in_a_tighter_bend(side, no_learning):
  """Above 1.5 m/s^2 the real assist lets go, with 0.6 m/s^3; the push fills in with 0.08: the sum moves with 0.52 at the most."""
  b = drive(returning(side, ay=1.4), frames=40, recenter_enabled=True)
  assert b.recenter_latched and b.lean_extra == 0.0
  geom, last, drops = returning(side, ay=1.6), sum(together(b)), []
  for _ in range(12):
    drive(geom, blend=b, frames=1, recenter_enabled=True)
    total = sum(together(b))
    drops.append((abs(last) - abs(total)) / DT_MDL)
    last = total
    assert not b.recenter_latched and abs(total) <= max(lcb.LEAN_ACC, abs(together(b)[1])) + 1e-9
  assert b.recenter_releases == {'curve': 1} and b.recenter_curvature == 0.0 and b.lean_extra != 0.0
  assert max(drops) <= lcb.LRA_JERK + 1e-6 and np.median(drops[2:8]) == pytest.approx(lcb.LRA_JERK - lcb.LEAN_JERK, abs=0.01)
  assert max(drops[1:]) <= lcb.LRA_JERK - lcb.LEAN_JERK + 0.01


@pytest.mark.parametrize('side', [-1, 1])
def test_assist_the_other_way_makes_no_room(side, no_learning, no_calm):
  """The push has taken the car past the middle and the model plans the way back in: the real assist helps it, against what is left
  of the push. That goes at its own pace and is not cut by it."""
  b = drive(scene(side, car=1.3, ay=1.4))
  for car in np.arange(1.3, -0.3, -0.05):
    drive(scene(side, ay=1.4, car=max(car, -0.28)), blend=b, frames=1)
  geom = returning(side, ay=1.4, car=-0.28, back=-0.05)
  both = 0
  for _ in range(60):
    before = abs(b.lean_extra)
    drive(geom, blend=b, frames=1, recenter_enabled=True)
    own, assist = together(b)
    assert side * assist >= 0.0 and abs(own + assist) <= max(lcb.LEAN_ACC, abs(assist)) + 1e-9
    assert abs(b.lean_extra) == pytest.approx(max(0.0, before - lcb.LEAN_JERK * DT_MDL), abs=1e-9)
    both += own != 0.0 and assist != 0.0
  assert both > 1 and b.recenter_latched


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('learned, assist, left', [
  (0.10, 0.00, 0.15), (0.00, 0.10, 0.15), (0.08, 0.06, 0.11), (0.20, 0.20, 0.00),  # same way: what the others leave
  (0.10, -0.06, 0.15), (0.10, -0.20, 0.15),                                        # an assist the other way makes no room
  (-0.10, 0.28, 0.07), (-0.10, 0.05, 0.25),                                        # a learned correction the other way does
])
def test_room_the_others_leave(side, learned, assist, left):
  b = LaneCenterBlend()
  b.lean_extra = side * lcb.LEAN_ACC
  b.curvature = side * learned / V ** 2
  b.recenter_curvature = side * assist / V ** 2
  b._add_lean(side * lcb.LEAN_ACC, V, lcb.LEAN_JERK)
  assert b.lean_extra == pytest.approx(side * left, abs=1e-9)
  assert acc(b) == pytest.approx(side * (learned + left))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('move, on', [(0.5, True), (0.79, True), (0.81, False)])
def test_line_that_jumps(side, move, on):
  """The lines move a little from frame to frame and the push stays. Another line: off for two seconds."""
  x, left, right, t, px, path = geom = scene(side, half=1.6)
  for jump in ((-move, 0.0), (0.0, move), (move, move)):
    b = drive(geom)
    drive((x, left + jump[0], right + jump[1], t, px, path), blend=b, frames=1)
    assert (abs(acc(b)) == pytest.approx(push(0.6, 1.6) - lcb.LEAN_JERK_OFF * DT_MDL)) != on
  if not on:
    drive(geom, blend=b, frames=int(lcb.JUMP_HOLD_S / DT_MDL) - 1)
    assert b.lean_extra == 0.0
    drive(geom, blend=b, frames=4)
    assert b.lean_extra != 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_lane_that_gets_wider_bit_by_bit_is_no_jump(side):
  geom = scene(side, half=1.5)
  b = drive(geom)
  for extra in np.linspace(0.0, 0.9, 60):
    x, left, right, t, px, path = geom
    outer = pair(side, extra, 0.0)
    drive((x, left - outer[0], right + outer[1], t, px, path), blend=b, frames=1)
    assert b.lean_extra != 0.0 and b.lean_off_t == 0.0


def test_switch_off_drops_it_at_once():
  geom = scene(1)
  b = drive(geom, blind=(True, True), frames=1)
  drive(geom, blend=b, frames=FRAMES)
  assert b.update(False, False, V, 0.9, 0.9, *geom, False, False, objects=()) == 0.0
  assert b.lean_extra == 0.0
  drive(geom, blend=b, frames=1)
  assert 0.0 < abs(acc(b)) <= lcb.LEAN_JERK * DT_MDL + 1e-9
  b = drive(geom)
  drive(geom, blend=b, blind=(True, True), frames=1)
  b.reset()
  assert b.lean_extra == 0.0 and b.radar_miss == 0 and b.tight_k == 0.0 and b.lean_lines is None
  assert b.armed == {-1: False, 1: False} and b.blind_hold == {-1: 0, 1: 0} and b.stand_frames == {-1: 0, 1: 0} and b.outer_need == {-1: 0.0, 1: 0.0}


def test_gates_weight_and_learning_stay_untouched():
  """Random drives: apart from the push itself everything is what it was without the radar."""
  rng = np.random.default_rng(1)
  a, b = LaneCenterBlend(OUTWARD), LaneCenterBlend(OUTWARD)
  pushed = plain = 0
  for i in range(4000):
    geom = scene(1, ay=2.0 * np.sin(i / 300), car=0.3 * np.sin(i / 90), lean=0.95 * np.sin(i / 70 + rng.normal(0, 0.05)))
    probs = (0.9, 0.9 if i % 500 < 400 else 0.3)
    change, press = i % 900 > 850, i % 700 > 670
    a.update(True, False, V, *probs, *geom, change, press)
    b.update(True, False, V, *probs, *geom, change, press, objects=())
    assert (a.w, a.offset, a.gates, a.e) == (b.w, b.offset, b.gates & ~LEAN_PUSH, b.e)
    if b.gates & LEAN_PUSH:
      pushed += 1
      assert abs(acc(b)) <= max(abs(acc(a)), lcb.LEAN_ACC) + 1e-9
    else:
      plain += 1
      assert a.curvature == b.curvature
  assert pushed > 300 and plain > 1000
  for name in ('table', 'r_base', 'r_base_curve'):
    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_straight_and_gentle_roads_are_bit_identical():
  rng = np.random.default_rng(1)
  a, b = LaneCenterBlend(OUTWARD), LaneCenterBlend(OUTWARD)
  tripped = 0
  for i in range(4000):
    geom = scene(1, ay=0.49 * np.sin(i / 300), car=0.3 * np.sin(i / 90), lean=0.95 * np.sin(i / 70 + rng.normal(0, 0.05)))
    a.update(True, False, V, 0.9, 0.9, *geom, False, False)
    b.update(True, False, V, 0.9, 0.9, *geom, False, False, objects=())
    assert (a.curvature, a.w, a.gates) == (b.curvature, b.w, b.gates)
    tripped += bool(a.gates & GATE_AVOID)
  assert tripped > 200


# ---- lcb_v60: what asks for the push (LEAN_ARM), the exit of a bend, a car beside us
def beside_line(side, room, half=HALF, **kw):
  """A steady car with `room` m to the inner line, R 400 m"""
  return scene(side, ay=V ** 2 / 400.0, half=half, car=half - lcb.HALF_WIDTH - room, **kw)


@pytest.mark.parametrize('side', [-1, 1])
def test_arms_only_near_the_inner_line(side):
  for room, on in ((0.40, False), (0.21, False), (0.201, False), (0.199, True), (0.10, True), (-0.10, True)):
    b = drive(beside_line(side, room))
    assert b.armed == {side: on, -side: False} and (b.lean_extra != 0.0) == on
  # where it will be in a second counts, not where it is
  assert drive(scene(side, car=0.3, lean=0.6)).armed[side] and not drive(scene(side, car=0.6, lean=0.3)).armed[side]


@pytest.mark.parametrize('side', [-1, 1])
def test_stays_armed_to_the_end_of_the_bend(side, no_learning):
  """Once near the line the push goes on to the room wanted. The next bend starts from nothing."""
  b = drive(beside_line(side, 0.15), frames=5)
  drive(beside_line(side, 0.40), blend=b)
  assert b.armed[side] and abs(acc(b)) == pytest.approx(lcb.LEAN_KP * 0.2)
  drive(scene(side, ay=0.51, car=0.36), blend=b, frames=3)
  assert b.armed[side]
  drive(scene(side, ay=0.49, car=0.36), blend=b, frames=1)
  assert b.armed == {-1: False, 1: False}
  drive(beside_line(side, 0.40), blend=b)
  assert b.lean_extra == 0.0 and not b.armed[side]


@pytest.mark.parametrize('side', [-1, 1])
def test_one_side_does_not_arm_the_other(side):
  b = near_once(-side)                                       # the last bend's, which went the other way
  drive(beside_line(side, 0.40), blend=b, frames=1)
  assert b.armed == {-1: False, 1: False}
  drive(beside_line(side, 0.40), blend=b)
  assert b.lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
def test_does_not_arm_beside_a_car(side):
  """Near the line with something beyond the outer one: not armed, for as long as it counts. Then it is."""
  geom = beside_line(side, 0.10)
  for kw in ({'objects': radar(-side, 1.7, 12.0, V, geom)}, {'blind': pair(side, True, False)}, {'objects': None}):
    b = drive(geom, **kw)
    assert b.outer_need[-side] > 0.0 and not b.armed[side] and b.lean_extra == 0.0
    drive(geom, blend=b, frames=HOLD - 1)
    assert not b.armed[side]
    drive(geom, blend=b, frames=4)
    assert b.armed[side] and b.lean_extra != 0.0
  b = near_once(side)                                        # one that was armed before stays so
  drive(geom, blend=b, objects=radar(-side, 1.7, 12.0, V, geom), frames=5)
  assert b.armed[side] and b.lean_extra == 0.0


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('why', ['driver steers', 'driver has just steered', 'not engaged', 'lane change', 'blinker', 'lane mode', 'too wide'])
def test_gated_time_near_the_line_does_not_arm(side, why, no_learning):
  """A1. Near the line (or over it) while somebody else steers, then steady at 0.40 m: no push. Nobody saw the car come near the line
  under our control."""
  kw = {'driver steers': {'pressed': True}, 'driver has just steered': {'pressed': True},
        'not engaged': {'lat_active': False}, 'lane change': {'change': True},
        'blinker': {'blinker': True}, 'lane mode': {'lane_mode': True}, 'too wide': {}}[why]
  half = 2.15 if why == 'too wide' else HALF
  b = drive(beside_line(side, 0.40), frames=20)
  for room in (0.10,) * 40 if why not in ('lane change', 'blinker') else np.linspace(0.40, -1.4, 40):      # those go across the line
    drive(beside_line(side, room, half=half), blend=b, frames=1, **kw)
    assert b.armed == {-1: False, 1: False}
  if why == 'driver has just steered':                       # let go, but still held back for a second (steer_block)
    for _ in range(int(lcb.STEER_BLOCK_HOLD_S / DT_MDL) - 1):
      drive(beside_line(side, 0.10), blend=b, frames=1)
      assert b.steer_block and b.armed == {-1: False, 1: False}
  for _ in range(120):
    drive(beside_line(side, 0.40), blend=b, frames=1)
    assert b.lean_extra == 0.0 and not b.armed[side]
  drive(beside_line(side, 0.10), blend=b, frames=5)          # ... and under our control it is there
  assert b.armed[side] and b.lean_extra != 0.0


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('why', [
  'pressed', 'not engaged', 'lane change', 'blinker', 'lane mode',
  'GATE_WIDTH', 'GATE_SPEED', 'GATE_CURVE', 'GATE_INVALID', 'another line', 'off',
])
def test_every_gate_unarms_at_once(side, why):
  """A1. Armed, and one frame of it: both sides have to start again."""
  b = drive(beside_line(side, 0.10), frames=5)
  assert b.armed[side]
  b.armed[-side] = True
  geom, v, kw = beside_line(side, 0.10), V, {}
  if why == 'GATE_WIDTH':
    geom = beside_line(side, 0.10, half=2.15)
  elif why == 'GATE_SPEED':
    v = 0.99 * lcb.V_OFF
    geom = scene(side, v=v, ay=1.3)
  elif why == 'GATE_CURVE':
    geom = scene(side, v=18.5, ay=18.5 ** 2 / 49.0)
    v = 18.5
  elif why == 'GATE_INVALID':
    geom = (*geom[:5], geom[5] * np.nan)
  elif why == 'another line':
    x, left, right, t, px, path = geom
    geom = x, left + side * 0.85, right + side * 0.85, t, px, path + side * 0.85
  elif why == 'off':
    b.update(False, False, V, 0.9, 0.9, *geom, False, False, objects=())
    assert b.armed == {-1: False, 1: False}
    return
  else:
    kw = {'pressed': {'pressed': True}, 'not engaged': {'lat_active': False}, 'lane change': {'change': True},
          'blinker': {'blinker': True}, 'lane mode': {'lane_mode': True}}[why]
  drive(geom, v=v, blend=b, frames=1, **kw)
  assert b.armed == {-1: False, 1: False}
  assert why[:5] != 'GATE_' or b.gates & getattr(lcb, why)
  assert why != 'another line' or b.lean_off_t == pytest.approx(lcb.JUMP_HOLD_S)


@pytest.mark.parametrize('side', [-1, 1])
def test_what_does_not_unarm(side):
  """AVOID trips on the very lean this is against, and the outer line is faint in many bends."""
  b = drive(beside_line(side, 0.10), frames=5)
  drive(beside_line(side, 0.40, turn=0.2), blend=b)          # the model swerves in: AVOID
  assert b.gates & GATE_AVOID and b.armed[side] and b.lean_extra != 0.0
  drive(beside_line(side, 0.40), blend=b, probs=pair(side, 0.1, 0.9))
  assert b.gates & GATE_PROB and b.armed[side] and b.lean_extra != 0.0


def bend_and_path(side, road_ay, path_ay, ahead_ay, car=0.65):
  """The road turns with road_ay for the first 1.2 s, and with ahead_ay from there on; the car's own path with path_ay for a second.
  After that it keeps its direction to the road. All toward `side`."""
  x, left, right, t, px, path = on_road([(side * road_ay, 1.2), (side * ahead_ay, 99.0)], car=side * car)
  return x, left, right, t, px, path + side * (path_ay - road_ay) * np.where(T <= 1.0, T ** 2 / 2, T - 0.5)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('now, path, ahead, on', [
  (0.6, 0.1, 2.0, True),
  (0.6, 0.05, 2.0, True),
  (0.6, -0.05, 2.0, False),                                # the road turns in, the car does not yet
  (0.6, -0.3, 2.0, False),
  (1.5, -0.3, 2.0, False),
  (0.0, 0.1, 2.0, True),                                   # before it
  (0.0, -0.1, 2.0, False),
  (0.3, 0.8, 0.3, False),                                  # a path that turns alone does not start one
])
def test_next_bend_waits_for_the_cars_own_path(side, now, path, ahead, on):
  """H2: toward a bend the sign of the car's own path of the next second decides, not the road's."""
  geom = bend_and_path(side, max(now, 0.0), path, ahead)
  want, _ = wanted(near_once(side), geom, side, now=now)
  assert (want > 0.0) == on


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('now, path, share, jerk', [
  (0.1, 0.8, 0.6, lcb.LEAN_JERK),                          # the road is straight again, the car still comes out of the bend
  (-0.3, 0.8, 0.6, lcb.LEAN_JERK),                         # ... or is in the next bend already
  (0.1, 0.65, 0.3, lcb.ENTRY_JERK),
  (0.1, 1.2, 1.0, lcb.LEAN_JERK),
  (0.1, 0.45, 0.0, lcb.ENTRY_JERK),                        # the car is out as well
  (-0.3, 0.2, 0.0, lcb.ENTRY_JERK),
  (0.1, -0.2, 0.0, lcb.ENTRY_JERK),
])
def test_holds_on_while_the_car_still_turns(side, now, path, share, jerk, no_calm):
  """H1, the exit: a push that is on goes with the car's own path. One that is not does not begin there."""
  geom = bend_and_path(side, 0.1, path, 0.0, car=2.0)
  b = near_once(side)
  b.lean_extra = -side * 0.1
  want, rate = wanted(b, geom, side, now=now)
  assert want == pytest.approx(share * lcb.LEAN_ACC, abs=0.01) and rate == jerk
  assert b.armed[side] == (share > 0.0)
  b = near_once(side)
  assert wanted(b, geom, side, now=now)[0] == 0.0 and not b.armed[side]


@pytest.mark.parametrize('side', [-1, 1])
def test_calms_at_the_exit_as_in_the_bend(side):
  """H1: the share of the model's steering that is taken back goes with the larger of road and path."""
  geom = bend_and_path(side, 0.1, 1.3, 0.0, car=0.3)
  calm, want = lcb.LEAN_CALM, []
  for share in (0.0, calm):
    lcb.LEAN_CALM = share
    try:
      b = near_once(side)
      b.lean_extra = -side * 0.1
      want.append(wanted(b, geom, side, now=0.1)[0])
    finally:
      lcb.LEAN_CALM = calm
  assert want[1] != pytest.approx(want[0], abs=0.02)


@pytest.mark.parametrize('side', [-1, 1])
def test_does_not_grow_beside_a_car(side, no_calm, no_learning):
  """H5. A push that is on is held or goes, however much the car leans in; the learned correction only takes from it."""
  weak, strong = scene(side, half=1.9, car=0.8), scene(side, half=1.9, car=0.8, lean=1.5)
  car = radar(-side, 1.7, 12.0, V, strong)
  for table in (None, 0.1 * OUTWARD, -OUTWARD):
    b = drive(weak, blend=near_once(side, table))
    on = last = abs(b.lean_extra)
    assert 0.0 < on < 0.8 * lcb.LEAN_ACC
    for _ in range(60):
      drive(strong, blend=b, objects=car, frames=1)
      assert abs(b.lean_extra) <= last + 1e-12
      last = abs(b.lean_extra)
    assert table is not None or last == pytest.approx(on)
    for _ in range(HOLD - 1):                                # out of sight beside us: the same for 2 s
      drive(strong, blend=b, frames=1)
      assert abs(b.lean_extra) <= last + 1e-12
      last = abs(b.lean_extra)
    drive(strong, blend=b, frames=2)
    assert abs(b.lean_extra) > last


@pytest.mark.parametrize('side', [-1, 1])
def test_half_a_metre_beside_a_truck(side):
  """The radar point is the middle of a 2.5 m wide truck, or nearer to us: with the room it keeps there is 0.5 m between the two."""
  geom = scene(side, car=0.9)
  for gap in np.arange(-0.39, 2.49, 0.1):
    b = drive(geom, objects=radar(-side, gap, 12.0, V, geom), frames=1)
    assert b.outer_need[-side] + gap - 2.5 / 2 >= 0.5 - 1e-6
    assert b.outer_need[-side] == pytest.approx(max(0.6, 0.85 + 0.9 - gap))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('kmh, radius, ramp, jerk', [
  (80.0, 199.0, 0.0, lcb.ENTRY_JERK),                      # into a ramp
  (80.0, 300.0, 1.0, lcb.ENTRY_JERK),                      # out of one: it still counts
  (80.0, 205.0, 0.0, lcb.LEAN_JERK),                       # not quite one
  (64.1, 300.0, 0.0, lcb.LEAN_JERK),
])
def test_goes_faster_in_a_ramp(side, kmh, radius, ramp, jerk):
  """Q17: where a ramp takes all of the push it goes with ENTRY_JERK, also in the bend, where anything else goes with LEAN_JERK."""
  v = kmh / 3.6
  b = near_once(side)
  b.lean_extra, b.tight_k = -side * 0.2, ramp * lcb.TIGHT_K[1] + 0.002 * ramp
  geom = scene(side, v=v, ay=v ** 2 / radius, car=0.8)
  want, rate = wanted(b, geom, side, v=v)
  assert rate == jerk and (want == 0.0) == (jerk == lcb.ENTRY_JERK) and want < 0.05
  b = drive(scene(side, v=v, ay=v ** 2 / 300.0, car=1.3), v=v, frames=60)
  on = abs(b.lean_extra)
  if kmh > 70.0 and radius < 200.0:
    drive(scene(side, v=v, ay=v ** 2 / radius, car=1.3), v=v, blend=b, frames=4)
    assert on > 0.1 and abs(b.lean_extra) == pytest.approx(on - 4 * lcb.ENTRY_JERK * DT_MDL)


def handed_over(car=None, param=1, alive=True, valid=True, **state):
  planner = make_planner(param_value=param, **(car or {}))
  calls = []
  planner.lane_center_blend.update = lambda *args, **kwargs: calls.append(kwargs)
  sm = inputs()
  for name, value in state.items():
    setattr(sm['carState'], name, value)
  sm['carControl'] = SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=-0.7))
  sm['liveTracks'] = SimpleNamespace(points=[SimpleNamespace(dRel=5.0, yRel=3.0, vRel=-1.0)])
  sm['alive'], sm['valid'] = {'liveTracks': alive}, {'liveTracks': valid}
  planner.update(sm, SimpleNamespace(atc_active=False))
  return calls[0]


def test_planner_hands_over_what_is_beside_the_car():
  kw = handed_over(leftBlindspot=True)
  assert kw['blind'] == (True, False) and kw['objects'] == [(5.0, 3.0, -1.0)] and kw['motor'] == 0.7 and not kw['blinker']
  assert handed_over(rightBlindspot=True)['blind'] == (False, True)
  assert handed_over(leftBlinker=True)['blinker'] and handed_over(rightBlinker=True)['blinker']


@pytest.mark.parametrize('kw', [{'alive': False}, {'valid': False}, {'param': 0}, {'car': {'radarUnavailable': True}},
                                {'car': {'enableBsm': False}}])
def test_no_push_on_a_car_that_does_not_see_its_sides(kw):
  assert 'objects' not in handed_over(**kw)


@pytest.mark.parametrize('kw', [{'alive': False}, {'valid': False}])
def test_planner_hands_over_the_rest_while_the_radar_drops_out(kw):
  got = handed_over(leftBlindspot=True, rightBlinker=True, **kw)
  assert got == got | {'blind': (True, False), 'blinker': True, 'motor': 0.7} and 'objects' not in got
