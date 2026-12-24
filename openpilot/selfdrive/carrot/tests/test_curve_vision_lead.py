"""A camera-only lead in a curve sits on the inside of the model path."""

import math
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot.radar_motion import DPathRadarController


V_EGO = 28.0
STRAIGHT = 1e9


def s_curve(x):
  """Left curve for 45 m, then a right curve: 6 m left of us at 90 m, bending to the right there."""
  u = max(0.0, x - 45.0)
  return min(x, 45.0) ** 2 / 600.0 + 0.15 * u - u * u / 500.0


def model(d_rel, d_path, radius=600.0, left=True, probability=0.9, lane_change="off", center=None, path_end=150.0):
  """Car d_path metres left (+) of a path that bends with this radius (y of the model is right +)."""
  sign = 1.0 if left else -1.0
  xs = tuple(path_end * (i / 32) ** 2 for i in range(33))
  center = center or (lambda x: sign * x * x / (2.0 * radius))
  slope = center(d_rel + 0.5) - center(d_rel - 0.5)
  norm = math.hypot(1.0, slope)
  # Offset normal to the path at the car's range.
  x, y = d_rel - d_path * slope / norm, center(d_rel) + d_path / norm
  return SimpleNamespace(
    position=SimpleNamespace(x=xs, y=tuple(-center(v) for v in xs)),
    meta=SimpleNamespace(laneChangeState=lane_change),
    leadsV3=(SimpleNamespace(prob=probability, x=(x + 1.52,), y=(-y,), v=(22.0,), xStd=(4.0,), yStd=(0.7,), vStd=(1.5,)),),
  )


def controller():
  return DPathRadarController(prefer_corner_radar=False, enable_radar_tracks=1, cut_in_sensitivity=0)


def drive(offsets, d_rel=90.0, step=0.05, v_ego=V_EGO, **kwargs):
  c = controller()
  return [
    c.update(time_s=i * step, v_ego=v_ego, radar_points=(), model=model(d_rel, offset, **kwargs)).lead_one
    for i, offset in enumerate(offsets)
  ]


@pytest.mark.parametrize("left", (True, False))
def test_car_on_the_inside_of_a_curve_is_a_lead(left):
  inside = 1.0 if left else -1.0
  # 90 m ahead the path of a 600 m curve has moved 6.8 m sideways.
  lead, = drive((1.6 * inside,), left=left)
  assert lead is not None and not lead["radar"]
  assert drive((2.3 * inside,), left=left) == [None]


@pytest.mark.parametrize("left", (True, False))
def test_car_on_the_outside_of_a_curve_is_no_lead(left):
  outside = -1.0 if left else 1.0
  assert drive((1.2 * outside,), left=left) == [None]
  # Not even when it was the lead a frame ago: there is no way to walk over to the next lane.
  lead, dropped = drive((0.9 * outside, 1.2 * outside), left=left)
  assert lead is not None and dropped is None


@pytest.mark.parametrize("offset", (1.1, -1.1, 1.6, -1.6))
def test_straight_road_keeps_the_one_metre_limit(offset):
  assert drive((offset,), radius=STRAIGHT) == [None]
  # Not even for the car that was the lead a frame ago.
  lead, dropped = drive((math.copysign(0.9, offset), offset), radius=STRAIGHT)
  assert lead is not None and dropped is None


def test_limit_grows_with_the_bend_of_the_path():
  # 40 m ahead: 0.8 m sideways in a 1000 m curve, 2.0 m in 400 m, 3.2 m in 250 m.
  assert drive((1.1,), d_rel=40.0, radius=1000.0) == [None]
  assert drive((1.4,), d_rel=40.0, radius=400.0)[0] is not None
  assert drive((1.7,), d_rel=40.0, radius=400.0) == [None]
  assert drive((1.9,), d_rel=40.0, radius=250.0)[0] is not None


def test_s_curve_is_judged_by_the_bend_at_the_car():
  # 6 m left of us, but the road bends to the right there: a car on the left is on the outside.
  assert drive((0.9,), center=s_curve)[0] is not None
  assert drive((1.5,), center=s_curve) == [None]


def test_slow_or_close_keeps_the_one_metre_limit():
  sharp = {"radius": 60.0}
  assert drive((1.6,), d_rel=25.0, v_ego=9.0, **sharp)[0] is not None
  assert drive((1.6,), d_rel=25.0, v_ego=8.0, **sharp) == [None]
  assert drive((1.6,), d_rel=13.0, v_ego=9.0, radius=25.0)[0] is not None
  assert drive((1.6,), d_rel=9.0, v_ego=9.0, radius=12.0) == [None]


def test_car_beyond_the_end_of_the_path_keeps_the_one_metre_limit():
  # The car is moved back along the normal, so d_rel stays just inside or just beyond the end.
  assert drive((1.6,), path_end=95.0)[0] is not None
  assert drive((1.6,), path_end=85.0) == [None]


@pytest.mark.parametrize("state", ("preLaneChange", "laneChangeStarting", "laneChangeFinishing"))
def test_lane_change_keeps_the_one_metre_limit(state):
  assert drive((1.6,), lane_change=state) == [None]


def test_unsure_camera_is_no_lead():
  assert drive((1.6,), probability=0.38) == [None]


def test_nearer_visual_car_on_the_inside_does_not_reject_the_radar_lead():
  """The wider limit is for the camera-only lead; the radar veto keeps its one metre."""
  from openpilot.selfdrive.carrot.radar_motion.controller import _central_vision_fallback_allowed
  from openpilot.selfdrive.carrot.radar_motion.primary import vision_lead_from_model
  m = model(60.0, 1.5)
  path = tuple(zip(m.position.x, m.position.y, strict=True))
  assert not _central_vision_fallback_allowed(vision_lead_from_model(m), path)
