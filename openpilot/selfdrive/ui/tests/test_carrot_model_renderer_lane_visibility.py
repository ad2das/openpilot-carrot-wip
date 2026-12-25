import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


MODEL_RENDERER_PATH = Path(__file__).parents[1] / "onroad" / "model_renderer.py"


@pytest.mark.parametrize('half_width', [.025, .05])
def test_batched_dash_projection_preserves_clipping_and_gaps(model_renderer_module, half_width):
  module = model_renderer_module
  renderer = object.__new__(module.ModelRenderer)
  renderer._clip_region = module.rl.Rectangle(0., 0., 2160., 1080.)
  rng = np.random.default_rng(5)
  for _ in range(25):
    renderer._car_space_transform = np.array([[1080., -950., 0.], [540., 0., 950.], [1., 0., 0.]], dtype=np.float32)
    line = np.column_stack((np.linspace(-2., 100., 33), rng.normal(0, 3, 33), rng.normal(0, 1, 33))).astype(np.float32)
    segments = module.lane_dash_segments(line, 95.)
    expected = [renderer._map_line_to_polygon(s, half_width, 0., len(s) - 1, float(s[-1, 0])) for s in segments]
    expected = [p for p in expected if p.size]
    actual = module.project_lane_segments(segments, half_width, renderer._car_space_transform, renderer._clip_region)
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
      np.testing.assert_allclose(got, want, atol=.001, rtol=1e-6)


def test_batch_projection_handles_empty_and_fully_clipped_dashes(model_renderer_module):
  module = model_renderer_module
  clip = module.rl.Rectangle(0., 0., 10., 10.)
  assert module.project_lane_segments([], .05, np.eye(3), clip) == []
  line = np.array([[0., 0., 0.], [5., 0., 0.]], dtype=np.float32)
  assert module.project_lane_segments([line], .05, np.eye(3), clip) == []


@pytest.fixture
def model_renderer_module(monkeypatch):
  @dataclass(frozen=True)
  class Color:
    r: int
    g: int
    b: int
    a: int

  @dataclass(frozen=True)
  class Rectangle:
    x: float
    y: float
    width: float
    height: float

  @dataclass(frozen=True)
  class Vector2:
    x: float
    y: float

  class Font:
    pass

  class Texture:
    pass

  raylib = types.ModuleType("pyray")
  raylib.Color = Color
  raylib.Rectangle = Rectangle
  raylib.Vector2 = Vector2
  raylib.Font = Font
  raylib.Texture = Texture
  raylib.WHITE = Color(255, 255, 255, 255)
  raylib.RL_QUADS = 7
  raylib.get_time = lambda: 0.0
  for name in (
    "draw_circle",
    "draw_circle_v",
    "draw_circle_gradient",
    "draw_line_ex",
    "draw_ring",
    "draw_rectangle_gradient_h",
    "draw_rectangle_gradient_v",
    "draw_rectangle_lines_ex",
    "draw_rectangle_rec",
    "draw_rectangle_rounded",
    "draw_rectangle_rounded_lines_ex",
    "draw_triangle",
    "draw_triangle_fan",
    "measure_text_ex",
    "rl_begin",
    "rl_color4ub",
    "rl_disable_texture",
    "rl_end",
    "rl_pop_matrix",
    "rl_push_matrix",
    "rl_scalef",
    "rl_translatef",
    "rl_vertex2f",
  ):
    setattr(raylib, name, lambda *args, **kwargs: None)

  class FirstOrderFilter:
    def __init__(self, *args, **kwargs):
      pass

  class Params:
    def get(self, _key):
      return None

  class Widget:
    def __init__(self):
      pass

  @dataclass
  class Gradient:
    start: tuple[float, float]
    end: tuple[float, float]
    colors: list
    stops: list[float]

  lane_change_state = SimpleNamespace(off=0, preLaneChange=1)
  cereal = types.ModuleType("openpilot.cereal")
  cereal.messaging = SimpleNamespace(log_from_bytes=lambda *_args: None)
  cereal.car = SimpleNamespace(CarParams=object)
  cereal.log = SimpleNamespace(LaneChangeState=lane_change_state)

  stubs = {
    "pyray": raylib,
    "openpilot.cereal": cereal,
    "openpilot.common.filter_simple": SimpleNamespace(FirstOrderFilter=FirstOrderFilter),
    "openpilot.common.params": SimpleNamespace(Params=Params),
    "openpilot.selfdrive.locationd.calibrationd": SimpleNamespace(HEIGHT_INIT=(1.22,)),
    "openpilot.selfdrive.ui.ui_state": SimpleNamespace(ui_state=SimpleNamespace(is_metric=True)),
    "openpilot.system.ui.lib.application": SimpleNamespace(
      gui_app=SimpleNamespace(target_fps=20, width=2160, height=1080, font=lambda _weight: Font(),
                              has_font=lambda _weight: False),
      FontWeight=SimpleNamespace(NORMAL=0, MEDIUM=1, BOLD=2, SEMI_BOLD=3, DISPLAY=4),
      FONT_DIR=Path("openpilot/system/assets/fonts"),
      KR_ATLAS_SCALE=1.25,
      KR_ATLAS_RAISE=0.125,
      GL_VERSION="#version 300 es",
    ),
    "openpilot.common.swaglog": SimpleNamespace(cloudlog=SimpleNamespace(error=lambda *_args: None)),
    "openpilot.system.ui.lib.text_draw": SimpleNamespace(draw_text_ui_style=lambda *args, **kwargs: None),
    "openpilot.system.ui.lib.shader_polygon": SimpleNamespace(
      draw_polygon=lambda *args, **kwargs: None,
      draw_polygon_solid=lambda *args, **kwargs: None,
      draw_polygons=lambda *args, **kwargs: None,
      VERTEX_SHADER="",
      Gradient=Gradient,
    ),
    "openpilot.system.ui.widgets": SimpleNamespace(Widget=Widget),
  }
  for name, stub in stubs.items():
    monkeypatch.setitem(sys.modules, name, stub)

  module_name = f"_test_carrot_model_renderer_lane_{id(raylib)}"
  spec = importlib.util.spec_from_file_location(module_name, MODEL_RENDERER_PATH)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, module_name, module)
  spec.loader.exec_module(module)
  return module


def test_lane_draw_skips_zero_alpha_projection(model_renderer_module, monkeypatch):
  module = model_renderer_module
  renderer = object.__new__(module.ModelRenderer)
  renderer._carrot_show_lane_info = 1
  renderer._lane_line_probs = np.array([0.3, 0.31, np.nan, 0.9], dtype=np.float32)
  renderer._road_edge_stds = np.zeros(2, dtype=np.float32)
  renderer._lane_lines = [
    module.ModelPoints(raw_points=np.array([[0.0, i, 0.0], [20.0, i, 0.0]], dtype=np.float32))
    for i in range(4)
  ]
  renderer._road_edges = [module.ModelPoints(), module.ModelPoints()]
  renderer._rect = module.rl.Rectangle(0.0, 0.0, 2160.0, 1080.0)
  renderer._get_path_length_idx = lambda *_args: 1

  projected = []

  def project(line, *args):
    projected.append((line, args))
    return np.array([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)

  renderer._map_line_to_polygon = project
  fills = []
  renderer._fade_fill_carrot = lambda pts, rgb, alpha, bell=False: fills.append((pts, rgb, alpha, bell))

  class LaneSubMaster:
    valid = {"modelV2": True, "carState": True}

    def __getitem__(self, key):
      assert key == "carState"
      return SimpleNamespace(leftLaneLine=24, rightLaneLine=0)

  renderer._draw_lane_lines_carrot(LaneSubMaster())

  actual_lines = [entry[0] for entry in projected]
  expected_lines = [
    renderer._lane_lines[1].raw_points,
    renderer._lane_lines[1].raw_points,
    renderer._lane_lines[3].raw_points,
  ]
  assert all(actual is expected for actual, expected in zip(actual_lines, expected_lines, strict=True))
  assert projected[1][1][-2:] == (True, -0.3)
  # One bell fade per visible lane, plus the second pass of the double-left lane.
  assert len(fills) == 3
  assert all(fill[3] for fill in fills)
  # Lane type >= 20 paints the left lane yellow; the right lane stays white.
  assert [fill[1] for fill in fills] == [module.LANE_YELLOW, module.LANE_YELLOW, module.LANE_WHITE]
  assert fills[0][2] == fills[1][2]

  projected.clear()
  fills.clear()
  renderer._lane_line_probs = np.array([0.31, 0.3, 0.0, 0.0], dtype=np.float32)

  renderer._draw_lane_lines_carrot(LaneSubMaster())

  assert len(projected) == 1
  assert projected[0][0] is renderer._lane_lines[0].raw_points
  assert len(fills) == 1

  projected.clear()
  fills.clear()
  renderer._lane_line_probs = np.array([0.3, 0.0, np.nan, -1.0], dtype=np.float32)

  renderer._draw_lane_lines_carrot(LaneSubMaster())

  assert projected == []
  assert fills == []


def test_lane_dash_segments_are_anchored_and_truncated(model_renderer_module):
  module = model_renderer_module
  line = np.array(
    [[0.0, 0.0, 0.0], [5.0, 0.5, 0.0], [10.0, 1.0, 0.0], [20.0, 2.0, 0.0]],
    dtype=np.float32,
  )

  segments = module.lane_dash_segments(line, 12.0)

  assert len(segments) == 2
  np.testing.assert_allclose(segments[0][[0, -1], 0], [0.0, module.LANE_DASH_LENGTH_M])
  np.testing.assert_allclose(segments[1][[0, -1], 0], [9.4, 12.0])
  np.testing.assert_allclose(segments[1][[0, -1], 1], [0.94, 1.2])
  assert all(np.all(np.diff(segment[:, 0]) > 0) for segment in segments)


def test_negative_lane_type_keeps_model_geometry_visible(model_renderer_module, monkeypatch):
  module = model_renderer_module
  renderer = object.__new__(module.ModelRenderer)
  renderer._carrot_show_lane_info = 1
  renderer._lane_line_probs = np.ones(4, dtype=np.float32)
  renderer._road_edge_stds = np.zeros(2, dtype=np.float32)
  renderer._lane_lines = [
    module.ModelPoints(raw_points=np.array([[0.0, i, 0.0], [20.0, i, 0.0]], dtype=np.float32))
    for i in range(4)
  ]
  renderer._road_edges = [module.ModelPoints(), module.ModelPoints()]
  renderer._rect = module.rl.Rectangle(0.0, 0.0, 2160.0, 1080.0)
  renderer._get_path_length_idx = lambda *_args: 1

  projected = []

  def project(line, *_args):
    projected.append(line)
    return np.array([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)

  renderer._map_line_to_polygon = project
  fills = []
  renderer._fade_fill_carrot = lambda pts, rgb, alpha, bell=False: fills.append((pts, rgb, alpha, bell))

  class LaneSubMaster:
    valid = {"modelV2": True, "carState": True}

    def __getitem__(self, key):
      assert key == "carState"
      return SimpleNamespace(leftLaneLine=-1, rightLaneLine=-1)

  renderer._draw_lane_lines_carrot(LaneSubMaster())

  assert len(projected) == 4
  assert all(actual is expected.raw_points for actual, expected in zip(projected, renderer._lane_lines, strict=True))
  # Negative lane types have no dash classification: every lane keeps the solid style.
  assert len(fills) == 4
  assert all(fill[1] == module.LANE_WHITE for fill in fills)


def ribbon_renderer(module, near=1000.0, far=100.0):
  renderer = object.__new__(module.ModelRenderer)
  # Two symmetric rims: six rows each, running from the bottom of the view towards the horizon.
  ys = np.linspace(near, far, 6)
  left = np.column_stack((300.0 + np.arange(6) * 40.0, ys))
  right = np.column_stack((800.0 - np.arange(6) * 40.0, ys))
  renderer._path = module.ModelPoints(projected_points=np.concatenate([left, right[::-1]]).astype(np.float32))
  renderer._rect = module.rl.Rectangle(0.0, 0.0, 2160.0, 1000.0)
  renderer._ribbon_far = None
  renderer._carrot_lead_status = False
  renderer._lead_place = None
  renderer._lead_figures_inside = False
  renderer._lead_box_carrot = lambda: (900.0, 300.0, 200.0, 200.0)
  drawn = []
  renderer._path_ribbon = SimpleNamespace(draw=lambda *args: drawn.append(args) or True)
  return renderer, drawn


def test_ribbon_runs_from_the_bottom_of_the_view_to_the_end_of_the_path(model_renderer_module):
  module = model_renderer_module
  renderer, drawn = ribbon_renderer(module)

  renderer._draw_path_ribbon_carrot(color_idx=13, brake_valid=False)
  renderer._draw_path_ribbon_carrot(color_idx=13, brake_valid=True)

  (left, right, rgb, strength, near, far), braking = drawn
  assert (rgb, strength, near, far) == (module.PATH_PALETTE[3], 1.0, 1000.0, 100.0)
  assert braking[2] == module.BRAKE_RGB
  # Its rims are the car's sides, on every row.
  pts = renderer._path.projected_points
  np.testing.assert_array_equal(left, pts[:6])
  np.testing.assert_array_equal(right, pts[::-1][:6])


@pytest.mark.parametrize("camera_height", [1.21, 1.41])
def test_ribbon_is_as_wide_as_the_car_on_the_road(model_renderer_module, camera_height):
  module = model_renderer_module
  renderer = object.__new__(module.ModelRenderer)
  x = np.linspace(0.0, 100.0, 33)
  raw = np.column_stack((x, 0.002 * x ** 2, np.zeros_like(x))).astype(np.float32)
  renderer._path = module.ModelPoints(raw_points=raw)
  renderer._path_offset_z = camera_height
  focal, cx, cy = 2600.0, 1080.0, 500.0
  renderer._car_space_transform = np.array([[cx, focal, 0.0], [cy, 0.0, focal], [1.0, 0.0, 0.0]], dtype=np.float32)
  renderer._clip_region = module.rl.Rectangle(-500.0, -500.0, 3160.0, 2080.0)
  renderer._carrot_show_path_mode_normal, renderer._carrot_show_path_color_normal = 9, 13

  class SubMaster:
    valid = {"modelV2": True, "carState": True, "lateralPlan": False}

    def __getitem__(self, key):
      return {"controlsState": SimpleNamespace(activeLaneLine=False), "selfdriveState": SimpleNamespace(enabled=True)}[key]

  assert renderer._make_path_data_carrot(SubMaster())
  pts = renderer._path.projected_points
  half = len(pts) // 2
  left, right = pts[:half], pts[::-1][:half]
  # Back from the screen to the road below the camera.
  ahead = focal * camera_height / (left[:, 1] - cy)
  assert half > 20 and ahead[0] < 6.0 and ahead[-1] > 90.0
  np.testing.assert_allclose((right - left)[:, 0] * ahead / focal, module.CAR_WIDTH, rtol=2e-3)
  np.testing.assert_allclose(((right + left)[:, 0] / 2 - cx) * ahead / focal, np.interp(ahead, x, raw[:, 1]), atol=0.02)


def test_ribbon_ends_below_the_figures_of_the_lead(model_renderer_module):
  module = model_renderer_module
  renderer, drawn = ribbon_renderer(module)
  renderer._draw_path_ribbon_carrot(13, False)
  renderer._carrot_lead_status, renderer._lead_place = True, (1000.0, 500.0, 100.0)
  for _ in range(60):
    renderer._draw_path_ribbon_carrot(13, False)

  ends = [args[5] for args in drawn]
  below_figures = 500.0 + module.LEAD_LIFT + module.LEAD_CARD_H / 2
  assert ends[0] == 100.0 and ends[-1] == pytest.approx(below_figures, abs=0.1)
  # It glides there: a lead that shows up never makes the ribbon jump.
  assert all(a <= b for a, b in zip(ends, ends[1:], strict=False))
  assert ends[1] - ends[0] == pytest.approx((below_figures - 100.0) * module.RIBBON_PACE)

  renderer._lead_figures_inside = True
  assert renderer._ribbon_far_target_carrot(100.0) == 500.0


def test_ribbon_goes_when_only_a_stub_is_left(model_renderer_module):
  module = model_renderer_module
  for length, strength in ((60.0, None), (150.0, 0.5), (400.0, 1.0)):
    renderer, drawn = ribbon_renderer(module, far=1000.0 - length)
    renderer._draw_path_ribbon_carrot(13, False)
    assert [args[3] for args in drawn] == ([] if strength is None else [pytest.approx(strength)])


def test_ribbon_falls_back_to_a_plain_fill_without_its_shader(model_renderer_module, monkeypatch):
  module = model_renderer_module
  renderer, _ = ribbon_renderer(module)
  renderer._path_ribbon = SimpleNamespace(draw=lambda *_args: False)
  fills = []
  monkeypatch.setattr(module.hs, "vertical_gradient", lambda pts, y0, y1, colors, stops: fills.append((pts, y0, y1, colors)))

  renderer._draw_path_ribbon_carrot(13, False)

  (pts, y0, y1, colors), = fills
  assert (pts.shape, y0, y1) == ((12, 2), 100.0, 1000.0)
  assert [color.a for color in colors] == [0, 150, 0]


def test_following_distance_rule_is_not_drawn_over_the_lead(model_renderer_module, monkeypatch):
  module = model_renderer_module
  renderer, _ = ribbon_renderer(module)
  rules = []
  monkeypatch.setattr(module.hs, "polyline", lambda points, width, color: rules.append(points))
  renderer._carrot_tf_distance = 30.0
  renderer._carrot_lead_status, renderer._lead_place = True, (1000.0, 500.0, 100.0)  # box foot at 500
  for y in (450.0, 499.0, 520.0):
    renderer._carrot_tf_left, renderer._carrot_tf_right = (900.0, y), (1100.0, y)
    renderer._draw_tf_marker_carrot()
  assert [rule[0][1] for rule in rules] == [520.0]


@pytest.mark.parametrize("y_shift", (-1.7, 1.7))
def test_blind_spot_barrier_vectorization_matches_scalar_reference(model_renderer_module, y_shift):
  module = model_renderer_module
  renderer = object.__new__(module.ModelRenderer)
  renderer._car_space_transform = np.array(
    [[0.0, 120.0, 960.0], [-18.0, 8.0, 720.0], [0.02, 0.0, 1.0]],
    dtype=np.float32,
  )
  renderer._clip_region = module.rl.Rectangle(-500.0, -500.0, 3000.0, 2000.0)
  model_position = np.array(
    [
      [-1.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [5.0, 0.2, 0.05],
      [10.0, -0.1, 0.10],
      [20.0, 0.4, 0.15],
      [30.0, -0.2, 0.20],
      [40.0, 0.1, 0.25],
      [50.0, 0.0, 0.30],
    ],
    dtype=np.float32,
  )

  max_idx = renderer._get_path_length_idx(model_position[:, 0], 40.0)
  upper_points = []
  lower_points = []
  for i in range(max_idx + 1):
    if model_position[i, 0] < 0:
      continue
    upper = renderer._map_to_screen(
      model_position[i, 0], model_position[i, 1] + y_shift, model_position[i, 2] + 1.15,
    )
    lower = renderer._map_to_screen(
      model_position[i, 0], model_position[i, 1] + y_shift, model_position[i, 2] + 0.6,
    )
    if upper is not None and lower is not None:
      if upper_points and upper[1] > upper_points[-1][1]:
        continue
      upper_points.append(upper)
      lower_points.insert(0, lower)
  expected = np.array(upper_points + lower_points, dtype=np.float32)

  actual = renderer._build_blind_spot_barrier_carrot(model_position, y_shift)

  np.testing.assert_array_equal(actual, expected)


def test_blind_spot_wall_is_one_continuous_fading_strip_with_rail(model_renderer_module, monkeypatch):
  module = model_renderer_module
  renderer = object.__new__(module.ModelRenderer)
  upper = np.array(
    [[100.0, 700.0], [110.0, 650.0], [120.0, 600.0], [130.0, 550.0], [140.0, 500.0], [150.0, 450.0]],
    dtype=np.float32,
  )
  lower = np.array(
    [[90.0, 710.0], [100.0, 660.0], [110.0, 610.0], [120.0, 560.0], [130.0, 510.0], [140.0, 460.0]],
    dtype=np.float32,
  )
  points = np.vstack((upper, lower[::-1]))
  color = module.rl.Color(255, 215, 0, 150)
  renderer._rect = module.rl.Rectangle(0.0, 0.0, 2160.0, 1080.0)

  # The old implementation filled each quad separately; the approved wall is a single polygon.
  fills = []
  renderer._fade_fill_carrot = lambda quad, rgb, alpha, bell=False: fills.append((quad, rgb, alpha, bell))
  polygons = []
  monkeypatch.setattr(module, "draw_polygon", lambda rect, pts, gradient=None: polygons.append((rect, pts, gradient)))
  rails = []
  monkeypatch.setattr(module.rl, "draw_line_ex",
                      lambda start, end, width, draw_color: rails.append((start, end, width, draw_color)))

  renderer._draw_blind_spot_segments_carrot(points, color)

  assert fills == []
  assert len(polygons) == 1
  rect, pts, gradient = polygons[0]
  assert rect is renderer._rect
  expected = module.hs.front_facing(np.ascontiguousarray(points, dtype=np.float32))
  np.testing.assert_array_equal(pts, expected)
  assert len(pts) == points.shape[0]

  # One gradient across the whole wall: fully transparent at its near (largest screen y) edge,
  # a translucent pane on the far stretch, and a coloured top rail that fades out before the near quarter.
  y0 = float(expected[:, 1].min())
  y1 = float(expected[:, 1].max())
  near = y0 + 0.75 * (y1 - y0)

  def frac(y):
    return 1.0 - y / renderer._rect.height

  np.testing.assert_allclose(gradient.stops, [frac(y1), frac(y0 + 0.3 * (y1 - y0)), frac(y0)], atol=1e-6)
  assert [(c.r, c.g, c.b, c.a) for c in gradient.colors] == [
    (255, 215, 0, 0), (255, 215, 0, 75), (255, 215, 0, 45),
  ]

  assert [(rail[0].x, rail[0].y, rail[1].x, rail[1].y, rail[2], rail[3].a) for rail in rails] == [
    (120.0, 600.0, 130.0, 550.0, 4.0, int(235 * (near - 600.0) / (near - y0) * 2.0)),
    (130.0, 550.0, 140.0, 500.0, 4.0, int(235 * (near - 550.0) / (near - y0) * 2.0)),
    (140.0, 500.0, 150.0, 450.0, 4.0, 235),
  ]
  assert all(rail[3].r == 255 and rail[3].g == 215 and rail[3].b == 0 for rail in rails)


@pytest.mark.parametrize('invalid_service, expected_draws', [
  ('radarState', ['left', 'left']),  # OEM blind-spot warnings do not depend on radarState.
  ('carState', ['left']),
  ('modelV2', ['left']),
])
def test_blind_spot_invalid_service_keeps_only_valid_oem_input(model_renderer_module, invalid_service, expected_draws):
  module = model_renderer_module
  renderer = object.__new__(module.ModelRenderer)
  renderer._carrot_lane_barrier_vertices = [np.ones((4, 2), dtype=np.float32), np.ones((4, 2), dtype=np.float32)]
  car_state = SimpleNamespace(leftBlindspot=True, rightBlindspot=False, vEgo=10.0)
  radar_state = SimpleNamespace(
    leadLeft=SimpleNamespace(status=False, dRel=100.0),
    leadRight=SimpleNamespace(status=False, dRel=100.0),
  )
  model = SimpleNamespace(
    meta=SimpleNamespace(
      laneChangeState=module.LaneChangeState.off,
      laneChangeDirection="none",
    ),
  )

  class BlindSpotSubMaster(dict):
    def __init__(self):
      super().__init__(modelV2=model, carState=car_state, radarState=radar_state)
      self.valid = dict.fromkeys(self, True)

  sm = BlindSpotSubMaster()
  draws = []
  renderer._update_blind_spot_barriers_carrot = lambda *_args, **_kwargs: None
  renderer._draw_blind_spot_segments_carrot = lambda *_args: draws.append("left")
  renderer._draw_blind_spot_carrot(sm)
  assert draws == ["left"]

  sm.valid[invalid_service] = False
  renderer._draw_blind_spot_carrot(sm)
  assert draws == expected_draws
