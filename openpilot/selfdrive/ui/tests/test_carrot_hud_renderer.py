import ast
import importlib.util
import sys
import time as stdlib_time
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cffi
import numpy as np
import pytest


HUD_RENDERER_PATH = Path(__file__).parents[1] / "onroad" / "hud_renderer.py"


@pytest.fixture
def hud_module(monkeypatch):
  @dataclass(frozen=True)
  class Color:
    r: int
    g: int
    b: int
    a: int

  @dataclass
  class Rectangle:
    x: float
    y: float
    width: float
    height: float

  @dataclass
  class Vector2:
    x: float
    y: float

  class Texture:
    pass

  raylib = types.ModuleType("pyray")
  raylib.Color = Color
  raylib.Rectangle = Rectangle
  raylib.Vector2 = Vector2
  raylib.Texture = Texture
  raylib.WHITE = Color(255, 255, 255, 255)
  raylib.BLACK = Color(0, 0, 0, 255)
  raylib.BLANK = Color(0, 0, 0, 0)
  raylib.GREEN = Color(0, 255, 0, 255)
  raylib.YELLOW = Color(255, 255, 0, 255)
  for name in (
    "draw_line_ex",
    "draw_rectangle_gradient_v",
    "draw_rectangle_rounded",
    "draw_rectangle_rounded_lines_ex",
    "draw_text_ex",
    "draw_texture_pro",
    "draw_triangle",
  ):
    setattr(raylib, name, lambda *args, **kwargs: None)

  class Widget:
    def __init__(self):
      pass

  @dataclass
  class Gradient:
    start: tuple[float, float]
    end: tuple[float, float]
    colors: list
    stops: list[float]

  fake_ui_state = SimpleNamespace(
    params=None,
    sm=None,
    started_frame=0,
    status=0,
    is_metric=True,
    usbgpu_present=False,
    usbgpu_compiled=False,
    usbgpu_compile_pending=False,
    usbgpu_loading=False,
    usbgpu_active=False,
    usbgpu_startup_failed=False,
  )
  gui_app = SimpleNamespace(
    font=lambda weight: ("font", weight),
    has_font=lambda weight: False,
    texture=lambda path: ("texture", path),
    width=2160,
    height=1080,
  )

  stubs = {
    "pyray": raylib,
    "openpilot.common.constants": SimpleNamespace(
      CV=SimpleNamespace(MS_TO_KPH=3.6, MS_TO_MPH=2.2369362920544),
    ),
    "openpilot.system.hardware.usbgpu": SimpleNamespace(
      usbgpu_badge_state=lambda compiled, loading, active, failed, compile_pending=False: (
        "error" if failed else "loading" if loading else "compile_pending" if compile_pending
        else "active" if active else "ready" if compiled else "not_compiled"
      ),
    ),
    "openpilot.selfdrive.ui.ui_state": SimpleNamespace(
      ui_state=fake_ui_state,
      UIStatus=SimpleNamespace(ENGAGED=1, DISENGAGED=2, OVERRIDE=3),
    ),
    "openpilot.system.ui.lib.application": SimpleNamespace(
      gui_app=gui_app,
      GL_VERSION=3,
      FontWeight=SimpleNamespace(SEMI_BOLD=1, BOLD=2, MEDIUM=3, DISPLAY=4),
      FONT_DIR=Path("openpilot/system/assets/fonts"),
      KR_ATLAS_SCALE=1.25,
      KR_ATLAS_RAISE=0.125,
    ),
    "openpilot.system.ui.lib.multilang": SimpleNamespace(tr=lambda text: text),
    "openpilot.system.ui.lib.shader_polygon": SimpleNamespace(
      draw_polygon=lambda *args, **kwargs: None,
      draw_polygon_solid=lambda *args, **kwargs: None,
      draw_polygons=lambda *args, **kwargs: None,
      Gradient=Gradient,
    ),
    "openpilot.system.ui.lib.text_measure": SimpleNamespace(
      measure_text_cached=lambda font, text, size: Vector2(len(text) * size, size),
    ),
    "openpilot.system.ui.lib.text_draw": SimpleNamespace(draw_text_ui_style=lambda *args, **kwargs: None),
    "openpilot.system.ui.widgets": SimpleNamespace(Widget=Widget),
  }
  for name, stub in stubs.items():
    monkeypatch.setitem(sys.modules, name, stub)

  module_name = f"_test_carrot_hud_renderer_{id(fake_ui_state)}"
  spec = importlib.util.spec_from_file_location(module_name, HUD_RENDERER_PATH)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, module_name, module)
  spec.loader.exec_module(module)
  # Baked shades need a GL context the stub raylib does not have.
  monkeypatch.setattr(module.hs, "scrim", lambda *args: None)
  return module, fake_ui_state


class FakeParams:
  def __init__(self, values, failures=None):
    self.values = values
    self.failures = dict(failures or {})
    self.calls = []

  def get_int(self, key):
    self.calls.append(key)
    if self.failures.get(key, 0) > 0:
      self.failures[key] -= 1
      raise RuntimeError(f"failed to read {key}")
    return self.values[key]


def make_param_renderer(module, *, next_refresh=0.0):
  renderer = object.__new__(module.HudRenderer)
  renderer._hud_params_next_refresh_time = next_refresh
  renderer._show_device_state = 91
  renderer._show_date_time = 92
  renderer._show_tpms = 93
  renderer._show_plot_mode = 94
  renderer._longitudinal_personality = 95
  return renderer


def test_direct_hud_param_reads_are_isolated_to_refresh():
  tree = ast.parse(HUD_RENDERER_PATH.read_text(encoding="utf-8"))
  reads = []

  for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
    for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
      func = call.func
      if (
        isinstance(func, ast.Attribute)
        and func.attr == "get_int"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "params"
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "ui_state"
      ):
        assert len(call.args) == 1 and isinstance(call.args[0], ast.Constant)
        reads.append((function.name, call.args[0].value))

  assert reads == [
    ("_refresh_hud_params", "ShowDeviceState"),
    ("_refresh_hud_params", "ShowDateTime"),
    ("_refresh_hud_params", "ShowTpms"),
    ("_refresh_hud_params", "ShowPlotMode"),
    ("_refresh_hud_params", "LongitudinalPersonality"),
    ("_refresh_hud_params", "CruiseGapLevels"),
  ]


def test_hud_renderer_has_no_subsection_profiling():
  tree = ast.parse(HUD_RENDERER_PATH.read_text(encoding="utf-8"))

  assert not any(
    isinstance(node, ast.ClassDef) and node.name == "HudRenderTimings"
    for node in ast.walk(tree)
  )
  assert not any(
    isinstance(node, ast.Call)
    and isinstance(node.func, ast.Attribute)
    and node.func.attr == "monotonic_ns"
    for node in ast.walk(tree)
  )


def test_initial_cruise_gap_preserves_legacy_fallback(hud_module):
  module, _ = hud_module

  renderer = module.HudRenderer()

  assert renderer._longitudinal_personality == 7
  assert renderer._get_cruise_gap() == 8


def test_hud_params_are_refreshed_once_per_interval(hud_module):
  module, fake_ui_state = hud_module
  params = FakeParams({
    "ShowDeviceState": 1,
    "ShowDateTime": 2,
    "ShowTpms": 3,
    "ShowPlotMode": 4,
    "LongitudinalPersonality": 4,
    "CruiseGapLevels": 3,
  })
  fake_ui_state.params = params
  renderer = make_param_renderer(module)

  renderer._refresh_hud_params(0.0)
  assert (
    renderer._show_device_state,
    renderer._show_date_time,
    renderer._show_tpms,
    renderer._show_plot_mode,
    renderer._longitudinal_personality,
  ) == (1, 2, 3, 4, 4)
  assert renderer._hud_params_next_refresh_time == 1.0
  assert renderer._cruise_gap_levels == 3
  assert params.calls == [
    "ShowDeviceState",
    "ShowDateTime",
    "ShowTpms",
    "ShowPlotMode",
    "LongitudinalPersonality",
    "CruiseGapLevels",
  ]

  renderer._refresh_hud_params(0.999)
  assert len(params.calls) == 6

  renderer._refresh_hud_params(1.0)
  assert len(params.calls) == 12
  assert renderer._hud_params_next_refresh_time == 2.0


@pytest.mark.parametrize("levels, expected", [(2, 2), (3, 3), (4, 4), (1, 4), (9, 4)])
def test_cruise_gap_levels_outside_two_to_four_show_four(hud_module, levels, expected):
  module, fake_ui_state = hud_module
  fake_ui_state.params = FakeParams({
    "ShowDeviceState": 1,
    "ShowDateTime": 2,
    "ShowTpms": 3,
    "ShowPlotMode": 4,
    "LongitudinalPersonality": 1,
    "CruiseGapLevels": levels,
  })
  renderer = make_param_renderer(module)

  renderer._refresh_hud_params(0.0)

  assert renderer._cruise_gap_levels == expected


def test_cruise_gap_levels_read_failure_shows_four(hud_module):
  module, fake_ui_state = hud_module
  fake_ui_state.params = FakeParams({
    "ShowDeviceState": 1,
    "ShowDateTime": 2,
    "ShowTpms": 3,
    "ShowPlotMode": 4,
    "LongitudinalPersonality": 1,
    "CruiseGapLevels": 2,
  }, failures={"CruiseGapLevels": 1})
  renderer = make_param_renderer(module)

  renderer._refresh_hud_params(0.0)

  assert renderer._cruise_gap_levels == 4
  assert renderer._longitudinal_personality == 1


def test_show_param_failure_keeps_complete_snapshot_and_retries(hud_module):
  module, fake_ui_state = hud_module
  params = FakeParams({
    "ShowDeviceState": 1,
    "ShowDateTime": 2,
    "ShowTpms": 3,
    "ShowPlotMode": 4,
    "LongitudinalPersonality": 4,
  }, failures={"ShowDateTime": 1})
  fake_ui_state.params = params
  renderer = make_param_renderer(module)

  renderer._refresh_hud_params(0.0)

  assert (
    renderer._show_device_state,
    renderer._show_date_time,
    renderer._show_tpms,
    renderer._show_plot_mode,
    renderer._longitudinal_personality,
  ) == (91, 92, 93, 94, 95)
  assert renderer._hud_params_next_refresh_time == 0.0
  assert params.calls == ["ShowDeviceState", "ShowDateTime"]

  renderer._refresh_hud_params(0.1)
  assert (
    renderer._show_device_state,
    renderer._show_date_time,
    renderer._show_tpms,
    renderer._show_plot_mode,
    renderer._longitudinal_personality,
  ) == (1, 2, 3, 4, 4)
  assert renderer._hud_params_next_refresh_time == pytest.approx(1.1)


def test_personality_failure_uses_gap_eight_and_retries_next_frame(hud_module):
  module, fake_ui_state = hud_module
  params = FakeParams({
    "ShowDeviceState": 1,
    "ShowDateTime": 2,
    "ShowTpms": 3,
    "ShowPlotMode": 4,
    "LongitudinalPersonality": 4,
  }, failures={"LongitudinalPersonality": 1})
  fake_ui_state.params = params
  renderer = make_param_renderer(module)

  renderer._refresh_hud_params(0.0)

  assert (renderer._show_device_state, renderer._show_date_time, renderer._show_tpms, renderer._show_plot_mode) == (1, 2, 3, 4)
  assert renderer._get_cruise_gap() == 8
  assert renderer._hud_params_next_refresh_time == 0.0

  renderer._refresh_hud_params(0.1)
  assert renderer._get_cruise_gap() == 5
  assert renderer._hud_params_next_refresh_time == pytest.approx(1.1)
  assert params.calls.count("LongitudinalPersonality") == 2


def test_speed_limit_snapshot_reads_submaster_once(hud_module):
  module, fake_ui_state = hud_module
  carrot_man = SimpleNamespace(xSpdLimit="80", xSpdType=2.0, nRoadLimitSpeed=90)

  class CountingSubMaster:
    def __init__(self):
      self.calls = 0

    def __getitem__(self, key):
      assert key == "carrotMan"
      self.calls += 1
      if self.calls > 1:
        raise AssertionError("carrotMan was read more than once")
      return carrot_man

  fake_ui_state.sm = CountingSubMaster()
  renderer = object.__new__(module.HudRenderer)

  assert renderer._get_speed_limit_info() == (80, 2, 90)
  assert fake_ui_state.sm.calls == 1


@pytest.mark.parametrize(("vehicle", "sign"), ((-1, 70), (0, 0), (80, 80)))
def test_sign_shows_the_cars_own_road_limit_without_a_phone(hud_module, vehicle, sign):
  module, fake_ui_state = hud_module
  carrot_man = SimpleNamespace(xSpdLimit=0, xSpdType=-1, nRoadLimitSpeed=70, vehicleRoadLimit=vehicle)
  fake_ui_state.sm = {"carrotMan": carrot_man}
  assert object.__new__(module.HudRenderer)._get_speed_limit_info() == (0, -1, sign)


def test_drive_card_uses_one_limit_snapshot_and_keeps_draw_order(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._debug_speed_panel = False
  renderer.speed = 40.0
  renderer._over_limit = 0
  renderer.is_cruise_set = False
  renderer._engaged = False
  renderer._cruise_gap_levels = module.GAP_LEVELS_MAX
  calls = []
  labels = []

  renderer._type = SimpleNamespace(
    width=lambda text, size, weight, spacing=0.0: float(len(text) * 10),
    draw=lambda text, *args, **kwargs: (labels.append(text), 20.0)[1],
    draw_mid=lambda text, *args, **kwargs: (labels.append(text), 20.0)[1],
  )
  monkeypatch.setattr(renderer, "_cruise_text", lambda: (calls.append("cruise"), "--")[1])
  monkeypatch.setattr(renderer, "_update_cruise_speed_animation", lambda text: calls.append("animation"))
  limit_reads = []

  def limit_state():
    limit_reads.append(True)
    calls.append("limit")
    return 0, False

  monkeypatch.setattr(renderer, "_limit_state", limit_state)
  monkeypatch.setattr(module.hs, "set_speed_dial", lambda cx, cy, value, type_, share: (calls.append("dial"), (0.0, 1.0))[1])
  monkeypatch.setattr(renderer, "_override_chip", lambda: (calls.append("chip"), None)[1])
  monkeypatch.setattr(renderer, "_get_gear_text", lambda: (calls.append("gear"), "D")[1])
  monkeypatch.setattr(renderer, "_get_cruise_gap", lambda: (calls.append("gap"), 3)[1])
  monkeypatch.setattr(renderer, "_get_driving_mode_text_and_color", lambda: (calls.append("mode"), ("", module.hs.TEXT))[1])

  renderer._draw_drive_card(module.rl.Rectangle(10, 20, 1000, 600))

  assert limit_reads == [True]
  assert calls == ["cruise", "animation", "limit", "gear", "chip", "dial", "gap", "mode"]
  assert labels == ["P", "R", "N", "D", "40"]  # gears and speed: no captions, no unit


@pytest.mark.parametrize("gear, shown", [("D", "PRND"), ("R", "PRND"), ("P", "PRND"), ("S", "PRNS"), ("3", "PRN3")])
def test_gear_row_lights_only_the_engaged_gear(hud_module, monkeypatch, gear, shown):
  module, _ = hud_module
  drawn = _drive_block_colours(module, monkeypatch, gear=gear)

  assert [text for text in drawn if text in "PRNDS3"] == list(shown)
  assert [text for text in shown if drawn[text] is module.hs.TEXT] == [gear]


def test_set_speed_is_white_while_driving_and_quiet_while_not(hud_module, monkeypatch):
  module, _ = hud_module

  assert _drive_block_colours(module, monkeypatch, cruise="100")["100"] is module.hs.TEXT
  assert _drive_block_colours(module, monkeypatch, cruise="--")["--"].a < 160


@pytest.mark.parametrize("cruise, share", [("100", 0.4), ("30", 40 / 30), ("--", None)])
def test_dial_fills_up_to_our_own_speed_and_the_popup_lands_on_its_figure(hud_module, monkeypatch, cruise, share):
  module, _ = hud_module
  dials = []
  monkeypatch.setattr(module.hs, "set_speed_dial", lambda cx, cy, value, type_, share: (dials.append((cx, value, share)), (700.0, 112.0))[1])
  renderer = _drive_block(module, monkeypatch, cruise=cruise)
  assert dials == [(pytest.approx(10 + module.M_X + module.SIGN_X), cruise, None if share is None else pytest.approx(share))]
  assert renderer._set_anchor == (dials[0][0], 700.0, 112.0)


def _dial(module, monkeypatch):
  """The real dial over a texture that keeps what was uploaded."""
  ffi = cffi.FFI()
  uploads = []
  n = module.hs._DIAL_N
  rl = module.hs.rl
  for name, value in (("gen_image_color", lambda w, h, c: None), ("unload_image", lambda image: None), ("ffi", ffi),
                      ("load_texture_from_image", lambda image: SimpleNamespace(width=n, height=n)),
                      ("set_texture_filter", lambda *args: None),
                      ("TextureFilter", SimpleNamespace(TEXTURE_FILTER_BILINEAR=1)),
                      ("update_texture", lambda tex, data: uploads.append(
                        np.frombuffer(ffi.buffer(data, n * n * 4), np.uint8).reshape(n, n, 4).copy()))):
    monkeypatch.setattr(rl, name, value, raising=False)
  return module.hs._Dial(), uploads


def _ring_pixel(module, image, degrees):
  """Colour of the ring this far along its 270 degrees."""
  hs = module.hs
  x, y = hs.polar(hs._DIAL_N / 2, hs._DIAL_N / 2, hs.DIAL_R - hs._DIAL_W / 2, hs._DIAL_START + degrees)
  return tuple(int(v) for v in image[int(y), int(x)][:3])


@pytest.mark.parametrize("share, filled", [(0.0, 0), (0.2, 54), (0.5, 135), (0.87, 235), (1.0, 270), (1.3, 270)])
def test_dial_ring_is_green_exactly_up_to_our_speed(hud_module, monkeypatch, share, filled):
  module, _ = hud_module
  hs = module.hs
  dial, uploads = _dial(module, monkeypatch)
  dial.texture(share)
  green = (hs.LIVE_GREEN.r, hs.LIVE_GREEN.g, hs.LIVE_GREEN.b)
  track = (hs._DIAL_TRACK.r, hs._DIAL_TRACK.g, hs._DIAL_TRACK.b)
  for degrees in range(0, 271, 3):
    if abs(degrees - filled) > 5:  # the round end reaches 4 degrees further
      want = green if degrees < filled else track
      assert np.allclose(_ring_pixel(module, uploads[-1], degrees), want, atol=2), degrees
  assert (uploads[-1][[0, 0, -1, -1], [0, -1, 0, -1]] == 0).all()  # nothing in the corners


def test_dial_is_grey_with_a_quiet_wheel_while_we_do_not_drive(hud_module, monkeypatch):
  module, _ = hud_module
  dial, uploads = _dial(module, monkeypatch)
  dial.texture(None)
  dial.texture(0.0)
  off, on = uploads
  assert all(max(_ring_pixel(module, off, d)) < 80 for d in range(0, 271, 10))
  hub = (module.hs._DIAL_N // 2 + 84, module.hs._DIAL_N // 2)
  assert off[hub][:3].max() < 200 < on[hub][:3].min()


def test_dial_is_only_sent_again_when_its_ring_moves(hud_module, monkeypatch):
  module, _ = hud_module
  dial, uploads = _dial(module, monkeypatch)
  for share in (0.5, 0.5, 0.5005, 0.4995):
    dial.texture(share)
  assert len(uploads) == 1
  for share in (0.51, 0.51, None, None, 0.51):
    dial.texture(share)
  assert len(uploads) == 4
  for share in (1.0, 1.1, 1.3):  # downhill over the set speed: full and still
    dial.texture(share)
  assert len(uploads) == 5


@pytest.mark.parametrize("value, width", [("30", 1.02), ("80", 1.02), ("100", 1.42), ("188", 1.42)])
def test_set_speed_stays_inside_the_ring_and_above_the_wheel(hud_module, monkeypatch, value, width):
  module, _ = hud_module
  hs, figures = module.hs, []
  monkeypatch.setattr(hs, "_dials", [SimpleNamespace(texture=lambda share: SimpleNamespace(width=244, height=244))])
  monkeypatch.setattr(hs.rl, "draw_texture_ex", lambda *args: None, raising=False)
  type_ = SimpleNamespace(draw=lambda text, x, base, size, color, *args, **kwargs: figures.append((x, base, size)))
  assert hs.set_speed_dial(620.0, 300.0, value, type_, 0.5) == figures[0][1:]
  x, base, size = figures[0]
  cap = size * hs.INTER_CAP
  inner = hs.DIAL_R - hs._DIAL_W
  assert x == 620 and base - cap / 2 == pytest.approx(300)
  assert (size * width / 2) ** 2 + (cap / 2) ** 2 < inner ** 2
  assert base + 10 < 300 + 84 - 22


def _drive_block_colours(module, monkeypatch, *, gear="D", cruise="--"):
  monkeypatch.setattr(module.hs, "_dials", [SimpleNamespace(texture=lambda share: SimpleNamespace(width=244, height=244))])
  monkeypatch.setattr(module.hs.rl, "draw_texture_ex", lambda *args: None, raising=False)
  return _drive_block(module, monkeypatch, gear=gear, cruise=cruise).drawn


def _drive_block(module, monkeypatch, *, gear="D", cruise="--"):
  renderer = object.__new__(module.HudRenderer)
  renderer._debug_speed_panel = False
  renderer.speed = 40.0
  renderer._over_limit = 0
  renderer._cruise_gap_levels = module.GAP_LEVELS_MAX
  drawn = renderer.drawn = {}

  def draw(text, x, y, size, color, *args, **kwargs):
    drawn[text] = color
    return 20.0

  renderer._type = SimpleNamespace(width=lambda text, size, weight, spacing=0.0: float(len(text) * 10), draw=draw, draw_mid=draw)
  monkeypatch.setattr(renderer, "_cruise_text", lambda: cruise)
  monkeypatch.setattr(renderer, "_update_cruise_speed_animation", lambda text: None)
  monkeypatch.setattr(renderer, "_limit_state", lambda: (0, False))
  monkeypatch.setattr(renderer, "_override_chip", lambda: None)
  monkeypatch.setattr(renderer, "_get_gear_text", lambda: gear)
  monkeypatch.setattr(renderer, "_get_cruise_gap", lambda: 3)
  monkeypatch.setattr(renderer, "_get_driving_mode_text_and_color", lambda: ("", module.hs.TEXT))
  renderer._draw_drive_card(module.rl.Rectangle(10, 20, 1000, 600))
  return renderer


@pytest.mark.parametrize("speed, limit, camera, metric, colour", [
  (87.0, 0, False, True, "TEXT"),  # no limit known
  (82.4, 80, False, True, "TEXT"),
  (82.6, 80, False, True, "AMBER"),  # reads 83
  (89.4, 80, False, True, "AMBER"),
  (89.6, 80, False, True, "WARN_RED"),  # reads 90
  (82.4, 80, True, True, "TEXT"),
  (82.6, 80, True, True, "WARN_RED"),  # over a camera's limit: red at once
  (56.0, 50, False, False, "AMBER"),  # mph: red from 10 km/h over, 6.2 mph
  (57.0, 50, False, False, "WARN_RED"),
])
def test_speed_turns_amber_a_little_over_the_limit_and_red_well_over_it(hud_module, monkeypatch, speed, limit, camera,
                                                                      metric, colour):
  module, fake_ui_state = hud_module
  fake_ui_state.is_metric = metric
  renderer = object.__new__(module.HudRenderer)
  renderer._debug_speed_panel = False
  renderer.speed = speed
  renderer._over_limit = 0
  renderer.is_cruise_set = False
  renderer._engaged = False
  renderer._cruise_gap_levels = module.GAP_LEVELS_MAX
  drawn = {}
  renderer._type = SimpleNamespace(
    width=lambda text, size, weight, spacing=0.0: float(len(text) * 10),
    draw=lambda text, x, y, size, color, *args, **kwargs: (drawn.__setitem__(text, color), 20.0)[1],
    draw_mid=lambda text, *args, **kwargs: 20.0,
  )
  monkeypatch.setattr(renderer, "_cruise_text", lambda: "--")
  monkeypatch.setattr(renderer, "_update_cruise_speed_animation", lambda text: None)
  monkeypatch.setattr(renderer, "_limit_state", lambda: (limit, camera))
  monkeypatch.setattr(renderer, "_override_chip", lambda: None)
  monkeypatch.setattr(renderer, "_get_gear_text", lambda: "D")
  monkeypatch.setattr(renderer, "_get_cruise_gap", lambda: 3)
  monkeypatch.setattr(renderer, "_get_driving_mode_text_and_color", lambda: ("", module.hs.TEXT))
  monkeypatch.setattr(module.hs, "regulatory_sign", lambda *args, **kwargs: None)
  monkeypatch.setattr(module.hs, "set_speed_dial", lambda *args: (0.0, 1.0))

  renderer._draw_drive_card(module.rl.Rectangle(10, 20, 1000, 600))

  assert drawn[str(round(speed))] is getattr(module.hs, colour)


def test_speed_colour_does_not_flicker_while_cruising_on_a_threshold(hud_module):
  module, fake_ui_state = hud_module
  fake_ui_state.is_metric = True
  step = module.HudRenderer._over_limit_next

  def run(level, overs, camera=False):
    levels = []
    for over in overs:
      level = step(level, over, camera)
      levels.append(level)
    return levels

  assert run(0, [10, 9, 10, 9, 8, 7, 9]) == [2, 2, 2, 2, 2, 1, 1]  # cruising at limit + 10 stays red
  assert run(0, [3, 2, 1, 2, 0, 1, 2, 3]) == [1, 1, 1, 1, 0, 0, 0, 1]
  assert run(0, [4, 4], camera=True) == [2, 2]
  assert run(1, [1, 3, 1, 0], camera=True) == [1, 2, 2, 0]  # held amber is no reason to turn red
  assert run(2, [4, 0]) == [1, 0]  # camera passed: back to the road limit's rule
  assert run(2, [-20]) == [0]  # a higher limit clears it at once


def test_device_info_updates_only_on_first_frame_or_new_service_frame(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._device_info_loaded = False
  renderer._device_info_recv_frames = (-1, -1)
  renderer.is_cruise_set = True
  renderer.set_speed = 10
  renderer.speed = 20
  fake_ui_state.started_frame = 2
  fake_ui_state.sm = SimpleNamespace(
    recv_frame={"carState": 1, "deviceState": 10, "peripheralState": 20},
  )
  refreshes = []

  def update_device_info():
    refreshes.append(True)
    renderer._device_info_loaded = True

  monkeypatch.setattr(renderer, "_update_device_info", update_device_info)

  renderer._update_state()
  assert len(refreshes) == 1

  renderer._update_state()
  assert len(refreshes) == 1

  fake_ui_state.sm.recv_frame["deviceState"] = 11
  renderer._update_state()
  assert len(refreshes) == 2

  fake_ui_state.sm.recv_frame["peripheralState"] = 21
  renderer._update_state()
  assert len(refreshes) == 3


def test_device_display_cache_follows_service_receive_frames(hud_module):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._device_info_loaded = False
  renderer._device_info_recv_frames = (-1, -1)
  renderer.is_cruise_set = True
  renderer.set_speed = 10
  renderer.speed = 20
  device_state = SimpleNamespace(
    freeSpacePercent=55.0,
    memoryUsagePercent=20,
    cpuTempC=[40.0, 42.0],
    cpuUsagePercent=[10.0, 20.0],
  )
  peripheral_state = SimpleNamespace(voltage=12_500)

  class FakeSubMaster(dict):
    pass

  sm = FakeSubMaster(deviceState=device_state, peripheralState=peripheral_state)
  sm.recv_frame = {"carState": 1, "deviceState": 10, "peripheralState": 20}
  fake_ui_state.started_frame = 2
  fake_ui_state.sm = sm

  renderer._update_state()
  assert renderer._device_info_recv_frames == (10, 20)
  assert (
    renderer._cpu_temp_text,
    renderer._memory_usage_text,
    renderer._disk_usage_text,
    renderer._voltage_text,
  ) == ("41°C", "20%", "45%", "12.5V")

  device_state.cpuTempC = [50.0]
  device_state.memoryUsagePercent = 30
  device_state.freeSpacePercent = 40.0
  peripheral_state.voltage = 13_250
  renderer._update_state()
  assert (
    renderer._cpu_temp_text,
    renderer._memory_usage_text,
    renderer._disk_usage_text,
    renderer._voltage_text,
  ) == ("41°C", "20%", "45%", "12.5V")

  sm.recv_frame["deviceState"] = 11
  renderer._update_state()
  assert renderer._device_info_recv_frames == (11, 20)
  assert (
    renderer._cpu_temp_text,
    renderer._memory_usage_text,
    renderer._disk_usage_text,
    renderer._voltage_text,
  ) == ("50°C", "30%", "60%", "13.2V")


def test_incomplete_device_info_is_retried(hud_module):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)
  device_state = SimpleNamespace(
    freeSpacePercent=55.0,
    memoryUsagePercent=20,
    cpuUsagePercent=[10.0, 20.0],
  )
  peripheral_state = SimpleNamespace(voltage=12_500)
  fake_ui_state.sm = {
    "deviceState": device_state,
    "peripheralState": peripheral_state,
  }

  renderer._update_device_info()
  assert renderer._device_info_loaded is False

  device_state.cpuTempC = [40.0, 42.0]
  renderer._update_device_info()
  assert renderer._device_info_loaded is True
  assert renderer._cpu_temp == pytest.approx(41.0)
  assert renderer._cpu_usage == pytest.approx(15.0)
  assert renderer._voltage == pytest.approx(12.5)
  assert renderer._cpu_temp_text == "41°C"
  assert renderer._memory_usage_text == "20%"
  assert renderer._disk_usage_text == "45%"
  assert renderer._voltage_text == "12.5V"


def test_round_box_reuses_scratch_rectangle_without_changing_draw_geometry(hud_module, monkeypatch):
  module, _ = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._round_box_rect = module.rl.Rectangle(0, 0, 0, 0)
  fill_color = module.rl.Color(1, 2, 3, 4)
  line_color = module.rl.Color(5, 6, 7, 8)
  calls = []

  def snapshot(kind, rect, *args):
    calls.append((kind, id(rect), (rect.x, rect.y, rect.width, rect.height), args))

  monkeypatch.setattr(module.rl, "draw_rectangle_rounded", lambda rect, *args: snapshot("fill", rect, *args))
  monkeypatch.setattr(module.rl, "draw_rectangle_rounded_lines_ex", lambda rect, *args: snapshot("line", rect, *args))

  renderer._draw_round_box(1, 2, 3, 4, fill_color, line_color, 0.25, 8, 2)
  renderer._draw_round_box(5, 6, 7, 8, fill_color, line_color, 0.5, 4, 3)

  assert [call[0] for call in calls] == ["fill", "line", "fill", "line"]
  assert len({call[1] for call in calls}) == 1
  assert [call[2] for call in calls] == [
    (1.0, 2.0, 3.0, 4.0),
    (1.0, 2.0, 3.0, 4.0),
    (5.0, 6.0, 7.0, 8.0),
    (5.0, 6.0, 7.0, 8.0),
  ]
  assert calls[0][3] == (0.25, 8, fill_color)
  assert calls[1][3] == (0.25, 8, 2.0, line_color)
  assert calls[2][3] == (0.5, 4, fill_color)
  assert calls[3][3] == (0.5, 4, 3.0, line_color)


@pytest.mark.parametrize(("value", "expected_text", "expected_color_name"), (
  (4.9, "  -", "WHITE_220"),
  (5.0, "5", "TPMS_LOW"),
  (5.1, "5", "TPMS_LOW"),
  (30.9, "31", "TPMS_LOW"),
  (31.0, "31", "WHITE_220"),
  (31.1, "31", "WHITE_220"),
  (59.9, "60", "WHITE_220"),
  (60.0, "60", "WHITE_220"),
  (60.1, "  -", "WHITE_220"),
))
def test_tpms_legacy_display_boundaries(hud_module, value, expected_text, expected_color_name):
  module, _ = hud_module
  renderer = object.__new__(module.HudRenderer)

  assert renderer._get_tpms_text(value) == expected_text
  assert renderer._get_tpms_color(value) == getattr(module.COLORS, expected_color_name)


@pytest.mark.parametrize(("show_tpms", "top", "drawn"), (
  (0, True, False), (0, False, False),
  (1, True, True), (1, False, False),
  (2, True, False), (2, False, True),
  (3, True, True), (3, False, True),
))
def test_tpms_draws_only_when_that_hud_edge_is_enabled(hud_module, monkeypatch, show_tpms, top, drawn):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._show_tpms = show_tpms
  fake_ui_state.sm = {
    "carState": SimpleNamespace(tpms=SimpleNamespace(fl=31, fr=32, rl=33, rr=34)),
  }
  renderer._system_height = lambda: 0
  module.hs.zones.clear()
  module.hs.panels.clear()
  shades = []
  cars = []
  labels = []
  monkeypatch.setattr(module.hs, "scrim", lambda *args: shades.append(args))
  monkeypatch.setattr(renderer, "_draw_tpms_car", lambda cx, cy, lows: cars.append((cx, cy, lows)))
  renderer._type = SimpleNamespace(
    draw=lambda text, *args, **kwargs: (labels.append(text), 20.0)[1],
    width=lambda *args, **kwargs: 20.0,
    draw_mid=lambda *args, **kwargs: None,
  )
  rect = module.rl.Rectangle(10, 50, 1000, 750)

  renderer._draw_tpms(rect, top)

  assert (len(shades) == 1) == drawn
  if drawn:
    x = rect.x + rect.width - module.M_X - module.TPMS_W
    y = rect.y + module.M_TOP if top else rect.y + rect.height - module.M_BOTTOM - module.TPMS_H
    # No card behind the figures, but the block still claims its place against the other blocks and labels.
    claimed = module.hs.zones["tpms"] if top else module.hs.panels[-1]
    assert claimed == (x, y, module.TPMS_W, module.TPMS_H)
    assert len(cars) == 1
    assert labels == ["31", "32", "33", "34"]
  else:
    assert cars == []


@pytest.mark.parametrize("hour, minute, expected", [
  (0, 5, ("오전", "12:05")), (9, 0, ("오전", "9:00")), (11, 59, ("오전", "11:59")),
  (12, 0, ("오후", "12:00")), (13, 7, ("오후", "1:07")), (23, 59, ("오후", "11:59")),
])
def test_clock_12h(hud_module, hour, minute, expected):
  module, _ = hud_module
  assert module.clock_12h(stdlib_time.struct_time((2026, 7, 16, hour, minute, 0, 3, 197, 0))) == expected


def test_clock_reformats_only_when_minute_key_changes(hud_module, monkeypatch):
  module, _ = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._show_date_time = 1
  renderer._date_time_minute_key = None
  renderer._date_time_text = ""
  renderer._date_text = ""
  module.hs.zones.clear()
  module.hs.top_boxes.clear()
  draws = []
  renderer._type = SimpleNamespace(
    draw=lambda text, *args, **kwargs: (draws.append(text), 20.0)[1],
    width=lambda *args, **kwargs: 20.0,
    draw_mid=lambda *args, **kwargs: None,
  )
  moments = iter((
    stdlib_time.struct_time((2026, 7, 16, 12, 1, 1, 3, 197, 0)),
    stdlib_time.struct_time((2026, 7, 16, 12, 1, 59, 3, 197, 0)),
    stdlib_time.struct_time((2026, 7, 16, 12, 2, 0, 3, 197, 0)),
    stdlib_time.struct_time((2026, 7, 16, 13, 2, 0, 3, 197, 0)),
  ))
  localtime_calls = []
  format_calls = []
  real_clock_12h = module.clock_12h

  def fake_localtime():
    localtime_calls.append(True)
    return next(moments)

  def counting_clock_12h(now):
    format_calls.append((now.tm_hour, now.tm_min))
    return real_clock_12h(now)

  monkeypatch.setattr(module.time, "localtime", fake_localtime)
  monkeypatch.setattr(module, "clock_12h", counting_clock_12h)
  rect = module.rl.Rectangle(0, 0, 1000, 600)

  for _ in range(4):
    renderer._draw_clock(rect)

  assert len(localtime_calls) == 4
  # The wall-clock string is rebuilt only when the minute key changes.
  assert format_calls == [(12, 1), (12, 2), (13, 2)]
  assert draws == ["오후", "12:01", "7월 16일 (목)", "오후", "12:01", "7월 16일 (목)",
                   "오후", "12:02", "7월 16일 (목)", "오후", "1:02", "7월 16일 (목)"]
  assert renderer._date_time_minute_key == (2026, 197, 13, 2, 0)
  assert renderer._date_text == "7월 16일 (목)"

  renderer._show_date_time = 0
  monkeypatch.setattr(module.time, "localtime", lambda: pytest.fail("hidden clock read the clock"))
  renderer._draw_clock(rect)
  assert len(draws) == 12


def test_render_draws_each_hud_section_in_order(hud_module, monkeypatch):
  module, _ = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer.is_cruise_available = True
  renderer._show_plot_mode = 6
  renderer._font_display = object()
  renderer._blink_timer = 0
  renderer._disp_timer = 0
  calls = []

  renderer._plot_renderer = SimpleNamespace(
    draw=lambda rect, font, mode: calls.append(("plot", mode)),
  )
  monkeypatch.setattr(renderer, "_refresh_hud_params", lambda now: calls.append(("params", now)))
  monkeypatch.setattr(renderer, "_get_turn_info_hud_data", lambda: (calls.append("turns"), {})[1])
  monkeypatch.setattr(renderer, "_draw_guidance_card", lambda rect, info: calls.append("guide"))
  monkeypatch.setattr(renderer, "_draw_tpms", lambda rect, top: calls.append(("tpms", top)))
  monkeypatch.setattr(renderer, "_draw_system_card", lambda rect: calls.append("system"))
  monkeypatch.setattr(renderer, "_draw_trip", lambda rect, info: calls.append("trip"))
  monkeypatch.setattr(renderer, "_draw_drive_card", lambda rect: calls.append("drive"))
  monkeypatch.setattr(renderer, "_draw_clock", lambda rect: calls.append("clock"))
  monkeypatch.setattr(renderer, "_draw_soft_hold", lambda rect: calls.append("softhold"))
  monkeypatch.setattr(renderer, "_draw_egpu_badge", lambda rect: calls.append("egpu"))
  monkeypatch.setattr(renderer, "_draw_cruise_speed_animation", lambda rect: calls.append("animation"))
  monkeypatch.setattr(module.rl, "draw_rectangle_gradient_v", lambda *args: calls.append("shade"))
  monkeypatch.setattr(module.time, "monotonic", lambda: 12.5)

  renderer._render(module.rl.Rectangle(0, 0, 1000, 600))

  assert calls == [
    ("params", 12.5),
    "turns",
    "guide",
    ("tpms", True),
    "system",
    "trip",
    ("tpms", False),
    "drive",
    ("plot", 6),
    "clock",
    "softhold",
    "egpu",
    "animation",
  ]


def test_edge_shades_go_under_the_model_overlay(hud_module, monkeypatch):
  """A near lead's figures sit low on the screen: shades drawn after them would grey them out."""
  module, _ = hud_module
  shades = []
  monkeypatch.setattr(module.rl, "draw_rectangle_gradient_v", lambda *args: shades.append(args))

  module.HudRenderer.draw_shades(module.rl.Rectangle(30, 30, 2100, 1020))

  top, bottom = shades
  assert top[1] == 30 and bottom[1] + bottom[3] == 1050  # flush with the screen's edges
  assert top[1] + top[3] < bottom[1]  # the road between them stays as the camera shows it
  view = (HUD_RENDERER_PATH.parent / "augmented_road_view.py").read_text(encoding="utf-8")
  assert view.index("self._hud_renderer.draw_shades(") < view.index("timing.call('model'")


def hud_prompt_renderer(module, monkeypatch, calls, *, banner_alert=False, top_exit=False):
  """The order test's stubs, for the tests that only care about which centre element wins."""
  renderer = object.__new__(module.HudRenderer)
  renderer.is_cruise_available = True
  renderer._show_plot_mode = 6
  renderer._font_display = object()
  renderer._blink_timer = 0
  renderer._disp_timer = 0
  renderer._plot_renderer = SimpleNamespace(draw=lambda rect, font, mode: calls.append(("plot", mode)))
  monkeypatch.setattr(renderer, "_refresh_hud_params", lambda now: calls.append(("params", now)))
  monkeypatch.setattr(renderer, "_get_turn_info_hud_data", lambda: {})
  monkeypatch.setattr(renderer, "_draw_guidance_card", lambda rect, info: calls.append("guide"))
  monkeypatch.setattr(renderer, "_draw_tpms", lambda rect, top: calls.append(("tpms", top)))
  monkeypatch.setattr(renderer, "_draw_system_card", lambda rect: calls.append("system"))
  monkeypatch.setattr(renderer, "_draw_trip", lambda rect, info: calls.append("trip"))
  monkeypatch.setattr(renderer, "_draw_drive_card", lambda rect: calls.append("drive"))
  monkeypatch.setattr(renderer, "_draw_clock", lambda rect: calls.append("clock"))
  monkeypatch.setattr(renderer, "_draw_top_exit_prompt", lambda rect: calls.append("topexit"))
  monkeypatch.setattr(renderer, "_draw_soft_hold", lambda rect: calls.append("softhold"))
  monkeypatch.setattr(renderer, "_draw_egpu_badge", lambda rect: calls.append("egpu"))
  monkeypatch.setattr(renderer, "_draw_cruise_speed_animation", lambda rect: calls.append("animation"))
  monkeypatch.setattr(renderer, "_banner_alert_active", lambda: banner_alert)
  monkeypatch.setattr(renderer, "_tlv_top_exit", lambda: top_exit)
  monkeypatch.setattr(module.time, "monotonic", lambda: 12.5)
  return renderer


def test_render_shows_top_exit_prompt_instead_of_clock(hud_module, monkeypatch):
  module, _ = hud_module
  calls = []
  renderer = hud_prompt_renderer(module, monkeypatch, calls, top_exit=True)

  renderer._render(module.rl.Rectangle(0, 0, 2160, 1080))

  assert "topexit" in calls
  assert "clock" not in calls


def test_banner_alert_still_wins_over_top_exit_prompt(hud_module, monkeypatch):
  module, _ = hud_module
  calls = []
  renderer = hud_prompt_renderer(module, monkeypatch, calls, banner_alert=True, top_exit=True)

  renderer._render(module.rl.Rectangle(0, 0, 2160, 1080))

  assert "clock" not in calls
  assert "topexit" not in calls


def test_nav_route_path_needs_two_points_without_splitting_every_frame(hud_module):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)

  def has_route(paths):
    fake_ui_state.sm = {"carrotMan": SimpleNamespace(naviPaths=paths)}
    return renderer._has_nav_route_path()

  def old_rule(paths):
    # The previous per-frame rule: count non-empty ';' items and require more than one.
    text = str(paths or "").strip()
    return bool(text) and sum(1 for item in text.split(";") if item) > 1

  for paths, expected in (("", False), ("  ", False), ("1,0,0", False), ("1,0,0;", False), (";1,0,0;;", False),
                          ("1,0,0;2,0,0", True), (";;1,0,0;;2,0,0;;", True), ("1,0,0; ;", True), (None, False)):
    assert has_route(paths) is expected, paths
    assert old_rule(paths) is expected, paths

  fake_ui_state.sm = None
  assert renderer._has_nav_route_path() is False

  class CountingCarrotMan:
    def __init__(self):
      self.reads = 0

    @property
    def naviPaths(self):
      self.reads += 1
      return "1,0,0;2,0,0"

  class FakeSubMaster:
    def __init__(self):
      self.recv_frame = {"carrotMan": 7}
      self.carrot_man = CountingCarrotMan()

    def __getitem__(self, key):
      assert key == "carrotMan"
      return self.carrot_man

  sm = FakeSubMaster()
  fake_ui_state.sm = sm
  assert renderer._has_nav_route_path() is True
  assert renderer._has_nav_route_path() is True
  assert sm.carrot_man.reads == 1  # same carrotMan message: no re-read of the route string
  sm.recv_frame["carrotMan"] = 8
  assert renderer._has_nav_route_path() is True
  assert sm.carrot_man.reads == 2


def test_tlv_top_exit_reads_carrot_man_and_tolerates_old_schema(hud_module):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)

  fake_ui_state.sm = {"carrotMan": SimpleNamespace(tlvTopExit=True)}
  assert renderer._tlv_top_exit() is True

  fake_ui_state.sm = {"carrotMan": SimpleNamespace()}
  assert renderer._tlv_top_exit() is False

  fake_ui_state.sm = None
  assert renderer._tlv_top_exit() is False


def test_soft_hold_pill_draws_only_when_active(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)
  draws = []
  renderer._type = SimpleNamespace(
    width=lambda text, size, bold: 260.0,
    draw_mid=lambda *args, **kwargs: draws.append(("text", args)),
  )
  monkeypatch.setattr(module.hs, "chip", lambda *args: draws.append(("chip", args)))
  monkeypatch.setattr(module.hs, "glow", lambda *args: draws.append(("glow", args)))
  rect = module.rl.Rectangle(0, 0, 2160, 1080)

  fake_ui_state.sm = {"carState": SimpleNamespace(softHoldActive=0)}
  renderer._draw_soft_hold(rect)
  assert draws == []

  fake_ui_state.sm = {"carState": SimpleNamespace(softHoldActive=1)}
  renderer._draw_soft_hold(rect)

  chips = [entry for entry in draws if entry[0] == "chip"]
  assert len(chips) == 1
  x, y, w, h, _color = chips[0][1]
  assert h == module.SOFTHOLD_H
  # One pill, dead centre of the rect, and the text sits on the same centre.
  assert x + w / 2 == pytest.approx(1080, abs=0.5)
  assert y + h / 2 == pytest.approx(540, abs=0.5)
  text = [entry for entry in draws if entry[0] == "text"]
  assert len(text) == 1
  assert text[0][1][0] == "소프트홀드"
  assert text[0][1][1:3] == (1080, 540)


def test_vehicle_navigation_profile_does_not_force_speed_with_cruise_off(hud_module):
  module, _ = hud_module
  sm = {
    "longitudinalPlan": SimpleNamespace(cruiseTarget=0.0),
    "carrotMan": SimpleNamespace(
      vehicleNaviActive=True,
      vehicleNaviSpeed=105,
      desiredSpeed=105,
      desiredSource="hda_section",
    ),
  }

  override = module.SetSpeedOverride().compute(sm, set_speed_kph=105)

  assert not override.active
  assert override.speed_kph == 105
  assert override.label == "MAX"
  assert override.speed_color_mode == 0
  assert not override.force_persist


@pytest.mark.parametrize("dist, text", [
  (0, ""), (7, "10 m"), (83, "90 m"), (120, "120 m"), (299, "300 m"), (300, "300 m"),
  (347, "350 m"), (951, "1.0 km"), (1287, "1.3 km"),
])
def test_turn_distance_counts_down_in_calm_steps(hud_module, dist, text):
  module, fake_ui_state = hud_module
  fake_ui_state.is_metric = True
  renderer = object.__new__(module.HudRenderer)

  assert renderer._format_turn_distance_text(dist) == text


def turn_info(turn=0, dist=0, nxt=0, nxt_dist=0):
  return {"x_turn_info": turn, "x_dist_to_turn": dist, "x_turn_info_next": nxt, "x_dist_to_turn_next": nxt_dist}


@pytest.mark.parametrize("info, expected", [
  (turn_info(2, 350, 1, 530), (2, 350, 1, 180)),  # the turn after next, 180 m past the first
  (turn_info(2, 350), (2, 350, 0, 0)),            # no turn after next
  (turn_info(2, 350, 1, 300), (2, 350, 0, 0)),    # a stale next short of the first is ignored
  (turn_info(2, -10, 1, 170), (1, 170, 0, 0)),    # past the first turn: its successor is promoted
  (turn_info(-1, 0, 1, 170), (1, 170, 0, 0)),
  (turn_info(-1, 0), (0, 0, 0, 0)),
])
def test_turn_resolution_promotes_the_next_turn_once_past(hud_module, info, expected):
  module, _ = hud_module

  assert module.HudRenderer._resolve_turn(info) == expected


def test_a_short_feed_dropout_keeps_the_last_turn(hud_module):
  module, _ = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._guide_turn = None

  assert renderer._held_turn(turn_info(2, 350, 1, 530), True, 10.0) == (2, 350, 1, 180)
  assert renderer._held_turn(turn_info(), True, 11.9) == (2, 350, 1, 180)
  assert renderer._held_turn(turn_info(), False, 11.9) == (2, 350, 1, 180)
  assert renderer._held_turn(turn_info(), True, 12.0) == (0, 0, 0, 0)
  assert renderer._guide_turn is None


@pytest.mark.parametrize("metric, dist, text", [
  (True, 0, ""), (True, 237, "237 m"), (True, 999, "999 m"), (True, 1000, "1.0 km"), (True, 1234, "1.2 km"),
  (False, 100, "328 ft"), (False, 2000, "1.2 mi"),
])
def test_camera_distance_text_shows_the_exact_metres(hud_module, metric, dist, text):
  module, fake_ui_state = hud_module
  fake_ui_state.is_metric = metric
  renderer = object.__new__(module.HudRenderer)

  assert renderer._format_camera_distance_text(dist) == text


def test_camera_distance_is_latched_for_a_second_and_refreshes_at_once_for_a_new_camera(hud_module):
  module, _ = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._camera_dist_held = None
  key = ("camera", 2)

  assert renderer._camera_display_dist(key, 300, 0.0) == 300
  assert renderer._camera_display_dist(key, 292, 0.5) == 300  # held: within the refresh second
  assert renderer._camera_display_dist(key, 285, 1.0) == 285  # one second has passed
  assert renderer._camera_display_dist(("camera", 3), 240, 1.2) == 240  # a new camera shows its value at once
  assert renderer._camera_display_dist(("camera", 3), 260, 1.3) == 260  # rising distance (new camera) at once


def held_camera_renderer(module, fake_ui_state, *, spd_type=2):
  renderer = object.__new__(module.HudRenderer)
  renderer._camera_dist_held = None
  renderer._progress_key = None
  renderer._progress_start = module.NAV_PROGRESS_SPAN
  renderer._progress_last = 0
  renderer._guide_turn = None
  fake_ui_state.sm = {"carrotMan": SimpleNamespace(xSpdLimit=80, xSpdType=spd_type, nRoadLimitSpeed=90)}
  return renderer


def camera_card_draws(renderer, module, monkeypatch, dist, now):
  numbers = []
  renderer._type = SimpleNamespace(
    draw=lambda text, *args, **kwargs: (numbers.append(text), 20.0)[1],
    width=lambda *args, **kwargs: 20.0,
    draw_mid=lambda *args, **kwargs: None,
    ellipsize=lambda text, *args, **kwargs: text,
  )
  monkeypatch.setattr(module.hs, "glass_card", lambda *args, **kwargs: None)
  monkeypatch.setattr(module.hs, "regulatory_sign", lambda *args, **kwargs: None)
  monkeypatch.setattr(module.time, "monotonic", lambda: now)
  module.hs.zones.clear()
  module.hs.top_boxes.clear()
  info = {
    "x_spd_dist": dist,
    "n_go_pos_dist": 0,
    "n_go_pos_time": 0,
    "x_turn_info": 0,
    "x_dist_to_turn": 0,
    "x_turn_info_next": 0,
    "x_dist_to_turn_next": 0,
    "atc_type": "",
    "sdi_descr": "과속 단속",
  }
  renderer._draw_guidance_card(module.rl.Rectangle(10, 20, 1000, 600), info)
  return numbers[0] if numbers else None


def test_camera_card_holds_the_number_within_a_second_and_changes_after(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  renderer = held_camera_renderer(module, fake_ui_state)

  assert camera_card_draws(renderer, module, monkeypatch, 300, 0.0) == "300"
  assert camera_card_draws(renderer, module, monkeypatch, 292, 0.5) == "300"
  assert camera_card_draws(renderer, module, monkeypatch, 285, 1.0) == "285"


def test_camera_card_resets_the_latch_when_the_camera_comes_back(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  renderer = held_camera_renderer(module, fake_ui_state)

  assert camera_card_draws(renderer, module, monkeypatch, 300, 0.0) == "300"
  assert camera_card_draws(renderer, module, monkeypatch, 0, 0.4) is None  # camera gone: nothing drawn
  assert renderer._camera_dist_held is None
  assert camera_card_draws(renderer, module, monkeypatch, 250, 0.6) == "250"  # new camera shows at once


def test_camera_card_hides_speed_bump_xspdtype_22(hud_module, monkeypatch):
  """xSpdType 22 (speed bump) is never an enforcement-camera card: the card and its distance latch are dropped."""
  module, fake_ui_state = hud_module
  renderer = held_camera_renderer(module, fake_ui_state, spd_type=2)

  assert camera_card_draws(renderer, module, monkeypatch, 300, 0.0) == "300"
  fake_ui_state.sm["carrotMan"].xSpdType = 22
  assert camera_card_draws(renderer, module, monkeypatch, 180, 0.3) is None
  assert renderer._camera_dist_held is None


def test_limit_sign_is_centred_and_its_figures_stay_inside_the_ring(hud_module, monkeypatch):
  module, _ = hud_module
  hs, discs, figures = module.hs, [], []
  monkeypatch.setattr(hs, "_sign_disc", lambda radius: SimpleNamespace(width=224, height=224))
  monkeypatch.setattr(hs.rl, "draw_texture", lambda tex, x, y, color: discs.append((x, y)), raising=False)
  type_ = SimpleNamespace(draw=lambda text, x, baseline, size, color, *args, **kwargs: figures.append((text, x, baseline, size, color)))
  for value in ("30", "80", "100", "110"):
    hs.regulatory_sign(620.4, 300.2, value, type_, 98)
  assert discs == [(620 - 112, 300 - 112)] * 4
  face = 98 * (1 - hs.SIGN_RING_W)
  for text, x, baseline, size, color in figures:
    cap = size * hs.INTER_CAP
    assert x == 620 and baseline - cap / 2 == pytest.approx(300)
    assert color == hs.SIGN_INK
    width = size * {2: 1.02, 3: 1.42}[len(text)]  # measured on the renders ("80", "100")
    assert (width / 2) ** 2 + (cap / 2) ** 2 < (face - 3) ** 2, text


@pytest.mark.parametrize("letters", range(1, 13))
def test_override_chip_stays_left_of_the_limit_sign(hud_module, monkeypatch, letters):
  module, fake_ui_state = hud_module
  renderer = object.__new__(module.HudRenderer)
  renderer._debug_speed_panel = False
  renderer.speed = 40.0
  renderer._over_limit = 0
  renderer._cruise_gap_levels = module.GAP_LEVELS_MAX
  signs, chips = [], []
  renderer._type = SimpleNamespace(
    width=lambda text, size, weight, spacing=0.0: 0.55 * size * len(text),
    draw=lambda *args, **kwargs: 20.0,
    draw_mid=lambda *args, **kwargs: 20.0,
  )
  monkeypatch.setattr(renderer, "_cruise_text", lambda: "--")
  monkeypatch.setattr(renderer, "_update_cruise_speed_animation", lambda text: None)
  monkeypatch.setattr(renderer, "_limit_state", lambda: (60, False))
  monkeypatch.setattr(renderer, "_override_chip", lambda: ("x" * letters, "50", module.hs.LIVE_GREEN, False))
  monkeypatch.setattr(renderer, "_get_gear_text", lambda: "D")
  monkeypatch.setattr(renderer, "_get_cruise_gap", lambda: 3)
  monkeypatch.setattr(renderer, "_get_driving_mode_text_and_color", lambda: ("", module.hs.TEXT))
  monkeypatch.setattr(module.hs, "set_speed_dial", lambda *args: (0.0, 1.0))
  monkeypatch.setattr(module.hs, "regulatory_sign", lambda cx, cy, value, type_, radius: signs.append((cx, cy, radius)))
  monkeypatch.setattr(module.hs, "card", lambda x, y, w, h, fill=None, *args: chips.append(x + w) if fill == module.hs.LIVE_GREEN else None)
  module.hs.panels.clear()

  renderer._draw_drive_card(module.rl.Rectangle(10, 20, 1000, 600))

  (cx, cy, radius), = signs
  assert len(chips) == 1 and chips[0] <= cx - radius - 12
  assert (cx - radius, cy - radius, 2 * radius, 2 * radius) in module.hs.panels  # labels of other cars keep off it
  module.hs.panels.clear()


def _system_card_probe(module, fake_ui_state, monkeypatch, *, active_carrot=0, gps_fix=False, vertices=0,
                       device=True, cpu_temp=55.0, memory_usage=48, disk_text="91%", volt_text="12.2V",
                       disp_timer=0, blink_timer=0, zones=None, rect=None):
  """Draw the right-column system card once and return its box, link dots and text runs.

  `active_carrot`, `gps_fix` and `vertices` are the real inputs of `_system_links`, so the
  badges under test are the ones the renderer decides on. The text drawer is replaced with
  size-proportional metrics, so the sizes are the values under test rather than a render.
  """
  fake_ui_state.sm = {
    "carrotMan": SimpleNamespace(
      activeCarrot=active_carrot,
      naviPaths=";".join(f"{i},0,0" for i in range(vertices)),
    ),
    "gpsLocationExternal": SimpleNamespace(hasFix=gps_fix),
  }
  renderer = object.__new__(module.HudRenderer)
  renderer._show_device_state = 1 if device else 0
  renderer._blink_timer = blink_timer
  renderer._disp_timer = disp_timer
  renderer._cpu_temp = cpu_temp
  renderer._memory_usage = memory_usage
  renderer._memory_usage_text = f"{memory_usage}%"
  renderer._disk_usage_text = disk_text
  renderer._voltage_text = volt_text

  texts = []

  def draw_mid(text, x, middle, size, color, weight, align=0.0, shadow=False, spacing=0.0):
    width = 0.55 * size * len(text)
    left = x - width * align
    texts.append(SimpleNamespace(text=text, left=left, right=left + width, size=size, color=color))
    return width

  renderer._type = SimpleNamespace(
    width=lambda text, size, weight=None, spacing=0.0: 0.55 * size * len(text),
    draw_mid=draw_mid,
  )
  module.hs.zones.clear()
  module.hs.top_boxes.clear()
  module.hs.zones.update(zones or {})
  dots = []
  monkeypatch.setattr(module.hs, "dot", lambda x, y, radius, color: dots.append(color))

  renderer._draw_system_card(rect if rect is not None else module.rl.Rectangle(10, 50, 1000, 750))
  return SimpleNamespace(box=module.hs.zones.get("status"), dots=dots, texts=texts, renderer=renderer)


def test_system_card_is_exactly_tpms_width_and_right_aligned(hud_module, monkeypatch):
  """The readings take the tyre block's width and stand right under it, not beside the road."""
  module, fake_ui_state = hud_module
  rect = module.rl.Rectangle(10, 50, 1000, 750)
  tpms = (rect.x + rect.width - module.M_X - module.TPMS_W, rect.y + module.M_TOP, module.TPMS_W, module.TPMS_H)

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=1, gps_fix=True, vertices=2,
                             device=True, zones={"tpms": tpms}, rect=rect)

  x, top, w, h = probe.box
  assert w == module.TPMS_W
  assert x + w == rect.x + rect.width - module.M_X
  assert top == tpms[1] + tpms[3], "the readings do not stand under the tyres"
  assert module.hs.top_boxes == [(x, top, w, h)]


@pytest.mark.parametrize(("links_on", "device", "rows"), (
  (True, False, "links"),
  (False, True, "device"),
  (True, True, "both"),
  (False, False, None),
))
def test_system_card_height_follows_its_rows(hud_module, monkeypatch, links_on, device, rows):
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=1 if links_on else 0,
                             gps_fix=links_on, vertices=2 if links_on else 0, device=device)
  expected = {
    "links": module.SYS_LINK_H,
    "device": module.SYS_DEVICE_H,
    "both": module.SYS_LINK_H + module.SYS_DEVICE_H,
  }

  if rows is None:
    assert probe.texts == [] and probe.box is None
  else:
    assert probe.box[3] == expected[rows]


def test_system_card_text_stays_inside_the_card(hud_module, monkeypatch):
  """Worst case (100° and 100% with every badge lit) still fits the card's padding."""
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=1, gps_fix=True, vertices=2,
                             device=True, cpu_temp=100.0, memory_usage=100, disp_timer=32)

  x, _, w, _ = probe.box
  lo, hi = x + module.SYS_PAD - 1, x + module.SYS_W - module.SYS_PAD + 1
  assert probe.texts
  for item in probe.texts:
    assert lo <= item.left and item.right <= hi, (
      f"{item.text!r} spans {item.left:.0f}..{item.right:.0f}, outside {lo:.0f}..{hi:.0f}")

  values = [item for item in probe.texts if item.text in ("100°", "100%")]
  assert [item.text for item in values] == ["100°", "100%"]
  for i in range(len(values) - 1):
    left, right = values[i], values[i + 1]
    assert right.left - left.right >= module.SYS_MIN_GAP - 1, (
      f"{left.text!r} and {right.text!r} are {right.left - left.right:.1f} px apart")
  assert max(item.size for item in values) < module.SYS_VALUE_SIZE, "the worst case kept the full value size"


def test_normal_readings_keep_the_full_value_size(hud_module, monkeypatch):
  """Everyday readings have room to spare, so the shrinking path never touches them."""
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, device=True, cpu_temp=48.0, memory_usage=42)

  values = [item for item in probe.texts if item.text in ("48°", "42%")]
  assert [item.text for item in values] == ["48°", "42%"]
  assert [item.size for item in values] == [module.SYS_VALUE_SIZE] * 2


def test_system_card_shows_only_cpu_and_memory(hud_module, monkeypatch):
  """Disk and voltage are still measured, but the card draws neither, on any timer tick."""
  module, fake_ui_state = hud_module

  for disp_timer in (0, 32):
    probe = _system_card_probe(module, fake_ui_state, monkeypatch, device=True, cpu_temp=55.0, memory_usage=48,
                               disk_text="91%", volt_text="12.2V", disp_timer=disp_timer)
    drawn = [item.text for item in probe.texts]
    for gone in ("DISK", "VOLT", "91%", "12.2V"):
      assert gone not in drawn, f"{gone!r} is still drawn at disp_timer={disp_timer}"

    tags = [item.text for item in probe.texts if item.size == module.SYS_LABEL_SIZE]
    assert tags == ["CPU", "MEM"], f"tags drawn at disp_timer={disp_timer}: {tags}"


def test_hot_values_blink_red_and_links_keep_their_colour(hud_module, monkeypatch):
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=1, gps_fix=True, vertices=2,
                             device=True, cpu_temp=85.0, blink_timer=0)
  drawn = {item.text: item for item in probe.texts}

  assert drawn["85°"].color == module.hs.WARN_RED, "a hot CPU did not blink red"
  assert probe.dots == [module.NAV_BLUE, module.hs.LIVE_GREEN, module.hs.LIVE_GREEN]  # APM, GPS, ROUTE
  for label in ("APM", "GPS", "ROUTE", "CPU", "MEM"):
    assert drawn[label].color == module.hs.TEXT, f"{label} is not drawn bright"

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=2, gps_fix=True, vertices=2,
                             device=True, cpu_temp=85.0, blink_timer=0)
  drawn = {item.text: item for item in probe.texts}

  assert "APM" not in drawn, "the blue APM badge stayed up once APN took over"
  assert drawn["APN"].color == module.hs.TEXT and probe.dots[0] == module.hs.LIVE_GREEN


# ---- toll card: NAVER's TG icon, a named plaza, green only while auto turn control steers -------------


@pytest.mark.parametrize("atc_type, engaged", [
  ("none", False),
  ("straight", False),           # the car always sends a type; the old "not empty" test made every turn green
  ("straight prepare", False),
  ("turn right prepare", False),
  ("turn left canceled", False),
  ("atc right", True),
  ("fork left", True),
  ("", False),
  (None, False),
])
def test_atc_engaged_only_for_live_turn_control(hud_module, atc_type, engaged):
  """Green means auto turn control is steering this manoeuvre, not merely that atcType is set."""
  module, _ = hud_module

  assert module.hs.atc_engaged(atc_type) is engaged, atc_type


@pytest.mark.parametrize("main_text, label", [
  ("서울요금소", "서울요금소"),      # the plaza names itself
  (" 판교톨게이트 ", "판교톨게이트"),  # ...or says "toll gate": kept, trimmed
  ("강남대로 방면", "톨게이트"),      # a road name is not a plaza name
  ("", "톨게이트"),
])
def test_toll_label_prefers_the_plaza_name(hud_module, main_text, label):
  module, _ = hud_module

  assert module.HudRenderer._toll_label(main_text) == label


def toll_arrow_blits(module, monkeypatch, turn, color):
  """Draw one manoeuvre arrow and return (drawn, [(texture name, rgba)])."""
  blits = []
  monkeypatch.setattr(module.hs, "_texture", lambda name: SimpleNamespace(width=256, height=256, name=name))
  monkeypatch.setattr(module.hs, "_blit", lambda tex, x, y, w, h, tint: blits.append((tex.name, tint)))

  drawn = module.hs.maneuver_arrow(turn, 500.0, 400.0, 1.0, color)

  return drawn, [(name, (tint.r, tint.g, tint.b, tint.a)) for name, tint in blits]


def test_toll_icon_is_drawn_untinted(hud_module, monkeypatch):
  """The TG icon carries NAVER's own colours, so only its alpha may be changed; other arrows stay tinted."""
  module, _ = hud_module
  dimmed = module.hs.rgba(200, 200, 200, 120)

  drawn, blits = toll_arrow_blits(module, monkeypatch, module.hs.TURN_TOLL, dimmed)
  assert drawn is True
  assert blits == [("nav_toll", (255, 255, 255, 120))], "the toll icon was tinted"

  drawn, blits = toll_arrow_blits(module, monkeypatch, 1, dimmed)
  assert drawn is True
  assert blits == [("nav_turn_left", (200, 200, 200, 120))], "a turn arrow lost its tint"

  drawn, blits = toll_arrow_blits(module, monkeypatch, 99, dimmed)
  assert drawn is False and blits == [], "an unknown manoeuvre drew something"


def test_nav_toll_is_naver_tg_icon():
  """The asset is NAVER's TG pictogram: square RGBA with the logo's blue band across the top."""
  from PIL import Image
  import numpy as np

  asset = Path(__file__).parents[2] / "assets" / "images" / "nav" / "nav_toll.png"
  with Image.open(asset) as image:
    image.load()
    assert image.size == (256, 256)
    assert image.mode == "RGBA"
    band = np.asarray(image)[30:60, 100:157].reshape(-1, 4).mean(axis=0)

  r, g, b, a = (float(v) for v in band)
  assert a > 200, f"the top band is transparent (alpha {a:.1f})"
  assert b > r + 60, f"the top band is not blue (r {r:.1f}, b {b:.1f})"
