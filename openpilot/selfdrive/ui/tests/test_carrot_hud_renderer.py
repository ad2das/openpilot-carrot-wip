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
  module.real_shades = SimpleNamespace(corner_shade=module.hs.corner_shade, top_shade=module.hs.top_shade)
  for name in ("scrim", "corner_shade", "top_shade"):
    monkeypatch.setattr(module.hs, name, lambda *args, **kwargs: None)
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


def _drive_row(module, monkeypatch, *, speed=40.0, cruise="100", limit=80, chip=None, gear="D", mode="일반",
               gap=3, renderer=None):
  """Draw the drive block once with figures about as wide as the real ones and return where everything landed."""
  hs, calls = module.hs, []
  seen = SimpleNamespace(texts={}, signs=[], tiles=[], shades=[], calls=calls)

  def width(text, size, weight=None, spacing=0.0):
    return sum(size * (0.36 if c == "1" else 0.5 if c.isdigit() else 0.72) + spacing for c in text)

  def draw(text, x, y, size, color, weight=None, align=0.0, shadow=False, spacing=0.0):
    w = width(text, size, weight, spacing)
    calls.append(text)
    seen.texts[text] = SimpleNamespace(x=x, right=x + w, y=y, size=size, color=color)
    return w

  def read(name, value):
    return lambda *args: (calls.append(name), value)[1]

  if renderer is None:
    renderer = object.__new__(module.HudRenderer)
    renderer._debug_speed_panel = False
    renderer._wide_speed = False
    renderer._cruise_gap_levels = module.GAP_LEVELS_MAX
  renderer.speed = speed
  renderer._type = SimpleNamespace(width=width, draw=draw, draw_mid=draw)
  for name, value in (("_cruise_text", cruise), ("_update_cruise_speed_animation", None), ("_limit_shown", limit),
                      ("_override_chip", chip), ("_get_gear_text", gear), ("_get_cruise_gap", gap),
                      ("_get_driving_mode_text_and_color", (mode, hs.TEXT))):
    monkeypatch.setattr(renderer, name, read(name, value), raising=False)
  monkeypatch.setattr(hs, "regulatory_sign", lambda cx, cy, value, type_, radius: (
    calls.append("sign"), seen.signs.append(SimpleNamespace(x=cx, y=cy, value=value, r=radius))))
  monkeypatch.setattr(hs, "tile", lambda x, y, w, h, r, colors, edge=72: seen.tiles.append((x, y, w, h, colors[0])))
  monkeypatch.setattr(hs, "corner_shade", lambda *args, **kwargs: (calls.append("shade"), seen.shades.append(args)))
  hs.panels.clear()
  hs.zones.clear()
  renderer._draw_drive_card(module.rl.Rectangle(30, 30, 2100, 1020))
  seen.box, = hs.panels
  assert hs.zones["drive"] == seen.box
  hs.panels.clear()
  hs.zones.clear()
  seen.bars = [tile for tile in seen.tiles if tile[3] == module.GAP_BAR_H]
  seen.renderer = renderer
  return seen


DRIVE_X = 30 + 44


def test_drive_block_reads_the_limit_once_and_draws_on_its_shade(hud_module, monkeypatch):
  module, _ = hud_module
  row = _drive_row(module, monkeypatch, limit=0, chip=("커브", "64", module.hs.PROMPT_AMBER))

  assert row.calls.count("_limit_shown") == 1
  assert row.calls[0] == "shade" and row.shades == [(30, 1050, module.CORNER_W, module.CORNER_H, module.CORNER_ALPHA)]
  assert list(row.texts) == ["40", "100", "D", "일반", "커브", "64"]  # no captions, no units
  assert row.signs == []  # no limit known


@pytest.mark.parametrize("speed", [5, 47, 88, 99, 100, 123, 188])
@pytest.mark.parametrize("cruise", ["30", "88", "100", "180", "--"])
@pytest.mark.parametrize("limit", [30, 100])
def test_speed_set_speed_and_sign_stand_on_one_line_off_the_path(hud_module, monkeypatch, speed, cruise, limit):
  module, _ = hud_module
  row = _drive_row(module, monkeypatch, speed=speed, cruise=cruise, limit=limit)
  own, sign = row.texts[str(speed)] if str(speed) != cruise else None, row.signs[0]

  if own is not None:
    assert sign.y + sign.r == pytest.approx(own.y)  # same line
    assert 2 * sign.r == pytest.approx(own.size * module.hs.INTER_CAP)  # as tall as the speed
  if cruise == "--":
    dash, = [tile for tile in row.tiles if tile not in row.bars]
    left, right = dash[0], dash[0] + dash[2]
  else:
    left, right = row.texts[cruise].x, row.texts[cruise].right
  assert own is None or own.right + 8 < left
  assert right + 8 < sign.x - sign.r
  assert sign.x + sign.r <= DRIVE_X + module.ROW_W + 1
  x, y, w, h = row.box  # labels of other cars keep off all of it
  assert x <= DRIVE_X and y <= sign.y - sign.r and x + w >= sign.x + sign.r and y + h == 1050 - module.FOOT_Y


def test_set_speed_and_sign_stand_still_while_the_speed_counts(hud_module, monkeypatch):
  module, _ = hud_module

  def places(speeds):
    rows = [_drive_row(module, monkeypatch, speed=speed, cruise="90") for speed in speeds if speed != 90]
    return {(row.texts["90"].x, row.signs[0].x, row.signs[0].r) for row in rows}

  assert len(places(range(0, 100, 7))) == 1
  assert len(places(range(100, 200, 11))) == 1


def test_cruising_around_100_does_not_move_the_line_to_and_fro(hud_module, monkeypatch):
  module, _ = hud_module
  renderer, wide = None, []
  for speed in (98, 99.4, 99.6, 99, 100, 97, 95, 94, 99, 94, 100):
    renderer = _drive_row(module, monkeypatch, speed=speed, cruise="90", renderer=renderer).renderer
    wide.append(renderer._wide_speed)
  assert wide == [False, False, True, True, True, True, True, False, False, False, True]


def test_set_speed_is_green_while_driving_and_a_dash_while_not(hud_module, monkeypatch):
  module, _ = hud_module
  on = _drive_row(module, monkeypatch, cruise="100")
  off = _drive_row(module, monkeypatch, cruise="--")

  figure = on.texts["100"]
  assert figure.color is module.hs.SET_GREEN and len(on.tiles) == len(on.bars)
  # The popup of a new set speed settles exactly on it.
  assert on.renderer._set_anchor == (pytest.approx((figure.x + figure.right) / 2), figure.y, pytest.approx(figure.size))
  dash, = [tile for tile in off.tiles if tile not in off.bars]
  assert dash[4] is module.hs.SET_OFF and "--" not in off.texts


@pytest.mark.parametrize("letters", range(13))
@pytest.mark.parametrize("speed", [40, 120])
def test_reason_for_another_speed_stands_under_the_set_speed(hud_module, monkeypatch, letters, speed):
  module, _ = hud_module
  row = _drive_row(module, monkeypatch, speed=speed, chip=("x" * letters, "55", module.hs.PROMPT_AMBER))
  value, label, figure = row.texts["55"], row.texts.get("x" * letters), row.texts["100"]

  first = label or value
  assert abs(first.x - figure.x) < 8 and value.y - value.size * module.hs.INTER_CAP > figure.y
  assert value.right <= DRIVE_X + module.ROW_W
  assert value.color is module.hs.PROMPT_AMBER
  if label is not None:
    assert label.right <= value.x and label.color is module.hs.PROMPT_AMBER
  else:
    assert letters == 0 or letters > 8  # only a label that does not fit is left out, never the speed
  assert row.box[0] + row.box[2] >= value.right


@pytest.mark.parametrize("gear", ["D", "R", "P", "N"])
def test_only_the_engaged_gear_is_shown(hud_module, monkeypatch, gear):
  module, _ = hud_module
  row = _drive_row(module, monkeypatch, gear=gear)
  assert [text for text in row.texts if text in "PRND"] == [gear] and row.texts[gear].color is module.hs.TEXT


@pytest.mark.parametrize("speed, limit", [(47.0, 50), (78.0, 50), (132.0, 100), (60.0, 0)])
def test_speed_stays_white_whatever_the_limit(hud_module, monkeypatch, speed, limit):
  module, _ = hud_module
  row = _drive_row(module, monkeypatch, speed=speed, limit=limit)
  assert row.texts[str(round(speed))].color is module.hs.TEXT


@pytest.mark.parametrize("name", ["corner", "top"])
def test_shades_are_even_behind_the_type_and_end_before_their_edges(hud_module, monkeypatch, name):
  """On a white road a shade that is cut off shows as a line, and a thin one leaves the figures unreadable."""
  module, _ = hud_module
  hs, rl, ffi = module.hs, module.hs.rl, cffi.FFI()
  held, drawn = {}, []

  def gen(w, h, color):
    held["data"], held["size"] = ffi.new("unsigned char[]", w * h * 4), (h, w)
    return SimpleNamespace(data=held["data"])

  for key, value in (("gen_image_color", gen), ("unload_image", lambda image: None), ("ffi", ffi),
                     ("load_texture_from_image", lambda image: SimpleNamespace(width=held["size"][1], height=held["size"][0])),
                     ("set_texture_filter", lambda *args: None), ("set_texture_wrap", lambda *args: None),
                     ("TextureFilter", SimpleNamespace(TEXTURE_FILTER_BILINEAR=1)),
                     ("TextureWrap", SimpleNamespace(TEXTURE_WRAP_CLAMP=1)),
                     ("draw_texture_pro", lambda tex, source, dest, *args: drawn.append((source, dest)))):
    monkeypatch.setattr(rl, key, value, raising=False)
  monkeypatch.setattr(hs, "_corner_tex", None)
  hs._corner_texture()
  h, w = held["size"]
  alpha = np.frombuffer(ffi.buffer(held["data"], w * h * 4), np.uint8).reshape(h, w, 4)[..., 3] / 255.0

  if name == "top":
    module.real_shades.top_shade(30, 30, 2100, module.TOP_SHADE_H, 165)
    source, dest = drawn[-1]
    assert source.height < 0 and source.width == 1 and (dest.x, dest.y, dest.width) == (30, 30, 2100)
    column = alpha[::-1, 0]  # upside down: dark along the top
    assert column[:int(h * (module.M_TOP + module.CLOCK_H) / module.TOP_SHADE_H)].min() > 0.75 and column[-1] == 0
    return
  assert alpha[0].max() == 0 and alpha[:, -1].max() == 0
  steps = max(np.abs(np.diff(alpha, axis=0)).max(), np.abs(np.diff(alpha, axis=1)).max())
  assert steps < 0.03  # no visible line anywhere
  set_right = (module.M_X + module.ROW_W - module.SPEED_CAP) / module.CORNER_W
  figures = (module.FOOT_Y + module.FOOT_CAP + module.ROW_GAP + module.SET_CAP) / module.CORNER_H
  assert alpha[int(h * (1 - figures)):, :int(w * set_right)].min() > 0.7


@pytest.mark.parametrize("right, top", [(False, False), (True, False), (True, True)])
def test_corner_shade_lies_in_its_corner(hud_module, monkeypatch, right, top):
  module, _ = hud_module
  drawn = []
  monkeypatch.setattr(module.hs, "_corner_texture", lambda: SimpleNamespace(width=160, height=160))
  monkeypatch.setattr(module.hs.rl, "draw_texture_pro", lambda tex, source, dest, *args: drawn.append((source, dest)))
  module.real_shades.corner_shade(2130 if right else 30, 30 if top else 1050, 900, 500, 200, right=right, top=top)
  source, dest = drawn[-1]
  assert (source.width < 0, source.height < 0) == (right, top)  # mirrored, so its dark end is in the corner
  assert (dest.x, dest.y) == (1230 if right else 30, 30 if top else 550) and (dest.width, dest.height) == (900, 500)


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
  for name in ("scrim", "corner_shade"):
    monkeypatch.setattr(module.hs, name, lambda *args, **kwargs: shades.append(args))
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
  monkeypatch.setattr(module.hs, "top_shade", lambda *args: shades.append(args))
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
  return {"x_turn_info": turn, "x_dist_to_turn": dist, "x_turn_info_next": nxt, "x_dist_to_turn_next": nxt_dist,
          "tbt_main_text": ""}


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
  renderer._guide_turn, renderer._guide_name = None, ""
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
  monkeypatch.setattr(module.hs, "corner_shade", lambda *args, **kwargs: None)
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


def _system_card_probe(module, fake_ui_state, monkeypatch, *, active_carrot=0, gps_fix=False, vertices=0,
                       device=True, cpu_temp=55.0, memory_usage=48, disk_text="91%", volt_text="12.2V",
                       disp_timer=0, blink_timer=0, zones=None, rect=None):
  """Draw the right-column system card once and return its box and text runs.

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

  renderer._draw_system_card(rect if rect is not None else module.rl.Rectangle(10, 50, 1000, 750))
  return SimpleNamespace(box=module.hs.zones.get("status"), texts=texts, renderer=renderer)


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


@pytest.mark.parametrize("device", [False, True])
def test_system_card_height_follows_its_rows(hud_module, monkeypatch, device):
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, device=device)

  assert probe.box[3] == module.SYS_LINK_H + (module.SYS_DEVICE_H if device else 0) == probe.renderer._system_height()


def test_system_card_text_stays_inside_the_card(hud_module, monkeypatch):
  """Worst case (100° and 100% with every badge lit) still fits the card's padding."""
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=1, gps_fix=True, vertices=2,
                             device=True, cpu_temp=100.0, memory_usage=100, disp_timer=32)

  x, _, w, _ = probe.box
  lo, hi = x + module.SYS_PAD - 1, x + module.SYS_W - module.TRIP_COL_PAD + 1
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


def test_three_wide_link_words_stay_inside_the_column(hud_module, monkeypatch):
  """Words too wide for the usual gap move together instead of running out on to the road."""
  module, fake_ui_state = hud_module
  monkeypatch.setattr(module, "SYS_LINK_SIZE", 56)
  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=1, gps_fix=True, vertices=2, device=False)

  words = probe.texts
  assert [text.text for text in words] == ["APM", "GPS", "ROUTE"]
  assert words[0].left >= probe.box[0]
  assert words[-1].right == pytest.approx(probe.box[0] + probe.box[2] - module.TRIP_COL_PAD)
  assert all(left.right < right.left for left, right in zip(words, words[1:], strict=False))


def test_hot_values_blink_red_and_links_stay_white(hud_module, monkeypatch):
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=1, gps_fix=True, vertices=2,
                             device=True, cpu_temp=85.0, blink_timer=0)
  drawn = {item.text: item for item in probe.texts}

  assert drawn["85°"].color == module.hs.WARN_RED, "a hot CPU did not blink red"
  for label in ("APM", "GPS", "ROUTE", "CPU", "MEM"):
    assert drawn[label].color == module.hs.TEXT, f"{label} is not drawn bright"


@pytest.mark.parametrize("active_carrot, gps_fix, vertices, words", [
  (0, False, 0, {"APN": False, "GPS": False}),
  (1, True, 0, {"APM": True, "GPS": True}),
  (2, False, 0, {"APN": True, "GPS": False}),
  (2, True, 2, {"APN": True, "GPS": True, "ROUTE": True}),
])
def test_link_words_are_lit_when_connected_and_faint_when_not(hud_module, monkeypatch, active_carrot, gps_fix, vertices, words):
  """APN and GPS always stand there, so a lost one is seen; they end on the right edge of the rows below and never touch."""
  module, fake_ui_state = hud_module

  probe = _system_card_probe(module, fake_ui_state, monkeypatch, active_carrot=active_carrot, gps_fix=gps_fix,
                             vertices=vertices, device=False)

  assert [item.text for item in probe.texts] == list(words)
  for item in probe.texts:
    assert item.color == (module.hs.TEXT if words[item.text] else module.hs.LINK_OFF), item.text
    assert item.size >= 40
  x, _, w, _ = probe.box
  assert probe.texts[-1].right == pytest.approx(x + w - module.TRIP_COL_PAD)
  for left, right in zip(probe.texts, probe.texts[1:], strict=False):
    assert 20 <= right.left - left.right <= module.SYS_LINK_GAP


# ---- guidance (top left): the next one or two things, nearest first -----------------------------------


def _guide(module, fake_ui_state, monkeypatch, *, turn=0, dist=0, after=0, after_dist=0, name="", atc="", cam=0, cam_type=1,
           cam_dist=0, cam_name="", route=True, renderer=None, now=100.0, metric=True):
  """Draw the guidance once with figures about as wide as the real ones and return where everything landed."""
  hs = module.hs
  fake_ui_state.is_metric = metric
  fake_ui_state.sm = {"carrotMan": SimpleNamespace(xSpdLimit=cam, xSpdType=cam_type, nRoadLimitSpeed=90)}
  seen = SimpleNamespace(texts=[], icons=[], signs=[], shades=[])

  def width(text, size, weight=None, spacing=0.0):
    return sum(size * (0.36 if c == "1" else 0.5 if c.isdigit() else 0.72) + spacing for c in text)

  def draw(text, x, y, size, color, weight=None, align=0.0, shadow=False, spacing=0.0):
    w = width(text, size, weight, spacing)
    if text:
      seen.texts.append(SimpleNamespace(text=text, x=x, right=x + w, y=y, size=size, color=color))
    return w

  def ellipsize(text, size, max_width, weight=None):
    while width(text, size) > max_width:
      text = text[:-2] + "…"
    return text

  if renderer is None:
    renderer = object.__new__(module.HudRenderer)
    renderer._guide_turn = renderer._camera_dist_held = None
    renderer._guide_name = ""
  renderer._type = SimpleNamespace(width=width, draw=draw, draw_mid=draw, ellipsize=ellipsize)
  monkeypatch.setattr(module.time, "monotonic", lambda: now)
  monkeypatch.setattr(hs, "corner_shade", lambda *args, **kwargs: seen.shades.append((args, kwargs)))
  monkeypatch.setattr(hs, "regulatory_sign", lambda cx, cy, value, type_, radius: seen.signs.append((value, cx, cy, radius)))
  monkeypatch.setattr(hs, "maneuver_arrow", lambda icon, cx, cy, k, color: (
    seen.icons.append((icon, cx, cy, 140 * k, color)), icon in hs.MANEUVER_ICONS)[1])
  hs.zones.clear()
  hs.top_boxes.clear()
  renderer._draw_guidance_card(module.rl.Rectangle(30, 30, 2100, 1020), {
    "x_turn_info": turn, "x_dist_to_turn": dist, "x_turn_info_next": after, "x_dist_to_turn_next": after_dist,
    "x_spd_dist": cam_dist, "n_go_pos_dist": 9000 if route else 0, "n_go_pos_time": 900 if route else 0,
    "atc_type": atc, "sdi_descr": cam_name, "tbt_main_text": name})
  seen.words = [item.text for item in seen.texts]
  seen.box = hs.zones.get("guide")
  assert hs.top_boxes == ([seen.box] if seen.box else [])
  seen.renderer = renderer
  return seen


def test_guidance_stands_in_two_columns_on_one_shade(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  seen = _guide(module, fake_ui_state, monkeypatch, turn=2, dist=61, after=1, after_dist=200, name="강남대로55길")

  assert seen.words == ["70", "m", "강남대로55길", "140", "m"]
  (big, cx, cy, size, _), (small, cx2, cy2, size2, _) = seen.icons
  assert (big, small) == (2, 1) and cx == cx2 and cy < cy2 and size > 1.9 * size2
  figure, unit, name, after, after_unit = seen.texts
  assert figure.size > 1.7 * after.size and abs(figure.x - after.x) <= 4 and abs(figure.x - name.x) <= 6
  assert figure.y == unit.y < name.y < after.y == after_unit.y
  x, y, w, h = seen.box
  assert (x, y) == (30 + module.M_X, 30 + module.M_TOP)
  assert name.y - 0.8 * name.size > figure.y + 10 and after.y - after.size * module.hs.INTER_CAP > name.y + 20  # rows apart
  assert max(item.right for item in seen.texts) <= x + w + 1 and after.y < y + h
  assert cx + size / 2 * 0.75 < figure.x  # arrows fill 0.72 of the icon square
  assert min(item.size for item in seen.texts) >= 40
  ((sx, sy, sw, sh, alpha), flags), = seen.shades
  assert (sx, sy) == (30, 30) and sw > x + w and sh > 1.5 * h and alpha > 150 and flags == {"top": True}


@pytest.mark.parametrize("cam_dist, rows, signs", [
  (196, [("196", "신호과속"), ("350", "")], [("50", "big")]),   # the camera comes first, the turn stays on screen
  (420, [("350", "판교역 방면"), ("420", "")], [("50", "small")]),
])
def test_camera_and_turn_are_both_shown_nearest_first(hud_module, monkeypatch, cam_dist, rows, signs):
  module, fake_ui_state = hud_module
  seen = _guide(module, fake_ui_state, monkeypatch, turn=2, dist=350, name="판교역 방면 우회전", cam=50, cam_dist=cam_dist,
                cam_name="신호과속", atc="turn right")

  first, second = rows
  assert seen.words == [first[0], "m", first[1], second[0], "m"]
  (limit, cx, cy, radius), = seen.signs
  assert limit == signs[0][0] and radius == (module.GUIDE_SIGN_R if signs[0][1] == "big" else module.AFTER_SIGN_R)
  (icon, ix, iy, _, color), = seen.icons
  assert icon == 2 and ix == cx and (cy < iy) == (signs[0][1] == "big")
  assert color == module.hs.LIVE_GREEN  # the turn keeps its colour on either row


def test_only_the_two_nearest_things_are_shown(hud_module, monkeypatch):
  module, fake_ui_state = hud_module

  def show(cam_dist):
    return _guide(module, fake_ui_state, monkeypatch, turn=1, dist=200, after=2, after_dist=500, cam=80, cam_dist=cam_dist)

  assert [icon[0] for icon in show(300).icons] == [1] and show(300).words[-2:] == ["300", "m"]
  far = show(900)
  assert [icon[0] for icon in far.icons] == [1, 2] and far.signs == [] and far.words[-2:] == ["300", "m"]  # the gap between the turns


@pytest.mark.parametrize("atc, green", [("turn left", True), ("turn left prepare", False), ("none", False)])
def test_turn_is_green_only_while_auto_turn_control_steers_it(hud_module, monkeypatch, atc, green):
  module, fake_ui_state = hud_module
  seen = _guide(module, fake_ui_state, monkeypatch, turn=1, dist=180, after=2, after_dist=300, atc=atc)

  assert [icon[4] for icon in seen.icons] == [module.hs.LIVE_GREEN if green else module.hs.TEXT, module.hs.TEXT]
  assert all(item.color == module.hs.TEXT for item in seen.texts)


def test_distance_stands_on_the_icon_when_there_is_no_name(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  seen = _guide(module, fake_ui_state, monkeypatch, turn=7, dist=640)

  figure, _unit = seen.texts
  assert figure.y - figure.size * module.hs.INTER_CAP / 2 == pytest.approx(seen.icons[0][2])


def test_long_name_is_cut_and_leaves_the_clock_its_place(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  seen = _guide(module, fake_ui_state, monkeypatch, turn=4, dist=1200, name="서울세종고속도로 구리포천 방향 안성분기점")

  assert seen.words[2].endswith("…")
  x, _, w, _ = seen.box
  assert seen.texts[2].right <= x + w + 1 and x + w < 860


def test_name_stays_through_a_dropout_and_never_names_the_wrong_turn(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  first = _guide(module, fake_ui_state, monkeypatch, turn=2, dist=40, after=1, after_dist=200, name="강남대로55길")
  renderer = first.renderer

  held = _guide(module, fake_ui_state, monkeypatch, renderer=renderer, now=101.0)
  assert held.words == first.words

  # Past the turn: its successor comes up before the navigator has sent the successor's own text.
  passed = _guide(module, fake_ui_state, monkeypatch, turn=2, dist=0, after=1, after_dist=150, name="강남대로55길", renderer=renderer, now=101.1)
  assert passed.icons[0][0] == 1 and passed.words == ["150", "m"]
  assert _guide(module, fake_ui_state, monkeypatch, renderer=renderer, now=104.0).box is None


def test_guidance_is_empty_without_route_or_camera(hud_module, monkeypatch):
  module, fake_ui_state = hud_module

  assert _guide(module, fake_ui_state, monkeypatch, turn=2, dist=100, route=False).box is None
  assert _guide(module, fake_ui_state, monkeypatch, cam=80, cam_type=22, cam_dist=100).box is None  # a speed bump is no camera
  camera = _guide(module, fake_ui_state, monkeypatch, cam=100, cam_dist=420, route=False)
  assert camera.words == ["420", "m", "과속 단속"] and camera.signs[0][0] == "100"
  miles = _guide(module, fake_ui_state, monkeypatch, cam=100, cam_dist=420, route=False, metric=False)
  assert miles.signs[0][0] == "62" and miles.words[1] == "ft"


@pytest.mark.parametrize("turn, text, name", [
  (1, "역삼역 방면 좌회전", "역삼역 방면"),          # the icon shows the action
  (3, "부산 방면 오른쪽 고속도로 진입", "부산 방면"),
  (2, " 강남대로55길 ", "강남대로55길"),
  (1, "구룡터널 진입", "구룡터널 진입"),
  (1, "", ""),
  (6, "서울요금소", "서울요금소"),                 # the plaza names itself
  (6, " 판교톨게이트 1,200원", "판교톨게이트 1,200원"),
  (6, "강남대로 방면", "톨게이트"),                # a road name is not a plaza name
  (6, "", "톨게이트"),
])
def test_turn_name_drops_what_the_icon_shows(hud_module, turn, text, name):
  module, _ = hud_module

  assert module.HudRenderer._turn_name(turn, text) == name


def test_egpu_state_is_one_word_without_a_capsule(hud_module, monkeypatch):
  module, fake_ui_state = hud_module
  state = {"usbgpu_present": True, "usbgpu_active": True, "usbgpu_compiled": True, "usbgpu_loading": False, "usbgpu_startup_failed": False,
           "usbgpu_compile_pending": False, "usbgpu_delivery_badge": None, "jetlink_badge": None}
  for name, value in state.items():
    setattr(fake_ui_state, name, value)
  words = []
  renderer = object.__new__(module.HudRenderer)
  renderer._type = SimpleNamespace(width=lambda text, size, *args: 0.6 * size * len(text),
                                   draw_mid=lambda text, x, mid, size, color, *args, **kwargs: words.append((text, x + 0.6 * size * len(text), size)))
  for shape in ("chip", "dot", "tile"):
    monkeypatch.setattr(module.hs, shape, lambda *args, **kwargs: pytest.fail("a shape behind the word"))
  module.hs.zones.clear()
  module.hs.top_boxes.clear()
  renderer._draw_egpu_badge(module.rl.Rectangle(30, 30, 2100, 1020))

  (text, right, size), = words
  assert text == "eGPU" and size >= 40 and right == pytest.approx(30 + 2100 - module.M_X - module.TRIP_COL_PAD)
  assert module.hs.zones["egpu"] == module.hs.top_boxes[0]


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

  drawn, blits = toll_arrow_blits(module, monkeypatch, 8, dimmed)
  assert blits == [("nav_destination", (255, 255, 255, 120))], "the red TO pin was tinted"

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
