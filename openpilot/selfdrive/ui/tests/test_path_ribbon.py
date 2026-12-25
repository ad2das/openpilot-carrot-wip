from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.ui.onroad import path_ribbon


def rims(ys, width=100.0):
  ys = np.asarray(ys, dtype=np.float32)
  left = np.column_stack((np.full_like(ys, 500.0), ys))
  return left, left + np.array([width, 0.0], dtype=np.float32)


def test_rows_too_close_to_tell_apart_are_skipped():
  left, right = rims([1000.0, 900.0, 895.0, 890.0, 500.0, 498.0, 497.0])
  # 895 is too close to 900; 890 is 10 px on; the last row always closes the ribbon.
  assert path_ribbon.thin_rows(left, right, 0.0) == [0, 1, 3, 4, 6]


def test_nothing_is_drawn_beyond_the_far_end():
  left, right = rims([1000.0, 900.0, 700.0, 600.0, 400.0])
  assert path_ribbon.thin_rows(left, right, 650.0) == [0, 1, 2, 3]


class FakeRaylib:
  ShaderUniformDataType = SimpleNamespace(SHADER_UNIFORM_VEC4=3)
  ffi = SimpleNamespace(new=lambda _type, values: [float(v) for v in values])

  def __init__(self, compiles=True):
    self.compiles, self.uniforms, self.vertices, self.loads = compiles, {}, [], 0

  def load_shader_from_memory(self, *_sources):
    self.loads += 1
    return "shader"

  def get_shader_location(self, _shader, name):
    return ("nearColor", "farColor", "span", "mvp").index(name) if self.compiles else -1

  def set_shader_value(self, _shader, location, values, _kind):
    self.uniforms[("nearColor", "farColor", "span", "mvp")[location]] = values

  def rl_tex_coord2f(self, *rims_x):
    self.rims_x = rims_x

  def rl_vertex2f(self, x, y):
    self.vertices.append((x, y, self.rims_x))

  def __getattr__(self, name):
    return lambda *_args: None


@pytest.fixture
def screen(monkeypatch):
  monkeypatch.setattr(path_ribbon, "gui_app", SimpleNamespace(width=2160, height=1080))
  monkeypatch.setattr(path_ribbon, "cloudlog", SimpleNamespace(error=lambda *_args: None))

  def use(**kwargs):
    fake = FakeRaylib(**kwargs)
    monkeypatch.setattr(path_ribbon, "rl", fake)
    return fake
  return use


def test_every_corner_carries_the_rims_of_its_own_row(screen):
  fake = screen()
  left, right = rims([1000.0, 800.0, 600.0])
  assert path_ribbon.PathRibbon().draw(left, right, (0, 255, 0), 0.5, 1050.0, 550.0)
  assert len(fake.vertices) == 8  # two quads
  for x, _, (rim_left, rim_right) in fake.vertices:
    assert (rim_left, rim_right) == (500.0, 600.0)
    assert x in (rim_left - path_ribbon.SMOOTH, rim_right + path_ribbon.SMOOTH)
  # Counter-clockwise on a screen whose y runs down, the way raylib does not cull.
  (ax, ay, _), (bx, by, _), (cx, cy, _) = fake.vertices[:3]
  assert (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0


def test_fades_never_overlap_on_a_short_ribbon(screen):
  for near, far in ((1050.0, 250.0), (1050.0, 900.0)):
    fake = screen()
    left, right = rims([1050.0, 950.0, 200.0])
    path_ribbon.PathRibbon().draw(left, right, (0, 255, 0), 1.0, near, far)
    gl_near, gl_far, near_fade, far_fade = fake.uniforms["span"]
    assert (gl_near, gl_far) == (1080.0 - near, 1080.0 - far)
    assert 0 < near_fade <= path_ribbon.NEAR_FADE and 0 < far_fade <= path_ribbon.FAR_FADE
    assert near_fade + far_fade < near - far


def test_a_shader_that_does_not_compile_is_reported_once_and_never_used(screen):
  fake = screen(compiles=False)
  ribbon = path_ribbon.PathRibbon()
  left, right = rims([1000.0, 800.0, 600.0])
  assert not ribbon.draw(left, right, (0, 255, 0), 1.0, 1050.0, 550.0)
  assert not ribbon.draw(left, right, (0, 255, 0), 1.0, 1050.0, 550.0)
  assert fake.loads == 1 and not fake.vertices
