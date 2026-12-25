"""The driving path as one ribbon of light: bright rims, clear middle, shaded per pixel in one draw call."""
import numpy as np
import pyray as rl

from openpilot.system.ui.lib.application import gui_app, GL_VERSION
from openpilot.system.ui.lib.shader_polygon import VERTEX_SHADER
from openpilot.common.swaglog import cloudlog

# The texture coordinate carries the screen x of both rims at this height. Measuring from them keeps the light even
# where a row is much wider than the next one; a value interpolated from rim to rim would ripple there.
FRAGMENT_SHADER = GL_VERSION + """
in vec2 fragTexCoord;
in vec4 fragColor;
out vec4 finalColor;

uniform vec4 nearColor;
uniform vec4 farColor;
uniform vec4 span;  // GL y of the near end, GL y of the far end, near fade length, far fade length

const float BODY = 0.14;
const float EDGE = 0.92;
const float FALLOFF = 3.6;

void main() {
  float across = (gl_FragCoord.x - fragTexCoord.x) / max(fragTexCoord.y - fragTexCoord.x, 1.0);
  float inset = min(across, 1.0 - across);
  float px = inset / max(length(vec2(dFdx(across), dFdy(across))), 1e-5);
  float y = gl_FragCoord.y;
  float ahead = clamp((y - span.x) / max(span.y - span.x, 1.0), 0.0, 1.0);
  float ends = smoothstep(0.0, span.z, y - span.x) * smoothstep(0.0, span.w, span.y - y);
  float body = mix(BODY, EDGE, pow(clamp(1.0 - 2.0 * inset, 0.0, 1.0), FALLOFF));
  float rim_px = mix(5.0, 2.0, ahead);
  float rim = 1.0 - smoothstep(rim_px - 1.0, rim_px + 0.5, px);
  vec4 color = mix(nearColor, farColor, ahead);
  finalColor = vec4(min(color.rgb + 0.12 * rim, 1.0), color.a * max(body, rim) * clamp(px + 0.5, 0.0, 1.0) * ends);
}
"""

SMOOTH = 3.0  # px drawn past each rim, for the shader to blend the outline
ROW_STEP = 8.0  # px between two drawn rows: closer ones cannot be told apart
NEAR_FADE, FAR_FADE = 170.0, 230.0  # px over which the ribbon comes up at our car and dissolves ahead
_RL_QUADS = 7


def thin_rows(left: np.ndarray, right: np.ndarray, y_far: float) -> list[int]:
  """Rows worth drawing, near to far: at least ROW_STEP apart, and none beyond the far end but the one that closes it."""
  mid = (left + right) / 2.0
  rows, last = [0], mid[0]
  for i in range(1, len(mid)):
    if i < len(mid) - 1 and abs(mid[i, 0] - last[0]) + abs(mid[i, 1] - last[1]) < ROW_STEP and mid[i, 1] > y_far:
      continue
    rows.append(i)
    last = mid[i]
    if mid[i, 1] <= y_far:
      break
  return rows


class PathRibbon:
  def __init__(self):
    self._shader = None
    self._usable = True
    self._locations: dict[str, int] = {}

  def _load(self) -> bool:
    if self._shader is not None or not self._usable:
      return self._usable
    shader = rl.load_shader_from_memory(VERTEX_SHADER, FRAGMENT_SHADER)
    self._locations = {name: rl.get_shader_location(shader, name) for name in ("nearColor", "farColor", "span")}
    # raylib hands back its default shader when ours does not compile: that one knows none of these names.
    self._usable = min(self._locations.values()) >= 0
    if self._usable:
      self._shader = shader
      rl.set_shader_value_matrix(shader, rl.get_shader_location(shader, "mvp"),
                                 rl.matrix_ortho(0, gui_app.width, gui_app.height, 0, -1, 1))
    else:
      cloudlog.error("path ribbon shader failed to load")
    return self._usable

  def _set(self, name: str, values) -> None:
    rl.set_shader_value(self._shader, self._locations[name], rl.ffi.new("float[4]", values), rl.ShaderUniformDataType.SHADER_UNIFORM_VEC4)

  def draw(self, left: np.ndarray, right: np.ndarray, rgb, strength: float, y_near: float, y_far: float) -> bool:
    """Draw between two rims (near to far, screen px), fading in from y_near and out at y_far. False: no shader."""
    if not self._load():
      return False
    height = float(gui_app.height)
    length = y_near - y_far
    near = [c / 255.0 for c in rgb]
    self._set("nearColor", [*near, strength])
    self._set("farColor", [*(c + (1.0 - c) * 0.2 for c in near), strength])
    self._set("span", [height - y_near, height - y_far, min(NEAR_FADE, length * 0.36), min(FAR_FADE, length * 0.45)])

    rows = thin_rows(left, right, y_far)
    lefts, rights = left[rows].tolist(), right[rows].tolist()
    rims, vertex = rl.rl_tex_coord2f, rl.rl_vertex2f
    rl.begin_shader_mode(self._shader)
    rl.rl_begin(_RL_QUADS)
    rl.rl_color4ub(255, 255, 255, 255)
    for i in range(len(rows) - 1):
      (lx, ly), (rx, ry), (lx2, ly2), (rx2, ry2) = lefts[i], rights[i], lefts[i + 1], rights[i + 1]
      rims(lx, rx)
      vertex(lx - SMOOTH, ly)
      vertex(rx + SMOOTH, ry)
      rims(lx2, rx2)
      vertex(rx2 + SMOOTH, ry2)
      vertex(lx2 - SMOOTH, ly2)
    rl.rl_end()
    rl.end_shader_mode()
    return True
