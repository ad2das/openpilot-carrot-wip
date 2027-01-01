import pytest

from openpilot.selfdrive.ui.onroad import hud_renderer


def rgba(color):
  return (color.r, color.g, color.b, color.a)


@pytest.mark.parametrize("gap, levels", [(1, 4), (2, 4), (4, 4), (2, 3), (1, 2), (0, 4)])
@pytest.mark.parametrize("room", [90.0, 116.0, 400.0])
def test_gap_meter_lights_one_bar_per_gap_level_inside_its_room(monkeypatch, gap, levels, room):
  bars = []
  monkeypatch.setattr(hud_renderer.hs, "tile", lambda x, y, w, h, r, colors, edge: bars.append((x, y, w, h, rgba(colors[0]))))

  hud_renderer.HudRenderer._draw_gap_meter(260.0, 260.0 + room, 500.0, gap, levels)

  lit, dim = rgba(hud_renderer.hs.TEXT), rgba(hud_renderer.hs.GAP_OFF)
  assert [bar[4] for bar in bars] == [lit] * gap + [dim] * (levels - gap)
  assert all(y + h / 2 == 500.0 and h == hud_renderer.GAP_BAR_H and 12 <= w <= hud_renderer.GAP_BAR_W for _, y, w, h, _ in bars)
  assert bars[0][0] == 260 and bars[-1][0] + bars[-1][2] <= 260 + room + 1
  assert all(right[0] - left[0] - left[2] >= 8 for left, right in zip(bars, bars[1:], strict=False))
