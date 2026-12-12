"""Per-candidate sign audit on synthetic camera views."""
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import crops, signs, tracker

GEOM = {"x0": 640, "y0": 240, "scale": 1}


def box(x, y, w, h, geom=GEOM):
  return tuple(origin + v * geom["scale"] for origin, v in zip(
    (geom["x0"], geom["y0"]) * 2, (x, y, x + w, y + h), strict=True))


def test_speed_sign_needs_detached_panel_and_never_masks_neighbour():
  image = np.zeros((320, 640, 3), np.uint8)
  for x in (120, 290):
    image[100:110, x:x + 17] = (238, 15, 15)
    image[102:108, x + 3:x + 12] = (255, 234, 201)
  sign = box(120, 100, 20, 10)
  assert signs.sign_pattern(image, sign, GEOM) is None
  image[101:107, 149:166] = (255, 198, 35)
  assert signs.sign_pattern(image, sign, GEOM) == "disc_panel"
  assert signs.sign_pattern(image, box(290, 100, 20, 10), GEOM) is None
  # One of a pair of real lamps can have an adjacent yellow panel. Its
  # companion may be outside the detector's track list on either side.
  for col in (80, 185):
    image[101:108, col:col + 7] = (240, 70, 40)
    assert signs.sign_pattern(image, sign, GEOM) is None
    image[101:108, col:col + 7] = 0
  assert signs.sign_pattern(image, sign, GEOM) == "disc_panel"
  image[101:107, 149:166] = 0
  image[96:98, 140:170] = (255, 198, 35)
  assert signs.sign_pattern(image, sign, GEOM) is None


@pytest.mark.parametrize(("height", "gap", "panel_h", "panel_w"), [(7, 6, 3, 8), (18, 18, 12, 36), (11, 18, 6, 21)])
def test_complete_panel_at_different_view_scales(height, gap, panel_h, panel_w):
  image = np.zeros((320, 640, 3), np.uint8)
  x, y, h = 220, 100, height
  candidate = box(x, y, 2 * h, h)
  image[y:y + h, x:x + 2 * h] = (235, 31, 44)
  image[y + h // 4:y + h - h // 4, x + h // 3:x + 2 * h - h // 3] = (255, 230, 201)
  side = x + 2 * h + gap
  top = y + (h - panel_h) // 2
  image[top:top + panel_h, side:side + panel_w] = (240, 180, 30)
  assert signs.sign_pattern(image, candidate, GEOM) == "disc_panel"
  # A partial panel and a companion red each independently disqualify it.
  assert signs.sign_pattern(image[:, :side + panel_w - 1], candidate, GEOM) is None
  image[y:y + h, x - 5 * h:x - 4 * h] = (235, 31, 44)
  assert signs.sign_pattern(image, candidate, GEOM) is None


@pytest.mark.parametrize("scale", [1, 2])
def test_display_bands_and_red_with_turn_arrow(scale):
  geom = dict(GEOM, scale=scale)
  image = np.zeros((320, 640, 3), np.uint8)
  patch = image[101:111, 120:156]
  candidate = box(120, 101, 36, 10, geom)
  patch[:, :23] = (155, 42, 50)
  patch[:, 23:] = (33, 152, 75)
  assert signs.sign_pattern(image, candidate, geom) == "text_band"
  patch[3:7, 3:7] = (200, 194, 180)  # dimmed white core in a red halo
  assert signs.sign_pattern(image, candidate, geom) is None
  patch[3:7, 3:7] = (255, 120, 50)
  assert signs.sign_pattern(image, candidate, geom) is None
  patch[:5] = (223, 18, 163)
  patch[5:] = (24, 163, 204)
  assert signs.sign_pattern(image, candidate, geom) == "led_rows"
  patch[:] = (235, 20, 60)
  image[101:111, 84:120] = (242, 42, 206)
  assert signs.sign_pattern(image, candidate, geom) == "led_strip"
  assert signs.sign_pattern(image, box(-5, 100, 36, 10, geom), geom) is None
  assert signs.sign_pattern(image, (0, float("nan"), 3, 10), geom) is None


def test_partial_preprocessing_matches_full_sign_audit():
  geom = crops.far_geometry(600.0, 1928, 1208, 2648.0)
  pre = crops.FramePreprocessor()
  pre.y_crop.fill(60)
  pre.uv_pairs[:] = (128, 128)
  pre.uv_pairs[50:55, 60:71] = (128, 188)
  pre.uv_pairs[50:55, 71:78] = (105, 80)
  candidate = crops.map_model_box_to_full((120, 100, 156, 110), geom)
  result = signs.sign_pattern(pre, candidate, vars(geom))
  assert pre._rgb_rows == (94, 116)
  assert result == "text_band"
  assert signs.sign_pattern(pre.model_input[0].transpose(1, 2, 0), candidate, vars(geom)) == result


def test_shadow_does_not_transfer_votes_or_touch_live_confirmation():
  a = signs.SignAudit()
  image = np.zeros((320, 640, 3), np.uint8)
  image[10:20, 120:143] = (150, 30, 20)
  image[10:20, 143:156] = (30, 150, 70)
  tracks = [tracker.Track(track_id=i, first_frame=0, last_frame=0, cls=0, score=0.9, view="far",
                          box=box(x, 10, 36, 10), focal_px=2648.0) for i, x in ((1, 120), (2, 220))]
  for t in (10.0, 10.2, 10.4):
    for tr in tracks:
      tr.votes.append((t, 0, 0.9))
    a.observe(image, GEOM, tracks, {tr.track_id: tr.box for tr in tracks}, True)
  assert [r["id"] for r in a.pending] == [1, 1, 1]
  assert a.pending[-1]["red"] and not a.pending[-1]["shadow_red"]
  assert all(tr.classifier_confirmed(10.4, True)[0] == 0 for tr in tracks)
  image.fill(0)
  tracks[0].votes.append((12.0, 0, 0.9))
  a.observe(image, GEOM, tracks, {1: tracks[0].box}, True)
  assert len(a.pending) == 3 and not a.hits
