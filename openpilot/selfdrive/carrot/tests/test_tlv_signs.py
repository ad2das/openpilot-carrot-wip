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


@pytest.mark.parametrize("scale", [1, 2])
def test_red_rim_and_digit_texture_with_a_real_lamp_on_the_same_gantry(scale):
  geom = dict(GEOM, scale=scale)
  image = np.zeros((320, 640, 3), np.uint8)
  sign = box(120, 100, 24, 12, geom)
  lamp = box(167, 100, 24, 12, geom)
  for x in (130, 178):
    y, xx = np.ogrid[:320, :640]
    image[(y - 106)**2 + (xx - x)**2 < 9**2] = (242, 16, 22)
  image[102:110, 125:135] = (185, 176, 187)
  image[103:109, 127:133:2] = (132, 128, 125)
  image[102:110, 174:182] = (255, 255, 245)
  assert signs.sign_pattern(image, sign, geom) == "outlined_disc"
  for factor in (1., .87, .72):
    assert signs.sign_pattern((image * factor).astype(np.uint8), lamp, geom) is None
  # If the outer contour is cut or open, the centre alone is inconclusive.
  assert signs.sign_pattern(image[100:], box(120, 0, 24, 12, geom), geom) is None
  image[96:103, 127:134] = 0
  assert signs.sign_pattern(image, sign, geom) is None


def test_stacked_lettering_requires_distinct_green_and_vertical_overlap():
  image = np.zeros((320, 640, 3), np.uint8)
  candidate = box(120, 100, 26, 12)
  area = image[100:112, 120:146]
  area[:5] = (222, 30, 12)
  area[5:8] = (244, 164, 25)
  area[8:] = (34, 206, 42)
  assert signs.sign_pattern(image, candidate, GEOM) == "stacked_text"
  area[8:] = (55, 203, 186)  # cyan arrow below red glare
  assert signs.sign_pattern(image, candidate, GEOM) is None
  area[:] = (241, 118, 49)  # motion-blurred orange lamp
  assert signs.sign_pattern(image, candidate, GEOM) is None
  area[:, :13] = (205, 41, 35)
  area[:, 13:] = (34, 196, 50)
  assert signs.sign_pattern(image, candidate, GEOM) is None
  area[4:7] = (245, 170, 35)
  assert signs.sign_pattern(image, candidate, GEOM) is None

  # A green road sign that extends below a head can resemble a text row.
  area[:5] = (222, 30, 12)
  area[5:8] = (244, 164, 25)
  image[108:124, 120:146] = (34, 206, 42)
  assert signs.sign_pattern(image, candidate, GEOM) is None


@pytest.mark.parametrize("scale", [1, 2])
def test_dim_sign_needs_both_complete_rim_and_separate_plaque(scale):
  geom = dict(GEOM, scale=scale)
  image = np.full((320, 640, 3), 40, np.uint8)
  yy, xx = np.ogrid[:320, :640]
  d2 = (yy - 108)**2 + (xx - 128)**2
  image[d2 <= 8**2] = (99, 66, 61)
  image[d2 <= 4**2] = (79, 81, 75)
  candidate = box(120, 100, 16, 16, geom)
  head = box(175, 123, 28, 11, geom)
  image[123:134, 175:186] = (235, 33, 25)
  assert signs.sign_pattern(image, candidate, geom) is None
  image[104:112, 139:168] = (133, 85, 30)
  assert signs.sign_pattern(image, candidate, geom) == "rim_plaque"
  assert signs.sign_pattern(image, head, geom) is None
  for x in (68, 180):
    image[104:112, x:x + 8] = (238, 25, 30)
    assert signs.sign_pattern(image, candidate, geom) is None
    image[104:112, x:x + 8] = 40
  image[d2 < 4**2] = (100, 99, 99)  # relatively white lamp centre
  assert signs.sign_pattern(image, candidate, geom) is None
  image[d2 < 4**2] = (79, 81, 75)
  for blue in (10, 200):
    image[102:114, 140:148] = (30, 191, blue)
    assert signs.sign_pattern(image, box(120, 100, 32, 16, geom), geom) is None


@pytest.mark.parametrize("h", [10, 17, 30, 38, 48])
def test_rim_fitting_the_last_row_in_both_directions(h):
  # Ring radius and centre are independently rounded. The grey centre
  # has enough green variation for the outline test but flat red, so
  # the digit texture fallback cannot conceal an incorrect rejection.
  frame = np.zeros((h + 2*(h // 2), 4*h, 3), np.uint8)
  y, x = np.ogrid[:len(frame), :4*h]
  cy = round(.85 * h)
  frame[(x - 2*h)**2 + (y - cy)**2 <= (.7*h)**2] = (246, 10, 4)
  n = h // 4
  frame[cy-n:cy+n+1, 2*h-n:2*h+n+1] = (146, 125, 145)
  frame[cy-n:cy+n+1, 2*h-n:2*h+n+1:2] = (146, 165, 145)
  candidate = box(h, h // 2, 2*h, h)
  for view in (frame, frame[::-1]):
    assert signs.sign_pattern(view, candidate, GEOM) == "outlined_disc"


@pytest.mark.parametrize("gain", [.55, .60, 1., 1.2, 1.28])
def test_digits_at_different_gains_need_texture_and_a_closed_contour(gain):
  image = np.zeros((140, 280, 3), np.uint8)
  y, x = np.ogrid[:140, :280]
  image[(x - 130)**2 + (y - 60)**2 < 13**2] = (246, 0, 4)
  image[54:66, 122:138] = (232, 232, 235)
  image[54:66, 123:138:2] = (162, 172, 164)
  frame = np.clip(image * gain, 0, 255).astype(np.uint8)
  candidate = box(117, 50, 40, 20)
  assert signs.sign_pattern(frame, candidate, GEOM) == "outlined_disc"
  lamp = frame.copy()
  lamp[54:66, 122:138] = min(round(254 * gain), 255)
  assert signs.sign_pattern(lamp, candidate, GEOM) is None
  frame[43:55, 125:135] = 0
  assert signs.sign_pattern(frame, candidate, GEOM) is None


@pytest.mark.skipif(signs._sign_possible is None, reason="requires compiled recorder prefilter")
def test_native_prefilter_parity_across_colour_boundaries_and_layouts(monkeypatch):
  gate = signs._sign_possible
  rng = np.random.default_rng(541)
  palette = np.asarray([[0, 0, 0], [186, 21, 25], [250, 240, 240], [245, 155, 20],
                        [50, 205, 35], [60, 15, 176], [185, 40, 154]], np.uint8)
  hits = misses = 0
  for i in range(240):
    h = 6 + i % 43
    w = round((.8, 1.6, 2., 2.8, 3.2, 5.)[i % 6] * h)
    image = palette[rng.integers(0, len(palette), (h * 2, 3 * w))]
    if i % 3:
      image[:, :w] = (239, 25, 220)
      image[:, w:2*w] = (190, 20, 23)
    else:
      image.fill(i)
    candidate = box(w, h // 2, w, h)
    monkeypatch.setattr(signs, "_sign_possible", None)
    expected = signs.sign_pattern(image, candidate, GEOM)
    hits += expected is not None
    misses += expected is None
    monkeypatch.setattr(signs, "_sign_possible", gate)
    for view in (image, image.transpose(2, 0, 1).copy().transpose(1, 2, 0)):
      assert signs.sign_pattern(view, candidate, GEOM) == expected
  assert hits and misses


@pytest.mark.skipif(signs._sign_possible is None, reason="requires compiled recorder prefilter")
def test_native_bounds_defer_unsupported_views_and_handle_edges():
  image = np.zeros((96, 640, 3), np.uint8)
  gate = signs._sign_possible
  for bad in [(-1, 0, 8, 8), (0, -1, 8, 8), (635, 0, 8, 8), (0, 90, 8, 8), (0, 0, 0, 8),
              (0, 0, 10, 0), (0, 0, 241, 48), (0, 0, 10, 49)]:
    assert gate(image, *bad)
  assert gate(image[:, :, :2], 0, 0, 8, 8)
  assert gate(np.zeros((97, 640, 3), np.uint8), 0, 0, 8, 8)
  for a in (image, image[::-1, ::-1, ::-1]):
    for ok in [(0, 0, 240, 48), (400, 48, 240, 48), (610, 84, 30, 12)]:
      assert not gate(a, *ok)
