"""Lights and signs that the lamp classifier reads as red, told apart by their picture.

sign_face   a round speed-limit sign, dark or lit: a pale face with a thin red rim.
            A red lamp that is bright enough to look white glows red far beyond its edge.
amber_lamp  a flashing warning light or a yellow lane arrow: its glow holds half as
            much green as red and almost no blue.
text_board  a message board: a red and a green word side by side, and right under them
            a second row of text. The lamp classifier reads the words as red + arrow.

All read the current model view, the same picture that the recorder saves.

Checked on 90,451 saved looks (10-13 to 12-23): 0 of 6,018 looks at 310 real reds
matched sign_face. amber_lamp matched one there, which was a yellow lamp.
Signs by day (route 5a6, 12-30 14:35): of 64,622 saved looks with a red vote 221 matched instead
of 109, by day 106 instead of 2, and still none of the 16,368 at a real red.
text_board (10-15 to 12-29): 207 of 12,027 saved looks with a red + arrow or a
red + yellow matched, all of them on message boards and none on a signal.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from openpilot.selfdrive.carrot.tlv.refine import cv2

LAMP_AREA = .05         # least lit area of a lamp, as a share of the square of the short side of its box
MIN_FACE_PX = 8
FACE_H = (.8, 3.)       # face height in box heights; a lamp stays inside its housing
MIN_RIM_RED = 12., .1    # red excess of the rim, at least, and as a share of the brightest pixel
MAX_RIM_AMBER = .3      # green over blue against red in the rim: .21 at most on signs, .45 and more on amber lamps
MAX_OUTSIDE_RED = .14   # red excess around the sign as a share of the brightest pixel; .2 in the weakest of the bright real reds
MAX_FACE_LIGHT = .92    # face against the brightest pixel, each in its strongest colour. Signs by day .91 at most, lamps 1.
MAX_FACES = 3
MAX_H_PX = 60           # bounds the work; such a light is passed within a second
FULL_H_PX = 30          # larger lights are looked at with every second pixel
MAX_SURROUND = 110      # amber glows in the dark. By day a yellow housing has the same colour
MAX_WORD_GREEN = .6     # green against red in the red word; .75 and more in a yellow lamp


def in_view(view, box, geom):
  """The box as x, y, w, h in view pixels, None when it is cut off or has no usable size."""
  if not all(math.isfinite(v) for v in box):
    return None
  x, y, x2, y2 = (round((v - o) / geom.scale) for v, o in zip(box, (geom.x0, geom.y0, geom.x0, geom.y0), strict=True))
  if not 5 <= y2 - y <= MAX_H_PX or x2 - x < 4 or x < 0 or y < 0 or x2 > view.model_w or y2 > view.model_h:
    return None
  return x, y, x2 - x, y2 - y


def _planes(view, top, bottom, left, right, step=1):
  rgb = view.rgb_rows(top, bottom)[::step, left:right:step]
  return [rgb[:, :, i].astype(np.int16) for i in range(3)]


def _pale(r, g, b, peak):
  high, low = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
  return (high >= .45 * peak) & (low >= .62 * high)


def amber_lamp(view, box, geom) -> bool:
  spot = in_view(view, box, geom)
  if spot is None:
    return False
  x, y, w, h = spot
  r, g, b = _planes(view, y, y + h, x, x + w)
  peak = int(r.max())
  if peak < 180:
    return False
  # A green or a red lamp in the same housing: this is a signal.
  green_lamp, red_lamp = (g > r + 20) & (g > 90), (r >= .45 * peak) & (g < .38 * r) & (b < .6 * r)
  if max(np.count_nonzero(green_lamp), np.count_nonzero(red_lamp)) >= LAMP_AREA * min(w, h) ** 2:
    return False
  # The glow only. The middle of any bright lamp is white.
  glow = (r >= .45 * peak) & (r <= .9 * peak) & (r - b >= .25 * r)
  if np.count_nonzero(glow) < 4:
    return False
  red = r[glow].astype(np.float32)
  green, blue = g[glow] / red, b[glow] / red
  if np.median(green) < .5 or np.percentile(green, 25) < .45 or np.median(blue) > .15:
    return False
  return _surround(view, x, y, w, h) <= MAX_SURROUND


def text_board(view, box, geom) -> bool:
  spot = in_view(view, box, geom)
  if spot is None:
    return False
  x, y, w, h = spot
  if h < 6 or y + 2 * h > view.model_h:
    return False
  left, right = max(0, x - h // 2), x + w + h // 2
  r, g, b = _planes(view, y, y + h, left, right)
  redness = 2 * r - g - b
  red, green = _word(redness, h), _word(g - r, h)
  if red is None or green is None or green[2] < max(100., .35 * red[2]):
    return False
  # Two wide words next to each other, both of them in the box and not a sign beside a lamp.
  if not all(x <= left + .5 * (start + end) <= x + w for start, end, _ in (red, green)):
    return False
  red_w, green_w = (red[1] - red[0]) / h, (green[1] - green[0]) / h
  gap = (max(red[0], green[0]) - min(red[1], green[1])) / h
  if red_w < .55 or green_w < .8 or not -.2 <= gap <= .35:
    return False
  word = slice(red[0], red[1])
  strong = redness[:, word] >= .5 * red[2]
  if np.median(g[:, word][strong] / np.maximum(r[:, word][strong], 1)) > MAX_WORD_GREEN:
    return False
  # The row below. White and yellow text hold red and green light, the glow of one lamp does not.
  both = slice(min(red[0], green[0]), max(red[1], green[1]))
  below = np.minimum(*_planes(view, y + h, y + 2 * h, left, right)[:2])[:, both]
  text = below[:max(2, round(.8 * h))]
  level = np.percentile(text, 90)
  words = np.percentile(np.maximum(np.maximum(r, g), b)[:, both], 95)
  # Letters: a bright line of pixels with dark gaps in it. The sky or a plate below a lamp has
  # none, a pole in front of the sky makes one.
  dark, bright = np.percentile(text, (20, 90), axis=1)
  gaps = np.count_nonzero(np.diff((text < .5 * (dark + bright)[:, None]).astype(np.int8), axis=1) == 1, axis=1)
  letters = (gaps >= 2) & (bright >= .9 * level) & (bright - dark >= .11 * level)
  filled = np.mean(text > .6 * level, axis=1)
  if _surround(view, x, y, w, h, green=True) > MAX_SURROUND:
    # By day lamps do not glow and stay narrow.
    return bool(h >= 8 and gap <= .25 and level >= .6 * words and np.any(letters & (filled >= .55)))
  # At night a lamp and its arrow glow as wide as words. The text tells them apart: a full
  # line as bright as the words. The nearest signals: .64 as bright, or .74 of a line. What is
  # left is a lettered plate as wide and bright as both lamps, seen twice at 50 km/h (tracker.py).
  if red_w < .75 or green_w < 1. or level < .85 * words or not np.any(letters & (filled >= .9)):
    return False
  # Under the text the panel is dark. White text at night shines onto it.
  under = np.median(below[round(.6 * h):], axis=1).min()
  return bool(under <= (.95 if level >= 200 else .85) * level)


def _word(strength, h):
  """First and last column and strength of the strongest colour patch. Gaps between letters are closed."""
  if strength.shape[1] == 0:
    return None
  columns = np.sort(strength, axis=0)[-max(1, round(.35 * h)):].mean(axis=0)
  peak = float(columns.max())
  if peak <= 0.:
    return None
  lit = np.flatnonzero(columns >= .5 * peak)
  breaks = np.flatnonzero(np.diff(lit) > max(1, round(.2 * h)) + 1)
  starts, ends = np.r_[lit[0], lit[breaks + 1]], np.r_[lit[breaks], lit[-1]]
  i = int(np.searchsorted(ends, int(columns.argmax())))
  return int(starts[i]), int(ends[i]) + 1, peak


def _surround(view, x, y, w, h, green=False) -> float:
  """Median brightness between half and one and a half box heights around the box. In green
  light the red glow of a lamp on a wet windscreen does not count as daylight."""
  top, left, near, far = max(0, y - 3 * h // 2), max(0, x - 3 * h // 2), h // 2, 3 * h // 2
  rgb = view.rgb_rows(top, min(view.model_h, y + h + far))[:, left:x + w + far]
  high = rgb[:, :, 1] if green else rgb.max(axis=2)
  ring = np.ones(high.shape, bool)
  ring[max(0, y - near - top):y + h + near - top, max(0, x - near - left):x + w + near - left] = False
  return float(np.median(high[ring])) if ring.any() else 255.


def sign_face(view, box, geom) -> bool | None:
  """None when the picture is cut off too close above the box: a sign leaves the view there."""
  if cv2 is None:    # optional, as in refine.py
    return False
  spot = in_view(view, box, geom)
  if spot is None:
    return None if box[1] - geom.y0 < box[3] - box[1] else False
  x, y, w, h = spot
  no = None if y < h else False
  # Most red lamps end here, for the price of the box alone.
  inside = _planes(view, y, y + h, x, x + w)
  peak = max(int(plane.max()) for plane in inside)
  if peak < 60 or np.count_nonzero(_pale(*inside, peak)) < .1 * h * h:
    return False
  step = 1 if h <= FULL_H_PX else 2
  top, left = max(0, y - 2 * h), max(0, x - 2 * h)
  planes = _planes(view, top, min(view.model_h, y + 3 * h), left, x + w + 2 * h, step)
  return _is_sign(*planes, peak, (x - left) // step, (y - top) // step, w // step, h // step) or no


def _spread(mask):
  out = mask.copy()
  out[1:] |= mask[:-1]
  out[:-1] |= mask[1:]
  out[:, 1:] |= mask[:, :-1]
  out[:, :-1] |= mask[:, 1:]
  return out


def _closed_faces(pale, red, high, peak, x, y, w, h):
  """Round pale patches that reach into the box. By day the sky and the hills are pale too: the red
  rim is the border, and the box can start beside the sign."""
  closed = (_spread(pale & ~red) & ~red).astype(np.uint8)    # closes the strokes of the digits
  labels, stats = cv2.connectedComponentsWithStats(closed, connectivity=4)[1:3]
  for i in np.unique(labels[y:y + h, x:x + w]):
    left, top, wide, tall = stats[i][:4]
    # The size first: a message board or wet leaves leave hundreds of specks.
    if i == 0 or tall < max(MIN_FACE_PX, FACE_H[0] * h) or max(wide, tall) > FACE_H[1] * h + 2:
      continue
    part = slice(top, top + tall), slice(left, left + wide)
    patch = (labels[part] == i) & pale[part]
    for cy, cx, radius in _round_face(patch, h):
      cy, cx = cy + top, cx + left
      # The white core of a red lamp in front of a pale sky is closed off as well.
      if x <= cx <= x + w and y - h / 2 <= cy <= y + 1.5 * h and np.median(high[part][patch]) <= MAX_FACE_LIGHT * peak:
        yield cy, cx, radius


def _open_face(pale, x, y, w, h):
  """The connected pale patch that starts inside the box. At night a whole sign can look reddish."""
  ys, xs = np.nonzero(pale[y:y + h, x:x + w])
  if len(xs) == 0:
    return
  i = int(((ys - np.median(ys)) ** 2 + (xs - np.median(xs)) ** 2).argmin())
  filled = _spread(pale).astype(np.uint8)
  size = cv2.floodFill(filled, None, (int(x + xs[i]), int(y + ys[i])), 2, flags=4)[0]
  if size <= (FACE_H[1] * h + 2) ** 2:
    yield from _round_face((filled == 2) & pale, h)


def _round_face(patch, h):
  """Middle and radius of a patch that has the shape and the size of a sign."""
  ys, xs = np.nonzero(patch)
  if len(ys) == 0:
    return
  top, bottom, left, right = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
  tall, wide = bottom - top + 1, right - left + 1
  if (tall >= MIN_FACE_PX and .75 * wide <= tall <= 1.33 * wide and FACE_H[0] * h <= tall <= FACE_H[1] * h
      and len(ys) >= .45 * tall * wide):
    yield (top + bottom) / 2, (left + right) / 2, (tall + wide) / 4


def _is_sign(r, g, b, peak, x, y, w, h) -> bool:
  pale, red, high = _pale(r, g, b, peak), r - np.maximum(g, b) >= _rim_red(peak), np.maximum(np.maximum(r, g), b)
  faces = itertools.chain(itertools.islice(_closed_faces(pale, red, high, peak, x, y, w, h), MAX_FACES), _open_face(pale, x, y, w, h))
  return any(_has_rim(r, g, b, peak, x, y, w, h, *face) for face in faces)


def _rim_red(peak) -> float:
  return max(MIN_RIM_RED[0], MIN_RIM_RED[1] * peak)


def _has_rim(r, g, b, peak, x, y, w, h, cy, cx, radius) -> bool:
  """A thin red ring around the face, and neither a red lamp nor a red glow next to it."""
  # Only the ring around the face is needed from here on.
  reach = math.ceil(2.1 * radius + 2.5) + 1
  y0, x0 = max(0, math.floor(cy) - reach), max(0, math.floor(cx) - reach)
  part = slice(y0, math.ceil(cy) + reach + 1), slice(x0, math.ceil(cx) + reach + 1)
  excess = r[part] - np.maximum(g[part], b[part])
  yy, xx = np.ogrid[:excess.shape[0], :excess.shape[1]]
  dy, dx = yy + y0 - cy, xx + x0 - cx
  dist = np.hypot(dy, dx)
  rim = (dist > .9 * radius) & (dist <= 1.3 * radius + 1.5)
  outside = (dist > 1.55 * radius + 1.5) & (dist <= 2.1 * radius + 2.5)
  # A red lamp in the same box: this is a signal beside a sign. The glow of the rim is as strong all around.
  near = excess[(dist > 1.3 * radius + 1.5) & (dist <= 1.55 * radius + 1.5)]
  halo = np.median(near) if len(near) else 0.
  yy, xx = np.ogrid[y:y + h, x:x + w]
  beside = np.hypot(yy - cy, xx - cx) > 1.3 * radius + 1.5
  redness = r[y:y + h, x:x + w] - np.maximum(g[y:y + h, x:x + w], b[y:y + h, x:x + w])
  lamp = beside & (redness >= max(.25 * peak, 2. * halo))
  if np.count_nonzero(lamp) >= LAMP_AREA * min(w, h) ** 2:
    return False
  red = rim & (excess >= _rim_red(peak))
  if np.any(red) and np.median((g[part] - b[part])[red] / r[part][red]) > MAX_RIM_AMBER:
    return False
  for side in (dy < -abs(dx), dy > abs(dx), dx < -abs(dy), dx > abs(dy)):
    ring, beyond = excess[rim & side], excess[outside & side]
    if len(ring) < 3 or len(beyond) < 4:
      return False
    # The strongest part of the rim: it can be one or two pixels wide.
    strong, around = np.percentile(ring, 80), np.median(beyond)
    if strong < _rim_red(peak) or around > min(MAX_OUTSIDE_RED * peak, .5 * strong):
      return False
  return True
