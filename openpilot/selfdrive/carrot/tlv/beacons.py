"""Recognise the pair of red lamps on speed-limit and warning gantries.

Two equal red lamps hang side by side there, one lamp width apart, and the
detector and the lamp classifier read them as a red signal. A Korean signal head
lights one red lamp and its dark housing follows on the right, so two heads at
the same distance can never have their red lamps this close. Heads at different
distances can overlap, but then one hangs lower or looks smaller, except for about
a second on some uphill roads. The tracker therefore only holds back a new red.

Checked on 59,727 saved looks above 20 km/h (10-13 to 12-23): 0 of 3,604 looks at
real reds matched. Not valid while the car turns: the camera then shows every lamp
twice (11-04 14:31, 11-15 12:27). The caller checks that.
"""
from __future__ import annotations

import math

import numpy as np

MIN_H_PX = 8            # smaller boxes do not separate the two lamps
MAX_H_PX = 48
MAX_BACKGROUND = 60.    # luma; by day a housing or a red gantry can look alike
MIN_LIGHT = 17.
SPACING_H = (.4, 1.6)   # distance between the two peaks in box heights


def _colour(view, geom, xs, ys):
  """Mean RGB of full-frame pixels in the current model view, None outside of it."""
  vx, vy = (xs - geom.x0) // geom.scale, (ys - geom.y0) // geom.scale
  inside = (vx >= 0) & (vy >= 0) & (vx < view.model_w) & (vy < view.model_h)
  if not inside.any():
    return None
  vx, vy = vx[inside], vy[inside]
  top = int(vy.min())
  return view.rgb_rows(top, int(vy.max()) + 1)[vy - top, vx].mean(axis=0)


def twin_lamps(luma: np.ndarray, view, box, geom) -> bool:
  """True when the box holds two equal red lamps side by side in the dark.

  Shape comes from the full-resolution luma, which every frame has. The near
  view halves the resolution and merges the lamps when they are first seen.
  """
  if not all(math.isfinite(v) for v in box):
    return False
  x, y, x2, y2 = (round(v) for v in box)
  h = y2 - y
  if not MIN_H_PX <= h <= MAX_H_PX or x2 <= x or x < 0 or y < 0 or x2 > luma.shape[1] or y2 > luma.shape[0]:
    return False
  pad = round(.6 * h)
  left, top = max(0, x - pad), max(0, y - pad)
  light = luma[top:y2 + pad, left:x2 + pad].astype(np.float32)
  background = float(np.median(light))
  if background > MAX_BACKGROUND:
    return False
  light = np.maximum(light - background, 0.)
  if light.max() < MIN_LIGHT:
    return False

  # The brightest row band, and the best pair of peaks along it.
  k = max(1, round(.22 * h))
  row = int(np.convolve(light.max(axis=1), np.ones(2 * k + 1), "same").argmax())
  p = np.pad(light[max(0, row - k):row + k + 1].mean(axis=0), 1, "edge")
  p = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]
  peaks = np.flatnonzero((p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]) & (p[1:-1] > .5 * p.max())) + 1
  best = None
  for i, a in enumerate(peaks):
    for b in peaks[i + 1:]:
      if SPACING_H[0] * h <= b - a <= SPACING_H[1] * h:
        low, high = sorted((float(p[a]), float(p[b])))
        dip = low - float(p[a:b + 1].min())
        if best is None or dip / high > best[0]:
          best = dip / high, int(a), int(b), low, dip
  if best is None:
    return False
  _, a, b, low, dip = best
  # Glare has no clear edge: the lamps must stand out from the background.
  if dip < .08 * low or 3. * low < 2. * background:
    return False

  cut = a + int(p[a:b + 1].argmin())
  reach, half = round(.6 * (b - a)) + 2, round(.7 * h)
  first = max(0, row - half)
  lit = light > .5 * low
  lamps = []
  for x0, x1 in ((max(0, a - reach), cut), (cut + 1, b + reach)):
    ys, xs = np.nonzero(lit[first:row + half + 1, x0:x1])
    if len(xs) < 3:
      return False
    ys, xs = ys + first, xs + x0
    weight = light[ys, xs]
    lamps.append((xs, ys, float(np.average(xs, weights=weight)), float(np.average(ys, weights=weight))))
  (lx, ly, lcx, lcy), (rx, ry, rcx, rcy) = lamps
  # The pair has to be what the box shows, not something above or beside it.
  if left + lcx < x or left + rcx > x2 or not y <= top + (lcy + rcy) / 2 <= y2:
    return False
  gap, count = rcx - lcx, len(lx) + len(rx)
  nearby = lit[first:row + half + 1, max(0, a - 2 * (b - a)):b + 2 * (b - a) + 1]
  # Equal size, equal height, about one lamp apart, nothing else lit beside them.
  if (gap <= 0. or abs(rcy - lcy) > .12 * gap or min(len(lx), len(rx)) < .5 * max(len(lx), len(rx))
      or not .8 <= gap / math.sqrt(2 * count / math.pi) <= 2.2 or count < .85 * np.count_nonzero(nearby)):
    return False
  # One lamp with a visible LED pattern also has two peaks, but it is round.
  if np.concatenate((lx, rx)).std() + .29 < 1.4 * (np.concatenate((ly, ry)).std() + .29):
    return False

  # Both red, and the same red. A real head can light red and yellow side by side:
  # there the greens were .30/.66 to .33/.71 of the red (10-25 14:28).
  greens = []
  for xs, ys in ((lx, ly), (rx, ry)):
    colour = _colour(view, geom, left + xs, top + ys)
    if colour is None:
      return False
    r, g, b = (float(c) for c in colour)
    if r < 1. or g > .65 * r or b > .7 * r:
      return False
    greens.append(g / r)
  return abs(greens[0] - greens[1]) <= .25
