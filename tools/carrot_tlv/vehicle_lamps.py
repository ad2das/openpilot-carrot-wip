"""PC-only image review for a possible high-mounted brake light.

Geometry alone can match a signal facing a pair of distant vehicles. Look
for a window and either a lighter strip or broad matching side lamps.
Return the evidence for manual review, never a replacement lamp colour.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _lights(rgb, level, *, hue_factor=0):
  if not rgb.size:
    return
  r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
  mask = (r >= level) & (10*(r-g) > 3*level) & (4*(r-b) > level)
  _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
  if hue_factor:
    # A yellow text row can itself look like a high-mounted strip.
    # Require a red majority on the component itself. Use a narrower
    # hue range for the dimmer lower lights to exclude amber beacons.
    red = np.bincount(labels[hue_factor*(g-b) < r-b], minlength=len(stats))
  for i, (x, y, w, h, n) in enumerate(stats[1:].tolist(), 1):
    if n >= 4 and x > 0 and y > 0 and x+w < rgb.shape[1] and y+h < rgb.shape[0] and (not hue_factor or 2*red[i] > n):
      yield x, y, w, h, n


def _broad_pair(w, h, span, left, right):
  """A flat top bar plus two long, similar side lights on a wider car."""
  aw, ah = left[2]-left[0], left[3]-left[1]
  bw, bh = right[2]-right[0], right[3]-right[1]
  return (w >= 2.5*h and min(aw, bw) >= max(.65*w, .25*span)
          and min(aw/ah, bw/bh) >= 1.25 and min(ah, bh) >= .6*max(ah, bh)
          and min(aw, bw) >= .6*max(aw, bw) and aw+bw <= 1.45*span)


def _body_contrast(rgb, upper, centre, span, broad):
  """Keep the centre sample inside the vehicle when its top bar is long."""
  x, y, w, h, _ = upper
  cx, cy = x+w//2, y+h//2
  ux, offset = centre
  uy = cy + round(offset)
  scale = max(3, round(.2*span)) if broad else w
  if min(ux, cx) < scale or max(ux, cx)+scale > rgb.shape[1] or uy+scale > rgb.shape[0]:
    return None
  start = max(h//2+1, round(.45*scale)) if broad else round(.45*w)
  glass = rgb[cy+start:cy+round(.8*offset), cx-scale:cx+scale]
  panel = rgb[uy-round(.35*scale):uy+scale, ux-scale:ux+scale]
  if not glass.size or not panel.size:
    return None
  mean = float(glass.mean())
  spread = float(glass.mean(axis=2).std())
  contrast = float(panel.mean()) - mean
  if broad:
    return contrast if mean <= 135 and spread <= 45 and contrast >= -15 else None
  return contrast if mean <= 105 and spread <= 22 and contrast >= 10 and panel.mean(axis=(1, 2)).max() >= mean + 18 else None


def _rear(rgb, upper):
  x, y, w, h, area = upper
  cx, cy = x+w//2, y+h//2
  left = max(0, cx-6*w)
  lower = rgb[cy:cy+4*w, left:cx+6*w]
  if cy < w or lower.shape[0] < w:
    return
  # Yellow text just above a red line is common on road information
  # boards. Two unrelated vehicles below it can supply a convincing pair.
  r, g, b = rgb[max(0, y-h):y, max(0, x-w//2):x+w+w//2].astype(np.int16).transpose(2, 0, 1)
  if np.count_nonzero((r > 180) & (g > 125) & (np.minimum(r, g) > b+50)) >= .20*w*h:
    return
  # Coordinates are in units of the luminous bar's width. A detector
  # frequently includes much of the roof in the candidate rectangle.
  sides = [[], []]
  for u, v, a, b, n in _lights(lower, 90, hue_factor=4):
    dx, dy = (left+u+a/2-cx)/w, (v+b/2)/w
    if (.8 <= abs(dx) <= 4.5 and .45 <= dy <= 3.5 and .25 <= dy/abs(dx) <= 1.35
        and n >= .05*area and max(a, b) <= 2.5*w):
      sides[int(dx > 0)].append((dx, dy, [left+u, cy+v, left+u+a, cy+v+b]))
      if max(map(len, sides)) > 12:
        return
  for ax, ay, a_box in sides[0]:
    for bx, by, b_box in sides[1]:
      error = abs(ax+bx)/(bx-ax) + abs(ay-by)/(ay+by)
      if error > .20:
        continue
      compact = error <= .15 and all(abs(dx) >= 1.5 and dy >= 1 and .45 <= dy/abs(dx) <= 1.1
                                      for dx, dy in ((ax, ay), (bx, by)))
      span = (bx-ax)*w
      broad = (a_box[2] < cx < b_box[0] and (ay+by)*w >= .54*span and _broad_pair(w, h, span, a_box, b_box))
      if not (compact or broad):
        continue
      ux = cx + round((ax+bx)*w/2)
      offset = (ay+by)*w/2
      for layout, eligible in (("compact", compact), ("broad", broad)):
        if eligible:
          contrast = _body_contrast(rgb, upper, (ux, offset), span, layout == "broad")
          if contrast is not None:
            yield {"upper": [x, y, x+w, y+h], "left": a_box, "right": b_box,
                   "layout": layout, "pair_error": round(error, 4), "contrast": round(contrast, 2)}
            break


def vehicle_lamps(rgb, box):
  """Test one exactly linked model-view box. Absence of a match is inconclusive."""
  if len(box) != 4 or not all(math.isfinite(v) for v in box):
    return None
  x, y, x2, y2 = map(round, box)
  h, width = y2-y, x2-x
  if x < 0 or y < 0 or x2 > rgb.shape[1] or y2 > rgb.shape[0] or not 5 <= h <= 64 or not 9 <= width <= 240:
    return None
  top, left = max(0, y-h//2), max(0, x-h//2)
  crop = rgb[top:y2+h//2, left:x2+h//2]
  # A separate green lamp or arrow in the same housing is ambiguous.
  r, g, b = rgb[y:y2, x:x2].astype(np.int16).transpose(2, 0, 1)
  if np.count_nonzero((g > 110) & (g > r+30) & (g > b+10)) >= .04*h*width:
    return None
  matches = []
  for u, v, a, b, n in _lights(crop, 145, hue_factor=2):
    cx, cy = left+u+a//2, top+v+b//2
    if x <= cx < x2 and y <= cy < y2 and max(.2*width, 6) <= a <= min(64, width) and 1.65*b <= a <= 9*b and n >= .48*a*b:
      matches.extend(_rear(rgb, (left+u, top+v, a, b, n)))
  return min(matches, key=lambda m: m["pair_error"], default=None)
