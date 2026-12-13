"""Screen individual red candidates for sign-like patterns in the recorded RGB view.

These are appearance cues for auditing a candidate, not a colour classifier.
An adjacent panel alone is insufficient: real lamps and signs often share a gantry.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import numpy as np

from openpilot.selfdrive.carrot.tlv import tracker
from openpilot.selfdrive.carrot.tlv.crops import FramePreprocessor

try:
  from openpilot.selfdrive.carrot.tlv._colors_native import sign_possible as _sign_possible
except ImportError:  # offline tools and older native builds
  _sign_possible = None

NATIVE_PREFILTER = _sign_possible is not None


def _yellow_panel(side: np.ndarray, h: int) -> bool:
  """A detached, solid horizontal plaque aligned with the bright red disc."""
  r, g, b = side.astype(np.int16).transpose(2, 0, 1)
  yellow = (r > 180) & (g > 105) & (r > g + 8) & (g > b + 52) & (r > b + 100)
  # Require a filled rectangle with clear edges. This rejects an illuminated
  # strip above two actual red lights and the glare from isolated lamps.
  cols = np.flatnonzero(yellow.sum(axis=0) >= 0.3 * h)
  # Decimation in the near view can leave an 8x3 plaque beside a
  # seven-row disc. Only allow that rounding loss for a solid panel.
  small = h <= 7 and len(cols) < 1.3 * h
  min_width, min_gap, min_fill = (1.1, 0.6, 0.95) if small else (1.3, 0.25, 0.8)
  if len(cols) < min_width * h or not min_gap * h <= cols[0] <= 2 * h or cols[-1] >= side.shape[1] - 1:
    return False
  band = yellow[:, cols[0]:cols[-1] + 1]
  rows = np.flatnonzero(band.sum(axis=1) >= 0.5 * band.shape[1])
  if not len(rows):
    return False
  panel = band[rows[0]:rows[-1] + 1]
  height, width = panel.shape
  return (0.4 * h <= height <= h and 1.9 * height <= width <= 4 * height
          and abs((rows[0] + rows[-1] + 1) - side.shape[0]) <= h * 0.8
          and np.count_nonzero(panel) >= min_fill * panel.size)


def _another_red(strip: np.ndarray, h: int) -> bool:
  """Keep a possible paired signal even if the second head was never tracked."""
  r, g, b = strip.astype(np.int16).transpose(2, 0, 1)
  # Strong red excludes the amber panel itself. Err toward retaining the
  # candidate when a separate patch of red lies on the same horizontal bar.
  return np.count_nonzero((r >= 140) & (r >= 2 * g) & (2 * r >= 3 * b)) >= 0.1 * h * h


def _closed_rim(rim, m, gap, h) -> bool:
  mid = slice(m - gap, m + gap)
  sides = (rim[:m - gap, mid], rim[m + gap:, mid], rim[mid, :m - gap].T, rim[mid, m + gap:].T)
  return all(np.count_nonzero(s) >= .25 * s.size and s.sum(axis=0).min() >= max(1, h // 10) for s in sides)


def _outlined_disc(rgb, x, y, r, g, b) -> bool:
  """A neutral centre completely surrounded by a thick, saturated red rim.

  A speed sign can be between two real heads. Check the rim around this
  centre only. A blown-out lamp or a rim clipped by the view is inconclusive.
  """
  h, w = r.shape
  if (h < 9 or w > 2.8 * h or np.count_nonzero((r >= 240) & (g >= 238) & (b >= 232)) > .025 * h * h
      or np.count_nonzero((r > 210) & (g > 160) & (b > 112)) >= .35 * h * h):
    return False
  core = (g >= 100) & (g < 235) & (b >= 100) & (np.abs(g - b) < 45) & (np.abs(r - b) < 55)
  if np.count_nonzero(core) <= .12 * h * h:
    return False
  # A white lamp can look grey in a darker exposure. Its centre is still
  # near the patch peak. Require a relatively dim, textured interior.
  peak = int(r.max())
  if r[core].mean() >= .86 * peak or g[core].mean() >= .84 * peak or g[core].std() < .04 * peak:
    return False
  rows, cols = np.nonzero(core)
  cx, cy = round(float(cols.mean())), round(float(rows.mean()))
  if not (.08 * w < cx < .92 * w and abs(cy - .5 * h) < .35 * h):
    return False
  cx, cy = x + cx, y + cy
  m, gap = round(.85 * h), round(.23 * h)
  if cx < m or cy < m or cx + m >= rgb.shape[1] or cy + m >= rgb.shape[0]:
    return False
  rr, gg, bb = rgb[cy - m:cy + m + 1, cx - m:cx + m + 1].astype(np.int16).transpose(2, 0, 1)
  rim = (rr > 150) & (gg < 80) & (bb < 90) & (rr - gg >= 105)
  return _closed_rim(rim, m, gap, h)


def _textured_disc(rgb, x, y, r, g, b) -> bool:
  """Fallback for gain changes. Require digit texture and a sharp outer edge.

  A glowing lamp can also have four red sides. Its centre tends to be
  uniformly saturated, and its halo fades more slowly outside the ring.
  """
  h, w = r.shape
  if not (9 <= h <= 38 and 1.6 * h <= w <= 2.8 * h):
    return False
  peak = int(r.max())
  if peak < 110 or np.count_nonzero((g > r + 35) & (g > max(100, .5 * peak))) >= .055 * h * h:
    return False
  white = np.minimum(g, b)
  # Use the same integer thresholds in the native prefilter. Inputs have
  # been promoted to int16 so 100 times a channel difference still fits.
  core = (100 * white > 38 * peak) & (100 * np.abs(g - b) < 26 * peak) & (100 * np.abs(r - b) < 32 * peak)
  if np.count_nonzero(core) <= .11 * h * h:
    return False
  digits = core & (100 * white > 64 * int(white[core].max()))
  pixels = r[digits]
  if (pixels.size < .09 * h * h or np.count_nonzero(100 * pixels > 98 * peak) >= .6 * pixels.size
      or pixels.std() <= .06 * peak):
    return False
  rows, cols = np.nonzero(digits)
  sy, sx = rows.std(), cols.std()
  cx, cy = round(float(cols.mean())), round(float(rows.mean()))
  if not (0 < sy <= sx <= 1.65 * sy and .12 * w < cx < .88 * w and abs(cy - .5 * h) < .33 * h):
    return False
  cx, cy = x + cx, y + cy
  m, gap = round(.85 * h), round(.22 * h)
  if cx < m or cy < m or cx + m >= rgb.shape[1] or cy + m >= rgb.shape[0]:
    return False
  rr, gg, bb = rgb[cy - m:cy + m + 1, cx - m:cx + m + 1].astype(np.int16).transpose(2, 0, 1)
  rim = (rr > .61 * peak) & (5 * gg < 2 * rr) & (5 * bb < 2 * rr) & (rr - gg >= .42 * peak)
  if not _closed_rim(rim, m, gap, h):
    return False
  yy, xx = np.ogrid[-m:m + 1, -m:m + 1]
  d2 = (xx**2 + yy**2) / (h * h)
  return rr[(d2 >= .21) & (d2 <= .40)].mean() - rr[d2 >= .64].mean() > .27 * peak


def _rim_by_plaque(rgb, x, y, r, g, b) -> str | None:
  """Check the ring itself, including dim or non-emissive signs.

  The plaque locates the disc. Require greater relative redness on every
  side of the annulus than inside the disc or beyond the contour.
  """
  h, w = r.shape
  if not (9 <= h <= 38 and w <= 2.8 * h):
    return None
  start = x + round(.85 * h)
  side = rgb[:, start:x + w + 3 * h]
  if side.shape[1] <= h:
    return None
  # Skip full colour arithmetic on empty surroundings.
  if np.count_nonzero(side[:, :, 1] > 37) < .18 * h * h:
    return None
  rr, gg, bb = side.astype(np.int16).transpose(2, 0, 1)
  yellow = (rr > 55) & (gg > 37) & (rr > gg + 6) & (gg > bb + 25) & (rr > bb + 42) & (5 * rr < 12 * gg)
  cols = np.flatnonzero(yellow.sum(axis=0) >= .18 * h)
  if len(cols) < 1.08 * h or cols[-1] == side.shape[1] - 1:
    return None
  panel = yellow[:, cols[0]:cols[-1] + 1]
  rows = np.flatnonzero(panel.mean(axis=1) > .56)
  if len(rows) < 2:
    return None
  ph = rows[-1] - rows[0] + 1
  if not (.23 * h <= ph <= h and 1.9 * ph <= panel.shape[1] <= 5 * ph and abs(rows[0] + rows[-1] + 1 - len(panel)) < .65 * h
          and panel[rows[0]:rows[-1] + 1].mean() >= .72):
    return None

  # A protected arrow on the housing can share a row with a separate
  # plaque. A white lamp core stays relatively bright even in dim shots.
  peak = int(r.max())
  if (np.count_nonzero((g > r + 25) & (g > 100)) >= .08 * h * h
      or np.count_nonzero((r > peak * .92) & (g > peak * .91) & (b > peak * .86)) >= .05 * h * h):
    return None

  red = r - np.maximum(g, b)
  indices = np.flatnonzero(((red > 12) & (red * 20 > 3 * r)).sum(axis=0) >= .22 * h)
  if not len(indices) or indices[0] > .45 * w:
    return None
  plaque_x = start + int(cols[0])
  right = min(x + w, plaque_x - 1)
  cx = x + round((int(indices[0]) + min(int(indices[-1]), right - x - 1) + 1) / 2)
  cy = y + h // 2
  radius = min(round((right - x - int(indices[0])) / 2), round(h * .65))
  if (radius < 5 or plaque_x - cx > 2.5 * h or cx < radius or cy < radius
      or cx + radius >= rgb.shape[1] or cy + radius >= rgb.shape[0]):
    return None
  rr, gg, bb = rgb[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1].astype(np.float32).transpose(2, 0, 1)
  other = np.maximum(gg, bb)
  ratio = (rr - other) / (rr + other + 1.)
  yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
  d2 = (xx**2 + yy**2) / (radius * radius)
  rim = (d2 >= .49) & (d2 <= .96)
  dimmest = min(ratio[rim & direction].mean() for direction in (xx > 0, xx < 0, yy > 0, yy < 0))
  if dimmest >= .08 and dimmest - ratio[d2 <= .25].mean() >= .05 and ratio[rim].mean() - ratio[d2 > 1.2].mean() >= .05:
    if _paired_head(rgb, x, x + w, h):
      return None
    return "rim_plaque"
  return None


def _paired_head(strip: np.ndarray, x: int, x2: int, h: int) -> bool:
  """A plaque beside the candidate is ambiguous when the bar has a second red head."""
  return (_another_red(strip[:, max(0, x - 10 * h):max(0, x - h // 2)], h)
          or _another_red(strip[:, x2 + h // 2:x2 + 10 * h], h))


def _lettering(r, g, b) -> str | None:
  """Stacked red, yellow and green text. Motion can smear a lamp into a solid orange bar."""
  h, w = r.shape
  red = (r > g + 32) & (r > b + 14) & (r > 130)
  n = np.count_nonzero(red)
  if n < .08 * w * h:
    return None
  yellow = (r >= 183) & (g > 112) & (b < 120) & (r > b + 55) & (g > b + 42)
  count = np.count_nonzero(yellow)
  if count < .10 * w * h:
    return None
  # A red lamp and a green arrow can bloom into each other. Require three
  # colours, vertical overlap and a substantial non-cyan green region.
  green = (g > r + 20) & (g > b + 8) & (g > 110)
  if (np.count_nonzero(green & (g > r + 55) & (g > b + 20)) >= .05 * w * h
      and np.count_nonzero(green & (b * 4 < g * 3)) > .5 * np.count_nonzero(green)
      and np.count_nonzero(red & ~yellow) > .08 * w * h
      and np.count_nonzero((red[:h // 3].sum(axis=0) >= h * .2) & (green[(h + 1) // 2:].sum(axis=0) >= h * .2)) > .5 * h
      and np.count_nonzero(red | green | yellow) > .60 * w * h):
    return "stacked_text"
  return None


def sign_pattern(rgb: np.ndarray | FramePreprocessor, box, geom: dict) -> str | None:
  """Map one full-frame track to a complete patch in the current recorder view."""
  scale = geom["scale"]
  if scale not in (1, 2) or len(box) != 4 or not all(math.isfinite(v) for v in box):
    return None
  x, y, x2, y2 = (round((v - geom[axis]) / scale) for v, axis in zip(box, ("x0", "y0", "x0", "y0"), strict=True))
  w, h = x2 - x, y2 - y
  height, width = (rgb.model_h, rgb.model_w) if isinstance(rgb, FramePreprocessor) else rgb.shape[:2]
  if (x < 0 or y < 0 or x2 > width or y2 > height
      or not 6 <= h <= 48 or not .8 * h <= w <= 5 * h
      or (w < 1.6 * h and not 9 <= h <= 38)):
    return None
  # Use exactly the same bounded support when reviewing a saved JPEG.
  top, bottom = max(0, y - h // 2), min(height, y2 + h // 2)
  rgb = rgb.rgb_rows(top, bottom) if isinstance(rgb, FramePreprocessor) else rgb[top:bottom]
  y, y2 = y - top, y2 - top
  if _sign_possible is not None and rgb.dtype == np.uint8 and not _sign_possible(rgb, x, y, w, h):
    return None
  r, g, b = rgb[y:y2, x:x2].astype(np.int16).transpose(2, 0, 1)
  red = (r > g + 25) & (r > b + 12)
  red_cols = red.sum(axis=0) >= 0.2 * h
  if w < 1.6 * h or np.count_nonzero(red_cols) < 0.45 * w:
    return _rim_by_plaque(rgb, x, y, r, g, b)

  # A bright core inside the red patch, plus a separate yellow plaque.
  # A saturated red lamp by itself can also have a large white core.
  if w <= 2.6 * h and np.count_nonzero((r > 215) & (g > 160) & (b > 118)) >= 0.18 * w * h:
    if y >= h // 2 and y2 + h // 2 <= rgb.shape[0] and x2 + 3 * h <= rgb.shape[1]:
      strip = rgb[y - h // 2:y2 + h // 2]
      # Preserve the trailing edge as the gap widens on approach.
      if _yellow_panel(strip[:, x2:x2 + 4 * h], h):
        if _paired_head(strip, x, x2, h):
          return None
        return "disc_panel"

  # Broad, adjacent colour bands on a text board. Require more than a
  # lamp-width of red lettering, not just simultaneous red and green.
  green_cols = ((g > r + 20) & (g > b + 8)).sum(axis=0) >= 0.2 * h
  # Preserve highlights. Bloom on a red lamp plus a protected left arrow
  # also spans the housing, especially at dusk.
  if (w >= 3 * h and r.max() < 220 and np.count_nonzero(red_cols) >= 1.7 * h
      and np.count_nonzero(green_cols) >= 0.75 * h and np.count_nonzero(green_cols | red_cols) >= 0.75 * w
      and np.count_nonzero(green_cols[:w // 2]) == 0):
    left_r = r[:, :w // 2]
    peak = int(left_r.max())
    # Exposure changes the absolute peak. Retain a lamp with a near-white
    # core relative to its own red peak even on an underexposed frame.
    if not np.any((left_r >= 0.9 * peak) & (g[:, :w // 2] >= 0.8 * peak)):
      return "text_band"

  # Multicolour LED rows or a segment cropped from a much wider pink display.
  if np.count_nonzero(red_cols) >= 0.75 * w:
    pink = (r > g + 22) & (b > g + 10) & (r > 120) & (b > 85)
    if (np.count_nonzero(pink) >= 0.15 * w * h and np.count_nonzero((b > r + 28) & (b > 110)) >= 0.15 * w * h
        and np.count_nonzero((r > 220) & (g > 160)) < 0.04 * w * h):
      return "led_rows"
    if x >= w and np.count_nonzero(red) >= 0.75 * w * h:
      rr, gg, bb = rgb[y:y2, x - w:x].astype(np.int16).transpose(2, 0, 1)
      if np.count_nonzero((rr > gg + 45) & (bb > gg + 50) & (bb > 150)) >= 0.2 * w * h:
        return "led_strip"
  if _outlined_disc(rgb, x, y, r, g, b):
    return "outlined_disc"
  pattern = _rim_by_plaque(rgb, x, y, r, g, b)
  if pattern is not None:
    return pattern
  # The lower row of text needs this many green columns on its own.
  # Most candidates have none even over the entire patch.
  pattern = _lettering(r, g, b) if np.count_nonzero(green_cols) > .5 * h else None
  if pattern and y2 < rgb.shape[0]:
    # A nearby green direction board can touch the housing after a shift.
    rr, gg, bb = rgb[y2:, x:x2].astype(np.int16).transpose(2, 0, 1)
    if np.count_nonzero((gg > rr + 22) & (gg > bb + 12)) >= .18 * gg.size:
      return None
  if pattern is None and _textured_disc(rgb, x, y, r, g, b):
    return "outlined_disc"
  return pattern


class SignAudit:
  """Compare per-track confirmation with suspect votes masked on a private copy.

  Only the recorder owns this state. A hit never changes the original votes,
  the signal state, the selected lamp, or its eligibility for release.
  """

  def __init__(self) -> None:
    self.hits: deque[tuple[int, float]] = deque(maxlen=128)
    self.pending: deque[dict] = deque(maxlen=128)

  def observe(self, rgb, geom: dict, tracks, boxes: dict, onset_strict: bool, *,
              relevant_track_id: int = -1, state: int = 0) -> dict:
    current = {}
    for track in tracks:
      box = boxes.get(track.track_id)
      if box is None or not track.votes:
        continue
      now, cls, prob = track.votes[-1]
      if cls not in tracker.RED_FAMILY:
        continue
      pattern = sign_pattern(rgb, box, geom)
      current[track.track_id] = (now, box, cls, None)
      if pattern is not None:
        self.hits.append((track.track_id, now))
      while self.hits and self.hits[0][1] <= now - tracker.CLASSIFIER_RED_CONFIRM_WINDOW_S:
        self.hits.popleft()
      times = {t for tid, t in self.hits if tid == track.track_id}
      if not times:
        continue
      # OFF keeps the vote timestamp and prevents the previous red vote
      # becoming the latest again. Never give a different track this mask.
      votes = deque((t, tracker.LampClass.OFF if t in times else c, p) for t, c, p in track.votes)
      shadow = replace(track, votes=votes)
      before = track.classifier_confirmed(now, onset_strict)
      after = shadow.classifier_confirmed(now, onset_strict)
      # The next admitted image may belong to a different track. Include
      # the actual selection and the evidence window at the time of the vote.
      evidence = [(float(t), int(c), float(p), t in times) for t, c, p in track.votes
                  if now - tracker.CLASSIFIER_RED_CONFIRM_WINDOW_S < t <= now]
      self.pending.append({
        "id": int(track.track_id), "t_mono": float(now), "box": list(box),
        "relevant_track_id": int(relevant_track_id), "state": int(state), "votes": evidence,
        "cls": int(cls), "prob": float(prob), "pattern": pattern, "onset_strict": bool(onset_strict),
        "red": before is not None and before[0] in tracker.RED_FAMILY,
        "shadow_red": after is not None and after[0] in tracker.RED_FAMILY,
        "likely": track.classifier_red_likely(now, onset_strict),
        "shadow_likely": shadow.classifier_red_likely(now, onset_strict),
      })
      current[track.track_id] = (now, box, cls, self.pending[-1])
    return current
