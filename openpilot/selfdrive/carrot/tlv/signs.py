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


def sign_pattern(rgb: np.ndarray | FramePreprocessor, box, geom: dict) -> str | None:
  """Map one full-frame track to a complete patch in the current recorder view."""
  scale = geom["scale"]
  if scale not in (1, 2) or len(box) != 4 or not all(math.isfinite(v) for v in box):
    return None
  x, y, x2, y2 = (round((v - geom[axis]) / scale) for v, axis in zip(box, ("x0", "y0", "x0", "y0"), strict=True))
  w, h = x2 - x, y2 - y
  height, width = (rgb.model_h, rgb.model_w) if isinstance(rgb, FramePreprocessor) else rgb.shape[:2]
  if (x < 0 or y < 0 or x2 > width or y2 > height
      or not 6 <= h <= 48 or not 1.6 * h <= w <= 5 * h):
    return None
  if isinstance(rgb, FramePreprocessor):
    top = max(0, y - h // 2)
    rgb = rgb.rgb_rows(top, min(height, y2 + h // 2))
    y, y2 = y - top, y2 - top
  r, g, b = rgb[y:y2, x:x2].astype(np.int16).transpose(2, 0, 1)
  red = (r > g + 25) & (r > b + 12)
  red_cols = red.sum(axis=0) >= 0.2 * h
  if np.count_nonzero(red_cols) < 0.45 * w:
    return None

  # A bright core inside the red patch, plus a separate yellow plaque.
  # A saturated red lamp by itself can also have a large white core.
  if w <= 2.6 * h and np.count_nonzero((r > 215) & (g > 160) & (b > 118)) >= 0.18 * w * h:
    if y >= h // 2 and y2 + h // 2 <= rgb.shape[0] and x2 + 3 * h <= rgb.shape[1]:
      strip = rgb[y - h // 2:y2 + h // 2]
      # Preserve the trailing edge as the gap widens on approach.
      if _yellow_panel(strip[:, x2:x2 + 4 * h], h):
        if (_another_red(strip[:, max(0, x - 10 * h):max(0, x - h // 2)], h)
            or _another_red(strip[:, x2 + h // 2:x2 + 10 * h], h)):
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
      r, g, b = rgb[y:y2, x - w:x].astype(np.int16).transpose(2, 0, 1)
      if np.count_nonzero((r > g + 45) & (b > g + 50) & (b > 150)) >= 0.2 * w * h:
        return "led_strip"
  return None


class SignAudit:
  """Compare per-track confirmation with suspect votes masked on a private copy.

  Only the recorder owns this state. A hit never changes the original votes,
  the signal state, the selected lamp, or its eligibility for release.
  """

  def __init__(self) -> None:
    self.hits: deque[tuple[int, float]] = deque(maxlen=128)
    self.pending: deque[dict] = deque(maxlen=128)

  def observe(self, rgb, geom: dict, tracks, boxes: dict, onset_strict: bool, *,
              relevant_track_id: int = -1, state: int = 0) -> None:
    for track in tracks:
      box = boxes.get(track.track_id)
      if box is None or not track.votes:
        continue
      now, cls, prob = track.votes[-1]
      if cls not in tracker.RED_FAMILY:
        continue
      pattern = sign_pattern(rgb, box, geom)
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
