"""Tells other red things from a signal: lamps of trucks and buses, message boards, shop lights,
signs, beacons. The lamp classifier only sees the lamp itself and reads them as a red light.

A small network looks at the light and its surroundings, 13.5 x 6.2 box heights, always
at the same scale and with the light at the same place. The answer is a score, above 0 it
is something else than a signal. tracker.OTHER_MIN_SCORE says what happens then. Pixels outside
the model view are black, as they were in training. models/README.md has the training data
and the measured error rates.
"""
from __future__ import annotations

import numpy as np

from openpilot.selfdrive.carrot.tlv import backends, lookalikes
from openpilot.selfdrive.carrot.tlv.refine import cv2

CROP_H, CROP_W = 80, 176
BOX_H = 13.             # height of the box in the crop
BOX_X, BOX_Y = 79., 34.   # centre of the box in the crop
MAX_LIGHTS = 2   # in one frame; the light that is followed comes first. Time on the C3X: `board_ms` in the vote records


class BoardNet(backends.OnnxCpuBackend):
  def __init__(self, model_path: str = backends.BUNDLED_BOARD) -> None:
    if cv2 is None:
      raise backends.BackendError("cv2 is not available")
    super().__init__(model_path, param_name="picture model")
    self._crops = np.zeros((MAX_LIGHTS, 3, CROP_H, CROP_W), dtype=np.uint8)
    for count in range(1, MAX_LIGHTS + 1):
      self._scores(count)   # compile before the first real light

  def _scores(self, count: int) -> np.ndarray:
    scores = np.asarray(self.infer(self._crops[:count])[0]).reshape(-1)
    if len(scores) != count or not np.isfinite(scores).all():
      raise backends.BackendError("invalid picture scores")
    return scores

  def looks(self, view, boxes, geom) -> list[float | None]:
    """A score for each box, None for a box that is cut off or has no usable size."""
    scores: list[float | None] = [None] * len(boxes)
    seen = []
    for i, box in enumerate(boxes):
      if len(seen) < MAX_LIGHTS and lookalikes.in_view(view, box, geom) is not None:
        crop_into(view, box, geom, self._crops[len(seen)])
        seen.append(i)
    if seen:
      for i, score in zip(seen, self._scores(len(seen)), strict=True):
        scores[i] = float(score)
    return scores


def crop_into(view, box, geom, out: np.ndarray) -> None:
  """The picture around the box, at the scale and place that the network knows."""
  x1, y1, x2, y2 = ((v - o) / geom.scale for v, o in zip(box, (geom.x0, geom.y0, geom.x0, geom.y0), strict=True))
  step = max(y2 - y1, 6.) / BOX_H   # view pixels per crop pixel
  left, top = .5 * (x1 + x2) - BOX_X * step, .5 * (y1 + y2) - BOX_Y * step
  first, last = max(0, int(top) - 2), min(view.model_h, int(top + CROP_H * step) + 3)
  # Crop pixel centres in the rows that were read
  matrix = np.array([[step, 0., left + .5 * step - .5], [0., step, top + .5 * step - .5 - first]])
  picture = cv2.warpAffine(np.ascontiguousarray(view.rgb_rows(first, last)), matrix, (CROP_W, CROP_H),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
  np.copyto(out, picture.transpose(2, 0, 1))
