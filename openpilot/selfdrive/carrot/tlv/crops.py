"""Road-camera crop geometry and NV12 -> RGB conversion for the TLV detector.

Optional compiled conversion with a NumPy fallback. All public coordinates
are full-frame road-camera pixels; the model input is a 320x640 (H x W) RGB
uint8 NCHW tensor per CONTRACT.md.

Geometry per CONTRACT:
  FAR  = native-resolution 640x320 crop, effective focal 2648 px.
  NEAR = 1280x640 region downsampled x2, effective focal 1324 px.
The calibrated horizon sits at 75% of the crop height (clamped to the image).
Focal values scale with the actual frame width (1928 px reference).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openpilot.common.transformations.camera import get_view_frame_from_calib_frame

try:
  from openpilot.selfdrive.carrot.tlv._colors_native import convert_rows as _convert_rows
except ImportError:  # PC tools and checkouts without a native build
  _convert_rows = None

REFERENCE_WIDTH = 1928
REFERENCE_HEIGHT = 1208
FOCAL_REFERENCE_PX = 2648.0

MODEL_W = 640
MODEL_H = 320
HORIZON_CROP_FRACTION = 0.75
# Standstill/creep (CONTRACT.md): NEAR crop shifted up so the horizon sits at
# 90% of the crop height, covering overhead lights near the stop line.
STANDSTILL_HORIZON_CROP_FRACTION = 0.90

FAR_CROP = (640, 320)
NEAR_CROP = (1280, 640)

# Lamp-classifier crop (CONTRACT.md): housing box padded 25%, resized to 32x64.
LAMP_CROP_H = 32
LAMP_CROP_W = 64
LAMP_PAD_FRACTION = 0.25
MAX_LAMP_CROPS = 4


@dataclass(frozen=True)
class ViewGeometry:
  view: str
  x0: int
  y0: int
  w: int
  h: int
  scale: int
  focal_px: float

  @property
  def model_w(self) -> int:
    return self.w // self.scale

  @property
  def model_h(self) -> int:
    return self.h // self.scale


def focal_px_for_width(frame_width: int, reference_focal: float = FOCAL_REFERENCE_PX,
                       reference_width: int = REFERENCE_WIDTH) -> float:
  return float(reference_focal) * float(frame_width) / float(reference_width)


def horizon_row(rpy_calib, focal_px: float, width: int, height: int) -> float:
  """Pixel row where the calibrated road horizon projects (image centre fallback)."""
  centre = 0.5 * float(height)
  if rpy_calib is None or len(rpy_calib) != 3:
    return centre
  view_from_calib = get_view_frame_from_calib_frame(float(rpy_calib[0]), float(rpy_calib[1]), float(rpy_calib[2]), 0.0)[:, :3]
  forward_view = view_from_calib.dot(np.array([1.0, 0.0, 0.0]))
  if forward_view[2] <= 1e-3:
    return centre
  row = centre + focal_px * float(forward_view[1]) / float(forward_view[2])
  return float(row)


def vanishing_point(rpy_calib, focal_px: float, width: int, height: int) -> tuple[float, float]:
  """(foe_x, foe_y) of the calibrated camera axis, in full-frame pixels.

  foe_y is the horizon row; foe_x accounts for the calibration yaw only:
  x = width/2 + focal * tan(yaw) for a valid rpyCalib (common/transformations/camera.py), else the image centre.
  """
  y = horizon_row(rpy_calib, focal_px, width, height)
  x = 0.5 * float(width)
  if rpy_calib is not None and len(rpy_calib) == 3:
    yaw = float(rpy_calib[2])
    if np.isfinite(yaw):
      x = 0.5 * float(width) + float(focal_px) * float(np.tan(yaw))
  return float(x), float(y)


def _even_down(value: int) -> int:
  return int(value) - (int(value) & 1)


def _clamp_even(value: int, lo: int, hi: int) -> int:
  return max(_even_down(lo), min(_even_down(value), _even_down(hi)))


def _geometry(view: str, crop: tuple[int, int], horizon_y: float, width: int, height: int,
              focal_px: float, scale: int,
              horizon_fraction: float = HORIZON_CROP_FRACTION) -> ViewGeometry:
  w = min(_even_down(crop[0]), _even_down(width))
  h = min(_even_down(crop[1]), _even_down(height))
  x0 = _clamp_even((width - w) // 2, 0, width - w)
  y0 = _clamp_even(int(round(horizon_y - horizon_fraction * h)), 0, height - h)
  effective_focal = focal_px / scale if scale > 1 else focal_px
  return ViewGeometry(view=view, x0=x0, y0=y0, w=w, h=h, scale=scale, focal_px=float(effective_focal))


def far_geometry(horizon_y: float, width: int, height: int, focal_px: float,
                 horizon_fraction: float = HORIZON_CROP_FRACTION) -> ViewGeometry:
  return _geometry("far", FAR_CROP, horizon_y, width, height, focal_px, scale=1,
                   horizon_fraction=horizon_fraction)


def near_geometry(horizon_y: float, width: int, height: int, focal_px: float,
                  horizon_fraction: float = HORIZON_CROP_FRACTION) -> ViewGeometry:
  return _geometry("near", NEAR_CROP, horizon_y, width, height, focal_px, scale=2,
                   horizon_fraction=horizon_fraction)


def nv12_planes(data, width: int, height: int, stride: int, uv_offset: int):
  """Validated Y and UV plane views of a padded NV12 allocation."""
  if width <= 0 or height <= 0 or stride < width:
    raise ValueError("invalid NV12 dimensions or stride")
  if width % 2 or height % 2:
    raise ValueError("NV12 frame dimensions must be even")
  raw = np.frombuffer(data, dtype=np.uint8)
  y_size = stride * height
  uv_end = uv_offset + stride * (height // 2)
  if uv_offset < y_size or raw.size < uv_end:
    raise ValueError(f"short NV12 frame: {raw.size} < {uv_end}")
  y = raw[:y_size].reshape(height, stride)
  uv = raw[uv_offset:uv_end].reshape(height // 2, stride)
  return y, uv


def nv12_crop(y: np.ndarray, uv: np.ndarray, geom: ViewGeometry):
  """Visible crop planes; UV stays a byte view with interleaved U/V pairs."""
  y_roi = y[geom.y0:geom.y0 + geom.h, geom.x0:geom.x0 + geom.w]
  uv_roi = uv[geom.y0 // 2:(geom.y0 + geom.h) // 2, geom.x0:geom.x0 + geom.w]
  if geom.scale == 1:
    return np.ascontiguousarray(y_roi), np.ascontiguousarray(uv_roi)
  y_small = np.ascontiguousarray(y_roi[::2, ::2])
  h2, w2 = uv_roi.shape
  uv_pairs = uv_roi.reshape(h2, w2 // 2, 2)[::2, ::2, :]
  uv_small = np.ascontiguousarray(uv_pairs.reshape(h2 // 2, w2 // 2))
  return y_small, uv_small


def nv12_to_rgb(y: np.ndarray, uv: np.ndarray) -> np.ndarray:
  """NV12 (2x2 subsampled chroma, BT.601 limited range) to uint8 RGB (H, W, 3)."""
  y_f = y.astype(np.float32)
  h, w = y_f.shape
  pairs = uv.reshape(h // 2, w // 2, 2).astype(np.float32)
  u = np.repeat(np.repeat(pairs[:, :, 0], 2, axis=0), 2, axis=1) - 128.0
  v = np.repeat(np.repeat(pairs[:, :, 1], 2, axis=0), 2, axis=1) - 128.0
  c = np.maximum(y_f - 16.0, 0.0) * 1.164383
  r = c + 1.596027 * v
  g = c - 0.391762 * u - 0.812968 * v
  b = c + 2.017232 * u
  rgb = np.stack((r, g, b), axis=-1)
  return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


class FramePreprocessor:
  """Preallocated workspace for crop + NV12->RGB + NCHW packing.

  RESOURCE_BUDGET.md: every per-frame buffer is allocated once here; the hot
  path only writes into these arrays (ufunc out=, slice copies), so no per-frame
  numpy allocation happens. Instantiate once per process and reuse.

  Layout: the model input is MODEL_H x MODEL_W (320x640) for both views - FAR is
  a native crop, NEAR is a x2 decimation.
  """

  def __init__(self, model_h: int = MODEL_H, model_w: int = MODEL_W) -> None:
    self.model_h = int(model_h)
    self.model_w = int(model_w)
    h, w = self.model_h, self.model_w
    self.y_crop = np.empty((h, w), dtype=np.uint8)
    self.uv_pairs = np.empty((h // 2, w // 2, 2), dtype=np.uint8)
    self._rgb = np.empty((1, 3, h, w), dtype=np.uint8)
    self._rgb_rows: tuple[int, int] | None = None
    self._convert_rows = _convert_rows if w % 4 == 0 else None
    if self._convert_rows is not None:
      return
    self._yf = np.empty((h, w), dtype=np.float32)
    self._uf = np.empty((h, w), dtype=np.float32)
    self._vf = np.empty((h, w), dtype=np.float32)
    self._cf = np.empty((h, w), dtype=np.float32)
    self._rf = np.empty((h, w), dtype=np.float32)
    self._gf = np.empty((h, w), dtype=np.float32)
    self._bf = np.empty((h, w), dtype=np.float32)
    self._tf = np.empty((h, w), dtype=np.float32)

  def model_input_from_frame(self, data, width: int, height: int, stride: int, uv_offset: int,
                             geom: ViewGeometry) -> np.ndarray:
    """Copy the crop out of `data` and write the NCHW input into the workspace.

    The returned array never references `data`, so the caller can release the
    VisionIPC buffer as soon as this returns (RESOURCE_BUDGET.md: VisionIPC).
    """
    self.capture_nv12(data, width, height, stride, uv_offset, geom)
    return self.model_input

  def capture_nv12(self, data, width: int, height: int, stride: int, uv_offset: int, geom: ViewGeometry) -> None:
    """Own the new frame before releasing VisionIPC. Invalidate all RGB rows."""
    self._rgb_rows = None
    if geom.model_h != self.model_h or geom.model_w != self.model_w:
      raise ValueError(f"geometry {geom.model_w}x{geom.model_h} does not fit workspace {self.model_w}x{self.model_h}")
    y, uv = nv12_planes(data, width, height, stride, uv_offset)
    self._crop_into(y, uv, geom)

  @property
  def model_input(self) -> np.ndarray:
    """Detector and recorder always get a complete frame."""
    self._ensure_rows(0, self.model_h)
    return self._rgb

  def take_lamp_rows(self, ys: np.ndarray, out: np.ndarray) -> None:
    # The crop builder samples in ascending order. NV12 chroma covers pairs
    # of rows, so expand the half-open interval to even boundaries.
    self._ensure_rows(int(ys[0]) & ~1, (int(ys[-1]) + 2) & ~1)
    np.take(self._rgb[0], ys, axis=1, out=out)

  def rgb_rows(self, start: int, stop: int) -> np.ndarray:
    """Current HWC rows for a local inspection before the next capture."""
    if not 0 <= start < stop <= self.model_h:
      raise ValueError("invalid RGB row interval")
    self._ensure_rows(start & ~1, (stop + 1) & ~1)
    return self._rgb[0, :, start:stop].transpose(1, 2, 0)

  def _ensure_rows(self, start: int, stop: int) -> None:
    # Keep a single continuous band per frame. Subsequent lights, or an
    # accepted recording, only pay for the missing rows on either side.
    if self._rgb_rows is None:
      self._nv12_to_nchw_into(start, stop)
      self._rgb_rows = start, stop
      return
    lo, hi = self._rgb_rows
    if start < lo:
      self._nv12_to_nchw_into(start, lo)
      lo = start
    if stop > hi:
      self._nv12_to_nchw_into(hi, stop)
      hi = stop
    self._rgb_rows = lo, hi

  def _crop_into(self, y: np.ndarray, uv: np.ndarray, geom: ViewGeometry) -> None:
    x, y0, step = geom.x0, geom.y0, geom.scale
    np.copyto(self.y_crop, y[y0:y0 + geom.h:step, x:x + geom.w:step])
    # Copy each interleaved U,V pair as one unit. Slice off row padding
    # before the view so an odd camera stride is also valid. Identical
    # dtypes on both ends preserve byte order without a conversion.
    pairs = uv[y0 // 2:(y0 + geom.h) // 2:step, x:x + geom.w].view(np.uint16)
    np.copyto(self.uv_pairs.view(np.uint16)[:, :, 0], pairs[:, ::step])

  def _nv12_to_nchw_into(self, start: int, stop: int) -> None:
    if self._convert_rows is not None:
      self._convert_rows(self.y_crop, self.uv_pairs, self._rgb, start, stop)
      return
    rows = slice(start, stop)
    yf, uf, vf, cf = self._yf[rows], self._uf[rows], self._vf[rows], self._cf[rows]
    np.copyto(yf, self.y_crop[rows], casting="unsafe")
    yf -= 16.0
    np.maximum(yf, 0.0, out=yf)
    np.multiply(yf, 1.164383, out=cf)
    uv = self.uv_pairs[start // 2:stop // 2]
    for buf, src in ((uf, uv[:, :, 0]), (vf, uv[:, :, 1])):
      np.copyto(buf[0::2, 0::2], src, casting="unsafe")
      np.copyto(buf[0::2, 1::2], src, casting="unsafe")
      np.copyto(buf[1::2, 0::2], src, casting="unsafe")
      np.copyto(buf[1::2, 1::2], src, casting="unsafe")
      buf -= 128.0
    rf, gf, bf, tf = self._rf[rows], self._gf[rows], self._bf[rows], self._tf[rows]
    np.multiply(vf, 1.596027, out=rf)
    np.add(rf, cf, out=rf)
    np.multiply(uf, -0.391762, out=gf)
    np.multiply(vf, -0.812968, out=tf)
    np.add(gf, tf, out=gf)
    np.add(gf, cf, out=gf)
    np.multiply(uf, 2.017232, out=bf)
    np.add(bf, cf, out=bf)
    np.clip(rf, 0.0, 255.0, out=rf)
    np.clip(gf, 0.0, 255.0, out=gf)
    np.clip(bf, 0.0, 255.0, out=bf)
    np.copyto(self._rgb[0, 0, rows], rf, casting="unsafe")
    np.copyto(self._rgb[0, 1, rows], gf, casting="unsafe")
    np.copyto(self._rgb[0, 2, rows], bf, casting="unsafe")


class LampCropBuffer:
  """Preallocated [MAX_LAMP_CROPS, 3, 32, 64] uint8 builder for the classifier.

  Each crop is the track box padded by 25% and resized nearest into 32x64, in
  the CURRENT view's model space (640x320). Buffers are allocated once; build()
  only writes into them (np.take with out=).
  """

  def __init__(self, max_tracks: int = MAX_LAMP_CROPS) -> None:
    self.max_tracks = int(max_tracks)
    self.crops = np.zeros((self.max_tracks, 3, LAMP_CROP_H, LAMP_CROP_W), dtype=np.uint8)
    self._rows = np.empty((3, LAMP_CROP_H, MODEL_W), dtype=np.uint8)
    self._ys = np.empty(LAMP_CROP_H, dtype=np.intp)
    self._xs = np.empty(LAMP_CROP_W, dtype=np.intp)
    self.filled_indices: list[int] = []

  def build(self, model_input: np.ndarray | FramePreprocessor, geom: ViewGeometry,
            boxes) -> tuple[np.ndarray, int]:
    """Write up to max_tracks lamp crops; returns (crops [4,3,32,64], count)."""
    if isinstance(model_input, FramePreprocessor):
      if (model_input.model_h, model_input.model_w) != (MODEL_H, MODEL_W):
        raise ValueError("unexpected lamp workspace dimensions")
      image = model_input
    else:
      if model_input.shape != (1, 3, MODEL_H, MODEL_W):
        raise ValueError(f"unexpected model input shape {model_input.shape}")
      image = model_input[0]
    self.filled_indices = []
    count = 0
    for idx, box in enumerate(boxes):
      if count >= self.max_tracks:
        break
      if self._fill_crop(image, geom, box, count):
        self.filled_indices.append(idx)
        count += 1
    return self.crops, count

  def _fill_crop(self, image: np.ndarray | FramePreprocessor, geom: ViewGeometry, box, slot: int) -> bool:
    x1 = (box[0] - geom.x0) / geom.scale
    y1 = (box[1] - geom.y0) / geom.scale
    x2 = (box[2] - geom.x0) / geom.scale
    y2 = (box[3] - geom.y0) / geom.scale
    pad_x = LAMP_PAD_FRACTION * max(0.0, x2 - x1)
    pad_y = LAMP_PAD_FRACTION * max(0.0, y2 - y1)
    x1, x2 = x1 - pad_x, x2 + pad_x
    y1, y2 = y1 - pad_y, y2 + pad_y
    if not (np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2)):
      return False
    if x2 <= 0.0 or y2 <= 0.0 or x1 >= MODEL_W or y1 >= MODEL_H:
      return False
    x1 = max(x1, 0.0)
    y1 = max(y1, 0.0)
    x2 = min(x2, float(MODEL_W))
    y2 = min(y2, float(MODEL_H))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
      return False
    for i in range(LAMP_CROP_H):
      self._ys[i] = min(MODEL_H - 1, int(y1 + (i + 0.5) * (y2 - y1) / LAMP_CROP_H))
    for j in range(LAMP_CROP_W):
      self._xs[j] = min(MODEL_W - 1, int(x1 + (j + 0.5) * (x2 - x1) / LAMP_CROP_W))
    if isinstance(image, FramePreprocessor):
      image.take_lamp_rows(self._ys, self._rows)
    else:
      np.take(image, self._ys, axis=1, out=self._rows)
    np.take(self._rows, self._xs, axis=2, out=self.crops[slot])
    return True


def model_input_from_frame(data, width: int, height: int, stride: int, uv_offset: int,
                           geom: ViewGeometry, workspace: FramePreprocessor | None = None) -> np.ndarray:
  """Crop + convert one NV12 frame into the [1, 3, 320, 640] uint8 NCHW input.

  With `workspace` the result is written into its preallocated arrays (no
  per-frame allocation); without one a fresh workspace is allocated per call
  (PC convenience only - never do that in the tlvd hot path).
  """
  if workspace is None:
    workspace = FramePreprocessor()
  return workspace.model_input_from_frame(data, width, height, stride, uv_offset, geom)


def map_model_box_to_full(box: tuple[float, float, float, float], geom: ViewGeometry) -> tuple[float, float, float, float]:
  """Model-space xyxy (640x320) to full-frame pixel xyxy."""
  scale = float(geom.scale)
  return (
    geom.x0 + box[0] * scale,
    geom.y0 + box[1] * scale,
    geom.x0 + box[2] * scale,
    geom.y0 + box[3] * scale,
  )
