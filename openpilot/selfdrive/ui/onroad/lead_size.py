"""How wide and how tall the car ahead is, measured in the camera picture where the radar says it stands.

A car's size does not change while we follow it, so the picture is read a few times a second only and the readings are
averaged per car, in metres. Every edge comes with its own spread, and readings of one car err alike: many of them are
worth little more than one. So the average is weighed against what vehicles are like, an ordinary car or a large one,
and a car that cannot be read keeps the size of an ordinary one. For the on-road screen only; nothing here reaches the
controls.
"""
from pathlib import Path

import numpy as np

CELLS = 64
CELL = 0.075  # m
LEFT, TOP = -2.4, 4.3  # the window: metres right of the lead's point on the road, metres above it
PERIOD = 0.25  # s between two readings
CAMERA_BEHIND_RADAR = 1.52  # m
MIN_DIST, MAX_DIST = 2.5, 100.0  # m

DEFAULT_W, DEFAULT_H = 1.85, 1.5  # m, an ordinary car
# What the recorded drives had ahead: how common, width and height with their spreads (m).
KINDS = (
  (0.82, 1.83, 0.14, 1.50, 0.18),  # cars
  (0.13, 1.95, 0.20, 1.95, 0.15),  # vans, small trucks
  (0.05, 2.40, 0.25, 3.00, 0.50),  # trucks, buses
)
SHARED = 0.7  # part of a reading's error that all readings of the same car have in common
MIN_SPREAD = 0.08  # m, the best a single reading is trusted
MEMORY = 24.0  # readings: older ones fade out, so a wrong start is forgotten
PLACE_MEMORY = 0.5  # the same for where the radar's point lies on the car, which wanders within seconds
W_RANGE, H_RANGE = (1.4, 2.8), (1.1, 4.2)  # m
SIDE_MAX, FOOT_MAX = 1.1, 0.5  # m, the lead's point can be off the middle of the car
LOST = 1.5  # s without the lead before its size is dropped
GLIDE = 0.2  # s, how quickly the drawn size follows the measured one

WEIGHTS = Path(__file__).parent / "lead_size.npz"


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
  """Stride-2 convolution with ReLU, on (H, W, C); w is (k * k * C, out)."""
  p = k // 2
  x = np.pad(x, ((p, p), (p, p), (0, 0)))
  v = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(0, 1))[::2, ::2]
  h, n = v.shape[:2]
  y = np.ascontiguousarray(v).reshape(h * n, -1) @ w
  y += b
  np.maximum(y, 0.0, out=y)
  return y.reshape(h, n, -1)


class SizeNet:
  """Four small convolutions; edges (left, right, roof, foot) in metres of the window and the log of their spread."""

  def __init__(self, path: Path = WEIGHTS):
    with np.load(path) as f:
      self._w = {k: f[k].astype(np.float32) for k in f.files}

  def __call__(self, patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = self._w
    x = np.log(patch.astype(np.float32) + 6.0)
    x = ((x - x.mean()) / (x.std() + 0.15))[:, :, None]
    for i, k in enumerate((5, 3, 3, 3), 1):
      x = _conv(x, w[f"c{i}w"], w[f"c{i}b"], k)
    x = np.maximum(x.transpose(2, 0, 1).reshape(-1) @ w["f1w"] + w["f1b"], 0.0)
    out = x @ w["f2w"] + w["f2b"]
    return out[:4], np.exp(np.clip(out[4:], -4.0, 2.0))


def window(luma, width: int, height: int, stride: int, cx: float, foot: float, scale: float) -> np.ndarray | None:
  """The window round the lead as CELLS x CELLS mean grey values. cx, foot: its road point in pixels; scale: pixels per metre."""
  luma = np.asarray(luma)  # the camera hands out a memoryview; no copy is made
  step = CELL * scale
  n = int(np.clip(round(step), 1, 4))
  at = (np.arange(CELLS * n) + 0.5) * (step / n)
  cols = np.floor(cx + LEFT * scale + at).astype(np.intp)
  rows = np.floor(foot - TOP * scale + at).astype(np.intp)
  col_in, row_in = (cols >= 0) & (cols < width), (rows >= 0) & (rows < height)
  if col_in.mean() < 0.5 or row_in.mean() < 0.35:
    return None
  c0, c1 = np.flatnonzero(col_in)[[0, -1]]
  r0, r1 = np.flatnonzero(row_in)[[0, -1]]
  out = np.zeros((CELLS * n, CELLS * n), dtype=np.uint8)
  out[r0:r1 + 1, c0:c1 + 1] = luma[(rows[r0:r1 + 1, None] * stride + cols[None, c0:c1 + 1])]
  if n == 1:
    return out
  return out.reshape(CELLS, n, CELLS, n).mean(axis=(1, 3), dtype=np.float32)


class _Mean:
  """Running mean of one number, each reading weighted by how sure it was."""

  def __init__(self, value: float = 0.0, spread: float = 1e3):
    self.value, self._weight, self._count = value, 1.0 / spread ** 2, 0.0

  def add(self, value: float, spread: float, memory: float) -> None:
    w = 1.0 / max(spread, MIN_SPREAD) ** 2
    keep = min(1.0, memory / max(self._count, 1.0))
    self._weight = self._weight * keep + w
    self._count = self._count * keep + 1.0
    self.value += (value - self.value) * w / self._weight

  @property
  def variance(self) -> float:
    """Of the mean, with the part that does not average out."""
    n = max(self._count, 1.0)
    return n / self._weight * (SHARED + (1.0 - SHARED) / n)


def likely_size(width: _Mean, height: _Mean) -> tuple[float, float]:
  """The readings weighed against each kind of vehicle, and the kinds by how well they explain the readings."""
  odds, sizes = [], []
  for share, w, w_spread, h, h_spread in KINDS:
    chance, size = np.log(share), []
    for read, usual, spread in ((width, w, w_spread), (height, h, h_spread)):
      own, var = spread ** 2, read.variance
      chance -= 0.5 * ((read.value - usual) ** 2 / (own + var) + np.log(own + var))
      size.append((usual * var + read.value * own) / (own + var))
    odds.append(chance)
    sizes.append(size)
  part = np.exp(np.array(odds) - max(odds))
  w, h = part @ np.array(sizes) / part.sum()
  return float(w), float(h)


class LeadSize:
  """Size of the lead, and where its middle and wheels are against the radar's point; all in metres."""

  def __init__(self, net=None):
    self._net = net
    self._track = -2
    self._dist = 0.0
    self._seen = self._read = self._shown = -1e9
    self._reset()

  def _reset(self) -> None:
    self._w, self._h = _Mean(), _Mean()
    self._side, self._foot = _Mean(0.0, 0.3), _Mean(0.0, 0.1)
    self._size = DEFAULT_W, DEFAULT_H
    self.width, self.height, self.side, self.foot = DEFAULT_W, DEFAULT_H, 0.0, 0.0
    self.readings = 0

  def follow(self, track: int, dist: float, now: float) -> bool:
    """Take the lead of this frame; True when it is another car than before."""
    lost = now - self._seen > LOST
    jumped = abs(dist - self._dist) > max(4.0, 0.25 * self._dist)
    # A track number belongs to one car. The stock radar and the camera have none: a jump in distance is another car.
    # Going between the two at the same distance is the same car seen by something else.
    other = lost or jumped or (track >= 1 and self._track >= 1 and track != self._track and abs(dist - self._dist) > 1.5)
    if other:
      self._reset()
    self._track, self._dist, self._seen = track, dist, now
    return other

  def due(self, now: float) -> bool:
    return MIN_DIST < self._dist < MAX_DIST and now - self._read >= PERIOD

  def read(self, patch: np.ndarray | None, now: float) -> None:
    self._read = now
    if patch is None:
      return
    if self._net is None:
      self._net = SizeNet()
    (left, right, roof, foot), spread = self._net(patch)
    self.take(left, right, roof, foot, spread)

  def take(self, left: float, right: float, roof: float, foot: float, spread) -> None:
    self.readings += 1
    self._w.add(float(np.clip(right - left, *W_RANGE)), float(np.hypot(spread[0], spread[1])), MEMORY)
    self._h.add(float(np.clip(roof - foot, *H_RANGE)), float(np.hypot(spread[2], spread[3])), MEMORY)
    self._size = likely_size(self._w, self._h)
    self._side.add(float(np.clip((left + right) / 2.0, -SIDE_MAX, SIDE_MAX)), float(np.hypot(spread[0], spread[1])) / 2.0, PLACE_MEMORY)
    self._foot.add(float(np.clip(foot, -FOOT_MAX, FOOT_MAX)), float(spread[3]), PLACE_MEMORY)

  def glide(self, now: float) -> None:
    """Let the drawn figures follow the measured ones without a step."""
    k = 1.0 if now - self._shown > 1.0 else 1.0 - np.exp(-(now - self._shown) / GLIDE)
    self._shown = now
    self.width += (self._size[0] - self.width) * k
    self.height += (self._size[1] - self.height) * k
    self.side += (self._side.value - self.side) * k
    self.foot += (self._foot.value - self.foot) * k
