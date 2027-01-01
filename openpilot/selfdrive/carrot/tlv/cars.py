"""Cars far ahead in the road picture, for the lane of far radar cars (radar_motion/car_sight.py)
and for standing and much slower cars the radar does not have yet (radar_motion/picture_closing.py).

The front radar knows how far a car at 100 to 175 m is and how fast, but it reports
the side about 0.9 s late, up to a lane off in a bend. The picture has the side.
This network runs on the far view the light detector has just looked at.

The lights come first. They never wait for a look: it runs in a thread, its boxes go out
with a later message, and its processor time does not count against the credit of the
lights: 5 ms for a look, 1 % of a core. It must fit in before the next light; looks that
keep taking longer end it. The server starts before the lights so that their own check
covers both, and it stays off for good once the lights lost the DSP in a drive with it.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import math
import os
import time
from collections import deque

import numpy as np

from openpilot.selfdrive.carrot.tlv import backends, crops, resources
from openpilot.selfdrive.carrot.tlv.decode import REG_MAX, _nms

DLC = os.path.join(os.path.dirname(backends.DSP_DLC), "car_detector_q.dlc")
MIN_SPEED_KPH = 40.0      # picture_closing.py starts at 45 and goes on down to here, car_sight.py needs 60
INTERVAL_S = 0.4          # looks right after each other make the same mistakes
FRAME_WIDTH = 1928        # car_sight.py knows this camera only
SLACK_S = 0.02            # the ticks of the 10 Hz loop jitter
LATEST_START_S = 0.06     # of the 0.1 s between two lights
SLOW_MS = 60.0            # then the next light needs the DSP too: it prepares its picture for 20 ms first
MAX_SLOW = 10             # of the last 100 looks
MIN_SCORE = 0.25
MAX_BOXES = 16
OVERLAP = 0.6             # cars in a row cover each other more than lamps do
MIN_FREE_BYTES = 850 * resources.MB   # to start
KEEP_FREE_BYTES = 700 * resources.MB  # to go on: the lights pause below 600, and the server gives back about 85
MAX_FAILURES = 3
GOOD_LOOKS = 3000         # about ten minutes: earlier failures were not the network's fault
FIRST_LOOK_TIMEOUT_S = 2.0
STRIDES = (8, 16, 32)
_MIN_LOGIT = math.log(MIN_SCORE / (1.0 - MIN_SCORE))
_BINS = np.arange(REG_MAX, dtype=np.float32)[None, :, None]


class CarBackend(backends.DspBackend):
  """The server of the lights with another network, and without a CPU detector behind it."""
  dlc = DLC
  shm_name = "cars"
  ready_timeout_s = 10.0
  frame_timeout_s = 0.5
  after_failure = "cars are off"

  def __init__(self, **kwargs) -> None:
    super().__init__(backends.BUNDLED_DETECTOR, **kwargs)

  def warmup(self) -> None:
    self.frame_timeout_s = FIRST_LOOK_TIMEOUT_S
    super().warmup()
    del self.frame_timeout_s

  def _switch_to_fallback(self, reason: str) -> None:
    self._reap()
    self._close_shm()
    self._active = "off"
    self.fallback_reason = " | ".join(filter(None, (str(reason), self._server_log_tail())))
    raise backends.BackendError(self.fallback_reason)


def decode(heads) -> list[tuple[float, float, float, float, float]]:
  """(x1, y1, x2, y2, score) in view pixels, best first. Only cells above the limit are decoded."""
  boxes, scores = [], []
  for stride, box, cls in zip(STRIDES, heads[::2], heads[1::2], strict=True):
    logits = cls[0, 0].ravel()
    cells = np.flatnonzero(logits > _MIN_LOGIT)
    if not len(cells):
      continue
    sides = box[0].reshape(4, REG_MAX, -1)[:, :, cells]
    sides = np.exp(sides - sides.max(axis=1, keepdims=True))
    left, top, right, bottom = (sides * _BINS).sum(axis=1) / sides.sum(axis=1)
    row, column = np.divmod(cells, cls.shape[-1])
    boxes.append(np.stack([column + .5 - left, row + .5 - top, column + .5 + right, row + .5 + bottom], axis=1) * stride)
    scores.append(1.0 / (1.0 + np.exp(-logits[cells])))
  if not boxes:
    return []
  box, score = np.concatenate(boxes), np.concatenate(scores)
  keep = _nms(box, score, np.zeros(len(box)), OVERLAP, MAX_BOXES)
  box = box[keep].clip(0, (crops.MODEL_W, crops.MODEL_H) * 2)
  return [(*map(float, b), float(s)) for b, s in zip(box, score[keep], strict=True) if b[2] > b[0] and b[3] > b[1]]


class CarFinder:
  def __init__(self, make=CarBackend) -> None:
    self._make = make
    self._server = None
    self._thread = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="cars")   # the only user of the running server
    self._look: concurrent.futures.Future | None = None
    self._copy_s = self._find_s = 0.0   # one for each thread
    self.on = False
    self.reason = ""
    self.network = ""
    self._tried = False        # in this drive, even if it failed or ended since
    self._last = -math.inf
    self._looks = 0
    self._slow: deque[bool] = deque(maxlen=100)

  @property
  def state(self) -> str:
    return f"on {self.network}" if self.on else f"off: {self.reason}"

  # -- start and end ----------------------------------------------------------

  def _failures(self, add: int = 0) -> int:
    """Failures of this network on this device, kept over restarts."""
    count = 0
    try:
      path = os.path.join(backends.DSP_CACHE_ROOT, f"cars_failed_{self.network}")
      if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
          count = int(f.read() or 0)
      if count + add != count and count + add >= 0:
        os.makedirs(backends.DSP_CACHE_ROOT, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
          f.write(str(count + add))
    except (OSError, ValueError):
      pass
    return count + add

  def start(self, free_bytes: int | None) -> None:
    """Blocks for a few seconds. Never raises."""
    try:
      with open(CarBackend.dlc, "rb") as f:
        self.network = hashlib.sha256(f.read()).hexdigest()[:12]
    except OSError:
      self.reason = "no network"
      return
    if free_bytes is not None and free_bytes < MIN_FREE_BYTES:
      self.reason = f"memory:{free_bytes // resources.MB}MB"
    elif self._failures() >= MAX_FAILURES:
      self.reason = "failed before"
    else:
      try:
        self._thread.submit(int).result(timeout=1.0)   # without this thread nobody could end the server either
        self._tried = True
        self._server = self._make()
        self._server.warmup()
        self.on = True
      except Exception as exc:
        self.close(str(exc), failures=1)
    print(f"tlvd: cars {self.state}", flush=True)

  def close(self, reason: str = "closed", wait: bool = True, failures: int = 0) -> None:
    """No more looks. The server ends after one that still runs, without `wait` nobody waits for that."""
    self.on, self.reason, self._look = False, reason, None
    if self._server is not None or failures:
      self._later(self._end, failures, wait=wait)

  def _end(self, failures: int) -> None:
    try:
      if self._server is not None:
        self._server.close()   # first: the lights may be waiting for the DSP
    finally:
      if failures:
        self._failures(add=failures)

  def _later(self, job, *args, wait: bool = False) -> None:
    """In the thread of the looks: neither files nor a server that hangs take time from the lights."""
    try:
      done = self._thread.submit(job, *args)
    except RuntimeError:   # this process ends, and the server with it
      return
    if wait:
      concurrent.futures.wait([done], timeout=5.0)

  def lights_lost(self, wait: bool = False) -> bool:
    """The DSP failed for the lights in a drive with this server: never beside them again.
    A stall can hit the cars first, so it counts after their end too. False without a server."""
    if not self._tried:
      return False
    self._tried = False
    self.close("lights lost the DSP", wait, MAX_FAILURES)
    return True

  def cpu_seconds(self) -> float:
    """Processor time of the looks inside this process. The server is a process of its own."""
    return self._copy_s + self._find_s

  # -- looking ------------------------------------------------------------------

  def due(self, now: float, v_ego_kph: float, tick_s: float = 0.0) -> bool:
    """`tick_s`: what this tick has taken so far."""
    return (self.on and self._look is None and v_ego_kph >= MIN_SPEED_KPH
            and now - self._last >= INTERVAL_S - SLACK_S and tick_s <= LATEST_START_S)

  def look(self, now: float, picture: np.ndarray, geom: crops.ViewGeometry, frame_id: int) -> None:
    """Starts a look and returns; the lights go on using `picture`. `now`: when this tick began (monotonic)."""
    began = time.thread_time()
    self._last = now
    self._look = self._thread.submit(self._timed_find, now, time.monotonic(), picture.copy(), geom, frame_id)
    self._copy_s += time.thread_time() - began

  def _timed_find(self, *args) -> tuple[int, list, float, float, float, float]:
    began = time.thread_time()
    try:
      return self._find(*args)
    finally:
      self._find_s += time.thread_time() - began

  def _find(self, tick: float, started: float, picture: np.ndarray, geom: crops.ViewGeometry,
            frame_id: int) -> tuple[int, list, float, float, float, float]:
    now = time.monotonic()
    if now - tick > LATEST_START_S:   # held up since `due`: the next light comes first
      return 0, [], (now - started) * 1000.0, 0.0, 0.0, 0.0
    boxes = [(*crops.map_model_box_to_full(box[:4], geom), box[4]) for box in decode(self._server.infer(picture))]
    return frame_id, boxes, (time.monotonic() - started) * 1000.0, geom.x0, geom.y0, float(picture[..., ::4, ::4].mean())

  def take(self) -> tuple[int, list, float, float, float, float]:
    """(frame id, boxes, ms, left and top edge and light of the view) of a finished look, once; frame id 0 without one. Never raises."""
    nothing = 0, [], 0.0, 0.0, 0.0, 0.0
    if self._look is None or not self._look.done():
      return nothing
    look, self._look = self._look, None
    if look.exception() is not None:
      self.close(str(look.exception()), wait=False, failures=1)
      return nothing
    self._looks += 1
    self._slow.append(look.result()[2] > SLOW_MS)
    if sum(self._slow) >= MAX_SLOW:
      self.close(f"slow: {look.result()[2]:.0f} ms", wait=False, failures=1)
    elif self._looks == GOOD_LOOKS:
      self._later(lambda: self._failures(add=-self._failures()))
    return look.result()
