"""C3X-native training-data recorder for tlvd (W129: active whenever tlvd runs).

Records exactly the 640x320 RGB model input the detector just saw, one JPEG per
saved unit plus one metadata line in <session>/index.jsonl. The hot path only
copies the model input into a preallocated 4-slot ring and hands a metadata dict
to a single daemon writer thread, which does the JPEG encode, the file write and
the storage-cap checks. Nothing here may slow the tlvd frame loop: every public
call is defensive, and offer() returns False instead of raising.

Sampling (decided on the hot path with cheap comparisons only):
  light      >=1 det OR >=1 track OR red_likely OR state != none:
             at most 1 per 0.5 s while v_ego >= 1 m/s, 1 per 3 s below;
  background none of the above: at most 1 per 5 s while v_ego >= 3, or 1 per 1 s on the FAR view while v_ego >= 8;
  transition machine state changed vs the previous processed frame, or a
             stopped-lamp correction: shared maximum of 4 per 10 s.
  evidence   separate allowance of 2 per 10 s for a current observation,
             only with spare processing credit and a completely idle ring.
             Does not reset transition, light or background sampling.
At a red light the wide camera's photos (w<seq>.jpg, see widecam.py) go to a
separate wide.jsonl: readers of index.jsonl keep finding road photos only.

Storage: root <= 1.0 GB (oldest session dirs deleted first, never the current
one; a current session over 1.0 GB stops recording), and a pause below 5 GB
free on the filesystem that clears above 6 GB. Caps are enforced in the writer
thread with a running byte counter and a full rescan at most once per 60 s.

Sessions: the session being written is named in root/.active (heartbeat every
5 s) and rotates every SESSION_ROTATE_S = 60 s (or when its directory
disappears); rotation happens in _ensure_session on the next write, so a quiet
period leaves the current session .active until the next frame. Finished
sessions are uploaded by carrot_log_sync as folder tlvrec--<session> and are
deleted from the device after a complete upload (see log_sync.py).

No GPS or location data of any kind is recorded.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import threading
import time
from collections import deque
from datetime import datetime, timedelta

import numpy as np

from openpilot.selfdrive.carrot.tlv import observations
from openpilot.selfdrive.carrot.tlv.crops import FramePreprocessor
from openpilot.selfdrive.carrot.tlv.signs import SignAudit

try:
  import cv2
  cv2.setNumThreads(1)
except Exception:  # pragma: no cover - cv2 is required in production
  cv2 = None

MB = 1024 * 1024
MODEL_H = 320
MODEL_W = 640
JPEG_QUALITY = 90
RING_SLOTS = 4
QUEUE_MAXSIZE = 4

DEFAULT_ROOT = "/data/media/0/carrot_tlv_rec"
DEFAULT_MAX_ROOT_BYTES = 1024 * MB
DEFAULT_DISK_MIN_FREE_BYTES = 5 * 1024 * MB
DEFAULT_DISK_REARM_FREE_BYTES = 6 * 1024 * MB

LIGHT_INTERVAL_S = 0.5
STANDSTILL_INTERVAL_S = 3.0
STANDSTILL_V_MS = 1.0
BACKGROUND_INTERVAL_S = 5.0
BACKGROUND_MIN_V_MS = 3.0
# FAR background frames feed the far-light detector training set (WFAR1, 10-26): before a light's
# first detection only background saves exist, so keep them dense on the FAR view while moving.
FAR_BACKGROUND_INTERVAL_S = 1.0
FAR_BACKGROUND_MIN_V_MS = 8.0
TRANSITION_WINDOW_S = 10.0
TRANSITION_MAX = 4
RESCAN_INTERVAL_S = 60.0
ERROR_LOG_INTERVAL_S = 60.0

SESSION_ROTATE_S = 60.0
ACTIVE_NAME = ".active"
INDEX_NAME = "index.jsonl"
WIDE_INDEX_NAME = "wide.jsonl"
ACTIVE_HEARTBEAT_S = 5.0
SESSION_NAME_BUMP_MAX = 60

SESSION_NAME_RE = re.compile(r"^\d{8}-\d{6}$")


def _encode_jpeg(rgb_hwc: np.ndarray) -> bytes | None:
  """HWC RGB uint8 -> JPEG quality 90 (BGR for cv2)."""
  if cv2 is None:
    return None
  bgr = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2BGR)
  ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
  if not ok:
    return None
  return buf.tobytes()


def _geom_dict(geom) -> dict:
  return {
    "x0": int(geom.x0),
    "y0": int(geom.y0),
    "w": int(geom.w),
    "h": int(geom.h),
    "scale": int(geom.scale),
    "focal_px": float(geom.focal_px),
    "model_w": int(geom.model_w),
    "model_h": int(geom.model_h),
  }


def _finite_json(value):
  """Slow-path repair for invalid telemetry. Do not turn a NaN into zero."""
  if isinstance(value, np.bool_):
    return bool(value)
  if isinstance(value, np.integer):
    return int(value)
  if isinstance(value, np.floating):
    value = float(value)
  if isinstance(value, tuple):
    return tuple(_finite_json(v) for v in value)
  if isinstance(value, list):
    return [_finite_json(v) for v in value]
  if isinstance(value, dict):
    return {key: _finite_json(v) for key, v in value.items()}
  if isinstance(value, (str, int, bool)) or (isinstance(value, float) and math.isfinite(value)):
    return value
  return None


def _metadata_line(record: dict) -> tuple[str, bool]:
  """Serialize intact measurements and report whether the image link survived."""
  try:
    return json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n", True
  except (TypeError, ValueError, OverflowError):
    repaired = _finite_json(record)
    repaired["invalid_metadata"] = True
    # Votes require complete, finite coordinates and scores. If one frame
    # is bad, keep the other frames and their original image identities.
    if "observations" in record:
      snap = repaired["observations"]
      valid = []
      for raw, row in zip(record["observations"]["frames"], snap["frames"], strict=True):
        if raw == row:
          valid.append(row)
        else:
          snap["errors"] += 1
          snap["lost"] += 1
          if row["jpeg"]:
            snap.pop("image", None)
      snap["frames"] = valid
    if "sign_audit" in record and repaired["sign_audit"] != record["sign_audit"]:
      repaired.pop("sign_audit")
    if "interruptions" in record:
      gaps = repaired["interruptions"]
      valid = [span for span in gaps["spans"] if None not in span[:2]]
      gaps["lost"] += len(gaps["spans"]) - len(valid)
      gaps["spans"] = valid
    linked = "image" in repaired.get("observations", {})
    return json.dumps(repaired, separators=(",", ":"), allow_nan=False) + "\n", linked


class TlvRecorder:
  """One recorder instance per tlvd process; active whenever tlvd runs."""

  def __init__(self, root: str | None = None, *, active: bool = True, clock=time.monotonic,
               statvfs_fn=None, encode_fn=None,
               max_root_bytes: int = DEFAULT_MAX_ROOT_BYTES,
               disk_min_free_bytes: int = DEFAULT_DISK_MIN_FREE_BYTES,
               disk_rearm_free_bytes: int = DEFAULT_DISK_REARM_FREE_BYTES,
               rescan_interval_s: float = RESCAN_INTERVAL_S,
               session_name_fn=None) -> None:
    self.root = str(root) if root else DEFAULT_ROOT
    self.active = bool(active)
    self._clock = clock
    self._statvfs_fn = statvfs_fn
    self._encode = encode_fn if encode_fn is not None else _encode_jpeg
    self._max_root_bytes = int(max_root_bytes)
    self._disk_min_free_bytes = int(disk_min_free_bytes)
    self._disk_rearm_free_bytes = int(disk_rearm_free_bytes)
    self._rescan_interval_s = float(rescan_interval_s)
    self._session_name_fn = session_name_fn if session_name_fn is not None else (
      lambda: time.strftime("%Y%m%d-%H%M%S", time.localtime()))

    self._slots = [np.empty((MODEL_H, MODEL_W, 3), dtype=np.uint8) for _ in range(RING_SLOTS)]
    self._busy = [False] * RING_SLOTS
    self._queue: queue.Queue = queue.Queue(maxsize=QUEUE_MAXSIZE)
    self._stop = threading.Event()

    self._prev_state = 0
    self._last_light = -float("inf")
    self._last_background = -float("inf")
    self._transition_times: deque[float] = deque(maxlen=TRANSITION_MAX)
    self._next_seq = 0
    self._sign_audit = SignAudit()
    self._sign_epoch: int | None = None
    self._history = observations.History()
    # The writer may finish all existing slots after begin_frame() drains
    # the feedback, then finish the newly admitted image before the next call.
    self._results: deque[tuple[bool, dict]] = deque(maxlen=RING_SLOTS + 1)
    self._pause_count = self._seen_pause = 0

    self.saved = 0
    self.dropped_full = 0
    self.dropped_rate = 0
    self.dropped_write = 0
    self._unsaved_frames = 0
    self._unsaved_images = 0
    self._unsaved_gaps = 0
    self._paused: str | None = None
    self._bytes = 0
    self._sizes: dict[str, int] = {}
    self._session_name: str | None = None
    self._session_started = -float("inf")
    self._last_heartbeat = -float("inf")
    self._last_scan = -float("inf")
    self._last_error_log = -float("inf")

    self._thread = threading.Thread(target=self._writer_loop, name="tlv-recorder", daemon=True) if self.active else None
    if self._thread is not None:
      self._thread.start()

  # -- hot path ---------------------------------------------------------------

  @property
  def observing(self) -> bool:
    return self.active and self._paused is None and not self._stop.is_set()

  def begin_frame(self) -> bool:
    """Check the writer's pause generation on the producer thread only."""
    active = self.observing
    generation = self._pause_count
    if not active or generation != self._seen_pause:
      self._history.interrupt()
      self._sign_audit.hits.clear()
      self._sign_audit.pending.clear()
      self._sign_epoch = None
      self._seen_pause = generation
    while self._results:
      saved, row = self._results.popleft()
      if saved:
        self._history.saved(row)
      else:
        self._history.failed(row)
    return active

  def offer(self, model_input, *, now: float, frame_id: int, view: str, raised: bool, geom,
            horizon_y: float, calib_rpy, v_ego, a_ego, yaw_rate, steering_angle_deg,
            left_blinker, right_blinker, dets, tracks, relevant_track_id: int,
            state: int, state_conf: float, red_likely: bool,
            gated=(), wall_time_iso: str | None = None, red_vote_boxes=None, onset_strict: bool = False,
            stopped_match: dict | None = None, probe: observations.Probe | None = None,
            exposure: float | None = None, skipped: int = 0, dropped: int = 0,
            interruptions: observations.Interruptions | None = None, spare: bool = False, frame_source: str = "packet") -> bool:
    """Queue one view crop if the sampling policy allows it. Never raises."""
    slot: int | None = None
    try:
      prev_state = self._prev_state
      self._prev_state = int(state)
      if not self.begin_frame():
        return False

      # Audit fresh votes before sampling. A track may change before the
      # next JPEG, so each observation carries its own timestamp and ID.
      if (probe.epoch if probe is not None else None) != self._sign_epoch:
        self._sign_audit.hits.clear()
        self._sign_audit.pending.clear()
        self._sign_epoch = probe.epoch if probe is not None else None
      checks = None
      if red_vote_boxes:
        try:
          rgb = model_input if isinstance(model_input, FramePreprocessor) else model_input[0].transpose(1, 2, 0)
          checks = self._sign_audit.observe(rgb, _geom_dict(geom), tracks, red_vote_boxes, onset_strict,
                                            relevant_track_id=relevant_track_id, state=state)
        except Exception:
          self._history.errors += 1

      # No pixels or references to the camera workspace enter History. An
      # unavailable observation must not prevent the normal photo from saving.
      current = None
      if probe is not None:
        try:
          current = self._history.observe(probe, frame_id=frame_id, tracks=tracks, geom=geom,
                                          selected=relevant_track_id, state=state, strict=onset_strict,
                                          exposure=exposure, skipped=skipped, dropped=dropped, checks=checks)
        except Exception:
          self._history.errors += 1

      light = bool(dets) or bool(tracks) or bool(red_likely) or int(state) != 0
      speed = float(v_ego) if v_ego is not None else 0.0
      reason = None
      if (int(state) != prev_state or stopped_match is not None) and self._transition_due(now):
        reason = "transition"
      elif light and now - self._last_light >= (LIGHT_INTERVAL_S if speed >= STANDSTILL_V_MS else STANDSTILL_INTERVAL_S):
        reason = "light"
      elif (not light) and speed >= BACKGROUND_MIN_V_MS and now - self._last_background >= (
          FAR_BACKGROUND_INTERVAL_S if (view == "far" and speed >= FAR_BACKGROUND_MIN_V_MS) else BACKGROUND_INTERVAL_S):
        reason = "background"
      elif current is not None and self._history.wants_image(current, now, spare=spare, busy=any(self._busy)):
        reason = "evidence"
      if reason is None:
        if light or speed >= BACKGROUND_MIN_V_MS:
          self.dropped_rate += 1
        return False

      slot = self._take_slot()
      if slot is None:
        if current is not None:
          current["deferred"] = "full"
        self.dropped_full += 1
        return False

      # Resolve a partial classify-only frame only after admission. The
      # background writer must never hold the reusable camera workspace.
      self._copy_image(slot, model_input)
      seq = self._next_seq
      self._next_seq = seq + 1
      if wall_time_iso is None:
        wall_time_iso = datetime.now().astimezone().isoformat(timespec="milliseconds")
      meta = {
        "file": f"{seq:07d}.jpg",
        "t_mono": float(now),
        "wall_time_iso": wall_time_iso,
        "frame_id": int(frame_id),
        "frame_source": frame_source,
        "view": str(view),
        "raised": bool(raised),
        "geom": _geom_dict(geom),
        "horizon_y": float(horizon_y),
        "calib_rpy": list(calib_rpy) if calib_rpy is not None else None,
        "v_ego": None if v_ego is None else float(v_ego),
        "a_ego": None if a_ego is None else float(a_ego),
        "yaw_rate": None if yaw_rate is None else float(yaw_rate),
        "steering_angle_deg": None if steering_angle_deg is None else float(steering_angle_deg),
        "left_blinker": None if left_blinker is None else bool(left_blinker),
        "right_blinker": None if right_blinker is None else bool(right_blinker),
        "dets": [
          {"cls": int(d.cls), "score": float(d.score), "x1": float(d.x1), "y1": float(d.y1),
           "x2": float(d.x2), "y2": float(d.y2)}
          for d in dets
        ],
        # Flat-road tail-light gate: detections dropped this frame, same format
        # as "dets" (the kept list) so uploaded photos can be audited.
        "gated": [
          {"cls": int(d.cls), "score": float(d.score), "x1": float(d.x1), "y1": float(d.y1),
           "x2": float(d.x2), "y2": float(d.y2)}
          for d in gated
        ],
        "tracks": [self._track_meta(t) for t in tracks],
        "relevant_track_id": int(relevant_track_id),
        "state": int(state),
        "state_conf": float(state_conf),
        "red_likely": bool(red_likely),
        "reason": reason,
      }
      if self._sign_audit.pending:
        meta["sign_audit"] = list(self._sign_audit.pending)
      if stopped_match is not None:
        meta["stopped_match"] = stopped_match
      if self._history.frames or self._history.errors or self._history.lost:
        try:
          meta["observations"] = self._history.snapshot(current)
        except Exception:
          self._history.errors += 1
      if interruptions is not None and interruptions.finished:
        meta["interruptions"] = {"spans": list(interruptions.finished), "lost": interruptions.lost}
      try:
        self._queue.put_nowait((slot, meta))
      except queue.Full:
        if current is not None:
          current["deferred"] = "full"
        self._busy[slot] = False
        self.dropped_full += 1
        return False
      slot = None  # exclusively owned by the writer after admission
      self._sign_audit.pending.clear()
      if "interruptions" in meta:
        interruptions.committed()
      if "observations" in meta:
        self._history.committed(now, reason == "evidence", matched=current is not None)
      elif reason == "evidence":
        self._history.extra.append(now)
      if reason == "transition":
        self._transition_times.append(float(now))
      if reason == "background":
        self._last_background = float(now)
      if reason != "evidence":
        self._last_light = float(now)
      return True
    except Exception:
      if slot is not None:
        self._busy[slot] = False
      return False

  @property
  def wide_ready(self) -> bool:
    """Leaves two free slots to the road camera, whose photo of the same moment may be in the ring already."""
    return self.observing and sum(self._busy) < RING_SLOTS - 2

  def offer_wide(self, model_input, *, geom, reason: str, tracks, **fields) -> bool:
    """Queue one wide-camera photo. Never raises."""
    slot: int | None = None
    try:
      slot = self._take_slot() if self.wide_ready else None
      if slot is None:
        return False
      self._copy_image(slot, model_input)
      seq = self._next_seq
      self._next_seq = seq + 1
      self._queue.put_nowait((slot, {
        "file": f"w{seq:07d}.jpg",
        "wall_time_iso": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "view": "wide",
        "geom": _geom_dict(geom),
        "reason": reason,
        "road_tracks": [self._track_meta(t) for t in tracks],
        **fields,
      }))
      return True
    except Exception:
      if slot is not None:
        self._busy[slot] = False
      return False

  def _copy_image(self, slot: int, model_input) -> None:
    plane = (model_input.model_input if isinstance(model_input, FramePreprocessor) else model_input)[0]
    dest = self._slots[slot]
    np.copyto(dest[:, :, 0], plane[0])
    np.copyto(dest[:, :, 1], plane[1])
    np.copyto(dest[:, :, 2], plane[2])

  @staticmethod
  def _track_meta(track) -> dict:
    meta = {
      "id": int(track.track_id),
      "cls": int(track.cls),
      "score": float(track.score),
      "box": [float(v) for v in track.box],
      "last_frame": int(track.last_frame),
    }
    if track.votes:
      vote_t, vote_cls, vote_prob = track.votes[-1]
      meta["vote_t_mono"] = float(vote_t)
      meta["vote_cls"] = int(vote_cls)
      meta["vote_prob"] = float(vote_prob)
    return meta

  def _transition_due(self, now: float) -> bool:
    times = self._transition_times
    if len(times) >= TRANSITION_MAX and now - times[0] < TRANSITION_WINDOW_S:
      return False
    return True

  def _take_slot(self) -> int | None:
    busy = self._busy
    for i in range(RING_SLOTS):
      if not busy[i]:
        busy[i] = True
        return i
    return None

  # -- writer thread ----------------------------------------------------------

  def _writer_loop(self) -> None:
    while True:
      try:
        item = self._queue.get(timeout=0.5)
      except queue.Empty:
        self._poll_storage()
        if self._stop.is_set():
          return
        continue
      if item is None:
        return
      self._handle(item)
      if self._stop.is_set() and self._queue.empty():
        return

  def _handle(self, item) -> None:
    slot, meta = item
    wide = meta["view"] == "wide"
    pending_path = None
    written_ok = linked = False
    try:
      if self._paused is None:
        self._ensure_session()
        # Only the writer knows which offers reached both files. Distinguish
        # queue admission from a successful save in the next valid record.
        record = dict(meta)
        if self._unsaved_images and not wide:
          record["write_loss"] = {"images": self._unsaved_images, "frames": self._unsaved_frames, "gaps": self._unsaved_gaps}
        line, linked = _metadata_line(record)
        jpeg = self._encode(self._slots[slot])
        if not jpeg:
          raise RuntimeError("jpeg encode failed")
        path = os.path.join(self.root, self._session_name, meta["file"])
        with open(path, "xb") as f:
          pending_path = path
          f.write(jpeg)
        with open(os.path.join(self.root, self._session_name, WIDE_INDEX_NAME if wide else INDEX_NAME), "a", encoding="utf-8") as f:
          f.write(line)
        written_ok = True
        if not wide:
          self._unsaved_images = self._unsaved_frames = self._unsaved_gaps = 0
        written = len(jpeg) + len(line)
        self._sizes[self._session_name] = self._sizes.get(self._session_name, 0) + written
        self._bytes += written
        self.saved += 1
    except Exception as exc:
      self._log_error(exc)
    finally:
      obs = meta.get("observations", {})
      if obs.get("image") and obs.get("frames"):
        self._results.append((written_ok and linked, obs["frames"][-1]))
      if not written_ok:
        self.dropped_write += 1
        if not wide:
          self._unsaved_images += 1
          gaps = meta.get("interruptions", {})
          self._unsaved_frames += len(obs.get("frames", ())) + obs.get("lost", 0)
          self._unsaved_gaps += len(gaps.get("spans", ())) + gaps.get("lost", 0)
        if pending_path is not None:
          try:
            os.unlink(pending_path)
          except OSError as exc:
            self._log_error(exc)
      # Caps are enforced before the slot is released, so a drained queue
      # always has its storage state observed (tests rely on this order).
      try:
        self._poll_storage()
      finally:
        self._busy[slot] = False

  def _ensure_session(self) -> None:
    name = self._session_name
    if name is not None:
      rotated = self._clock() - self._session_started >= SESSION_ROTATE_S
      vanished = not os.path.isdir(os.path.join(self.root, name))
      if not rotated and not vanished:
        return
      self._session_name = None
    chosen = self._session_name_fn()
    bumps = 0
    while os.path.exists(os.path.join(self.root, chosen)):
      if bumps >= SESSION_NAME_BUMP_MAX:
        raise RuntimeError("no free session name")
      chosen = (datetime.strptime(chosen, "%Y%m%d-%H%M%S")
                + timedelta(seconds=1)).strftime("%Y%m%d-%H%M%S")
      bumps += 1
    os.makedirs(os.path.join(self.root, chosen), exist_ok=False)
    self._session_name = chosen
    self._sizes.setdefault(chosen, 0)
    self._session_started = self._clock()
    self._write_heartbeat(force=True)

  def _write_heartbeat(self, force: bool = False) -> None:
    name = self._session_name
    if name is None:
      return
    now = self._clock()
    if not force and now - self._last_heartbeat < ACTIVE_HEARTBEAT_S:
      return
    try:
      tmp_path = os.path.join(self.root, ACTIVE_NAME + ".tmp")
      with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(name)
      os.replace(tmp_path, os.path.join(self.root, ACTIVE_NAME))
      self._last_heartbeat = now
    except OSError as exc:
      self._log_error(exc)

  def _log_error(self, exc: Exception) -> None:
    now = self._clock()
    if now - self._last_error_log >= ERROR_LOG_INTERVAL_S:
      self._last_error_log = now
      print(f"tlvrec: writer error: {exc!r}", flush=True)

  # -- storage caps -----------------------------------------------------------

  def _poll_storage(self) -> None:
    now = self._clock()
    free = self._free_disk_bytes()
    if free is not None:
      if self._paused == "disk_low":
        if free >= self._disk_rearm_free_bytes:
          self._paused = None
      elif free < self._disk_min_free_bytes:
        self._pause_count += 1
        self._paused = "disk_low"
    if now - self._last_scan >= self._rescan_interval_s:
      self._last_scan = now
      self._rescan()
    self._enforce_caps()
    if self.active:
      self._write_heartbeat()

  def _free_disk_bytes(self) -> int | None:
    fn = self._statvfs_fn if self._statvfs_fn is not None else getattr(os, "statvfs", None)
    if fn is None:
      return None
    path = self.root
    while path and not os.path.exists(path):
      parent = os.path.dirname(path)
      if parent == path:
        path = "."
        break
      path = parent
    try:
      st = fn(path or ".")
      return int(st.f_bavail) * int(st.f_frsize)
    except Exception:
      return None

  def _rescan(self) -> None:
    sizes: dict[str, int] = {}
    try:
      names = os.listdir(self.root)
    except OSError:
      return
    for name in names:
      if not SESSION_NAME_RE.match(name):
        continue
      dir_path = os.path.join(self.root, name)
      if not os.path.isdir(dir_path):
        continue
      total = 0
      for base, _dirs, files in os.walk(dir_path):
        for fname in files:
          try:
            total += os.path.getsize(os.path.join(base, fname))
          except OSError:
            continue
      sizes[name] = total
    self._sizes = sizes
    self._bytes = sum(sizes.values())

  def _enforce_caps(self) -> None:
    if self._bytes <= self._max_root_bytes:
      return
    current = self._session_name
    for name in sorted(self._sizes):
      if self._bytes <= self._max_root_bytes:
        break
      if name == current:
        continue
      freed = self._sizes.pop(name, 0)
      shutil.rmtree(os.path.join(self.root, name), ignore_errors=True)
      self._bytes = max(0, self._bytes - freed)
    if current is not None and self._sizes.get(current, 0) > self._max_root_bytes:
      if self._paused != "size_cap":
        self._pause_count += 1
      self._paused = "size_cap"

  # -- lifecycle / introspection ----------------------------------------------

  def stats(self) -> dict:
    return {
      "saved": self.saved,
      "dropped_full": self.dropped_full,
      "dropped_rate": self.dropped_rate,
      "dropped_write": self.dropped_write,
      "bytes": self._bytes,
      "paused": self._paused,
      "session": self._session_name,
    }

  def wait_idle(self, timeout_s: float = 5.0) -> bool:
    """Test helper: wait until the queue drained and no slot is in flight."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
      if self._queue.empty() and not any(self._busy):
        return True
      time.sleep(0.005)
    return False

  def close(self, timeout_s: float = 1.0) -> None:
    """Drain the queue with a bounded join; safe to call more than once."""
    self._stop.set()
    try:
      self._queue.put_nowait(None)
    except queue.Full:
      pass
    thread = self._thread
    if thread is not None and thread.is_alive():
      thread.join(timeout_s)
    if self._unsaved_images:
      print(f"tlvrec: unsaved images={self._unsaved_images} frames={self._unsaved_frames} gaps={self._unsaved_gaps}", flush=True)
    name = self._session_name
    if name is None:
      return
    try:
      active_path = os.path.join(self.root, ACTIVE_NAME)
      with open(active_path, encoding="utf-8") as f:
        content = f.read()
      if content == name:
        os.remove(active_path)
    except (OSError, ValueError):
      pass
