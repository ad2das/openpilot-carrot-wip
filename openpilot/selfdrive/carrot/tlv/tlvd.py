#!/usr/bin/env python3
"""On-device traffic-light detector process (carrotTlv service).

Pipeline per processed frame:
  VisionIPC road NV12 -> per-view crop (FAR native 640x320 / NEAR 1280x640 down X2)
  -> NV12->RGB on the crop only -> CPU-only backend -> raw-head decoder (train/decode.py port)
  -> full-frame detections -> tracker (IoU+centre, M-of-N) -> relevant-light
  selection -> Korean signal state machine -> carrotTlv @10 Hz.

Zero-stutter policy (RESOURCE_BUDGET.md, enforced here, not by the scheduler):
  cores 1-3, SCHED_IDLE, nice 19, never config_realtime_process; newest frame
  only (no queueing; busy frames counted as droppedFrames); thread caps set by
  tlvd_launch before this module's numpy import (main() re-applies them for
  direct runs); strict CPU credit budget at <= 40% of one
  core of TOTAL process CPU (W99: no 1 Hz floor; frames that cannot afford
  their estimated cost are skipped and counted in skippedBudget, never in
  droppedFrames); /proc/stat cores 1-3 idle guard; RSS soft/hard caps with a
  clean non-restart-looping exit; MemAvailable floor; oom_score_adj=1000;
  copy-then-release for VisionIPC frames; no per-frame prints; <= 16 dets
  published.

Messaging imports are lazy so this module stays importable (and lintable) on a PC.
"""
from __future__ import annotations

import copy
import gc
import math
import os
import time
from collections import deque

import numpy as np

# Thread caps (one thread for BLAS; the tinygrad backend additionally caps its
# own CPU pool at 2) and DEV=CPU must be in the environment BEFORE this module
# is imported: numpy/OpenBLAS load through the tlv imports below, and with DEV
# unset tinygrad's Device.DEFAULT probes ALL_DEVICES in order (CUDA/QCOM ahead
# of CPU, tinygrad_repo/tinygrad/device.py:14,45-51) and opens the first that
# exists - on TICI the QCOM GPU next to modeld. tlvd_launch sets both in the
# spawn child before importing this module; the module level must stay free of
# os.environ writes so the manager's preimport (process.py:181-187) leaks
# nothing. main() re-applies setdefaults for direct runs.
from openpilot.selfdrive.carrot.tlv import backends, before_turn, board_net, cars, crops, observations, pipeline, range_est, recorder, resources, signs, tracker, widecam
from openpilot.selfdrive.carrot.tlv.watchdog import STATUS_BASELINE, STATUS_RUNNING, STATUS_SUSPENDED, SuspendWatchdog

CONNECT_RETRY_S = 0.5
FRAME_STALE_S = 1.2
# Exceeds carrot_serv.TLV_SUSPEND_HOLD_MAX_S (3.0 s) so transient CPU/memory
# suspensions preserve tracks and red_confirmed_s across WHOLE1 / W74D resume,
# while prolonged pauses still clear stale detections and state.
SUSPEND_PIPELINE_RESET_S = 4.0
PUBLISH_HZ = 10.0
MODEL_FRESH_S = 0.5
LIVEPOSE_MAX_AGE_S = 0.5
STOPPED_STATE_MAX_AGE_S = 0.2
LEFT_INTENT_ATCTYPES = ("turn left", "atc left")
PROC_POLL_S = 1.0
STATS_INTERVAL_S = 10.0
ERROR_LOG_INTERVAL_S = 10.0
RECORDER_RETRY_S = 60.0
MAX_PUBLISHED_DETS = 16
CAPNP_VIEW = {"far": "farView", "near": "nearView"}
# W99 cost-aware scheduling (credit). Classify-only frames keep a 5 Hz cadence
# target; on the DSP build the detector runs every tick while the budget has
# credit (with or without tracks); the budget decides. There is no frame-rate
# floor.
CLASSIFY_INTERVAL_S = 0.2
# W121 L2: faster lamp votes while all tracks are in the far tier (>120 m)
CLASSIFY_INTERVAL_FAR_S = 0.1
DETECT_INTERVAL_S = 0.1
DETECT_INTERVAL_TRACKS_S = 0.1
# WSNPE15: the 10 Hz loop's ticks jitter by a few ms; an interval check that
# lands 1 ms short would cost a whole tick, so intervals are compared with slack.
SCHED_SLACK_S = 0.02
DETECT_MAX_GAP_S = 3.0
# Flat-road tail-light gate needs a calibrated camera (crops.horizon_row uses
# rpyCalib); str(calStatus) because pycapnp enums stringify as the enum name.
GATE_CAL_STATUS = "calibrated"
# Crash-loop guard: more than this many starts inside the window sets the
# CarrotTlvDisabled latch so a struggling device cannot keep relaunching tlvd.
CRASH_LOOP_MAX_STARTS = 5
CRASH_LOOP_WINDOW_S = 300.0

PROC_STAT = "/proc/stat"
PROC_MEMINFO = "/proc/meminfo"
PROC_SELF_STATM = "/proc/self/statm"


def choose_frame_kind(*, now: float, last_detect: float, last_classify: float, has_tracks: bool,
                      classifier_enabled: bool, budget: resources.CpuCreditBudget,
                      far_tracks_only: bool = False) -> str | None:
  """What this frame should run: "detect", "classify", or None (skip).

  Detector first, then the cheap classifier while tracks exist; when the
  detector is overdue (DETECT_MAX_GAP_S) a classify frame that would starve it
  of its estimate is refused. Pure apart from budget.can_run()/estimate().
  """
  detect_interval = DETECT_INTERVAL_TRACKS_S if has_tracks else DETECT_INTERVAL_S
  if now - last_detect >= detect_interval - SCHED_SLACK_S and budget.can_run("detect", now):
    return "detect"
  classify_interval = CLASSIFY_INTERVAL_FAR_S if far_tracks_only else CLASSIFY_INTERVAL_S
  if not (classifier_enabled and has_tracks and now - last_classify >= classify_interval - SCHED_SLACK_S):
    return None
  if not budget.can_run("classify", now):
    return None
  if (now - last_detect >= DETECT_MAX_GAP_S
      and budget.credit - budget.estimate("classify") < budget.estimate("detect")):
    return None  # save the credit for the overdue detector
  return "classify"


def _param_int(params, key: str, default: int = 0) -> int:
  try:
    value = params.get_int(key)
    return default if value is None else int(value)
  except Exception:
    return default


def _param_text(params, key: str, default: str = "") -> str:
  try:
    value = params.get(key)
  except Exception:
    return default
  if value is None:
    return default
  if isinstance(value, bytes):
    value = value.decode("utf-8", "replace")
  value = str(value).strip()
  return value if value else default


def _param_bool(params, key: str, default: bool = False) -> bool:
  try:
    value = params.get_bool(key)
    return default if value is None else bool(value)
  except Exception:
    return default

def _host_is_tici() -> bool:
  try:
    from openpilot.system.hardware import TICI
    return bool(TICI)
  except Exception:
    return False


def _as_float(value):
  return None if value is None else float(value)


def _child_cpu(backend) -> float:
  """CPU seconds of a backend's child processes (the SNPE server); 0.0 when the
  backend has no such hook or it fails. Never raises: this runs inside the
  budget's clock."""
  getter = getattr(backend, "child_cpu_seconds", None)
  if getter is None:
    return 0.0
  try:
    return float(getter())
  except Exception:
    return 0.0


def _enum_ordinal(value) -> int:
  """Ordinal for a capnp enum field (int() on _DynamicEnum raises TypeError).

  Real cereal enums (e.g. deviceState.thermalStatus) expose `.raw` as the
  schema index (green=0, yellow=1, ...); plain ints from test fakes pass
  through int()."""
  raw = getattr(value, "raw", None)
  return int(raw) if raw is not None else int(value)


def resolve_backend_name(value: str, is_tici: bool) -> str:
  """Resolve CarrotTlvBackend. "" / "auto" mean the Hexagon DSP detector on TICI
  (the WSNPE13 default: the DLC runs at 16 ms per frame there) and onnxruntime
  CPU everywhere else. "cpu" forces the onnxruntime CPU backend, TICI included.
  "onnx" on TICI is the pre-DSP default that manager set_default_params() wrote
  to every device, so it also means the DSP detector there (WSNPE14; route 468
  ran dafc2e9c8 on the CPU because of it). 'dsp', 'null', 'tinygrad' and any
  other explicit name are untouched."""
  name = (value or "").strip()
  if name in ("", "auto"):
    return "dsp" if is_tici else "onnx"
  if name == "cpu":
    return "onnx"
  if name == "onnx" and is_tici:
    return "dsp"
  return name


def apply_cpu_policy() -> list[str]:
  """Cores 1-3 + SCHED_IDLE + nice19 on POSIX; silently skipped on Windows."""
  applied: list[str] = []
  try:
    os.sched_setaffinity(0, {1, 2, 3})
    applied.append("affinity=1,2,3")
  except (AttributeError, OSError, ValueError):
    pass
  try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    applied.append("sched=SCHED_IDLE")
  except (AttributeError, OSError, ValueError):
    pass
  try:
    os.nice(19)
    applied.append("nice=19")
  except (AttributeError, OSError, ValueError):
    pass
  return applied


class TlvRunner:
  def __init__(self, params, *, recorder_root: str | None = None) -> None:
    self.params = params
    self.watchdog = SuspendWatchdog()

    self.backend = None
    self.decoder = None
    self.backend_error = ""
    self.classifier = backends.NullClassifier()
    self.classifier_error = ""
    self.runtime_name = ""
    self.dsp_error = ""
    self._logged_runtime: tuple[str, str] | None = None
    # W129: vision is always on while tlvd runs (gated by TrafficLightDetectMode
    # in the manager); the mode toggle no longer exists.
    is_tici = _host_is_tici()
    name = resolve_backend_name(_param_text(params, "CarrotTlvBackend", ""), is_tici)
    model_path = _param_text(params, "CarrotTlvModelPath", "") or backends.BUNDLED_DETECTOR
    lamp_path = _param_text(params, "CarrotTlvLampModelPath", "") or backends.BUNDLED_LAMP

    def _build_backend(backend_name: str):
      """Build detector+classifier+warmups for one runtime name; raises on error."""
      backend, decoder = backends.make_backend(backend_name, model_path)
      try:
        classifier = backends.NullClassifier()
        classifier_error = ""
        try:
          classifier = backends.make_classifier(backend_name, lamp_path)
          classifier.warmup()
        except Exception as exc:
          # On TICI with the onnx runtime, the lamp classifier IS the colour
          # source (the detector is single-class); swallowing its failure would
          # silently lose all red/green, so raise to trigger the tinygrad
          # fallback, which rebuilds BOTH models. tinygrad and PC keep the old
          # swallow: a bad lamp model then costs only the classifier
          # (CONTRACT.md detect-then-track). The dsp backend keeps the lamp on
          # onnx CPU (WSNPE13), so it needs the same protection.
          if backend_name in ("onnx", "dsp") and is_tici:
            raise backends.BackendError(f"{backend_name} classifier failed: {exc!r}") from exc
          classifier_error = str(exc)
          classifier = backends.NullClassifier()
        # Detector warm-up BEFORE the run loop and before the budget exists:
        # the first real detect frame otherwise pays the one-time compile
        # (route 00000443: 12.2 s, credit -9.0, then rss_soft forever).
        try:
          backend.warmup()
        except Exception as exc:
          raise backends.BackendError(f"detector warmup failed: {exc!r}") from exc
        return backend, decoder, classifier, classifier_error
      except Exception:
        # A backend that will not be used must release what it holds (the dsp
        # backend's server process and /dev/shm files) before the next try.
        try:
          backend.close()
        except Exception:
          pass
        raise

    def _fallback_to_tinygrad(reason) -> None:
      """On TICI, rebuild BOTH models with tinygrad after an onnx failure."""
      print(f"tlvd: onnxruntime unavailable ({reason}); falling back to tinygrad", flush=True)
      try:
        self.backend, self.decoder, self.classifier, self.classifier_error = _build_backend("tinygrad")
        self.runtime_name = "tinygrad"
        self.backend_error = ""
      except Exception as fallback_exc:
        self.backend_error = f"fallback failed after onnx error ({reason}): {fallback_exc!r}"

    self.cars = cars.CarFinder()
    if name == "dsp" and is_tici:
      self.cars.start(resources.read_mem_available_bytes(PROC_MEMINFO))
    try:
      built = None
      try:
        built = _build_backend(name)
      except Exception:
        if not self.cars.lights_lost(wait=True):
          raise
      if built is not None and getattr(built[0], "active", None) != "dsp" and self.cars.lights_lost(wait=True):
        built[0].close()
        built = None
      # Whatever failed beside the cars gets one more try without them.
      self.backend, self.decoder, self.classifier, self.classifier_error = built or _build_backend(name)
      self.runtime_name = name
    except NotImplementedError as exc:
      self.backend_error = str(exc)
    except Exception as exc:
      # BackendError and unexpected runtime errors (session/warmup) share one
      # path. On TICI a dsp failure first retries the onnx CPU backend (the
      # WSNPE13 rule: every DSP failure ends on onnx, never on nothing), then
      # the tinygrad fallback; an onnx failure goes straight to tinygrad. On PC
      # it stays an error so the tests keep their meaning.
      self.backend_error = str(exc) if isinstance(exc, backends.BackendError) else f"detector build failed: {exc!r}"
      if name == "dsp" and is_tici:
        self.dsp_error = str(exc)
        print(f"tlvd: dsp backend unavailable ({exc}); retrying with the onnx CPU detector", flush=True)
        try:
          self.backend, self.decoder, self.classifier, self.classifier_error = _build_backend("onnx")
          self.runtime_name = "onnx"
          self.backend_error = ""
        except Exception as onnx_exc:
          self.backend_error = f"onnx fallback failed after dsp error ({exc}): {onnx_exc!r}"
          _fallback_to_tinygrad(onnx_exc)
      elif name == "onnx" and is_tici:
        _fallback_to_tinygrad(exc)
    self.pipeline = pipeline.FramePipeline(self.backend, self.decoder, classifier=self.classifier, board_net=self._make_board_net())

    # Training recorder: wanted whenever tlvd runs (W129: no mode gate).
    # The recorder is constructed lazily on the first poll (TICI or an injected
    # test root); the root is only injected by tests.
    self._recorder_root = recorder_root
    self._recorder_last_try = -RECORDER_RETRY_S
    self._recorder_failures = 0
    self.recorder = None
    self._sync_recorder_mode()
    self.wide_photos = widecam.WidePhotos()
    self.wide_camera = widecam.WideCamera()
    self.wide_green = widecam.WideGreen()
    self.wide_crops = crops.LampCropBuffer()
    self.wide_decoder = copy.copy(self.decoder)
    if self.wide_decoder is not None:
      self.wide_decoder.score_threshold = widecam.DETECT_MIN

    # W99: strict CPU credit budget (replaces the pacing governor) and the
    # ego-motion odometry used for track-box prediction between detect frames.
    # W127: built only AFTER both model warm-ups; the budget's accounting
    # baseline is taken at creation, so warm-up CPU is never charged to frames.
    # WSNPE13: the SNPE server is a separate process, so its CPU is added to
    # the process total (a missing hook costs 0.0, never a crash).
    self.budget = resources.CpuCreditBudget(cpu_clock=lambda: resources.os_cpu_seconds() + _child_cpu(self.backend) - self.cars.cpu_seconds())
    self.odo = tracker.EgoOdometry()
    self.before_turn = before_turn.BeforeTurn()
    self._range_m = 0.0
    self.last_detect = -float("inf")
    self.last_classify = -float("inf")
    self.skipped_budget = 0
    self._interruptions = observations.Interruptions()
    self._frame_times: dict[str, deque[float]] = {"detect": deque(maxlen=256), "classify": deque(maxlen=256)}
    self.cpu_guard = resources.CpuContentionGuard()
    self.mem_guard = resources.MemoryGuard()
    self.page_size = resources.default_page_size()
    self._cpu_reason: str | None = None
    self._mem = resources.MemoryDecision()
    self._mem_available: int | None = None
    self._hard_exit_reason: str | None = None
    self._rss_bytes = 0
    self._last_proc_poll = 0.0
    self._last_stats = 0.0
    self._last_error_log = 0.0

    self.sm = None
    self.pub = None
    self.client = None
    self.last_connect_try = 0.0
    self.last_frame_mono = 0.0
    self._last_camera_sof = 0
    self._last_camera_id: int | None = None
    # Recorded timestamps on a replay host belong to another boot. On the
    # device camerad timestamps the start of exposure using CLOCK_BOOTTIME.
    self._live_camera = is_tici and not os.getenv("REPLAY")
    self._exposure_time = -math.inf
    # More than the 300 ms eligibility window at 10 Hz. Repeated publishes
    # or a switch of relevant track must use the timestamp of its own vote.
    self._capture_times: deque[tuple[float, float]] = deque(maxlen=16)

    self.dropped = 0
    self.processed = 0
    self.last_view = "far"
    self._geom: crops.ViewGeometry | None = None   # of the picture in the workspace
    self._horizon_y: float | None = None
    self._calib_rpy = None
    self._calib_height_m: float | None = None
    self._gate_enabled = False
    self._suspend_since: float | None = None
    self._suspend_reset_done = False

  # -- vision ---------------------------------------------------------------

  def _connect(self) -> bool:
    if self.client is not None and self.client.is_connected():
      return True
    now = time.monotonic()
    if now - self.last_connect_try < CONNECT_RETRY_S:
      return False
    self.last_connect_try = now
    from msgq.visionipc import VisionIpcClient, VisionStreamType
    client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_ROAD, True)
    if not client.connect(False) or not client.num_buffers:
      return False
    if self.client is not None:
      self.pipeline.reset()
    self.client = client
    self.last_frame_mono = now
    self._last_camera_sof = 0
    self._last_camera_id = None
    self._capture_times.clear()
    print(f"tlvd: connected road stream {client.width}x{client.height}", flush=True)
    try:
      self.wide_camera.connect()
    except Exception as exc:
      self._log_error(f"tlvd: wide stream error: {exc!r}", now)
    return True

  def _disconnect(self) -> None:
    print("tlvd: vision stream lost; reconnecting", flush=True)
    self.client = None
    self.last_frame_mono = 0.0
    self.pipeline.reset()

  def _drain_newest_frame(self):
    """Newest unread frame; intermediate frames are skips while busy."""
    newest = None
    skipped = 0
    while True:
      frame = self.client.recv(timeout_ms=0)
      if frame is None:
        break
      if newest is not None:
        skipped += 1
      newest = frame
    if newest is None:
      return None
    # Never count a repeated exposure as another independent lamp vote.
    # Some synthetic streams omit both identifiers (zero).
    sof = int(getattr(self.client, "timestamp_sof", 0))
    fid = getattr(self.client, "frame_id", None)
    invalid = (sof > 0 and sof <= self._last_camera_sof) or (bool(fid) and fid == self._last_camera_id)
    if self._live_camera:
      now = time.monotonic()
      age = (time.clock_gettime_ns(time.CLOCK_BOOTTIME) - sof) * 1e-9
      if sof <= 0 or not 0 <= age <= tracker.GREEN_VOTE_MAX_AGE_S:
        # Bad packets must not keep the stream alive indefinitely. They
        # follow the same timeout and reconnect path as a missing frame.
        self.pipeline.interrupt_release(now)
        invalid = True
      else:
        self._exposure_time = now - age
    if self._can_infer():
      self.dropped += skipped + int(invalid)
    if invalid:
      return None
    if sof > 0:
      self._last_camera_sof = sof
    self._last_camera_id = fid
    return newest

  def _update_horizon(self) -> float:
    calib = self.sm["liveCalibration"] if self.sm is not None and self.sm.seen["liveCalibration"] else None
    if calib is not None:
      rpy = list(calib.rpyCalib) if len(calib.rpyCalib) == 3 else None
      self._calib_rpy = rpy
      heights = getattr(calib, "height", None)
      if heights is not None and len(heights) > 0:
        h0 = _as_float(heights[0])
        if h0 is not None and h0 > 0.0:
          self._calib_height_m = h0
      # Flat-road tail-light gate is only valid on a calibrated camera.
      self._gate_enabled = bool(
        rpy is not None and all(math.isfinite(v) for v in rpy)
        and str(calib.calStatus) == GATE_CAL_STATUS
      )
    width = self.client.width if self.client is not None else crops.REFERENCE_WIDTH
    height = self.client.height if self.client is not None else crops.REFERENCE_HEIGHT
    focal = crops.focal_px_for_width(width)
    if self._horizon_y is None or calib is not None:
      self._horizon_y = crops.horizon_row(self._calib_rpy, focal, width, height)
    return float(self._horizon_y)

  # -- inference ------------------------------------------------------------

  def _can_infer(self) -> bool:
    return (self.backend is not None
            and not self.backend_error
            and self.watchdog.inferring
            and self._cpu_reason is None
            and self._mem.suspend_reason is None)

  def _process_frame(self, frame, *, kind: str, v_ego_kph: float) -> tuple[pipeline.FrameOutput, crops.ViewGeometry, str, bool, float] | None:
    detect = kind == "detect"
    self._geom = None
    width, height = frame.width, frame.height
    focal = crops.focal_px_for_width(width)
    horizon = self._update_horizon()
    # Ego-motion context for predicted track boxes (anchors/crops/association).
    foe_x, _foe_y = crops.vanishing_point(self._calib_rpy, focal, width, height)
    self.pipeline.ego = tracker.EgoFrame(
      odo=self.odo, focal_px=focal, foe_x=foe_x, foe_y=horizon, image_w=width, image_h=height,
    )
    # WCV4: the model path is read once here and reused for every crop, so all
    # views of one frame aim with the same path sample.
    path_x, path_y = self._path_x(), self._path_y()
    if detect:
      # Only detect frames advance the speed-aware ViewScheduler.
      view = self.pipeline.next_view(v_ego_kph)
    else:
      far_geom = self.pipeline.path_geometry(
        "far", horizon, width, height, focal, raised=False,
        path_x=path_x, path_y=path_y, v_ego_kph=v_ego_kph,
      )
      view = self.pipeline.classify_view(far_geom)
    raised = view == "near" and v_ego_kph < pipeline.STANDSTILL_V_KPH
    geom = self.pipeline.path_geometry(
      view, horizon, width, height, focal, raised=raised,
      path_x=path_x, path_y=path_y, v_ego_kph=v_ego_kph,
    )

    data = frame.data
    # VisionIPC: copy the ROI into the preallocated workspace NOW and drop the
    # frame before inference. The VisionBuf only borrows a client-owned buffer
    # (msgq/visionipc/visionipc_client.cc:108) that camerad can reuse as soon as
    # we recv again (msgq/visionipc/visionipc_pyx.pyx:153), so it must never be
    # held across the model call.
    if detect:
      self.pipeline.prepare(data, width, height, frame.stride, frame.uv_offset, geom)
    else:
      # A classify-only frame needs RGB only for verified lamp rows, unless
      # the recorder accepts it. Copy both NV12 planes while they are valid.
      self.pipeline.preprocess.capture_nv12(data, width, height, frame.stride, frame.uv_offset, geom)
    # W134 Addendum A: copy the full-resolution luma for NCC template
    # re-localisation before the buffer is dropped (same lifetime rule).
    try:
      y_plane, _uv = crops.nv12_planes(data, width, height, frame.stride, frame.uv_offset)
      self.pipeline.capture_luma(y_plane, width)
    except Exception:
      pass
    # A shared buffer can be recycled while copying. Check its identity
    # against the packet after both the ROI and the luma have been copied.
    packet_id = getattr(self.client, "frame_id", None)
    if packet_id is not None and getattr(frame, "frame_id", packet_id) != packet_id:
      raise ValueError("recycled road camera buffer")
    del frame, data
    self._geom = geom if width == cars.FRAME_WIDTH else None

    now = time.monotonic()
    if self._live_camera:
      self._capture_times.append((now, self._exposure_time))
    observe = self.recorder is not None
    if isinstance(self.recorder, recorder.TlvRecorder):
      try:
        observe = self.recorder.begin_frame()
      except Exception:
        observe = False
    self._update_before_turn(now, focal, foe_x)
    out = self.pipeline.infer(
      view, geom, image_width=width, path_x=path_x, path_y=path_y,
      left_intent=self._left_intent(), now=now, detect=detect, stopped=self._stopped(now),
      observe=observe,
      horizon_y=horizon, gate_enabled=self._gate_enabled, v_ego_kph=v_ego_kph,
    )
    self.last_view = out.view
    self.processed += 1
    return (out, geom, view, raised, horizon) if observe else None

  def _offer_recorder(self, out, geom: crops.ViewGeometry, view: str, raised: bool, horizon: float) -> None:
    """Hand this frame's crop + metadata to the shadow-mode recorder (hot path)."""
    car = self.sm["carState"] if self.sm is not None and self.sm.seen["carState"] else None
    # The drained VisionIPC packet identifies the actual pixels. The last
    # roadCameraState received by the separate service can be a frame behind.
    packet_id = getattr(self.client, "frame_id", None)
    if packet_id is not None:
      frame_id = int(packet_id)
      frame_source = "packet"
    elif self.sm is not None and self.sm.seen["roadCameraState"]:
      frame_id = int(self.sm["roadCameraState"].frameId)
      frame_source = "camera"
    else:
      frame_id = self.pipeline.probe.index if self.pipeline.probe is not None else int(self.pipeline.frame_idx) - 1
      frame_source = "step"

    self.recorder.offer(
      self.pipeline.preprocess,
      now=time.monotonic(),
      frame_id=frame_id,
      frame_source=frame_source,
      view=out.view,
      raised=bool(raised),
      geom=geom,
      horizon_y=float(horizon),
      calib_rpy=self._calib_rpy,
      v_ego=_as_float(car.vEgo) if car is not None else None,
      a_ego=_as_float(car.aEgo) if car is not None else None,
      # Same left-positive rad/s value odometry uses (W134): livePose -z, not
      # carState.yawRate, so tlvrec analysis sees one consistent unit/sign.
      yaw_rate=self._yaw_rate_left_rps(),
      steering_angle_deg=_as_float(getattr(car, "steeringAngleDeg", None)),
      left_blinker=bool(car.leftBlinker) if car is not None else None,
      right_blinker=bool(car.rightBlinker) if car is not None else None,
      dets=out.dets,
      gated=out.gated,
      tracks=self.pipeline.tracker.tracks,
      red_vote_boxes=self.pipeline.red_vote_boxes,
      stopped_match=self.pipeline.stopped_match,
      probe=self.pipeline.probe,
      exposure=self._exposure_time if self._live_camera else None,
      skipped=self.skipped_budget, dropped=self.dropped,
      interruptions=self._interruptions,
      spare=(self.pipeline.probe is not None and self.pipeline.probe.detect
             and self.budget.credit_now() >= self.budget.estimate("detect") + self.budget.estimate("classify")),
      onset_strict=self.pipeline.red_vote_onset_strict,
      relevant_track_id=int(out.track_id),
      state=int(out.state),
      state_conf=float(out.state_conf),
      red_likely=bool(out.red_likely),
    )

  def _look_for_cars(self, now: float, kind: str | None) -> None:
    """After the publish, on the picture the light detector has just seen."""
    if getattr(self.backend, "active", None) != "dsp":
      self.cars.lights_lost()
    if not self.cars.on:
      return
    if self._mem.suspend_reason is not None:
      self.cars.close(self._mem.suspend_reason, wait=False)
    elif self._mem_available is not None and self._mem_available < cars.KEEP_FREE_BYTES:
      self.cars.close(f"memory:{self._mem_available // resources.MB}MB", wait=False)
    elif (kind == "detect" and self.last_view == "far" and self._geom is not None and self._status()[0] == STATUS_RUNNING
          and self.cars.due(now, self._v_ego_kph(), time.monotonic() - now)):
      self.cars.look(now, self.pipeline.preprocess.model_input, self._geom, int(self._last_camera_id or 0))

  def _offer_wide(self, now: float, looked: bool) -> None:
    """One wide-camera photo of a light, after the publish and only with processor time to spare: standing at a
    visible red there is hardly any, and every millisecond comes off the next look at the light.
    The same picture is read while the car waits at a red that has left the road camera's picture."""
    if not self.sm.seen["carState"]:
      return
    v_ego = float(self.sm["carState"].vEgo)
    state = self.pipeline.last_state
    box = self.pipeline.last_relevant_box
    reason = self.wide_photos.due(now, v_ego, state, 0.0 if box is None else box[2] - box[0])
    if not looked or self._status()[0] != STATUS_RUNNING:  # without a look the boxes are older than the road frame id
      return
    if state in widecam.RED_STATES:
      if box is not None:  # the red is held for 2 s after its light has left the picture
        self.wide_green.road_red(now, box, self.odo.s)
    elif state not in (tracker.SignalState.none, tracker.SignalState.redLikely):
      self.wide_green.forget()
    credit = self.budget.credit_now()
    read = (state == tracker.SignalState.none and self.classifier.enabled and not self._left_intent()
            and getattr(self.backend, "active", None) == "dsp"  # on the processor one picture takes 280 ms
            and self.wide_green.due(now, v_ego, self.odo.s, credit))
    rec = self.recorder
    spare = self.budget.estimate("detect") + self.budget.estimate("classify") if reason in ("gone", "stop") else widecam.LIGHT_CREDIT_S
    if not isinstance(rec, recorder.TlvRecorder) or not rec.wide_ready or credit < spare:
      reason = None
    if reason is None and not read:
      return
    calib = self.sm["liveCalibration"] if self.sm.seen["liveCalibration"] else None
    wide_from_device = [float(x) for x in calib.wideFromDeviceEuler] if calib is not None else None
    photo = self.wide_camera.grab(self._last_camera_sof, self._calib_rpy, wide_from_device)
    if photo is None:
      return
    if self._live_camera and time.clock_gettime_ns(time.CLOCK_BOOTTIME) - photo["timestamp_sof"] > widecam.MAX_AGE_S * 1e9:
      return
    heads = self._read_wide(now, photo) if read else None
    if reason is None:
      return
    since_red = now - self.wide_photos.last_red
    if rec.offer_wide(
      **photo, reason=reason, tracks=self.pipeline.tracker.tracks, t_mono=time.monotonic(),
      calib_rpy=self._calib_rpy, wide_from_device=wide_from_device, v_ego=v_ego,
      state=int(state), state_conf=float(self.pipeline.last_conf), since_red_s=since_red if math.isfinite(since_red) else None,
      top_exit=bool(self.sm.seen["carrotMan"] and self.sm["carrotMan"].tlvTopExit),
      relevant_track_id=int(self.pipeline.last_track_id), relevant_box=None if box is None else [float(v) for v in box],
      road_frame_id=self._last_camera_id, road_timestamp_sof=self._last_camera_sof, road_horizon_y=self._horizon_y,
      heads=heads, greens=self.wide_green.greens,
    ):
      self.wide_photos.taken(now, reason)

  def _read_wide(self, now: float, photo: dict) -> list:
    """The lights of a wide picture, for the rule that waits for the green."""
    self.wide_green.last_read = now
    greens, self.wide_green.greens = self.wide_green.greens, 0  # a picture that cannot be read breaks the row of greens
    geom, image = photo["geom"], photo["model_input"].model_input
    width, height = self.client.width, self.client.height
    focal = crops.focal_px_for_width(width)
    ahead = widecam.vanishing_point(self._calib_rpy, None, focal, width, height)
    aim = self.wide_green.aim(self.odo.s, ahead, focal, photo["ahead"], geom.focal_px)
    found = self.wide_decoder.decode(self.backend.infer(image), "far")
    boxes = self.wide_green.nearest(aim, [crops.map_model_box_to_full((d.x1, d.y1, d.x2, d.y2), geom) for d in found])
    batch, count = self.wide_crops.build(image, geom, boxes)
    heads = []
    if count:
      active = getattr(self.classifier, "classify_active", None)
      logits = active(batch, count) if active is not None else self.classifier.classify(batch)
      if logits is None:
        return heads
      probs = np.empty((count, 8), dtype=np.float32)
      pipeline._softmax_rows_into(probs, logits[:count])
      heads = [widecam.head(image[0], geom, boxes[i], p) for i, p in zip(self.wide_crops.filled_indices, probs, strict=True)]
    self.wide_green.greens = greens
    if self.wide_green.read(now, aim, heads):
      from openpilot.common.swaglog import cloudlog
      cloudlog.event("tlv_wide_green", since_red_s=now - self.wide_green.seen_s, aim=aim, heads=heads)
    return heads

  def _path_x(self):
    if self.sm is not None and self.sm.seen["modelV2"] and self._model_fresh():
      return tuple(self.sm["modelV2"].position.x)
    return ()

  def _path_y(self):
    if self.sm is not None and self.sm.seen["modelV2"] and self._model_fresh():
      return tuple(self.sm["modelV2"].position.y)
    return ()

  def _road_edge_xz(self):
    sm = getattr(self, "sm", None)
    if sm is not None and sm.seen["modelV2"] and self._model_fresh():
      return range_est.road_edges_mean_z(getattr(sm["modelV2"], "roadEdges", None))
    return None, None

  def _model_fresh(self) -> bool:
    return bool(self.sm is not None and time.monotonic() - self.sm.recv_time["modelV2"] <= MODEL_FRESH_S)

  def _left_intent(self) -> bool:
    if self.sm is None:
      return False
    if self.sm.seen["carState"] and bool(self.sm["carState"].leftBlinker):
      return True
    if self.sm.seen["carrotMan"] and str(self.sm["carrotMan"].atcType) in LEFT_INTENT_ATCTYPES:
      return not self._is_before_turn()
    return False

  def _left_turn_ahead_m(self) -> float | None:
    """Metres to an announced left turn; None once it has begun or with the left blinker on."""
    sm = self.sm
    if (sm is None or not sm.seen["carrotMan"] or not sm.seen["carState"] or sm["carState"].leftBlinker
        or str(sm["carrotMan"].atcType) != "atc left"):
      return None
    return float(sm["carrotMan"].xDistToTurn)

  def _last_vote(self) -> int:
    track = self.pipeline.tracker.track_by_id(self.pipeline.last_track_id) if self.pipeline.last_track_id >= 0 else None
    return track.votes[-1][1] if track is not None and track.votes else -1

  def _is_before_turn(self) -> bool:
    """Asked before each inference and for each message, also for one without a new picture."""
    rule = getattr(self, "before_turn", None)
    return (rule is not None and rule.on and self._left_turn_ahead_m() is not None
            and rule.holds(v_ego=self._v_ego_kph() / 3.6, track_id=self.pipeline.last_track_id,
                           box=self.pipeline.last_relevant_box, vote=self._last_vote()))

  def _update_before_turn(self, now: float, focal_px: float, ahead_x: float) -> None:
    pipe = self.pipeline
    others = [t.box for t in pipe.tracker.tracks
              if t.track_id != pipe.last_track_id and sum(cls != tracker.LampClass.OFF for _, cls, _ in t.votes) >= 2]
    self.before_turn.update(
      now, route_m=self._left_turn_ahead_m(), v_ego=self._v_ego_kph() / 3.6, track_id=pipe.last_track_id,
      box=pipe.last_relevant_box, range_m=self._range_m, vote=self._last_vote(),
      others=others, focal_px=focal_px, ahead_x=ahead_x)

  def _stopped(self, now: float) -> bool:
    # The scheduling speed defaults to zero without carState. A missing
    # speed must never qualify an image for the stopped-lamp comparison.
    sm = self.sm
    if (sm is None or not sm.seen.get("carState") or not sm.valid.get("carState")
        or not 0.0 <= now - sm.recv_time.get("carState", -math.inf) <= STOPPED_STATE_MAX_AGE_S):
      return False
    car = sm["carState"]
    return bool(car.standstill and not car.leftBlinker and not car.rightBlinker)

  def _v_ego_kph(self) -> float:
    if self.sm is not None and self.sm.seen["carState"]:
      return float(self.sm["carState"].vEgo) * 3.6
    return 0.0

  # -- system guards --------------------------------------------------------

  def _poll_system(self, now: float) -> None:
    """1 Hz: /proc/stat cores guard, RSS soft/hard, MemAvailable floor."""
    if now - self._last_proc_poll < PROC_POLL_S:
      return
    self._last_proc_poll = now
    self._sync_recorder_mode()
    self._cpu_reason = self.cpu_guard.update(now, resources.read_text(PROC_STAT))
    rss_bytes = resources.read_rss_bytes(PROC_SELF_STATM, self.page_size)
    mem_available = resources.read_mem_available_bytes(PROC_MEMINFO)
    if rss_bytes is None:
      return
    self._rss_bytes = rss_bytes
    self._mem, self._mem_available = self.mem_guard.update(now, rss_bytes, mem_available), mem_available
    if self._mem.run_gc:
      gc.collect()
    if self._mem.drop_caches:
      resources.drop_caches()
    if self._mem.exit_reason is not None:
      self._hard_exit_reason = self._mem.exit_reason

  def _handle_hard_exit(self) -> None:
    """Hard RSS limit: publish status=error and set the CarrotTlvDisabled latch
    so the manager's enable_tlvd() goes False and tlvd is not restarted
    (restart_if_crash alone would start the process again regardless of exit
    code). The latch clears on the next manager start."""
    reason = self._hard_exit_reason or "rss_hard"
    self._publish("error", reason)
    try:
      self.params.put_bool("CarrotTlvDisabled", True)
    except Exception as exc:
      print(f"tlvd: failed to set CarrotTlvDisabled on {reason}: {exc!r}", flush=True)
    print(f"tlvd: hard memory limit ({reason}); exiting without restart", flush=True)

  def close_recorder(self) -> None:
    """Drain the recorder queue (bounded) when tlvd shuts down."""
    if self.recorder is None:
      return
    try:
      self.recorder.close(timeout_s=1.0)
    except Exception:
      pass

  def _sync_recorder_mode(self) -> None:
    """Recorder is wanted whenever tlvd runs (W129: no mode gate).

    The manager does not restart tlvd on setting changes, so this stays on the
    1 Hz poll; a tlvd with no recorder yet constructs it lazily (TICI or an
    injected test root) with the RECORDER_RETRY_S backoff."""
    if self.recorder is not None:
      self.recorder.active = True
      return
    if not (_host_is_tici() or self._recorder_root is not None):
      return
    now = time.monotonic()
    if now - self._recorder_last_try < RECORDER_RETRY_S:
      return  # backoff so a failing construction cannot retry every second
    self._recorder_last_try = now
    try:
      self.recorder = recorder.TlvRecorder(root=self._recorder_root, active=True)
      print(f"tlvd: recorder root={self.recorder.root}", flush=True)
    except Exception as exc:
      self._recorder_failures += 1
      if self._recorder_failures == 1:
        print(f"tlvd: recorder disabled: {exc!r}", flush=True)

  def _update_odometry(self, now: float) -> None:
    """Integrate fresh carState vEgo and livePose yaw for ego-motion prediction.

    vEgo comes from carState; the yaw rate comes from livePose, NOT
    carState.yawRate. The unit trap: on this Hyundai (opendbc
    hyundai/carstate.py:520, ESP12.YAW_RATE) carState.yawRate is in deg/s with
    the OPPOSITE sign to openpilot's rad/s-left-positive convention, so feeding
    it to EgoOdometry made a 0.77 deg/s straight-road bias a -0.77 rad/s yaw and
    the predicted boxes flew off-frame (field route 00000449). livePose is
    rad/s; the camera/device z axis points DOWN, so a left turn is negative z and
    yaw_left = -angularVelocityDevice.z. It is used only when livePose is seen,
    valid, and younger than LIVEPOSE_MAX_AGE_S; otherwise yaw_rate_rps=None
    (EgoOdometry keeps the previous yaw). If livePose was never seen the yaw
    stays 0 (no psi integration); carState.yawRate is never used here.
    """
    if self.sm is None:
      return
    v_ego = None
    if self.sm.updated["carState"]:
      v_ego = _as_float(self.sm["carState"].vEgo)
    if self.sm.seen.get("livePose") and self.sm.valid.get("livePose"):
      av = self.sm["livePose"].angularVelocityDevice
      age = time.monotonic() - self.sm.recv_time.get("livePose", 0.0)
      if bool(av.valid) and age <= LIVEPOSE_MAX_AGE_S:
        self.odo.update(now, v_ego, -_as_float(av.z))
        return
    # No fresh valid livePose: advance time/vEgo only (yaw unchanged).
    if self.sm.updated["carState"]:
      self.odo.update(now, v_ego, None)

  def _yaw_rate_left_rps(self) -> float | None:
    """Left-positive rad/s yaw from livePose (same value odometry integrates)."""
    if self.sm is None or not (self.sm.seen.get("livePose") and self.sm.valid.get("livePose")):
      return None
    av = self.sm["livePose"].angularVelocityDevice
    if not bool(av.valid):
      return None
    if time.monotonic() - self.sm.recv_time.get("livePose", 0.0) > LIVEPOSE_MAX_AGE_S:
      return None
    return -_as_float(av.z)

  # -- watchdog -------------------------------------------------------------

  def _feed_watchdog(self, now: float) -> None:
    # Every signal is intrinsic to its message (a value the publisher wrote),
    # never an inter-arrival time measured by tlvd: tlvd blocks ~0.7 s in each
    # detect, so its own sampling gaps looked like controls/camera stress and
    # suspended tlvd right after every resume (field route 447).
    frame_drop = None
    exec_time = None
    thermal = None
    max_temp_c = None
    controls_lag_ms = None
    if self.sm.updated["modelV2"]:
      model = self.sm["modelV2"]
      frame_drop = float(model.frameDropPerc)
      exec_time = _as_float(model.modelExecutionTime)
    if self.sm.updated["deviceState"]:
      device = self.sm["deviceState"]
      thermal = _enum_ordinal(device.thermalStatus)
      max_temp_c = _as_float(getattr(device, "maxTempC", None))
    if self.sm.seen["carState"] and self.sm.updated["carState"]:
      controls_lag_ms = _as_float(getattr(self.sm["carState"], "cumLagMs", None))
    self.watchdog.update(
      now, frame_drop=frame_drop, exec_time=exec_time, thermal=thermal,
      controls_lag_ms=controls_lag_ms, max_temp_c=max_temp_c,
    )

  # -- publish --------------------------------------------------------------

  def _publish(self, status: str, reason: str) -> None:
    from openpilot.cereal import messaging
    msg = messaging.new_message("carrotTlv")
    out = msg.carrotTlv
    # W138: the message carries a real payload and its consumer checks status
    # itself, so mark it valid (the capnp default is False; the missing valid
    # bit kept every carrotTlv message out of carrot_serv's fusion path).
    msg.valid = True
    out.status = status
    out.suspendReason = reason
    out.view = CAPNP_VIEW[self.last_view]
    out.inferMs = float(self.pipeline.infer_ms)
    out.procMs = float(self.pipeline.proc_ms)
    out.droppedFrames = int(self.dropped)
    now = time.monotonic()
    out.cpuCredit = float(self.budget.credit)
    out.cpuDuty = float(self.budget.duty or 0.0)
    out.detHz = float(self._frame_rate("detect", now))
    out.clsHz = float(self._frame_rate("classify", now))
    out.detCostMs = float(self.budget.estimate_ms("detect"))
    out.clsCostMs = float(self.budget.estimate_ms("classify"))
    out.skippedBudget = int(self.skipped_budget)
    out.tailGated = int(self.pipeline.tail_gated_total)
    ordered = self._ordered_dets()[:MAX_PUBLISHED_DETS]
    out.init("dets", len(ordered))
    for i, det in enumerate(ordered):
      d = out.dets[i]
      d.cls = int(det.cls)
      d.score = float(det.score)
      d.x1 = float(det.x1)
      d.y1 = float(det.y1)
      d.x2 = float(det.x2)
      d.y2 = float(det.y2)
    track = self.pipeline.tracker.track_by_id(self.pipeline.last_track_id) if self.pipeline.last_track_id >= 0 else None
    out.state = "redLikely" if self.pipeline.last_red_likely else self.pipeline.last_state.name
    out.stateConf = float(self.pipeline.last_conf)
    if self.pipeline.last_red_likely and track is not None and track.votes:
      # Before the first confirmed colour last_conf is 0, and carrot_serv drops a state below TLV_CONF_MIN:
      # 695 of 695 first suspected reds from 12-23 to 12-28 never reached the car.
      out.stateConf = max(out.stateConf, float(track.votes[-1][2]))
    out.relevantTrackId = int(self.pipeline.last_track_id)
    # W136: the relevant track's ego-predicted full-frame box for this frame.
    # Zero box otherwise (relevantTrackId < 0 or no box). Unlike dets[0] this
    # never falls back to an unrelated detection.
    rel_box = self.pipeline.last_relevant_box
    rel_range_m = 0.0
    if self.pipeline.last_track_id >= 0 and rel_box is not None:
      out.relevantBox.x1 = float(rel_box[0])
      out.relevantBox.y1 = float(rel_box[1])
      out.relevantBox.x2 = float(rel_box[2])
      out.relevantBox.y2 = float(rel_box[3])
      out.relevantBox.score = 1.0
      out.relevantBox.cls = 0
      client = getattr(self, "client", None)
      width = client.width if client is not None else crops.REFERENCE_WIDTH
      height = client.height if client is not None else crops.REFERENCE_HEIGHT
      focal = crops.focal_px_for_width(width)
      road_x, road_z = self._road_edge_xz()
      rel_range_m = range_est.fused_tl_range_m(
        rel_box, getattr(self, "_calib_rpy", None), focal, width, height,
        h_cam_m=getattr(self, "_calib_height_m", None),
        road_x=road_x, road_z=road_z,
      )
    out.relevantRangeM = self._range_m = float(rel_range_m)
    out.relevantProven = status == STATUS_RUNNING and track is not None and rel_range_m > 0.0 and track.proven(now)
    out.beforeTurn = status == STATUS_RUNNING and self.pipeline.last_track_id >= 0 and self._is_before_turn()
    # W139c: relevant track detector support (last 2.5 s) and cumulative red
    # sustain frames, for the fast-road phantom gate downstream.
    out.relevantDetSupport = int(min(255, max(0, self.pipeline.last_relevant_det_support)))
    out.redSustain = int(self.pipeline.red_sustain_total)
    # A publish can repeat an earlier inference across a turn-intent change
    # or the end of the track's red-history window.
    released = status == STATUS_RUNNING and getattr(self.pipeline, "last_released", False)
    confirmed = (status == STATUS_RUNNING and self.pipeline.last_track_id >= 0
                 and self.pipeline.last_track_id == getattr(self.pipeline, "confirmed_go_track_id", -1))
    left_intent = self._left_intent() if released or confirmed else False
    # Before the route's left turn only a confirmed green counts: an early release would leave the state red, and that
    # red would come back when the car has started and the turn counts again.
    out.relevantReleased = bool(
      released and not out.beforeTurn and self.pipeline.last_track_id == self.pipeline.release_track_id
      and self.pipeline.release_left_intent == left_intent
      and self.pipeline.tracker.go_after_red(self.pipeline.last_track_id, now)
    )
    # W150b may bridge an OFF or a weak green to prevent re-braking. A
    # consumer still waiting for a cue must check the current votes afresh.
    out.releaseMovement = "none"
    vote_cls, vote_prob, vote_age_ms = -1, 0.0, 0
    if track is not None and track.votes:
      t, vote_cls, vote_prob = track.votes[-1]
      captured = t
      if getattr(self, "_live_camera", False):
        captured = next((c for vote, c in reversed(self._capture_times) if vote == t), -math.inf)
      vote_age_ms = min(65535, math.ceil((now - captured) * 1000.0)) if math.isfinite(captured) and captured <= now else 65535
      if vote_age_ms > tracker.GREEN_VOTE_MAX_AGE_S * 1000:
        confirmed = False
      elif out.relevantReleased:
        release = self.pipeline.release_votes(track, now, left_intent)
        if release is not None:
          out.releaseMovement = "left" if left_intent else "straight"
          _, vote_cls, vote_prob = release[1]
    # A held state or the red history of a different lamp cannot initiate
    # a start. Detector-only configurations have no classifier telemetry.
    out.goAfterRed = bool(
      confirmed and track is not None and track.track_id == self.pipeline.last_track_id
      and self.pipeline.current_go_evidence(track, now, left_intent)
      and self.pipeline.tracker.go_after_red(track.track_id, now)
    )
    release_green_arrow = (
      out.relevantReleased and out.releaseMovement == "left"
      and vote_cls == int(tracker.LampClass.GREEN_LEFT)
      and tracker.GREEN_RELEASE_PROB <= vote_prob <= 1.0
    )
    confirmed_green_arrow = (
      out.goAfterRed and left_intent and track is not None
      and self.pipeline.green_arrow_ok(track, now)
    )
    out.greenArrow = bool(status == STATUS_RUNNING and not out.beforeTurn and (release_green_arrow or confirmed_green_arrow))
    out.relevantVoteCls = int(vote_cls)
    out.relevantVoteProb = float(vote_prob)
    out.relevantVoteAgeMs = int(vote_age_ms)
    out.wideGreen = (status == STATUS_RUNNING and now - self.wide_green.go_s <= widecam.GO_S
                     and self.pipeline.last_state == tracker.SignalState.none and not self._left_intent())
    out.earlyYellow = bool(
      status == STATUS_RUNNING
      and not self.pipeline.last_red_likely
      and self.pipeline.last_state == tracker.SignalState.yellow
      and getattr(self.pipeline, "last_early_yellow", False)
    )
    out.carFrameId, seen, out.carsMs, out.carsX0, out.carsY0, out.carsLight = self.cars.take()
    out.init("cars", len(seen))
    for car, (x1, y1, x2, y2, score) in zip(out.cars, seen, strict=True):
      car.x1, car.y1, car.x2, car.y2, car.score = x1, y1, x2, y2, score
    self.pub.send("carrotTlv", msg)
    # Record only the first publish for this inference. Repeated publishes
    # may legitimately change the release flags as votes expire.
    probe = getattr(self.pipeline, "probe", None)
    if probe is not None and probe.publication is None:
      try:
        probe.publication = {
          "t": now, "status": status, "id": int(out.relevantTrackId), "state": str(out.state),
          "released": bool(out.relevantReleased), "movement": str(out.releaseMovement), "go_after_red": bool(out.goAfterRed),
          "vote_age_ms": int(vote_age_ms), "range_m": float(out.relevantRangeM),
          "det_hz": float(out.detHz), "cls_hz": float(out.clsHz), "cpu_duty": float(out.cpuDuty), "proc_ms": float(out.procMs),
        }
      except Exception:
        # This diagnostic is optional on old replay schemas.
        pass

  def _ordered_dets(self) -> list[tracker.Detection]:
    last_track_id = self.pipeline.last_track_id
    if last_track_id < 0 or not self.pipeline.tracker.last_matches:
      return self.pipeline.last_dets
    relevant = None
    rest: list[tracker.Detection] = []
    for det, track_id in self.pipeline.tracker.last_matches:
      if track_id == last_track_id and relevant is None:
        relevant = det
      else:
        rest.append(det)
    if relevant is None:
      return self.pipeline.last_dets
    return [relevant, *rest]

  def _update_pipeline_for_status(self, status: str, now: float) -> bool:
    if status == STATUS_RUNNING:
      self._suspend_since = None
      self._suspend_reset_done = False
      return False
    # A short suspension retains red history. A detect-only resume or a
    # different track must never release the hold using pre-pause greens.
    self.pipeline.interrupt_release(now)
    if status == "error":
      self._suspend_since = None
      if not getattr(self, "_suspend_reset_done", False):
        self.pipeline.reset()
        self._suspend_reset_done = True
        return True
      return False
    since = getattr(self, "_suspend_since", None)
    if since is None:
      self._suspend_since = now
      return False
    if not getattr(self, "_suspend_reset_done", False) and now - since >= SUSPEND_PIPELINE_RESET_S:
      self.pipeline.reset()
      self._suspend_reset_done = True
      return True
    return False

  def _status(self) -> tuple[str, str]:
    if self.backend_error:
      return "error", self.backend_error
    if self._cpu_reason is not None:
      return "suspended", self._cpu_reason
    if self._mem.suspend_reason is not None:
      return "suspended", self._mem.suspend_reason
    if self.watchdog.status == STATUS_BASELINE:
      return "suspended", STATUS_BASELINE
    if self.watchdog.status == STATUS_SUSPENDED:
      return "suspended", self.watchdog.reason or STATUS_SUSPENDED
    if self.client is None or not self.client.is_connected():
      return "suspended", "no_camera"
    return STATUS_RUNNING, ""

  # -- logging --------------------------------------------------------------

  def _log_error(self, text: str, now: float) -> None:
    if now - self._last_error_log >= ERROR_LOG_INTERVAL_S:
      self._last_error_log = now
      print(text, flush=True)

  def _log_detector_runtime(self) -> None:
    """One rlog event when the detector runtime is first known or changes.

    A lost DSP only shows as a ~250 ms detector on the CPU (1.5 Hz instead of
    9), and stdout is not uploaded: AGNOS 20.8 dropped libcdsprpc.so and three
    drives ran like that with no trace of the reason."""
    runtime = getattr(self.backend, "active", None) or self.runtime_name or "none"
    if (runtime, self.cars.state) == self._logged_runtime:
      return
    self._logged_runtime = runtime, self.cars.state
    from openpilot.common.swaglog import cloudlog
    reason = str(getattr(self.backend, "fallback_reason", "") or self.dsp_error or self.backend_error)[:1200]
    # event() logs at error level whenever the key `error` is present.
    cloudlog.event("tlvDetectorRuntime", runtime=runtime, reason=reason, cars=self.cars.state[:300], **({"error": True} if reason else {}))

  def _frame_rate(self, kind: str, now: float) -> float:
    """Frames per second of `kind` over the last STATS_INTERVAL_S seconds."""
    times = self._frame_times[kind]
    while times and now - times[0] > STATS_INTERVAL_S:
      times.popleft()
    if len(times) < 2:
      return 0.0
    span = times[-1] - times[0]
    return (len(times) - 1) / span if span > 0.0 else 0.0

  def _maybe_log_stats(self, now: float) -> None:
    if now - self._last_stats < STATS_INTERVAL_S:
      return
    self._last_stats = now
    duty = self.budget.duty
    duty_text = "n/a" if duty is None else f"{duty * 100.0:.0f}%"
    status, _ = self._status()
    rss_mb = self._rss_bytes / resources.MB
    decoder_nc = getattr(self.decoder, "num_classes", None)
    det_nc_text = "-" if decoder_nc is None else str(decoder_nc)
    parts = (
      f"runtime={self.runtime_name or 'none'}",
      f"det_rt={getattr(self.backend, 'active', None) or self.runtime_name or 'none'}",
      f"frames={self.processed}",
      f"dropped={self.dropped}",
      f"skipped_budget={self.skipped_budget}",
      f"credit={self.budget.credit:.2f}s",
      f"duty={duty_text}",
      f"est_det={self.budget.estimate_ms('detect'):.0f}ms",
      f"est_cls={self.budget.estimate_ms('classify'):.0f}ms",
      f"det_nc={det_nc_text}",
      f"det_hz={self._frame_rate('detect', now):.2f}",
      f"cls_hz={self._frame_rate('classify', now):.2f}",
      f"tail_gated={self.pipeline.tail_gated_total}",
      f"standstill_box_votes={self.pipeline.standstill_box_votes}",
      f"rss={rss_mb:.0f}MB",
      f"infer={self.pipeline.infer_ms:.0f}ms",
      f"proc={self.pipeline.proc_ms:.0f}ms",
      status,
    )
    if self.recorder is not None:
      rec = self.recorder.stats()
      parts = parts + (
        f"rec_saved={rec['saved']}",
        f"rec_full={rec['dropped_full']}",
        f"rec_rate={rec['dropped_rate']}",
        f"rec_mb={rec['bytes'] / resources.MB:.1f}",
        f"rec_pause={rec['paused'] or 'no'}",
      )
    print("tlvd: stats " + " ".join(parts), flush=True)

  # -- main loop ------------------------------------------------------------

  def _publish_tick(self, now: float, frame, kind: str | None) -> None:
    """Publish before the recorder can request the remaining RGB rows.

    The recorder still copies the current workspace before the next recv.
    All work, including publication and recording, stays on the CPU budget.
    """
    record = None
    if kind is not None:
      self.budget.begin(kind, now)
    try:
      if kind is not None:
        try:
          record = self._process_frame(frame, kind=kind, v_ego_kph=self._v_ego_kph())
        except Exception as exc:
          # An incomplete frame must not publish a previous green release.
          self.pipeline.interrupt_release(time.monotonic())
          self._log_error(f"tlvd: frame processing error: {exc!r}", now)
        self._frame_times[kind].append(now)
        if kind == "detect":
          self.last_detect = now
        self.last_classify = now  # detect also classifies the tracked lights
        self.budget.tick(now)
      status, reason = self._status()
      reset = self._update_pipeline_for_status(status, now)
      if reset:
        self.before_turn = before_turn.BeforeTurn()
      self._publish(status, reason)
      if self.recorder is not None:
        try:
          # Backend error strings can contain paths. Close each interval on
          # the first running tick even when no picture is due on that tick.
          tag = None if status == STATUS_RUNNING else (status, str(reason)[:64] if status == STATUS_SUSPENDED else "error")
          self._interruptions.tick(now, tag)
          if record is not None and not reset:
            self._offer_recorder(*record)
        except Exception as exc:
          self._log_error(f"tlvd: recorder offer error: {exc!r}", time.monotonic())
    finally:
      if kind is not None:
        self.budget.end(now)

  def _make_board_net(self):
    """Optional: without it a red vote is taken as it is."""
    try:
      return board_net.BoardNet()
    except Exception as exc:
      print(f"tlvd: picture check of red lights off: {exc!r}", flush=True)
      return None

  def run(self) -> None:
    from openpilot.cereal import messaging

    self.sm = messaging.SubMaster(["modelV2", "deviceState", "controlsState", "roadCameraState", "carState", "carrotMan", "liveCalibration", "livePose"])
    self.pub = messaging.PubMaster(["carrotTlv"])
    # carrotTlv has no free text/enum field for the runtime, so it is printed
    # once here and repeated in the periodic stats line.
    print(f"tlvd: runtime={self.runtime_name or 'none'} sign_native={int(signs.NATIVE_PREFILTER)}", flush=True)
    if not self.pipeline.relocalizer.enabled:
      # cv2 (opencv-python-headless) is an optional wheel; without it template
      # re-localisation is disabled and behaviour is exactly the pre-W134 path
      # plus the livePose yaw fix.
      print("tlvd: refine disabled (cv2 unavailable); template re-localisation off", flush=True)
    if self.classifier_error:
      print(f"tlvd: lamp classifier disabled: {self.classifier_error}", flush=True)
    elif self.classifier.enabled:
      batch = "variable" if getattr(self.classifier, "variable_batch", False) else "fixed"
      print(f"tlvd: lamp classifier ready ({batch} batch)", flush=True)
    from openpilot.common.realtime import Ratekeeper
    rk = Ratekeeper(PUBLISH_HZ, print_delay_threshold=None)

    while True:
      now = time.monotonic()
      self.sm.update(0)
      self._update_odometry(now)
      self._feed_watchdog(now)
      self._log_detector_runtime()
      self._poll_system(now)
      # Keep credit/duty live even across suspensions (all process CPU charged).
      self.budget.tick(now)
      if self._hard_exit_reason is not None:
        self._handle_hard_exit()
        return  # exit code 0; the CarrotTlvDisabled latch keeps the manager from restarting tlvd

      frame = kind = None
      if self.client is None or not self.client.is_connected():
        self._connect()
      if self.client is not None:
        frame = self._drain_newest_frame()
        if frame is not None:
          self.last_frame_mono = now
          if self._can_infer():
            kind = choose_frame_kind(
              now=now, last_detect=self.last_detect, last_classify=self.last_classify,
              has_tracks=self.pipeline.has_tracks, classifier_enabled=self.classifier.enabled,
              budget=self.budget, far_tracks_only=self.pipeline.far_tracks_only,
            )
            if kind is None:
              self.skipped_budget += 1  # budget/schedule skip, NOT a dropped frame
        elif self.last_frame_mono > 0.0 and now - self.last_frame_mono > FRAME_STALE_S:
          self._disconnect()

      self._publish_tick(now, frame, kind)
      try:
        self._look_for_cars(now, kind)
      except Exception as exc:
        self.cars.close(repr(exc), wait=False)
        self._log_error(f"tlvd: cars error: {exc!r}", now)
      try:
        self._offer_wide(now, kind is not None)
      except Exception as exc:
        self._log_error(f"tlvd: wide photo error: {exc!r}", now)
      self._maybe_log_stats(now)
      rk.keep_time()


def crash_loop_guard(params, now: float) -> bool:
  """Record this start; True (and CarrotTlvDisabled set) when tlvd has started
  more than CRASH_LOOP_MAX_STARTS times within CRASH_LOOP_WINDOW_S."""
  starts: list[float] = []
  for item in _param_text(params, "CarrotTlvRecentStarts", "").split(","):
    try:
      t = float(item)
    except ValueError:
      continue
    if 0.0 <= now - t <= CRASH_LOOP_WINDOW_S:
      starts.append(t)
  starts.append(now)
  try:
    params.put("CarrotTlvRecentStarts", ",".join(f"{t:.1f}" for t in starts))
  except Exception:
    pass
  if len(starts) <= CRASH_LOOP_MAX_STARTS:
    return False
  try:
    params.put_bool("CarrotTlvDisabled", True)
  except Exception as exc:
    print(f"tlvd: failed to set CarrotTlvDisabled on crash loop: {exc!r}", flush=True)
  return True


def main() -> None:
  # Direct-run fallback: tlvd_launch sets these before importing this module in
  # the spawn child; setdefault keeps an explicit parent value for direct runs.
  for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(key, "1")
  os.environ.setdefault("DEV", "CPU")
  from openpilot.common.params import Params
  params = Params()
  # W129: no CarrotTlvMode gate; the manager starts tlvd whenever
  # TrafficLightDetectMode >= 1 and the CarrotTlvDisabled latch is clear.
  if _param_int(params, "TrafficLightDetectMode") < 1:
    print("tlvd: disabled (TrafficLightDetectMode off)", flush=True)
    return
  if _param_bool(params, "CarrotTlvDisabled"):
    print("tlvd: disabled (CarrotTlvDisabled latch)", flush=True)
    return
  if crash_loop_guard(params, time.monotonic()):
    print(f"tlvd: >{CRASH_LOOP_MAX_STARTS} starts in {CRASH_LOOP_WINDOW_S:.0f} s; CarrotTlvDisabled set", flush=True)
    return
  print(f"tlvd: start cpu-policy={apply_cpu_policy()}", flush=True)
  if not resources.write_oom_score_adj(1000):
    print("tlvd: oom_score_adj not writable (non-Linux or missing /proc)", flush=True)
  runner = TlvRunner(params)
  try:
    runner.run()
  finally:
    close_recorder = getattr(runner, "close_recorder", None)
    if close_recorder is not None:
      close_recorder()
    for component in (getattr(runner, "cars", None), getattr(runner, "backend", None), getattr(runner, "classifier", None)):
      close_fn = getattr(component, "close", None)
      if close_fn is not None:
        try:
          close_fn()
        except Exception:
          pass


if __name__ == "__main__":
  main()
