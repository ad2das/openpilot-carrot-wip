"""W125 real-schema tests: tlvd must run against actual cereal messages.

Field route 00000441: tlvd crash-looped on the device because
  (1) the launcher inherited launch_env.sh's QCOM_PRIORITY=12 and
      backends.gpu_env_reason() refused to build any backend, and
  (2) _feed_watchdog called len() on modelV2.modelExecutionTime, which is a
      scalar Float32 (TypeError -> crash -> crash-loop guard cleared the mode).
The old tests faked modelV2 with a list, so neither bug was caught. These tests
build REAL messages with cereal.messaging.new_message and run the runner
helpers the way the device loop does, plus the launcher env scrub.
"""
import time
from types import SimpleNamespace

import pytest

from openpilot.cereal import messaging
from openpilot.selfdrive.carrot.tlv import backends, crops, pipeline, tlvd, tlvd_launch, tracker


class FakeParams:
  def __init__(self, values) -> None:
    self._values = dict(values)

  def get_int(self, key):
    value = self._values.get(key)
    return None if value is None else int(value)

  def get(self, key):
    return self._values.get(key)

  def put_int(self, key, value) -> None:
    self._values[key] = value

  def put(self, key, value) -> None:
    self._values[key] = value


class FakeSM:
  """Minimal SubMaster: service readers plus updated/seen/recv_time/logMonoTime."""

  def __init__(self, services, now: float) -> None:
    self._services = dict(services)
    names = tuple(services)
    self.seen = dict.fromkeys(names, True)
    self.updated = dict.fromkeys(names, True)
    self.valid = dict.fromkeys(names, True)
    self.alive = dict.fromkeys(names, True)
    self.recv_time = dict.fromkeys(names, now)
    self.logMonoTime = {"controlsState": 950_000_000}

  def __getitem__(self, service):
    return self._services[service]


def build_runner():
  return tlvd.TlvRunner(FakeParams({"CarrotTlvBackend": "null"}))


def real_services(now: float):
  model = messaging.new_message("modelV2")
  m = model.modelV2
  m.modelExecutionTime = 0.031
  m.frameDropPerc = 0.5
  m.position.init("x", 33)
  m.position.init("y", 33)
  for i in range(33):
    m.position.x[i] = float(i)
    m.position.y[i] = 0.0

  device = messaging.new_message("deviceState")
  device.deviceState.thermalStatus = "green"
  device.deviceState.maxTempC = 74.5

  controls = messaging.new_message("controlsState")
  controls.logMonoTime = 950_000_000

  camera = messaging.new_message("roadCameraState")
  camera.roadCameraState.frameId = 123

  car = messaging.new_message("carState")
  car.carState.vEgo = 10.0  # m/s -> 36 km/h
  car.carState.aEgo = 0.0
  car.carState.yawRate = 0.01
  car.carState.steeringAngleDeg = 0.0
  car.carState.leftBlinker = True
  car.carState.rightBlinker = False
  car.carState.cumLagMs = 20.5  # card loop lateness, the watchdog lag signal

  carrot_man = messaging.new_message("carrotMan")
  carrot_man.carrotMan.atcType = "atc left"

  calib = messaging.new_message("liveCalibration")
  calib.liveCalibration.rpyCalib = [0.0, 0.1, 0.0]
  calib.liveCalibration.calStatus = "calibrated"

  return FakeSM({
    "modelV2": model.modelV2,
    "deviceState": device.deviceState,
    "controlsState": controls.controlsState,
    "roadCameraState": camera.roadCameraState,
    "carState": car.carState,
    "carrotMan": carrot_man.carrotMan,
    "liveCalibration": calib.liveCalibration,
  }, now)


def test_stopped_match_requires_fresh_valid_standstill_without_a_turn_signal():
  runner = build_runner()
  now = time.monotonic()
  runner.sm = real_services(now)
  car = runner.sm["carState"]
  car.vEgo = 0.0
  car.leftBlinker = False
  assert not runner._stopped(now)
  car.standstill = True
  assert runner._stopped(now)
  assert not runner._stopped(now + 0.25)
  assert not runner._stopped(now - 1.)
  car.rightBlinker = True
  assert not runner._stopped(now)
  car.rightBlinker = False
  runner.sm.valid["carState"] = False
  assert not runner._stopped(now)
  runner.sm = None
  assert not runner._stopped(now)


def test_runner_helpers_accept_real_cereal_messages(monkeypatch):
  runner = build_runner()
  now = time.monotonic()
  runner.sm = real_services(now)

  updates = []
  real_update = runner.watchdog.update
  monkeypatch.setattr(runner.watchdog, "update",
                      lambda t, **kw: (updates.append(kw), real_update(t, **kw))[1])

  # Every helper the device loop calls that reads sm[...] must not raise.
  horizon = runner._update_horizon()
  assert horizon == pytest.approx(horizon)  # finite
  assert runner._path_x() == tuple(float(i) for i in range(33))
  assert runner._path_y() == tuple(0.0 for _ in range(33))
  assert runner._left_intent() is True
  assert runner._v_ego_kph() == pytest.approx(36.0)
  runner._update_odometry(now)
  assert runner.odo._v == pytest.approx(10.0)
  runner._feed_watchdog(now)

  # The scalar Float32 must reach the watchdog as seconds (modeld.py:546
  # publishes mt3 - mt1 from perf_counter -> seconds).
  assert updates and updates[-1]["exec_time"] == pytest.approx(0.031)
  assert updates[-1]["frame_drop"] == pytest.approx(0.5)
  assert updates[-1]["thermal"] == 0  # real _DynamicEnum -> ordinal, not int()
  assert updates[-1]["max_temp_c"] == pytest.approx(74.5)
  # carState.cumLagMs (card.py:338) is the intrinsic controls-stress signal.
  assert updates[-1]["controls_lag_ms"] == pytest.approx(20.5)
  assert "camera_frame_id" not in updates[-1]
  assert "controls_interval" not in updates[-1]


def test_offer_recorder_accepts_real_cereal_messages():
  runner = build_runner()
  now = time.monotonic()
  runner.sm = real_services(now)

  offers = []

  class FakeRecorder:
    def offer(self, model_input, **kw):
      offers.append((model_input, kw))

  runner.recorder = FakeRecorder()
  horizon = runner._update_horizon()
  width, height = crops.REFERENCE_WIDTH, crops.REFERENCE_HEIGHT
  focal = crops.focal_px_for_width(width)
  geom = pipeline.FramePipeline.geometry("far", horizon, width, height, focal)
  out = pipeline.FrameOutput(view="far", dets=[], matches=[],
                             state=tracker.SignalState.none, state_conf=0.0,
                             track_id=-1, infer_ms=0.0, proc_ms=0.0)
  runner._offer_recorder(out, geom, "far", False, horizon)

  assert len(offers) == 1
  _model_input, kw = offers[0]
  assert kw["frame_id"] == 123  # roadCameraState.frameId, the real UInt32
  runner.client = SimpleNamespace(frame_id=124)
  runner._offer_recorder(out, geom, "far", False, horizon)
  assert offers[-1][1]["frame_id"] == 124
  assert kw["v_ego"] == pytest.approx(10.0)
  assert kw["left_blinker"] is True


# ---------------------------------------------------------------------------
# launcher env scrub (field crash: inherited QCOM_PRIORITY=12)
# ---------------------------------------------------------------------------

def test_scrub_constants_cover_the_backend_guard():
  assert set(tlvd_launch.SCRUB_ENV_PREFIXES) == set(backends.GPU_ENV_PREFIXES)
  for key in backends.GPU_ENV_KEYS:
    if not any(key.startswith(p) for p in backends.GPU_ENV_PREFIXES):
      assert key in tlvd_launch.SCRUB_ENV_KEYS, f"{key} not covered by a prefix or SCRUB_ENV_KEYS"


def test_set_process_env_scrubs_gpu_env_and_reenables_backend(monkeypatch):
  monkeypatch.setenv("QCOM_PRIORITY", "12")
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
  monkeypatch.setenv("DEV", "GPU")
  assert backends.gpu_env_reason() is not None  # the field failure state

  tlvd_launch.set_process_env()

  assert "QCOM_PRIORITY" not in __import__("os").environ
  assert "CUDA_VISIBLE_DEVICES" not in __import__("os").environ
  assert __import__("os").environ["DEV"] == "CPU"
  assert backends.gpu_env_reason() is None
  assert tlvd_launch.SCRUB_ENV_KEYS  # sanity: the exact-key list stays


def test_repeated_publish_rechecks_history_intent_and_suspension(monkeypatch):
  now = 200.0
  runner = build_runner()
  runner.sm = real_services(now)
  sent = []

  class FakePub:
    def send(self, service, msg):
      sent.append(bool(msg.carrotTlv.relevantReleased))

  runner.pub = FakePub()
  tr = tracker.Track(track_id=8, first_frame=0, last_frame=0, cls=0, score=0.95,
                     box=(950.0, 260.0, 974.0, 270.0), view="far", focal_px=2648.0)
  tr.red_confirmed_s = 80.0
  p = runner.pipeline
  p.tracker.tracks = [tr]
  p.last_track_id = p.release_track_id = tr.track_id
  p.last_released = True
  p.release_left_intent = True
  monkeypatch.setattr(tlvd.time, "monotonic", lambda: now)
  runner._publish("running", "")
  now += 0.01
  runner._publish("running", "")
  tr.red_confirmed_s = now - 1.0
  p.release_left_intent = False
  runner._publish("running", "")
  p.release_left_intent = True
  runner._update_pipeline_for_status("suspended", now)
  runner._publish("suspended", "thermal(1)")
  runner._update_pipeline_for_status("running", now + 0.1)
  runner._publish("running", "")
  assert sent == [True, False, False, False, False]


@pytest.mark.parametrize("left", [False, True])
def test_sticky_release_and_current_permission_are_distinct_on_the_wire(monkeypatch, left):
  now = 200.
  runner = build_runner()
  runner._left_intent = lambda: left
  sent = []
  runner.pub = SimpleNamespace(send=lambda _, msg: sent.append(msg.to_bytes()))
  p = runner.pipeline
  tr = tracker.Track(track_id=8, first_frame=0, last_frame=0, cls=0, score=.95,
                     box=(950., 260., 974., 270.), view="far", focal_px=2648.)
  tr.red_confirmed_s = 190.
  p.tracker.tracks = [tr]
  p.last_track_id = tr.track_id
  p.last_state = tracker.SignalState.red
  monkeypatch.setattr(tlvd.time, "monotonic", lambda: now)
  direction = "left" if left else "straight"
  for i in range(9):
    now += .15
    tr.votes.append((now, tracker.LampClass.GREEN_LEFT, .6 if i == 4 else .9))
    p._update_release(tr, now, left)
    runner._publish("running", "")
    with messaging.log.Event.from_bytes(sent[-1]) as msg:
      assert msg.carrotTlv.relevantReleased == (i >= 3)
      assert str(msg.carrotTlv.releaseMovement) == (direction if i in (3, 8) else "none")
  now += .31
  runner._publish("running", "")
  with messaging.log.Event.from_bytes(sent[-1]) as msg:
    assert msg.carrotTlv.relevantReleased
    assert str(msg.carrotTlv.releaseMovement) == "none"


@pytest.mark.parametrize("early", [True, False])
def test_live_green_age_includes_time_before_inference(monkeypatch, early):
  now = 200.
  runner = build_runner()
  runner._live_camera = True
  runner._left_intent = lambda: False
  sent = []
  runner.pub = SimpleNamespace(send=lambda _, m: sent.append(m.to_bytes()))
  p = runner.pipeline
  p.classifier = backends.StubClassifier(cls=2, prob=.9)
  tr = tracker.Track(track_id=8, first_frame=0, last_frame=0, cls=2, score=.95,
                     box=(950., 260., 974., 270.), view="far", focal_px=2648.)
  tr.red_confirmed_s = 190.
  p.tracker.tracks = [tr]
  p.last_track_id = tr.track_id
  for delta in (.75, .5, .25, 0.):
    tr.votes.append((now - delta, tracker.LampClass.GREEN, .99))
  if early:
    p.last_state = tracker.SignalState.red
    p._update_release(tr, now, False)
  else:
    p.last_state = tracker.SignalState.green
    p.confirmed_go_track_id = tr.track_id
  runner._capture_times.append((now, now - .125))
  monkeypatch.setattr(tlvd.time, "monotonic", lambda: now)
  for t, expected_ms, valid in [(200., 125, True), (200.125, 250, True), (200.25, 375, False)]:
    now = t
    runner._publish("running", "")
    with messaging.log.Event.from_bytes(sent[-1]) as msg:
      out = msg.carrotTlv
      assert out.relevantVoteAgeMs == expected_ms
      assert (str(out.releaseMovement) == "straight") == (early and valid)
      assert bool(out.goAfterRed) == (not early and valid)


def test_go_after_red_requires_this_lamps_recent_green(monkeypatch):
  now = 200.
  runner = build_runner()
  runner.sm = real_services(now)
  sent = []

  class FakePub:
    def send(self, service, msg):
      sent.append(bool(msg.carrotTlv.goAfterRed))

  runner.pub = FakePub()
  p = runner.pipeline
  p.classifier = backends.StubClassifier(cls=2, prob=.9)
  tr = tracker.Track(track_id=8, first_frame=0, last_frame=0, cls=2, score=.95,
                     box=(950., 260., 974., 270.), view="far", focal_px=2648.)
  tr.red_confirmed_s = 190.
  p.tracker.tracks = [tr]
  p.last_track_id = p.confirmed_go_track_id = tr.track_id
  p.last_state = tracker.SignalState.greenLeft
  for delta in (.75, .5, .25, 0.):
    tr.votes.append((now - delta, tracker.LampClass.GREEN_LEFT, .9))
  monkeypatch.setattr(tlvd.time, "monotonic", lambda: now)
  runner._publish("running", "")
  p.confirmed_go_track_id = 7
  runner._publish("running", "")
  p.confirmed_go_track_id = tr.track_id
  runner._publish("suspended", "cpu_contention")
  now += 0.31
  runner._publish("running", "")
  tr.votes.append((now, tracker.LampClass.RED, .98))
  runner._publish("running", "")
  assert sent == [True, False, False, False, False]


def test_publish_populates_fused_relevant_range_and_carrot_man_schema():
  now = time.monotonic()
  runner = build_runner()
  runner.sm = real_services(now)
  sent = []

  class FakePub:
    def send(self, service, msg):
      sent.append((service, msg))

  runner.pub = FakePub()
  runner._update_horizon()
  runner.pipeline.last_track_id = 7
  runner.pipeline.last_relevant_box = (950.0, 260.0, 974.0, 270.0)
  runner._publish("running", "")
  assert len(sent) == 1
  svc, msg = sent[0]
  assert svc == "carrotTlv"
  assert 50.0 < float(msg.carrotTlv.relevantRangeM) < 250.0

  runner.pipeline.last_track_id = -1
  runner.pipeline.last_relevant_box = None
  runner._publish("running", "")
  assert float(sent[1][1].carrotTlv.relevantRangeM) == 0.0

  cm = messaging.new_message("carrotMan")
  cm.carrotMan.tlvRangeM = 142.5
  assert float(cm.carrotMan.tlvRangeM) == pytest.approx(142.5)


@pytest.mark.parametrize("red_time,interrupted,status,allow", [(98., False, "running", True), (None, False, "running", False),
                                                              (98., True, "running", False), (98., False, "suspended", False)])
def test_recorder_does_not_change_published_lamp_or_release(monkeypatch, red_time, interrupted, status, allow):
  from openpilot.selfdrive.carrot.tests import test_tlv_release_history as history
  now = 100.
  monkeypatch.setattr(tlvd.time, "monotonic", lambda: now)
  sent = []
  for enabled in (False, True):
    runner = build_runner()
    runner.pub = SimpleNamespace(send=lambda service, msg: sent.append(msg.carrotTlv.to_dict()))
    p, _ = history._release_pipe(now, history.green_run(now), red_time=red_time)
    runner.pipeline = p
    if interrupted:
      p.interrupt_release(now)
    p.infer("far", history.GEOM, image_width=1928, now=now, detect=False, observe=enabled)
    assert (p.probe is not None) == enabled
    p.infer_ms, p.proc_ms = .1, .5  # hold the wall-clock readings constant
    runner._publish(status, "")
    if enabled:
      report = p.probe.publication
      assert report["released"] == allow and report["status"] == status
      assert report["movement"] == sent[-1]["releaseMovement"]
      assert report["state"] == sent[-1]["state"] and report["id"] == sent[-1]["relevantTrackId"]
      assert report["go_after_red"] == sent[-1]["goAfterRed"]
      # A later publish of the same inference must not rewrite history.
      runner._publish("suspended", "thermal")
      assert p.probe.publication == report and report["status"] == status
      sent.pop()
  assert sent[0] == sent[1]
  assert sent[0]["relevantReleased"] == allow


def test_the_vote_of_the_sure_head_goes_out_with_the_followed_light(monkeypatch):
  from openpilot.selfdrive.carrot.tests import test_tlv_release_history as history
  now = 100.
  monkeypatch.setattr(tlvd.time, "monotonic", lambda: now)
  sent = []
  runner = build_runner()
  runner._left_intent = lambda: False
  runner.pub = SimpleNamespace(send=lambda service, msg: sent.append(msg.carrotTlv.to_dict()))
  runner.pipeline = p = history._pair(history.FAINT, history.green_run(now))[0]
  runner._publish("running", "")
  assert sent[0]["relevantTrackId"] == 1 and sent[0]["relevantReleased"] and sent[0]["releaseMovement"] == "straight"
  assert sent[0]["relevantVoteCls"] == 2 and sent[0]["relevantVoteProb"] == pytest.approx(.9) and sent[0]["state"] == "red"
  # Without the other head the release stays, but it cannot start the car any more.
  p.tracker.tracks = p.tracker.tracks[:1]
  runner._publish("running", "")
  assert sent[1]["relevantReleased"] and sent[1]["releaseMovement"] == "none"
  assert sent[1]["relevantVoteProb"] == pytest.approx(.69)

