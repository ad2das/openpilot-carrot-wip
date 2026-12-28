"""Wide-camera photos of traffic lights (tlv/widecam.py): when they are taken, what is in them, and that they stay out of the way."""
from __future__ import annotations

import json
import math
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.selfdrive.carrot.tests.test_tlv_recorder import make_det, make_input, make_recorder, make_track, offer, session_dirs
from openpilot.selfdrive.carrot.tests.test_tlvd_real_schema import build_runner, real_services
from openpilot.selfdrive.carrot.tlv import crops, tracker, widecam

S = tracker.SignalState
W, H = crops.REFERENCE_WIDTH, crops.REFERENCE_HEIGHT


def drive(steps, saved=lambda i: True):
  """[(seconds, v_ego, state, width of the light)] at 10 Hz -> [(t, reason)] of the photos taken."""
  photos, taken, i = widecam.WidePhotos(), [], 0
  for seconds, v_ego, state, *light_px in steps:
    for _ in range(round(seconds * 10)):
      t = 100.0 + i / 10
      reason = photos.due(t, v_ego, state, *light_px or [0.0])
      if reason is not None and saved(i):
        photos.taken(t, reason)
        taken.append((round(t - 100.0, 1), reason))
      i += 1
  return taken


# -- when -----------------------------------------------------------------------------------------------------------------

def test_no_photo_without_a_red():
  assert drive([(20, 0.0, S.none), (20, 0.0, S.green), (20, 5.0, S.yellow), (20, 0.0, S.left)]) == []


def test_light_lost_over_the_top_until_the_driver_leaves():
  taken = drive([(5, 3.0, S.red), (10, 0.0, S.red), (30, 0.0, S.none), (3, 4.0, S.none), (5, 9.0, S.none), (30, 0.0, S.none)])
  assert [t for t, _ in taken if t < 5] == [0, 1, 2, 3, 4]
  assert [(t, r) for t, r in taken if 5 <= t < 15] == [(5, "stop")]
  assert [t for t, r in taken if r == "gone"] == [float(t) for t in range(15, 48)]
  assert max(t for t, _ in taken) < 48  # 40 m further the light is behind the car


def test_photos_stop_two_minutes_after_the_last_red():
  taken = drive([(3, 0.0, S.red), (300, 0.0, S.none)])
  assert 119 <= max(t for t, _ in taken) - 2.9 <= 120


def test_a_photo_that_could_not_be_taken_is_taken_at_the_next_look():
  assert drive([(12, 0.0, S.red), (3, 0.0, S.green)], saved=lambda i: i >= 95) == [(9.5, "stop")]
  assert drive([(12, 0.0, S.red), (3, 0.0, S.none)], saved=lambda i: i >= 125) == [(12.5, "gone"), (13.5, "gone"), (14.5, "gone")]


@pytest.mark.parametrize("v_ego, expected", [(8.0, True), (8.01, False), (30.0, False), (math.nan, False)])
def test_only_when_slow(v_ego, expected):
  assert bool(drive([(3, v_ego, S.red)])) is expected


def test_a_red_first_seen_at_speed_counts_once_the_car_has_slowed_down():
  taken = drive([(2, 14.0, S.red), (1, 7.0, S.none), (10, 0.0, S.none)])
  assert taken[0] == (2.0, "gone") and len(taken) == 11
  assert drive([(2, 14.0, S.red), (4, 14.0, S.none), (10, 0.0, S.none)]) == []


def test_a_light_driven_past_every_5_m_until_it_is_behind():
  taken = drive([(5, 20.0, S.green, 79.0), (1, 20.0, S.green, 80.0), (1, 20.0, S.none), (5, 20.0, S.none)])
  assert {r for _, r in taken} == {"pass"}
  assert [t for t, _ in taken] == pytest.approx([5.0, 5.3, 5.6, 5.9, 6.2, 6.5], abs=0.01)  # 15 m = 0.75 s after 5.9


@pytest.mark.parametrize("state, moving, standing", [(S.green, 4, 1), (S.yellow, 4, 1), (S.left, 4, 1), (S.none, 0, 0),
                                                     (S.red, 0, 6), (S.redLikely, 0, 0)])
def test_a_passed_light_has_been_read_and_is_not_red(state, moving, standing):
  assert len(drive([(2, 10.0, state, 100.0)])) == moving
  assert len(drive([(60, 0.0, state, 100.0)])) == standing
  assert drive([(20, 20.0, state, 0.0)]) == []


def test_a_light_that_turns_red_is_no_longer_passed():
  assert max(t for t, _ in drive([(1, 10.0, S.green, 100.0), (1, 10.0, S.red, 120.0), (3, 10.0, S.none)])) < 1


def test_leaving_a_red_at_5_to_8_m_s_keeps_one_photo_per_second():
  taken = drive([(3, 0.0, S.red, 100.0), (5, 7.0, S.green, 100.0)])
  assert taken == [(0.0, "stop"), *((float(t), "light") for t in range(3, 8))]


def test_the_first_photo_of_every_stop_at_a_red_has_its_own_name():
  stops = [(3, 5.0, S.red), (25, 0.0, S.red), (3, 2.0, S.redLeft), (12, 0.2, S.redLeft), (5, 0.0, S.green)]
  taken = drive(stops, saved=lambda i: not 280 <= i < 310)
  assert [t for t, r in taken if r == "stop"] == [3.0, 31.0]
  assert [t for t, r in taken if r == "light"] == [0.0, 1.0, 2.0, 13.0, 23.0, 41.0]
  assert [t for t, r in drive(stops) if r == "stop"] == [3.0]  # photographed while rolling up, the last 2 m before
  assert [r for _, r in drive([(1, 5.0, S.red), (2, 0.0, S.green)])] == ["light"]  # not for a light that has changed


def test_creeping_in_the_queue_is_not_a_new_stop():
  queue = [(2, 0.0, S.red), (1, 1.2, S.red)] * 10
  assert [t for t, r in drive(queue, saved=lambda i: i % 30 < 20) if r == "stop"] == [0.0]


def test_a_photo_without_the_light_does_not_stand_in_for_the_red_one():
  taken = drive([(1, 0.0, S.red), (2, 0.0, S.none), (5, 0.0, S.red)], saved=lambda i: i >= 10)
  assert taken == [(1.0, "gone"), (2.0, "gone"), (3.0, "stop")]


def test_a_bad_speed_does_not_stick():
  assert drive([(1, math.nan, S.green, 100.0), (2, 10.0, S.green, 100.0)])[1:] == [(t, "pass") for t in (1.4, 1.9, 2.4, 2.9)]


# -- the picture ----------------------------------------------------------------------------------------------------------

def test_vanishing_point_is_the_projection_the_ui_uses_for_the_wide_camera():
  rpy, wide = (0.0, 0.021, -0.013), (0.0, 0.03, -0.017)
  cam = DEVICE_CAMERAS[("mici", "ox03c10")].ecam
  far = cam.intrinsics @ view_frame_from_device_frame @ rot_from_euler(wide) @ rot_from_euler(rpy) @ np.array([1e6, 0.0, 0.0])

  def at(rpy, wide):
    return widecam.vanishing_point(rpy, wide, widecam.FOCAL_REFERENCE_PX, cam.width, cam.height)
  x, y = at(rpy, wide)
  assert (x, y) == pytest.approx((far[0] / far[2], far[1] / far[2]), abs=0.01)
  assert y < cam.height / 2 - 20 and abs(x - cam.width / 2) > 10
  assert cam.focal_length == widecam.FOCAL_REFERENCE_PX
  for bad in (None, (), (math.nan, 0.0, 0.0)):
    assert at(bad, wide) == (cam.width / 2, cam.height / 2)
  assert at(rpy, None) == at(rpy, ()) == at(rpy, (0.0, 0.0, 0.0))


@pytest.mark.parametrize("ahead, corner", [((964.0, 604.0), (644, 284)), ((937.3, 571.2), (616, 250)),
                                           ((-50.0, 100.0), (0, 0)), ((5000.0, 5000.0), (1288, 888))])
def test_crop_stands_on_the_horizon_and_stays_in_the_picture(ahead, corner):
  geom = widecam.crop_geometry(*ahead, W, H, 567.0)
  assert (geom.x0, geom.y0) == corner and (geom.w, geom.h, geom.scale, geom.view) == (640, 320, 1, "wide")


class FakeClient:
  def __init__(self, stream=None, connects=True) -> None:
    self.stream, self.up, self.num_buffers, self.connected, self.calls = stream, connects, 18, False, 0
    self.frames: list = []
    self.frame_id = self.timestamp_sof = 0

  def is_connected(self):
    return self.connected

  def connect(self, blocking):
    assert blocking is False
    self.calls += 1
    self.connected = self.up
    return self.up

  def recv(self, timeout_ms):
    assert timeout_ms == 0
    if not self.frames:
      return None
    frame, self.frame_id, self.timestamp_sof = self.frames.pop(0)
    return frame


def wide_frame(frame_id=610, lamp=None):
  """Grey NV12 frame, with a red lamp of 6x6 pixels at `lamp` (x, y)."""
  y, uv = np.full((H, W), 126, np.uint8), np.full((H // 2, W // 2, 2), 128, np.uint8)
  if lamp is not None:
    x0, y0 = lamp
    y[y0:y0 + 6, x0:x0 + 6] = 90
    uv[y0 // 2:y0 // 2 + 3, x0 // 2:x0 // 2 + 3] = 90, 240
  return SimpleNamespace(width=W, height=H, stride=W, uv_offset=W * H, frame_id=frame_id, data=y.tobytes() + uv.tobytes())


def camera(client) -> widecam.WideCamera:
  cam = widecam.WideCamera()
  cam.client = client
  cam.connect()
  return cam


@pytest.mark.parametrize("degrees", [2, 18, 28])
def test_grab_keeps_a_light_where_it_was(degrees):
  row = round(H / 2 - 567 * math.tan(math.radians(degrees))) & ~1
  client = FakeClient()
  client.frames = [(wide_frame(lamp=(1100, row)), 610, 5_000_000_000)]
  photo = camera(client).grab(5_000_100_000, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
  geom = photo["geom"]
  assert (geom.view, geom.w, geom.h, geom.scale, geom.focal_px) == ("wide", 640, 320, 1, 567.0)
  assert (photo["frame_id"], photo["timestamp_sof"]) == (610, 5_000_000_000)
  rgb = photo["model_input"].model_input[0]
  ys, xs = np.nonzero(rgb[0].astype(int) - rgb[1] > 60)
  assert (xs.min() + geom.x0, ys.min() + geom.y0) == (1100, row) and len(xs) == 36


@pytest.mark.parametrize("buffer_id, sof", [(611, 5_000_000_000), (610, 5_400_000_000), (610, 4_000_000_000)])
def test_grab_refuses_an_overwritten_buffer_and_a_picture_of_another_moment(buffer_id, sof):
  client = FakeClient()
  client.frames = [(wide_frame(buffer_id), 610, sof)]
  assert camera(client).grab(5_000_000_000, None, None) is None


def test_wide_stream_connects_with_the_road_stream_and_never_on_its_own(monkeypatch, tmp_path):
  import msgq.visionipc
  streams = msgq.visionipc.VisionStreamType
  made = []

  def client(name, stream, conflate):
    assert (name, conflate) == ("camerad", True)
    made.append(FakeClient(stream, connects=up[stream]))
    made[-1].width, made[-1].height = W, H
    return made[-1]

  up = {streams.VISION_STREAM_ROAD: False, streams.VISION_STREAM_WIDE_ROAD: False}
  monkeypatch.setattr(msgq.visionipc, "VisionIpcClient", client)
  runner = build_runner()
  runner.recorder = make_recorder(tmp_path)
  try:
    assert not runner._connect() and [c.stream for c in made] == [streams.VISION_STREAM_ROAD]
    up[streams.VISION_STREAM_ROAD] = True
    runner.last_connect_try = -math.inf
    assert runner._connect()  # the road camera counts, with or without the wide one
    wide, = [c for c in made if c.stream == streams.VISION_STREAM_WIDE_ROAD]
    for _ in range(50):
      assert runner._connect() and runner.wide_camera.grab(0, None, None) is None
    assert wide.calls == 1
    wide.up = True
    runner._disconnect()  # camerad restarted
    runner.last_connect_try = -math.inf
    assert runner._connect() and wide.calls == 2
    wide.frames = [(wide_frame(), 610, 0)]
    assert runner.wide_camera.grab(0, None, None) is not None
    assert sum(c.stream == streams.VISION_STREAM_WIDE_ROAD for c in made) == 1
  finally:
    runner.recorder.close()


def test_a_wide_stream_that_fails_does_not_cost_the_road_stream(monkeypatch, tmp_path):
  import msgq.visionipc
  runner = build_runner()
  runner.recorder = make_recorder(tmp_path)
  road = FakeClient()
  road.width, road.height = W, H
  monkeypatch.setattr(msgq.visionipc, "VisionIpcClient", lambda *_: road)
  monkeypatch.setattr(runner.wide_camera, "connect", lambda: 1 / 0)
  try:
    assert runner._connect() and runner.client is road
  finally:
    runner.recorder.close()


# -- the files ------------------------------------------------------------------------------------------------------------

def rows(root, name):
  path = os.path.join(root, session_dirs(root)[0], name)
  return [json.loads(line) for line in open(path, encoding="utf-8")] if os.path.exists(path) else []


GEOM = crops.ViewGeometry("wide", 644, 320, 640, 320, 1, 567.0)


def offer_wide(rec, geom=GEOM, **kw):
  return rec.offer_wide(make_input(200), geom=geom, reason="gone", tracks=[make_track()], t_mono=1.0, **kw)


def test_wide_photos_have_their_own_index_and_leave_the_road_sampling_alone(tmp_path):
  rec = make_recorder(tmp_path)
  try:
    assert offer(rec, 100.0, dets=[make_det()]) and rec.wait_idle()
    assert offer_wide(rec, frame_id=7, relevant_box=None) and rec.wait_idle()
    assert not offer(rec, 100.4, dets=[make_det()])
    assert offer(rec, 100.5, dets=[make_det()]) and rec.wait_idle()
  finally:
    rec.close()
  assert [r["file"] for r in rows(str(tmp_path), "index.jsonl")] == ["0000000.jpg", "0000002.jpg"]
  row, = rows(str(tmp_path), "wide.jsonl")
  assert (row["file"], row["view"], row["frame_id"], row["geom"]["focal_px"]) == ("w0000001.jpg", "wide", 7, 567.0)
  assert row["road_tracks"][0]["id"] == 1 and "tracks" not in row and "dets" not in row
  session = os.path.join(tmp_path, session_dirs(str(tmp_path))[0])
  assert abs(int(cv2.imread(os.path.join(session, "w0000001.jpg")).mean()) - 200) <= 2


def test_wide_photo_leaves_two_slots_to_the_road_camera(tmp_path):
  rec = make_recorder(tmp_path)
  try:
    rec._busy[2] = True
    assert rec.wide_ready
    rec._busy[0] = True
    assert not rec.wide_ready and not offer_wide(rec)
    rec._busy[:] = [False] * 4
    rec._paused = "disk_low"
    assert not rec.wide_ready and not offer_wide(rec)
    rec._paused = None
    assert not offer_wide(rec, geom=None)  # a bad call returns its slot
    assert not any(rec._busy) and offer_wide(rec)
  finally:
    rec.close()


def test_a_failed_wide_photo_is_not_reported_as_a_lost_road_photo(tmp_path):
  fail = [True]
  rec = make_recorder(tmp_path, encode_fn=lambda image: None if fail[0] else b"jpg")
  try:
    assert offer_wide(rec) and rec.wait_idle()
    assert rec.dropped_write == 1 and rec._unsaved_images == 0
    assert offer(rec, 100.0, dets=[make_det()]) and rec.wait_idle()
    fail[0] = False
    assert offer_wide(rec) and rec.wait_idle()
    assert offer(rec, 101.0, dets=[make_det()]) and rec.wait_idle()
  finally:
    rec.close()
  assert "write_loss" not in rows(str(tmp_path), "wide.jsonl")[0]
  assert rows(str(tmp_path), "index.jsonl")[0]["write_loss"]["images"] == 1


# -- tlvd -----------------------------------------------------------------------------------------------------------------

@pytest.fixture
def runner(tmp_path):
  r = build_runner()
  r.sm = real_services(0.0)
  r.sm["carState"].vEgo = 0.0
  r.sm["carrotMan"].tlvTopExit = True
  r.sm["liveCalibration"].wideFromDeviceEuler = [0.0, 0.03, -0.017]
  r.recorder = make_recorder(tmp_path)
  r.budget = SimpleNamespace(credit_now=lambda: r.credit, estimate=lambda kind: 0.05)
  r.credit, r.status = 2.0, "running"
  r._status = lambda: (r.status, "")
  r._last_camera_sof, r._last_camera_id = 5_000_000_000, 610
  r.wide_camera = camera(FakeClient())
  r.wide_camera.client.frames = [(wide_frame(), 610, 5_000_000_000) for _ in range(9)]
  r.wide_camera.client.recv = lambda timeout_ms, recv=r.wide_camera.client.recv: recv(timeout_ms)
  yield r
  r.recorder.close()


def test_runner_saves_the_wide_photo_of_a_held_red(runner, tmp_path):
  runner._update_horizon()
  runner.pipeline.last_state = S.red
  runner.wide_photos.stop_taken, runner.wide_photos.photo_m = True, 0.0
  runner.credit = 0.99
  runner._offer_wide(20.0, True)
  assert len(runner.wide_camera.client.frames) == 9  # a visible red and little spare time: the wide stream is not even touched
  runner.pipeline.last_state = S.none
  runner.credit = 0.1
  before = {k: v for k, v in vars(runner.pipeline).items() if isinstance(v, (int, float, str, bool, tuple, type(None)))}
  for t in (20.1, 20.5, 21.2):
    runner._offer_wide(t, True)
    assert runner.recorder.wait_idle()
  assert before == {k: vars(runner.pipeline)[k] for k in before}
  first, second = rows(str(tmp_path), "wide.jsonl")
  assert first["reason"] == second["reason"] == "gone"
  assert first["top_exit"] is True and first["state"] == 0 and first["since_red_s"] == pytest.approx(0.1)
  assert (first["frame_id"], first["road_frame_id"]) == (610, 610)
  assert first["wide_from_device"] == pytest.approx([0.0, 0.03, -0.017]) and first["calib_rpy"] == pytest.approx([0.0, 0.1, 0.0])
  assert not rows(str(tmp_path), "index.jsonl")


def test_runner_needs_little_credit_for_the_first_photo_of_a_stop(runner, tmp_path):
  runner.pipeline.last_state = S.red
  for t, credit in ((20.0, 0.09), (20.1, 0.1), (31.0, 0.99), (31.1, 1.0)):
    runner.credit = credit
    runner._offer_wide(t, True)
    assert runner.recorder.wait_idle()
  assert [(r["reason"], r["state"]) for r in rows(str(tmp_path), "wide.jsonl")] == [("stop", 1), ("light", 1)]
  assert len(runner.wide_camera.client.frames) == 7


def test_runner_takes_a_passing_light_only_with_half_the_credit_left(runner, tmp_path):
  runner.sm["carState"].vEgo = 20.0
  runner.sm["carrotMan"].tlvTopExit = False
  runner.pipeline.last_state = S.green
  runner.pipeline.last_relevant_box = (900.0, 40.0, 1000.0, 80.0)
  runner.credit = 0.99
  runner._offer_wide(20.0, True)
  runner.credit = 1.0
  runner._offer_wide(20.05, False)  # the road frame was not looked at
  assert len(runner.wide_camera.client.frames) == 9
  runner._offer_wide(20.1, True)
  runner.pipeline.last_relevant_box = None
  runner._offer_wide(20.2, True)
  runner._offer_wide(20.4, True)
  assert runner.recorder.wait_idle()
  first, second = rows(str(tmp_path), "wide.jsonl")
  assert first["reason"] == second["reason"] == "pass" and "invalid_metadata" not in first
  assert first["since_red_s"] is None and first["relevant_box"] == [900.0, 40.0, 1000.0, 80.0] and second["relevant_box"] is None


@pytest.mark.parametrize("age_s, saved", [(0.1, 1), (0.6, 1), (0.8, 0)])
def test_runner_drops_a_picture_whose_buffer_is_about_to_be_reused(runner, monkeypatch, age_s, saved):
  runner._live_camera = True
  monkeypatch.setattr(time, "clock_gettime_ns", lambda clock: 5_000_000_000 + int(age_s * 1e9))
  monkeypatch.setattr(time, "CLOCK_BOOTTIME", 7, raising=False)
  runner.pipeline.last_state = S.red
  runner._offer_wide(20.0, True)
  assert runner.recorder.wait_idle() and runner.recorder.saved == saved


def test_runner_keeps_counting_the_distance_while_suspended(runner):
  runner.sm["carState"].vEgo = 7.5
  runner.pipeline.last_state = S.red
  runner._offer_wide(20.0, True)
  runner.pipeline.last_state, runner.status = S.none, "suspended"
  for i in range(1, 60):
    runner._offer_wide(20.0 + i / 10, True)
  assert runner.wide_photos.red_m == pytest.approx(44.25) and len(runner.wide_camera.client.frames) == 8


@pytest.mark.parametrize("off", ["status", "recorder", "no_car", "paused"])
def test_runner_leaves_the_wide_stream_alone(runner, off):
  rec = runner.recorder
  if off == "status":
    runner.status = "suspended"
  elif off == "recorder":
    runner.recorder = None
  elif off == "no_car":
    runner.sm.seen["carState"] = False
  else:
    rec._paused = "disk_low"
  for i in range(30):
    runner.pipeline.last_state = S.red if i < 10 else S.none
    runner._offer_wide(20.0 + i / 10, True)
  assert len(runner.wide_camera.client.frames) == 9 and rec.saved == 0
  runner.recorder = rec
