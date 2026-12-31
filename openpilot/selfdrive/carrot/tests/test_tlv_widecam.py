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


def test_the_wide_stream_does_not_need_the_recorder(monkeypatch):
  import msgq.visionipc
  runner, road = build_runner(), FakeClient()
  road.width, road.height = W, H
  monkeypatch.setattr(msgq.visionipc, "VisionIpcClient", lambda *_: road)
  assert runner.recorder is None and runner._connect() and runner.wide_camera.client is not None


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


# -- the green of a light the road camera has lost ------------------------------------------------------------------------

ROAD_BOX = (900.0, 40.0, 1000.0, 74.0)   # 34 m away
AIM = (841.0, 410.0)
# Numbers of the wide photos of 12-30. 10:16 to 10:17, 14 degrees up, 62 s without the road camera:
LEFT_RED, RIGHT_RED = widecam.Head(841, 409, 28, .82, .01, 8), widecam.Head(914, 410, 25, .52, .06, 7)
RIGHT_WEAK = RIGHT_RED._replace(red=.44)
RIGHT_GREEN = widecam.Head(919, 410, 20, .04, .94, 57)


def wait_at_red(rule, reads, t=100.0, v_ego=0.0):
  """Look at every picture as soon as it is due; the last one stays. -> [seconds of the calls]."""
  calls, reads = [], list(reads)
  end = t + 0.7 * len(reads) + 3
  while t < end:
    if rule.due(t, v_ego, 0.0, 2.0):
      rule.last_read = t
      if rule.read(t, AIM, reads.pop(0) if len(reads) > 1 else reads[0]):
        calls.append(t)
    t = round(t + 0.1, 3)
  return calls


@pytest.fixture
def rule():
  rule = widecam.WideGreen()
  rule.road_red(99.0, ROAD_BOX, 0.0)
  return rule


REDS = [[LEFT_RED, RIGHT_RED], [LEFT_RED, RIGHT_WEAK]] * 3


def test_the_change_of_12_30_is_called_once_and_within_a_second(rule):
  calls = wait_at_red(rule, [*REDS, [RIGHT_GREEN]])  # only the neighbour of the followed light was read as green
  first_green = 100.0 + 6 * 0.7
  assert len(calls) == 1 and 0.35 <= calls[0] - first_green <= 1.2


@pytest.mark.parametrize("heads", [
  [LEFT_RED, RIGHT_GREEN],                                           # one of them is still red
  [RIGHT_GREEN._replace(green=.87, green_light=19)],                 # 10:51, a red with an arrow
  [RIGHT_GREEN._replace(green=.96, green_light=33)],                 # 10:10, an unlit housing
  [RIGHT_GREEN._replace(green=.86, green_light=49)],
  [RIGHT_GREEN._replace(green=.75)],
  [RIGHT_GREEN._replace(x=1010)],                                    # where nothing was red
  [RIGHT_GREEN._replace(y=425)],
  [],
])
def test_no_call(rule, heads):
  assert wait_at_red(rule, [*REDS, heads]) == []


def test_a_single_green_picture_is_not_enough(rule):
  assert wait_at_red(rule, [*REDS, [RIGHT_GREEN], [LEFT_RED], [RIGHT_GREEN], [RIGHT_GREEN], [LEFT_RED]]) == []


@pytest.mark.parametrize("move, calls", [({"x": 914}, 1), ({"x": 841 + 130}, 0), ({"x": 841 - 130}, 0), ({"y": 425}, 0),
                                         ({"y": 393}, 0), ({"width": 45}, 0), ({"width": 17}, 0)])
def test_only_a_light_beside_ours_and_of_its_size_counts(rule, move, calls):
  red, green = RIGHT_RED._replace(**move), RIGHT_GREEN._replace(x=914)._replace(**move)
  assert len(wait_at_red(rule, [*[[LEFT_RED, red]] * 6, [green]])) == calls


def test_greens_follow_one_another(rule):
  for i, heads in enumerate(REDS):
    rule.read(100.0 + 0.7 * i, AIM, heads)
  assert not rule.read(104.0, AIM, [RIGHT_GREEN]) and not rule.read(104.2, AIM, [RIGHT_GREEN])
  assert not rule.read(164.0, AIM, [RIGHT_GREEN]) and rule.greens == 0  # a minute without a picture


def test_a_light_that_is_not_seen_again_makes_room_for_the_real_one(rule):
  stray = LEFT_RED._replace(x=870, y=436)
  assert len(wait_at_red(rule, [[stray], *[[]] * 9, *REDS, [RIGHT_GREEN]])) == 1


def test_the_nearest_lights_are_read_and_no_small_ones():
  boxes = [(x, 400.0, x + w, 410.0) for x, w in ((700, 30), (760, 30), (830, 13.9), (600, 30), (820, 30), (900, 30), (500, 30))]
  assert [b[0] for b in widecam.WideGreen.nearest(AIM, boxes)] == [820, 760, 900, 700]


def test_an_arrow_alone_is_no_green():
  geom, image = crops.ViewGeometry("wide", 640, 320, 640, 320, 1, 567.0), np.zeros((3, 320, 640), np.uint8)
  head = widecam.head(image, geom, (700.0, 400.0, 728.0, 411.0), (.1, .02, .3, .03, .2, .04, .3, .01))
  assert head == pytest.approx((714.0, 405.5, 28.0, .17, .5, 0.0))  # red, red + arrow, red + yellow | green, green + arrow


def test_a_green_must_follow_the_red_at_once(rule):
  assert wait_at_red(rule, [*REDS, *[[]] * 4, [RIGHT_GREEN]]) != []
  rule.road_red(99.0, ROAD_BOX, 0.0)
  assert wait_at_red(rule, [*REDS, *[[]] * 9, [RIGHT_GREEN]]) == []


@pytest.mark.parametrize("reds, x, y, calls", [(0, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 1), (6, 0, 28, 1), (6, 0, -28, 1), (6, 44, 0, 1), (6, -44, 0, 1),
                                               (6, 0, 32, 0), (6, 0, -32, 0), (6, 46, 0, 0), (6, -120, 0, 0)])  # 32 px lower: next crossing
def test_a_light_must_have_been_red_three_times_near_the_computed_place(rule, reds, x, y, calls):
  red, green = (h._replace(x=h.x + x, y=h.y + y) for h in (LEFT_RED._replace(y=410), RIGHT_GREEN._replace(x=841)))
  assert len(wait_at_red(rule, [*[[red]] * reds, [green]])) == calls


def test_no_reading_while_moving_and_a_new_start_after_it(rule):
  assert not rule.due(100.0, 0.3, 0.0, 2.0)
  for i, heads in enumerate(REDS):
    assert rule.due(101.0 + i, 0.0, 0.0, 2.0)
    rule.last_read = 101.0 + i
    rule.read(101.0 + i, AIM, heads)
  assert rule.row and rule.due(108.0, 0.0, 0.2, 2.0) and rule.row
  assert rule.due(109.0, 0.0, 0.6, 2.0) and not rule.row


def test_reading_needs_a_red_time_and_credit(rule):
  assert not widecam.WideGreen().due(100.0, 0.0, 0.0, 2.0)
  assert not rule.due(100.0, 0.0, 0.0, 0.39)
  assert rule.due(100.0, 0.0, 0.0, 0.4) and rule.due(100.1, 0.0, 0.0, 0.4)  # until there is a picture
  rule.last_read = 100.0
  assert not rule.due(100.6, 0.0, 0.0, 2.0) and rule.due(100.699, 0.0, 0.0, 2.0)
  rule.greens = 1
  assert not rule.due(100.1, 0.0, 0.0, 2.0) and rule.due(100.199, 0.0, 0.0, 0.2) and not rule.due(100.2, 0.0, 0.0, 0.19)
  assert not rule.due(219.1, 0.0, 0.0, 2.0) and rule.box is None
  rule.road_red(300.0, ROAD_BOX, 50.0)
  assert not rule.due(301.0, 0.0, 65.1, 2.0) and rule.box is None


def test_the_computed_place_is_the_one_of_12_30():
  rule = widecam.WideGreen()
  road, wide = (985.0, 427.0), (943.5, 551.0)
  rule.road_red(0.0, (900.0, 4.0, 1000.0, 30.0), 10.0)
  near, far = rule.aim(18.0, road, 2648.0, wide, 567.0), rule.aim(10.0, road, 2648.0, wide, 567.0)
  up = [math.degrees(math.atan((551.0 - y) / 567.0)) for _, y in (near, far)]
  assert up[0] > up[1] + 1.5 and 10 < up[1] < 12  # 8 m closer it stands higher
  assert abs(near[0] - 915) < 5


def test_the_computed_place_does_not_depend_on_how_the_camera_is_turned():
  # The same light 30 m ahead, 2 m to the left and 5 m up, seen by the Palisade's cameras, the K5's and two others.
  wide_euler, offs = (0.0, 0.03, -0.017), []
  for yaw in (0.0082, -0.0435, 0.0435, 0.0):
    rpy, rule = (0.0, 0.03, yaw), widecam.WideGreen()

    def pixel(euler, focal, left_m, rpy=rpy):
      x, y, z = view_frame_from_device_frame @ rot_from_euler(euler) @ rot_from_euler(rpy) @ np.array([30.0, left_m, -5.0])
      return W / 2 + focal * x / z, H / 2 + focal * y / z
    (x1, y), (x2, _) = pixel((0.0, 0.0, 0.0), 2648.0, -2.64), pixel((0.0, 0.0, 0.0), 2648.0, -1.36)
    rule.road_red(0.0, (x1, y - 17, x2, y + 17), 0.0)
    aim = rule.aim(0.0, widecam.vanishing_point(rpy, None, 2648.0, W, H), 2648.0, widecam.vanishing_point(rpy, wide_euler, 567.0, W, H), 567.0)
    offs.append(np.subtract(aim, pixel(wide_euler, 567.0, -2.0)))
  assert np.ptp(offs, axis=0).max() < 6 and abs(offs[0][0] + 17) < 8


def test_green_light_is_where_the_green_lamp_is_and_nothing_beside_it_is_red():
  box = (30.0, 20.0, 58.0, 31.0)

  def housing(at, red_at=None):
    image = np.full((3, 60, 90), 60, np.uint8)
    image[1:, 23:28, at:at + 5] = 200
    if red_at is not None:
      image[0, 23:28, red_at:red_at + 5] = 220
    return widecam.green_light(image, box)
  assert housing(51) == housing(46) == pytest.approx(140, abs=2)
  # the middle of a housing against a bright sky (12-29 09:48), the red end, a green sign on either side
  assert housing(39) == housing(31) == housing(61) == housing(24) == 0
  assert housing(51, red_at=32) == housing(51, red_at=24) == 0

  # signs right above, below and on both sides of a dark housing
  for places in ([(15, 20, 48, 58)], [(31, 36, 48, 58)], [(18, 34, 58, 66), (18, 34, 25, 30)]):
    image = np.full((3, 60, 90), 60, np.uint8)
    for y1, y2, x1, x2 in places:
      image[1:, y1:y2, x1:x2] = 220
    assert widecam.green_light(image, box) < 5


def test_green_light_is_a_lamp_and_not_a_tint():
  image = np.full((3, 60, 90), 120, np.uint8)
  box = (30.0, 20.0, 58.0, 31.0)
  assert widecam.green_light(image, box) == 0
  image[1:, :, :] = 170                                # everything a little green
  assert widecam.green_light(image, box) == 0
  image[0, 23:28, 50:55] = 80
  assert widecam.green_light(image, box) == pytest.approx(40, abs=2)
  image[0, 23:28, 50:55] = 120
  image[0, 25, 52] = 0                                 # one pixel
  assert widecam.green_light(image, box) < 40
  assert widecam.green_light(image, (89.0, 59.0, 89.0, 59.0)) == 0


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
  r.recorder = rec = make_recorder(tmp_path)
  r.budget = SimpleNamespace(credit_now=lambda: r.credit, estimate=lambda kind: 0.05)
  r.credit, r.status = 2.0, "running"
  r._status = lambda: (r.status, "")
  r._last_camera_sof, r._last_camera_id = 5_000_000_000, 610
  r.wide_camera = camera(FakeClient())
  r.wide_camera.client.frames = [(wide_frame(), 610, 5_000_000_000) for _ in range(9)]
  r.wide_camera.client.recv = lambda timeout_ms, recv=r.wide_camera.client.recv: recv(timeout_ms)
  yield r
  rec.close()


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


class FakeEyes:
  """Detector and lamp network of the wide picture: `lights` = [(box in the 640 x 320 picture, colour)]."""
  enabled = answers = True

  def __init__(self, runner) -> None:
    self.lights: list = []
    runner.backend = SimpleNamespace(infer=lambda image: image.shape, active="dsp")
    runner.wide_decoder = SimpleNamespace(decode=lambda raw, view: [SimpleNamespace(x1=b[0], y1=b[1], x2=b[2], y2=b[3]) for b, _ in self.lights])
    runner.classifier = self

  def classify_active(self, batch, count):
    logits = np.zeros((4, 8), np.float32)
    large = [colour for b, colour in self.lights if b[2] - b[0] >= widecam.HEAD_MIN_PX]
    for i in range(count):
      logits[i, large[i] if i < len(large) and count == len(large) else 7] = 8.0
    return logits if self.answers else None


def test_the_wide_picture_has_its_own_threshold():
  runner = build_runner()
  assert runner.decoder.score_threshold == 0.25 and runner.wide_decoder.score_threshold == 0.10


def test_runner_reads_the_lost_light_and_publishes_its_green_for_two_seconds(runner, monkeypatch):
  runner.sm["liveCalibration"].rpyCalib = [0.0, 0.1, -0.0435]  # the K5
  runner._update_horizon()
  runner.sm["carState"].leftBlinker = False
  runner.sm["carrotMan"].atcType = "none"
  runner.client = SimpleNamespace(width=W, height=H)
  runner.recorder = None      # the chime does not need the recorder
  eyes = FakeEyes(runner)
  runner.wide_camera.client.frames = [(wide_frame(), 610, 5_000_000_000) for _ in range(40)]
  monkeypatch.setattr(widecam, "green_light", lambda image, box: 80.0)
  lose_the_red(runner)
  assert len(runner.wide_camera.client.frames) == 40
  geom = widecam.crop_geometry(*widecam.vanishing_point([0.0, 0.1, -0.0435], [0.0, 0.03, -0.017], 567.0, W, H), W, H, 567.0)
  k5 = 964 + 2648 * math.tan(-0.0435), 604 - 2648 * math.tan(0.1) / math.cos(0.0435)
  expected = runner.wide_green.aim(0.0, k5, 2648.0, widecam.vanishing_point([0.0, 0.1, -0.0435], [0.0, 0.03, -0.017], 567.0, W, H), 567.0)
  aim = []
  read = runner.wide_green.read
  monkeypatch.setattr(runner.wide_green, "read", lambda now, a, heads: (aim.append(a), read(now, a, heads))[1])
  runner._offer_wide(20.1, True)
  assert aim[0] == pytest.approx(expected, abs=1)
  x, y = aim[0][0] - geom.x0, aim[0][1] - geom.y0
  box = (x - 14, y - 5, x + 14, y + 6)
  small = [((x + i, y - 40, x + i + 13, y - 34), 0) for i in range(-40, 40, 20)]  # too small to be read
  published = []
  pub = SimpleNamespace(send=lambda name, msg: published.append(msg.carrotTlv.wideGreen))
  runner.pub = pub
  runner.cars = SimpleNamespace(take=lambda: (0, [], 0.0, 0.0, 0.0, 0.0))
  runner.budget.credit, runner.budget.duty, runner.budget.estimate_ms = 1.0, 0.3, lambda kind: 30.0
  green_from = 24.0
  for i in range(80):
    now = 20.2 + i / 10
    eyes.lights = [*small, (box, 0 if now < green_from else 2)]
    monkeypatch.setattr(time, "monotonic", lambda now=now: now)
    runner._publish("running", "")
    runner._offer_wide(now, True)
  on = [round(20.2 + i / 10, 1) for i, p in enumerate(published) if p]
  assert 24.4 <= on[0] <= 25.3 and on[-1] - on[0] == pytest.approx(1.9, abs=0.11)


def lose_the_red(runner):
  """As on the road: the light is in the picture, then its red is held for 2 s without a box, then there is none."""
  pipe = runner.pipeline
  pipe.last_state, pipe.last_relevant_box = S.red, ROAD_BOX
  runner._offer_wide(18.0, True)
  pipe.last_relevant_box = None
  for i in range(1, 21):
    runner._offer_wide(18.0 + i / 10, True)
  pipe.last_state = S.none


@pytest.fixture
def lost(runner):
  """The road camera has just lost a red light, and only the reading may touch the wide stream."""
  runner._update_horizon()
  runner.sm["carState"].leftBlinker = False
  runner.sm["carrotMan"].atcType = "none"
  runner.client = SimpleNamespace(width=W, height=H)
  runner.recorder, runner.eyes = None, FakeEyes(runner)
  lose_the_red(runner)
  runner.left = lambda: len(runner.wide_camera.client.frames)
  assert runner.left() == 9
  return runner


def test_the_lost_light_is_read_as_soon_as_there_is_a_picture_and_not_more_often(lost):
  frames, lost.wide_camera.client.frames = lost.wide_camera.client.frames, []
  lost._offer_wide(21.0, True)  # after a long pause the stream has no picture yet
  lost.wide_camera.client.frames = frames
  for t, left in ((21.1, 8), (21.7, 8), (21.8, 7)):
    lost._offer_wide(t, True)
    assert lost.left() == left


def test_a_read_that_fails_is_not_repeated_at_once_and_leaves_no_green(lost):
  rule = lost.wide_green
  rule.row, rule.greens, rule.last_green = [[RIGHT_RED, 9]], 2, 21.0
  lost.eyes.lights, lost.eyes.answers = [((200.0, 100.0, 230.0, 111.0), 2)], False
  lost._offer_wide(21.2, True)
  assert lost.left() == 8 and not math.isfinite(rule.go_s) and rule.greens == 0
  rule.greens, rule.last_green = 2, 21.3
  lost.backend.infer = lambda image: 1 / 0
  with pytest.raises(ZeroDivisionError):
    lost._offer_wide(21.4, True)
  assert rule.greens == 0
  lost._offer_wide(21.5, True)
  assert lost.left() == 7


@pytest.mark.parametrize("change", [
  lambda r: setattr(r.backend, "active", "onnx"),              # one picture would take 280 ms
  lambda r: setattr(r.eyes, "enabled", False),
  lambda r: setattr(r, "credit", 0.39),
  lambda r: setattr(r.sm["carState"], "vEgo", 0.4),
])
def test_runner_does_not_read_without_the_means(lost, change):
  change(lost)
  lost._offer_wide(21.0, True)
  assert lost.left() == 9


@pytest.mark.parametrize("state", [S.green, S.left, S.greenLeft, S.yellow])
def test_a_light_that_changed_in_the_road_picture_is_done_with(lost, state):
  lost.pipeline.last_state = state
  lost._offer_wide(20.5, True)
  assert lost.wide_green.box is None


def test_a_red_counts_from_the_look_that_saw_it(lost):
  lost.pipeline.last_state, lost.pipeline.last_relevant_box = S.red, ROAD_BOX
  lost._offer_wide(25.0, False)
  assert lost.wide_green.seen_s == 18.0


@pytest.mark.parametrize("state, blinker, atc, status, on", [
  (S.none, False, "none", "running", True), (S.red, False, "none", "running", False), (S.none, True, "none", "running", False),
  (S.none, False, "atc left", "running", False), (S.none, False, "none", "suspended", False),
])
def test_the_green_ends_when_the_red_is_back_or_we_turn_left(lost, monkeypatch, state, blinker, atc, status, on):
  sent = []
  lost.pub = SimpleNamespace(send=lambda name, msg: sent.append(msg.carrotTlv.wideGreen))
  lost.cars = SimpleNamespace(take=lambda: (0, [], 0.0, 0.0, 0.0, 0.0))
  lost.budget.credit, lost.budget.duty, lost.budget.estimate_ms = 1.0, 0.3, lambda kind: 30.0
  monkeypatch.setattr(time, "monotonic", lambda: 30.0)
  lost.wide_green.go_s = 29.0
  lost.pipeline.last_state, lost.sm["carState"].leftBlinker, lost.sm["carrotMan"].atcType = state, blinker, atc
  lost._publish(status, "")
  assert sent == [on]


@pytest.mark.parametrize("blinker, atc, state", [(True, "none", S.none), (False, "atc left", S.none), (False, "turn left", S.none),
                                                 (False, "none", S.green), (False, "none", S.red)])
def test_runner_reads_only_a_lost_light_that_we_pass_straight_on(runner, blinker, atc, state):
  runner.sm["carState"].leftBlinker = blinker
  runner.sm["carrotMan"].atcType = atc
  runner.recorder = None
  FakeEyes(runner)
  lose_the_red(runner)
  runner.pipeline.last_state = state
  runner._offer_wide(21.0, True)
  assert len(runner.wide_camera.client.frames) == 9
