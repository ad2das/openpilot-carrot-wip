"""The picture network (board_net.py): message boards, lamps of vehicles and signals.

"감속운전", the red triangle with "결빙주의 절대감속" and tunnel boards were read as red or as
red + arrow by both cars from October on. The boards and signals here are drawn into a full
NV12 frame, so the real conversion, crop and network are used. What its answer does to the
state is in test_tlv_lookalikes.py.
"""
import cv2
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tests.test_tlv_beacons import FOCAL, H, HORIZON, W, _geom, _view
from openpilot.selfdrive.carrot.tests.test_tlv_lookalikes import CX, CY, _box, _nv12, _paint
from openpilot.selfdrive.carrot.tlv import backends, board_net, observations, pipeline, tracker

L, S = tracker.LampClass, tracker.SignalState
RED, GREEN, WHITE, AMBER, OFF = (255, 60, 45), (60, 235, 130), (250, 250, 240), (255, 200, 30), (30, 32, 32)
LETTERS = [   # 감 속 운 전
  "###..#. ..#..#. ..#..## .#...#. .#####. .#...#. .#####.",
  "...#... ..#.#.. .#...#. ...#... ####### ....... ######.",
  "..###.. ..#.#.. ..###.. ####### ...#... #...... #######",
  "####.#. ..#..#. .##.##. #..#.#. .#...#. .#..... .######",
]
FONT = [np.array([[c == "#" for c in row] for row in letter.split()], np.float32) for letter in LETTERS]
SUPER = 4


def _board(h, top=(RED, RED, GREEN, GREEN), bottom=(WHITE,) * 4, night=22, panel=12, row_gap=.1, space=0.):
  """As in the pictures: letters .65 h high, wider when they glow at night. `space` (in h) goes between the two words."""
  canvas = np.full((320 * SUPER, 400 * SUPER, 3), float(night), np.float32)
  x0, y0 = (200 - .4 * h) * SUPER, (160 - .2 * h) * SUPER
  wide, high = (.66 if night < 110 else .52) * h * SUPER, .65 * h * SUPER
  cv2.rectangle(canvas, (int(x0 - wide), int(y0 - .4 * high)), (int(x0 + 5 * wide + space * h * SUPER), int(y0 + 2.7 * high)), (panel,) * 3, -1)
  for row, colours in enumerate((top, bottom)):
    for i, colour in enumerate(colours):
      if colour is None:
        continue
      left, up = int(x0 + i * wide + (space * h * SUPER if i > 1 else 0.)), int(y0 + row * (high + row_gap * h * SUPER))
      letter = cv2.resize(FONT[i % len(FONT)], (int((1. if night < 110 else .92) * wide), int(high)), interpolation=cv2.INTER_NEAREST)[..., None]
      spot = canvas[up:up + letter.shape[0], left:left + letter.shape[1]]
      spot += letter * (np.array(colour, np.float32) - spot)
  # The letters run together, as bright LEDs do in the camera.
  canvas = night + (cv2.GaussianBlur(canvas, (0, 0), .1 * h * SUPER) - night) * (2.5 if night < 110 else 1.6)
  return _nv12(cv2.resize(canvas, (400, 320), interpolation=cv2.INTER_AREA), night)


# Colour of a red lamp by the distance from its centre in box heights, medians of 1,330 real signals: night, dusk, dull day.
GLOW_AT = np.array([0, 2, 4, 6, 8, 10, 13, 17, 22, 30, 40, 90]) / 13.
GLOW = {
  (4, 5, 6): [(254, 252, 247), (255, 249, 234), (254, 191, 165), (190, 36, 20), (149, 23, 5), (115, 21, 3), (89, 19, 3), (79, 12, 3),
              (73, 8, 3), (66, 6, 3), (56, 6, 4), (20, 5, 5)],
  (46, 51, 54): [(251, 174, 64), (251, 155, 72), (217, 77, 67), (157, 44, 50), (106, 46, 51), (80, 50, 54), (65, 51, 55), (58, 52, 55),
                 (54, 52, 55), (51, 52, 55), (49, 52, 54), (46, 51, 54)],
  (66, 82, 90): [(237, 69, 66), (231, 72, 73), (193, 69, 77), (134, 64, 75), (97, 74, 82), (81, 80, 86), (74, 83, 89), (72, 83, 89),
                 (70, 83, 89), (68, 84, 91), (65, 81, 89), (66, 82, 90)],
}
DULL = (66, 82, 90)


def _head(h, lamps=(RED, OFF, OFF, OFF), sky=DULL, heads=((0., 0.),)):
  """Signal heads on a mast arm. The detector's box holds the whole head, which is 2.3 to 3.5 times as wide as high."""
  profile = np.array(GLOW[sky], np.float32) - sky
  canvas = np.full((320, 400, 3), sky, np.float32)
  canvas[int(160 + .05 * h):int(160 + .2 * h) + 1] *= .6
  rows, columns = np.mgrid[:320, :400].astype(np.float32)
  wide, light = .7 * len(lamps), np.zeros_like(canvas)
  for dx, dy in heads:
    x, y = 200 + (.6 + dx) * h, 160 + dy * h   # .6: middle of _box()
    left, right, up, down = (max(0, round(v)) for v in (x - .5 * wide * h, x + .5 * wide * h, y - .45 * h, y + .45 * h))
    canvas[up:down, left:right] = np.minimum((22, 24, 25), sky)
    for k, colour in enumerate(lamps):
      if colour is OFF:
        continue
      distance = np.hypot(columns - (x + (.7 * (k + .5) - .5 * wide) * h), rows - y) / h
      glow = np.stack([np.interp(distance, GLOW_AT, profile[:, c]) for c in range(3)], -1)
      light = np.maximum(light, glow if colour is RED else glow[..., [1, 0, 0]] * (.8, .9, .75))
  canvas = cv2.GaussianBlur(np.minimum(canvas + light, 255).astype(np.float32), (0, 0), .07 * h)
  canvas += np.random.default_rng(0).normal(0, 2.4, canvas.shape[:2])[..., None]
  return _nv12(np.clip(canvas, 0, 255).astype(np.float32), int(np.mean(sky)))


def _net():
  pytest.importorskip("onnxruntime")
  return board_net.BoardNet()


@pytest.fixture(scope="module")
def net():
  return _net()


def _score(net, frame, h, view="far"):
  return net.looks(_view(frame, view), [_box(h)], _geom(view))[0]


@pytest.mark.parametrize("view,h", [("far", 12), ("far", 16), ("far", 22), ("far", 32), ("near", 24), ("near", 32)])
@pytest.mark.parametrize("top", [(RED, RED, GREEN, GREEN), (GREEN, GREEN, RED, RED), (RED,) * 4, (AMBER, AMBER, RED, RED)])
@pytest.mark.parametrize("light", [{}, {"night": 175, "panel": 45}])
def test_boards_are_recognised(net, view, h, top, light):
  for bottom in (WHITE, AMBER, RED):
    assert _score(net, _board(h, top=top, bottom=(bottom,) * 4, **light), h, view) > tracker.OTHER_MIN_SCORE


@pytest.mark.parametrize("sky", GLOW, ids=["night", "dusk", "dull"])
@pytest.mark.parametrize("lamps", [(RED, OFF, OFF, OFF), (RED, OFF, GREEN, OFF), (RED, OFF, OFF)])
@pytest.mark.parametrize("view,h", [("far", 8), ("far", 12), ("far", 18), ("far", 30), ("near", 14), ("near", 20), ("near", 36)])
def test_signals_are_kept(net, view, h, lamps, sky):
  """Also alone in the dark: a road the cars have never been on."""
  for heads in (((0., 0.),), ((0., 0.), (5.5, 0.)), ((0., 0.), (-5.5, 0.), (4., 3.))):
    assert _score(net, _head(h, lamps, sky, heads), h, view) < 0.


@pytest.mark.parametrize("view", ["far", "near"])
def test_the_crop_has_the_light_in_its_place(view):
  """One box height is 13 pixels and the centre of the box is always the same pixel; black outside the view."""
  geom, h = _geom(view), 24
  for cx, cy in ((CX, CY), (geom.x0 + 2 * h, geom.y0 + h)):
    y, uv = np.full((H, W), 60, np.uint8), np.full((H // 2, W), 128, np.uint8)
    y[round(cy - h / 2):round(cy + h / 2), round(cx - h):round(cx + h)] = 220
    out = np.empty((3, board_net.CROP_H, board_net.CROP_W), np.uint8)
    board_net.crop_into(_view((y, uv), view), (cx - h, cy - h / 2, cx + h, cy + h / 2), geom, out)
    rows, columns = np.nonzero(out[0] > 140)
    assert abs(rows.mean() + .5 - board_net.BOX_Y) < .6 and abs(columns.mean() + .5 - board_net.BOX_X) < .6
    assert abs(np.ptp(rows) + 1 - board_net.BOX_H) <= 1.5 and abs(np.ptp(columns) + 1 - 2 * board_net.BOX_H) <= 2.5
  assert not out[:, 0].any() and not out[:, :, 0].any() and out[:, -1, -1].all()


def test_each_light_gets_its_own_score(net):
  frame, h = _board(20), 20
  view, geom = _view(frame, "far"), _geom("far")
  cut_off, away = _box(h, cx=geom.x0), (CX - 300, CY - 200, CX - 280, CY - 180)
  scores = net.looks(view, [away, cut_off, _box(h)], geom)
  assert scores[1] is None and scores[2] == pytest.approx(net.looks(view, [_box(h)], geom)[0], abs=1e-4)
  assert net.looks(view, [], geom) == [] and net.looks(view, [cut_off], geom) == [None]
  assert [s is None for s in net.looks(view, [_box(h)] * 6, geom)] == [False] * board_net.MAX_LIGHTS + [True] * (6 - board_net.MAX_LIGHTS)


def test_broken_boxes_and_noise(net):
  view, geom = _view(_board(20), "far"), _geom("far")
  for box in ((0., 0., 0., 0.), (np.nan,) * 4, (np.inf, 0., 5., 5.), _box(3), _box(400)):
    assert net.looks(view, [box], geom) == [None]
  rng = np.random.default_rng(0)
  frame = rng.integers(0, 256, (H, W), np.uint8), rng.integers(0, 256, (H // 2, W), np.uint8)
  for h in (6, 9, 20, 45):
    assert np.isfinite(_score(net, frame, h))


# -------------------------------------------------------------------- pipeline
def _drive(frame, cls=L.RED_LEFT, seconds=3., v=25., h=20, pipe=None):
  """Published states at 10 Hz while the classifier always says `cls`."""
  pipe = pipe or pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(cls), prob=.95), board_net=_net())
  odo = tracker.EgoOdometry()
  pipe.ego = tracker.EgoFrame(odo=odo, focal_px=FOCAL, foe_x=W / 2, foe_y=HORIZON, image_w=W, image_h=H)
  t = tracker.Track(track_id=7, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=_box(h), view="far", focal_px=FOCAL)
  pipe.tracker.tracks = [t]
  data = np.concatenate((frame[0].ravel(), frame[1].ravel()))
  states = []
  for i in range(round(seconds * 10)):
    now = 50. + .1 * i
    odo.update(now, v, 0.)
    t.anchor_box, t.box, t.anchor_s, t.anchor_psi, t.last_frame = _box(h), _box(h), odo.s, odo.psi, pipe.frame_idx
    pipe.preprocess.capture_nv12(data, W, H, W, W * H, _geom("far"))
    pipe.capture_luma(data[:W * H].reshape(H, W), W)
    pipe._relocalize = lambda *a, **k: setattr(pipe, "_verified_ids", {7})
    out = pipe.infer("far", _geom("far"), image_width=W, now=now, detect=False, v_ego_kph=v * 3.6, observe=True)
    states.append(int(out.state))
  return states, t, pipe


@pytest.mark.parametrize("frame,cls,board", [(_board(20), L.RED_LEFT, True), (_board(20, top=(RED,) * 4), L.RED, True),
                                             (_head(20), L.RED, False), (_head(20, (RED, OFF, GREEN, OFF)), L.RED_LEFT, False)])
def test_a_board_is_no_red_and_the_score_is_written_down(frame, cls, board):
  states, _, _ = _drive(frame, cls, seconds=2.)
  assert (set(states) == {int(S.none)}) == board and board or states[2:] == [int(S.redLeft if cls == L.RED_LEFT else S.red)] * 18
  _, track, pipe = _drive(frame, cls, seconds=.2)
  assert (pipe.probe.board_scores[7] > tracker.OTHER_MIN_SCORE) == board
  pipe.probe.detect = True
  row = observations.History().observe(pipe.probe, frame_id=1, tracks=[track], geom=_geom("far"), selected=7, state=0, strict=True,
                                       exposure=50.2, skipped=0, dropped=0)
  assert row["votes"][0]["board_score"] == round(pipe.probe.board_scores[7], 3) and row["board_ms"] > 0


def test_no_look_when_slow():
  assert not _drive(_head(20), L.RED, seconds=.2, v=5.)[2].probe.board_scores
