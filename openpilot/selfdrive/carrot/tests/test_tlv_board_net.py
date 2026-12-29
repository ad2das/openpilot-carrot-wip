"""Message boards and red lights (board_net.py). The score is only recorded so far.

"감속운전", the red triangle with "결빙주의 절대감속" and tunnel boards were read as red or as
red + arrow by both cars from October on. The boards and signals here are drawn into a full
NV12 frame, so the real conversion, crop and network are used.
"""
import cv2
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tests.test_tlv_beacons import FOCAL, H, HORIZON, W, _geom, _view
from openpilot.selfdrive.carrot.tests.test_tlv_lookalikes import CX, CY, _box, _nv12, _paint
from openpilot.selfdrive.carrot.tlv import backends, board_net, observations, pipeline, tracker

L, S = tracker.LampClass, tracker.SignalState
RED, GREEN, WHITE, AMBER = (255, 60, 45), (60, 235, 130), (250, 250, 240), (255, 200, 30)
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


def _head(h, lamps, night=22, bloom=1.):
  """A signal head: lamps are (offset in h, colour)."""
  radius = .3 * h
  shapes = [(CX + dx * h, CY, radius, colour) for dx, colour in lamps]
  return _paint(shapes, night=night, glow=[(3. * radius, tuple(bloom * .5 * c for c in lamps[0][1]))])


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
    assert _score(net, _board(h, top=top, bottom=(bottom,) * 4, **light), h, view) > board_net.MIN_SCORE


@pytest.mark.parametrize("night", [12, 40, 175])
@pytest.mark.parametrize("bloom", [.4, 1., 1.6])
@pytest.mark.parametrize("view,h", [("far", 8), ("far", 12), ("far", 18), ("far", 30), ("near", 14), ("near", 20), ("near", 36)])
def test_signals_are_kept(net, view, h, bloom, night):
  for lamps in ([(0., RED)], [(0., RED), (1.7, GREEN)], [(0., RED), (.85, AMBER)]):
    assert _score(net, _head(h, lamps, night, bloom), h, view) < board_net.MIN_SCORE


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
  assert [s is None for s in net.looks(view, [_box(h)] * 6, geom)] == [False] * 4 + [True] * 2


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


ARROW = [(0., RED), (1.7, GREEN)]


@pytest.mark.parametrize("frame,cls,board", [(_board(20), L.RED_LEFT, True), (_board(20, top=(RED,) * 4), L.RED, True), (_head(20, ARROW), L.RED_LEFT, False)])
def test_the_score_is_written_down_and_changes_nothing(frame, cls, board):
  states, tracks = [], []
  for net in (None, _net()):
    pipe = pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(cls), prob=.95), board_net=net)
    s, track, pipe = _drive(frame, cls, seconds=2., pipe=pipe)
    states.append(s)
    tracks.append((list(track.votes), list(track.board_times), track.red_confirmed_s))
  assert states[0] == states[1] and tracks[0] == tracks[1]
  _, track, pipe = _drive(frame, cls, seconds=.2)
  assert (pipe.probe.board_scores[7] > board_net.MIN_SCORE) == board
  pipe.probe.detect = True
  row = observations.History().observe(pipe.probe, frame_id=1, tracks=[track], geom=_geom("far"), selected=7, state=0, strict=True,
                                       exposure=50.2, skipped=0, dropped=0)
  assert row["votes"][0]["board_score"] == round(pipe.probe.board_scores[7], 3) and row["board_ms"] > 0


@pytest.mark.parametrize("v,seconds", [(5., .2), (25., 2.)])   # slow; the state is red already
def test_no_look_without_a_question(v, seconds):
  assert not _drive(_head(20, ARROW), seconds=seconds, v=v)[2].probe.board_scores


def test_a_network_that_breaks_down_changes_nothing():
  pipe = pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(L.RED), prob=.95), board_net=object())
  states, _, pipe = _drive(_head(20, ARROW), seconds=1., pipe=pipe)
  assert states[2:] == [int(S.red)] * 8 and pipe.board_net is None
