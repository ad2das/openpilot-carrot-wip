"""A message board with a red and a green word is not a red light with an arrow.

"감속" in red and "운전!" in green, with a row of white text below, was read as red + left
arrow by both cars on many evenings (12-15 to 12-29). The boards are drawn into a full
NV12 frame, so the real conversion is used.
"""
import cv2
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tests.test_tlv_beacons import FOCAL, H, HORIZON, W, _geom, _view
from openpilot.selfdrive.carrot.tests.test_tlv_lookalikes import CX, CY, _box, _nv12, _paint
from openpilot.selfdrive.carrot.tlv import backends, lookalikes, observations, pipeline, tracker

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


def _glowing(h, below=(), night=16, gap=.15, size=.55):
  """Red lamp and green arrow at night, as wide as words. below: (x, y, half width, half height, colour) in h, from the red lamp."""
  yy, xx = np.mgrid[:320, :400].astype(np.float32)
  rgb = np.full((320, 400, 3), float(night), np.float32)
  lamps = [(0., 0., size, .42, (255, 90, 60)), (2 * size + gap, 0., size, .42, (90, 255, 215))]
  for x, y, half_w, half_h, colour in (*lamps, *below):
    d = np.maximum(np.abs(xx - 200 - x * h) - half_w * h, np.abs(yy - 160 - y * h) - half_h * h) + .5
    rgb += (.5 - .5 * np.tanh(d))[..., None] * (np.array(colour, np.float32) - rgb)
  return _nv12(rgb + .5 * cv2.GaussianBlur(rgb, (0, 0), .5 * h), night)


def _look(frame, h, view="far"):
  return lookalikes.text_board(_view(frame, view), _box(h), _geom(view))


@pytest.mark.parametrize("view,h", [("far", 12), ("far", 16), ("far", 22), ("far", 32), ("near", 24), ("near", 32)])
@pytest.mark.parametrize("below", [WHITE, AMBER])
@pytest.mark.parametrize("order", [(RED, RED, GREEN, GREEN), (GREEN, GREEN, RED, RED)])
def test_boards_are_recognised_at_night(view, h, below, order):
  assert _look(_board(h, top=order, bottom=(below,) * 4), h, view)


@pytest.mark.parametrize("view,h", [("far", 14), ("far", 22), ("near", 28)])
def test_boards_are_recognised_by_day(view, h):
  assert _look(_board(h, night=175, panel=45), h, view)


@pytest.mark.parametrize("view", ["far", "near"])
@pytest.mark.parametrize("night", [12, 40, 175])
@pytest.mark.parametrize("bloom", [.4, 1., 1.6])
@pytest.mark.parametrize("h", [8, 12, 18, 26, 36])
def test_signals_are_kept(h, bloom, night, view):
  for spacing in (.85, 1., 1.3):   # between neighbouring lamps
    for lamps in ([(0., RED), (2 * spacing, GREEN)], [(0., RED), (spacing, AMBER)],
                  [(0., AMBER), (spacing, GREEN)], [(0., RED), (spacing, AMBER), (2 * spacing, GREEN)], [(0., RED)], [(0., GREEN)]):
      assert not _look(_head(h, lamps, night, bloom), h, view)


@pytest.mark.parametrize("frame", [
  dict(bottom=(None,) * 4),                        # one row only: could be a signal with an arrow
  dict(top=(RED,) * 4),                            # one colour
  dict(top=(RED, RED, WHITE, WHITE)),
  dict(top=(AMBER, AMBER, GREEN, GREEN)),
  dict(space=.8),                                  # the two words are apart like a lamp and its arrow
  dict(row_gap=1.2),                               # the text below belongs to something else
])
def test_half_a_board_is_no_board(frame):
  assert _look(_board(20), 20)
  assert not _look(_board(20, **frame), 20)


@pytest.mark.parametrize("view,h", [("far", 8), ("far", 14), ("far", 24), ("near", 20), ("near", 36)])
@pytest.mark.parametrize("gap", [.05, .15, .3])
def test_glowing_lamps_are_no_words(view, h, gap):
  """Most red lamps with an arrow look like this at night: the space between them is gone."""
  middle, white, grey = .55 + gap / 2, (250, 245, 235), (170, 170, 165)
  assert not _look(_glowing(h, gap=gap), h, view)
  # a road sign on the same arm, shorter or darker than the lamps
  assert not _look(_glowing(h, [(middle + .7, 1., .8, .3, white)], gap=gap), h, view)
  assert not _look(_glowing(h, [(middle, 1., 1.3, .3, grey)], gap=gap), h, view)
  # a white plate that is too bright for the camera
  for low in (.3, .45):
    assert not _look(_glowing(h, [(middle, 1., 1.5, low, (255, 255, 250))], gap=gap), h, view)
  # headlights and street lights further on
  assert not _look(_glowing(h, [(x, 1.1, .17, .17, white) for x in (-.3, .4, 1.1, 1.8)], gap=gap), h, view)


@pytest.mark.parametrize("sky", [130, 190, 245])
@pytest.mark.parametrize("view,h", [("far", 10), ("far", 14), ("far", 22), ("near", 20), ("near", 32)])
@pytest.mark.parametrize("up", [0., .15, .3])
@pytest.mark.parametrize("pole", [False, True])
def test_the_sky_below_two_lamps_is_no_text(view, h, sky, up, pole):
  """Red and green right next to each other in a dark housing, wide enough for two words. The box may sit too high."""
  canvas = np.full((320 * SUPER, 400 * SUPER, 3), float(sky), np.float32)
  x, y, size = 200 * SUPER, 160 * SUPER, h * SUPER
  cv2.rectangle(canvas, (int(x - .6 * size), y - size // 2), (int(x + 1.8 * size), y + size // 2), (30, 30, 28), -1)
  if pole:
    cv2.rectangle(canvas, (int(x + .3 * size), y + size // 2), (int(x + .7 * size), y + 5 * size), (60, 60, 58), -1)
  for i, colour in enumerate((RED, GREEN)):
    cv2.circle(canvas, (int(x + .82 * i * size), y), int(.4 * size), colour, -1)
  rgb = cv2.resize(cv2.GaussianBlur(canvas, (0, 0), .8 * SUPER), (400, 320), interpolation=cv2.INTER_AREA)
  assert not lookalikes.text_board(_view(_nv12(rgb, sky), view), _box(h, cy=CY - up * h), _geom(view))


@pytest.mark.parametrize("h", [8, 10, 14, 20])
def test_a_green_sign_beside_the_box_is_no_word(h):
  """A red lamp by day, a green shop sign outside the box and the arm that carries the signal."""
  rgb = np.full((320, 400, 3), 185., np.float32)
  rgb[160 - h // 2:160 + h // 2, 200 - h // 2:200 + h // 2] = 30
  rgb[160 + h // 2:162 + h // 2] = 45
  rgb[160 - h // 2:160 + h // 2, 200 + round(.55 * h):200 + round(2.3 * h)] = (20, 180, 80)
  yy, xx = np.mgrid[:320, :400]
  rgb[np.hypot(xx - 200, yy - 160) <= .38 * h] = (255, 60, 45)
  box = CX - .6 * h, CY - .5 * h, CX + .7 * h, CY + .5 * h
  assert not lookalikes.text_board(_view(_nv12(rgb, 185), "far"), box, _geom("far"))


def test_a_signal_above_white_text_is_kept():
  """A road sign with white letters right under the red lamp and the green arrow."""
  h = 20
  y, uv = _board(h, top=(None,) * 4)
  for spacing in (1., 1.7):
    lamps = _head(h, [(0., RED), (spacing, GREEN)], night=12, bloom=.3)
    y2, uv2 = y.copy(), uv.copy()
    edge = CY + h // 2
    y2[:edge], uv2[:edge // 2] = lamps[0][:edge], lamps[1][:edge // 2]
    assert not _look((y2, uv2), h)


def test_broken_boxes_and_noise():
  view, geom = _view(_board(20), "far"), _geom("far")
  for box in ((0., 0., 0., 0.), (np.nan,) * 4, (np.inf, 0., 5., 5.), _box(3), _box(400), _box(20, cx=geom.x0), _box(20, cy=geom.y0),
              _box(20, cy=geom.y0 + geom.scale * view.model_h - 12)):
    assert not lookalikes.text_board(view, box, geom)
  rng = np.random.default_rng(0)
  noise = rng.integers(0, 256, (H, W), np.uint8), rng.integers(0, 256, (H // 2, W), np.uint8)
  black = np.full((H, W), 16, np.uint8), np.full((H // 2, W), 128, np.uint8)
  for frame in (noise, black):
    view = _view(frame, "far")
    for h in (6, 9, 20, 45):
      assert lookalikes.text_board(view, _box(h), geom) in ((True, False) if frame is noise else (False,))


# ------------------------------------------------------------------ vote rules
def _track(votes, looks=()):
  t = tracker.Track(track_id=1, first_frame=0, last_frame=0, cls=0, score=1., box=(0., 0., 1., 1.), view="far", focal_px=1.)
  t.votes.extend(votes)
  t.board_times.extend(looks)
  return t


def test_one_wrong_look_costs_nothing():
  for wrong in range(3):
    votes = [(1. + .1 * i, int(L.RED_LEFT), .9) for i in range(3)]
    t = _track(votes, [votes[wrong][0]])
    assert t.classifier_confirmed(1.2, onset_strict=True) == (int(L.RED_LEFT), 1.) and t.classifier_red_likely(1.2)


def test_the_looks_must_be_most_of_the_red_votes():
  times = [1. + .1 * i for i in range(6)]
  board = [(t, int(L.RED_LEFT), .9) for t in times]
  assert _track(board, times[2:]).classifier_confirmed(1.5) is None and not _track(board, times[2:]).classifier_red_likely(1.5)
  assert _track(board, times[::2]).classifier_confirmed(1.5) == (int(L.RED_LEFT), 1.)
  assert _track(board, times[-2:]).classifier_confirmed(1.5) == (int(L.RED_LEFT), 1.)
  # The track goes over to a real light: three plain reds are enough.
  light = board[:3] + [(t, int(L.RED), .9) for t in times[3:]]
  assert _track(light, times[:3]).classifier_confirmed(1.5) is not None and _track(light, times[:3]).classifier_red_likely(1.5)
  assert not _track(board, times).board(2.2)


def test_yellow_and_green_are_not_held_back():
  times = [1. + .1 * i for i in range(9)]
  for cls in (L.YELLOW, L.GREEN):
    assert _track([(t, int(cls), .9) for t in times], times).classifier_confirmed(1.8) == (int(cls), 1.)
  # A light that was yellow is not yellow again because its red is taken for a board.
  turned = [(t, int(L.YELLOW), .9) for t in times[:6]] + [(t, int(L.RED_LEFT), .9) for t in times[6:]]
  assert _track(turned, times[6:]).classifier_confirmed(1.8) is None


# -------------------------------------------------------------------- pipeline
def _drive(frame, cls=L.RED_LEFT, seconds=3., v=25., yaw=0., h=20, before=None, pipe=None, start=50., behind=False):
  """Published states at 10 Hz while the classifier always says `cls`. `before`: picture of the first second."""
  pipe = pipe or pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(cls), prob=.95))
  odo = tracker.EgoOdometry()
  pipe.ego = tracker.EgoFrame(odo=odo, focal_px=FOCAL, foe_x=W / 2, foe_y=HORIZON, image_w=W, image_h=H)
  boxes = {7: _box(h)} | ({8: (CX + 60, CY - 40, CX + 74, CY - 34)} if behind else {})
  pipe.tracker.tracks = [tracker.Track(track_id=i, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=box, view="far", focal_px=FOCAL)
                         for i, box in boxes.items()]
  pictures = [np.concatenate((p[0].ravel(), p[1].ravel())) for p in (before or frame, frame)]
  states = []
  for i in range(round(seconds * 10)):
    now = start + .1 * i
    odo.update(now, v, yaw)
    for t in pipe.tracker.tracks:
      t.anchor_box, t.box, t.anchor_s, t.anchor_psi, t.last_frame = boxes[t.track_id], boxes[t.track_id], odo.s, odo.psi, pipe.frame_idx
    data = pictures[i >= 10]   # the first second shows `before`
    pipe.preprocess.capture_nv12(data, W, H, W, W * H, _geom("far"))
    pipe.capture_luma(data[:W * H].reshape(H, W), W)
    pipe._relocalize = lambda *a, **k: setattr(pipe, "_verified_ids", set(boxes))
    out = pipe.infer("far", _geom("far"), image_width=W, now=now, detect=False, v_ego_kph=v * 3.6, observe=True)
    states.append(int(out.state))
  return states, pipe.tracker.tracks[0], pipe


ARROW = [(0., RED), (1.7, GREEN)]


def test_pipeline_never_publishes_the_board():
  states, track, pipe = _drive(_board(20))
  assert set(states) == {int(S.none)} and not pipe.last_red_likely and track.red_confirmed_s is None
  assert len(track.board_times) == 30 and pipe.probe.boards == {7} and not pipe.probe.twins and not track.twin_times


def test_pipeline_keeps_a_real_red_and_arrow():
  states, track, pipe = _drive(_head(20, ARROW))
  assert states[2:] == [int(S.redLeft)] * 28 and not track.board_times and not pipe.probe.boards


def test_red_and_yellow_is_looked_at_too():
  """It never starts a red by itself, but such votes come in between on the same board."""
  _, track, _ = _drive(_board(20), L.RED_YELLOW, seconds=1.)
  assert len(track.board_times) == 10


def test_a_plain_red_is_never_questioned(monkeypatch):
  monkeypatch.setattr(lookalikes, "text_board", lambda *a: pytest.fail("looked at"))
  states, _, _ = _drive(_board(20), L.RED, seconds=1.)
  assert states[-1] == int(S.red)


@pytest.mark.parametrize("v,yaw", [(0., 0.), (5., 0.), (13.5, 0.), (25., .06), (25., None)])
def test_pipeline_does_not_judge_when_slow_or_turning(v, yaw):
  states, track, _ = _drive(_board(20), seconds=1., v=v, yaw=yaw)
  assert states[-1] == int(S.redLeft) and not track.board_times


def test_pipeline_never_lifts_a_red():
  states, track, _ = _drive(_board(20), seconds=3.5, before=_head(20, ARROW))
  assert states[2:] == [int(S.redLeft)] * 33 and not track.board_times


def test_nothing_further_on_is_published_past_the_board():
  """Like any light that is not read yet. A wrong look must not let the next junction decide."""
  states, _, _ = _drive(_board(20), seconds=1., behind=True)
  assert set(states) == {int(S.none)}


def test_the_recorder_marks_a_board():
  _, track, pipe = _drive(_board(20), seconds=.3)
  pipe.probe.detect = True
  row = observations.History().observe(pipe.probe, frame_id=1, tracks=[track], geom=_geom("far"), selected=7, state=0, strict=True,
                                       exposure=50.2, skipped=0, dropped=0)
  vote, = row["votes"]
  assert vote["board"] is True and "twin" not in vote
