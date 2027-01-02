"""Speed-limit signs and amber lights that the classifier calls red (route 58c, 12-23 19:41).

A 50 sign started a red, a row of flashing amber lights and a lit 50 sign kept it for
24 s. The pictures are drawn into a full NV12 frame, so the real conversion is used.
"""
import itertools
import math

import numpy as np
import pytest

from openpilot.selfdrive.carrot.tests.test_tlv_beacons import FOCAL, H, HORIZON, W, _geom, _view
from openpilot.selfdrive.carrot.tlv import backends, lookalikes, observations, pipeline, tracker

L, S = tracker.LampClass, tracker.SignalState
CX, CY = 964, 540


def _paint(shapes, night=22, glow=(), at=(CX, CY)):
  """shapes: (cx, cy, radius, (r, g, b)), painted in order. glow: (reach px, (r, g, b)) added around `at`."""
  y0, x0 = CY - 160, CX - 200
  yy, xx = np.mgrid[y0:y0 + 320, x0:x0 + 400].astype(np.float32)
  rgb = np.full((320, 400, 3), float(night), np.float32)
  for reach, colour in glow:
    rgb += np.exp(-np.hypot(xx - at[0], yy - at[1]) / reach)[..., None] * np.array(colour, np.float32)
  for cx, cy, radius, colour in shapes:
    a = (.5 - .5 * np.tanh(np.hypot(xx - cx, yy - cy) - radius))[..., None]
    rgb += a * (np.array(colour, np.float32) - rgb)
  return _nv12(rgb, night)


def _nv12(rgb, night):
  """A 320 x 400 picture around the light, in a full frame."""
  y0, x0 = CY - 160, CX - 200
  rgb = np.clip(rgb, 0, 255)
  r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
  planes = 16 + .257 * r + .504 * g + .098 * b, 128 - .148 * r - .291 * g + .439 * b, 128 + .439 * r - .368 * g - .071 * b
  y, uv = np.full((H, W), night, np.uint8), np.full((H // 2, W), 128, np.uint8)
  y[y0:y0 + 320, x0:x0 + 400] = planes[0]
  for k in (0, 1):
    uv[y0 // 2:y0 // 2 + 160, x0 + k:x0 + 400:2] = planes[k + 1].reshape(160, 2, 200, 2).mean(axis=(1, 3))
  return y, uv


def lit_sign(radius):
  return dict(shapes=[(CX, CY, 1.25 * radius, (215, 60, 90)), (CX, CY, radius, (255, 250, 252))])


def dark_sign(radius):
  digits = [(CX + dx * radius, CY + dy * radius, .13 * radius, (45, 42, 45)) for dx in (-.45, -.15, .2, .5) for dy in (-.35, 0., .35)]
  return dict(shapes=[(CX, CY, 1.25 * radius, (120, 45, 55)), (CX, CY, radius, (125, 118, 112)), *digits])


def day_sign(radius, face=(164, 166, 152), rim=(165, 105, 104), shine=(225, 225, 215)):
  """Route 5a6, 12-30 14:35 (medians of 43 looks): a dull face with a bright spot, a washed-out rim, a pale sky."""
  digits = [(CX + dx * radius, CY + dy * radius, .13 * radius, (105, 102, 104)) for dx in (-.45, -.15, .2, .5) for dy in (-.35, 0., .35)]
  return dict(shapes=[(CX, CY, 1.28 * radius, rim), (CX, CY, radius, face), *digits,
                      (CX, CY + .68 * radius, .24 * radius, shine)], night=105)


def red_lamp(radius, white=True):
  core = [(CX, CY, .8 * radius, (255, 250, 240))] if white else []
  return dict(shapes=[(CX, CY, radius, (255, 60, 40)), *core], glow=[(3.5 * radius, (230, 25, 15))])


def amber_lamp(radius):
  return dict(shapes=[(CX, CY, radius, (255, 165, 8)), (CX, CY, .7 * radius, (255, 250, 225))], glow=[(3.5 * radius, (170, 105, 0))], night=6)


def _box(h, cx=CX, cy=CY):
  return cx - .6 * h, cy - .5 * h, cx + 1.8 * h, cy + .5 * h


def _check(check, picture, h, view="far", **box):
  return check(_view(_paint(**picture), view), _box(h, **box), _geom(view))


@pytest.mark.parametrize("view,h", [("far", 14), ("far", 22), ("far", 30), ("near", 22), ("near", 30)])
@pytest.mark.parametrize("sign", [lit_sign, dark_sign])
def test_speed_limit_signs_are_recognised(sign, view, h):
  for size in (.55, .75, .95):   # face radius in box heights
    # The near view has half the resolution: the rim of a small sign is gone there.
    if size * h >= (9 if view == "far" else 16):
      assert _check(lookalikes.sign_face, sign(size * h), h, view) is True


@pytest.mark.parametrize("view,h", [("far", 14), ("far", 22), ("far", 40), ("near", 30), ("near", 50)])
def test_signs_are_recognised_in_front_of_a_pale_sky(view, h):
  for size in (.7, .95):
    assert _check(lookalikes.sign_face, day_sign(size * h), h, view) is True
    # The detector often puts the box on the arm beside the sign.
    assert _check(lookalikes.sign_face, day_sign(size * h), h, view, cx=CX + .45 * h, cy=CY + .4 * h) is True
    assert not _check(lookalikes.sign_face, day_sign(size * h, rim=(165, 149, 148)), h, view)
    # An amber lamp with a white core has no such rim.
    assert not _check(lookalikes.sign_face, day_sign(size * h, (255, 250, 225), (255, 165, 8)), h, view)


@pytest.mark.parametrize("sky", [150, 165, 180, 210])
@pytest.mark.parametrize("glow", [0, 25, 60])
@pytest.mark.parametrize("h,radius", [(9, .5), (11, .65), (14, .8), (22, .65), (40, .5)])
def test_a_red_lamp_with_a_white_core_in_front_of_a_pale_sky_is_no_sign(h, radius, sky, glow):
  """K5 10-26 17:30 and Palisade 11-27 17:20: the lens closes the white core off like the rim of a sign."""
  # A blown red lamp holds little blue: 255, 248, 175 on 10-26.
  for core, white in itertools.product((.65, .8, .9), ((255, 250, 240), (255, 248, 175))):
    shapes = [(CX, CY, radius * h, (255, 60, 40)), (CX, CY, core * radius * h, white)]
    picture = dict(shapes=shapes, night=sky, glow=[(h, (glow, .1 * glow, .1 * glow))])
    assert not _check(lookalikes.sign_face, picture, h)


def test_specks_are_dropped_by_their_size(monkeypatch):
  """A message board or wet leaves: hundreds of pale specks between red ones."""
  rng, rounds = np.random.default_rng(1), []
  noise = rng.choice(2, (150, 210))
  r, g, b = (np.where(noise, light, dark).astype(np.int16) for light, dark in ((200, 200), (190, 40), (180, 40)))
  monkeypatch.setattr(lookalikes, "_round_face", lambda patch, h: rounds.append(patch.shape) or ())
  assert not lookalikes._is_sign(r, g, b, 200, 60, 60, 90, 30)
  assert len(rounds) <= 2 and all(tall >= 24 for tall, _ in rounds)


@pytest.mark.parametrize("h,radius", [(14, .6), (22, .55), (22, .65), (30, .6)])
@pytest.mark.parametrize("light,glow", [(.35, 40), (.5, 60), (.6, 60)])
def test_a_red_lamp_in_a_dark_picture_is_no_sign(light, glow, h, radius):
  shapes = [(CX, CY, radius * h, (255 * light, 60 * light, 40 * light)), (CX, CY, .78 * radius * h, (255 * light, 250 * light, 240 * light))]
  assert not _check(lookalikes.sign_face, dict(shapes=shapes, night=8, glow=[(2.5 * radius * h, (glow, .1 * glow, .1 * glow))]), h)


@pytest.mark.parametrize("night", [22, 125, 170])
@pytest.mark.parametrize("h", [11, 16, 22, 40])
def test_a_yellow_lamp_beside_a_green_one_is_no_sign(h, night):
  """K5 12-26 00:14: the white core of the lamp is as round as a sign, its rim is amber."""
  picture = amber_lamp(.55 * h)
  picture.update(night=night, shapes=picture["shapes"] + [(CX + 1.3 * h, CY, .5 * h, (40, 235, 190))])
  assert not _check(lookalikes.sign_face, picture, h)


@pytest.mark.parametrize("view,h", [("far", 11), ("far", 22), ("far", 40), ("near", 22), ("near", 40)])
@pytest.mark.parametrize("white", [True, False])
def test_red_lamps_are_no_signs_and_not_amber(white, view, h):
  for size in (.25, .4, .55, .8):
    assert not _check(lookalikes.sign_face, red_lamp(size * h, white), h, view)
    assert not _check(lookalikes.amber_lamp, red_lamp(size * h, white), h, view)


@pytest.mark.parametrize("night", [22, 150])
@pytest.mark.parametrize("glow", [None, 10, 120])
@pytest.mark.parametrize("sign", [lit_sign, dark_sign])
@pytest.mark.parametrize("h,size,dx,dy", [(30, .6, 1.2, .3), (30, .5, 1.1, 0.), (22, .6, 1.25, 0.), (22, .45, -1.1, 0.), (16, .6, 1.3, 0.),
                                          (22, .75, 1.15, 0.), (30, .95, 1.4, 0.), (30, .95, -1.4, .2), (16, .75, -1.25, 0.), (40, 1.2, 1.7, 0.)])
def test_red_lamp_beside_a_sign_is_kept(sign, h, size, dx, dy, glow, night):
  """10-25 18:07 and 11-08 20:20: one box over a lit 50 sign and the red lamp next to it."""
  lamp = CX + dx * h, CY + dy * h
  picture = dict(sign(size * h), night=night)
  picture["shapes"] += [(*lamp, .3 * h, (255, 60, 40)), (*lamp, .15 * h, (255, 250, 240))]
  if glow is not None:
    picture.update(glow=[(1.5 * h, (glow, .1 * glow, .1 * glow))], at=lamp)
  left = min(0., dx) * h    # the box always holds both
  assert not _check(lookalikes.sign_face, picture, h, cx=CX + left)


@pytest.mark.parametrize("view,h", [("far", 11), ("far", 22), ("far", 40), ("near", 22), ("near", 40)])
def test_amber_lights_are_recognised(view, h):
  picture = amber_lamp(.3 * h)
  assert _check(lookalikes.amber_lamp, picture, h, view)
  assert not _check(lookalikes.sign_face, picture, h, view)
  # with a green arrow or a red lamp in the same housing it is a signal
  for colour in ((40, 235, 190), (255, 45, 35)):
    both = dict(picture, shapes=picture["shapes"] + [(CX + .9 * h, CY, .3 * h, colour)])
    assert not _check(lookalikes.amber_lamp, both, h, view)


@pytest.mark.parametrize("h", [11, 22, 40])
@pytest.mark.parametrize("sky", [140, 170, 230])
def test_a_yellow_housing_by_day_is_not_an_amber_light(monkeypatch, sky, h):
  """Signals with a yellow housing: a weak or blurred lamp leaves only the housing in the box."""
  housing = [(CX + dx * h, CY + dy * h, .3 * h, colour) for dx in np.arange(-.3, 1.6, .2)
             for dy, colour in ((-.25, (225, 165, 20)), (.25, (185, 132, 12)))]
  picture = dict(shapes=housing, night=sky)
  assert not _check(lookalikes.amber_lamp, picture, h)
  # Only the surroundings tell: the same colours in the dark are a light.
  assert _check(lookalikes.amber_lamp, dict(picture, night=22), h)
  monkeypatch.setattr(lookalikes, "MAX_SURROUND", 255)
  assert _check(lookalikes.amber_lamp, picture, h)


@pytest.mark.parametrize("w,h", [(14, 40), (20, 56), (8, 22)])
def test_a_small_red_lamp_in_an_upright_housing_is_a_signal(w, h):
  """The lamp is measured against the short side of the box."""
  picture = amber_lamp(.4 * w)
  picture["shapes"] += [(CX, CY - .3 * h, .3 * w, (255, 45, 35))]
  box = CX - .5 * w, CY - .5 * h, CX + .5 * w, CY + .5 * h
  assert not lookalikes.amber_lamp(_view(_paint(**picture), "far"), box, _geom("far"))


def test_a_sign_leaving_the_view_is_undecided():
  frame = _paint(**lit_sign(20.))
  geom = _geom("far")
  view = _view(frame, "far")
  top = geom.y0
  assert lookalikes.sign_face(view, (CX - 13., top - 10., CX + 40., top + 12.), geom) is None
  # Close to the top with nothing pale in the box: not the sign any more.
  assert lookalikes.sign_face(view, (CX - 13., top + 5., CX + 40., top + 27.), geom) is False
  assert lookalikes.sign_face(view, (CX + 60., CY - 11., CX + 113., CY + 11.), geom) is False
  # Cut off at a side, too large or too small: looked at, and no sign.
  for box in ((geom.x0 - 5., CY, geom.x0 + 50., CY + 22.), (CX, CY - 40., CX + 200., CY + 40.), (CX, CY, CX + 8., CY + 3.)):
    assert lookalikes.sign_face(view, box, geom) is False


def test_without_opencv_no_sign_is_recognised(monkeypatch):
  monkeypatch.setattr(lookalikes, "cv2", None)
  assert _check(lookalikes.sign_face, lit_sign(16.), 22) is False
  assert _check(lookalikes.amber_lamp, amber_lamp(7.), 22) is True


def test_broken_boxes_and_noise():
  view, geom = _view(_paint(**lit_sign(15.)), "far"), _geom("far")
  for box in ((math.nan,) * 4, (CX, CY, CX, CY), (W - 5., CY, W + 30., CY + 20.), (CX, CY, CX + 300., CY + 200.)):
    assert not lookalikes.sign_face(view, box, geom)
    assert not lookalikes.amber_lamp(view, box, geom)
  rng = np.random.default_rng(5)
  view = _view((rng.integers(0, 255, (H, W), np.uint8), rng.integers(0, 255, (H // 2, W), np.uint8)), "near")
  for x, y, w, h in rng.uniform((-20, -20, 0, 0), (W, H, 200, 60), (300, 4)):
    lookalikes.sign_face(view, (x, y, x + w, y + h), _geom("near"))
    lookalikes.amber_lamp(view, (x, y, x + w, y + h), _geom("near"))


# -------------------------------------------------------------------- pipeline
def _drive(picture, seconds=3., v=8., cls=L.RED, h=22, box=None, pipe=None, start=50., before=None):
  """Published states at 10 Hz while the classifier always says `cls`."""
  pipe = pipe or pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(cls), prob=.95))
  odo = tracker.EgoOdometry()
  pipe.ego = tracker.EgoFrame(odo=odo, focal_px=FOCAL, foe_x=W / 2, foe_y=HORIZON, image_w=W, image_h=H)
  box = box or _box(h)
  if not pipe.tracker.tracks:
    pipe.tracker.tracks = [tracker.Track(track_id=7, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=box, view="far", focal_px=FOCAL)]
  track = pipe.tracker.tracks[0]
  y, uv = _paint(**picture)
  data = np.concatenate((y.ravel(), uv.ravel()))
  states = []
  for i in range(round(seconds * 10)):
    now = start + .1 * i
    odo.update(now, v, 0.)
    track.anchor_box, track.box, track.anchor_s, track.anchor_psi, track.last_frame = box, box, odo.s, odo.psi, pipe.frame_idx
    pipe.preprocess.capture_nv12(data, W, H, W, W * H, _geom("far"))
    pipe.capture_luma(y, W)
    pipe._relocalize = lambda *a, **k: setattr(pipe, "_verified_ids", {t.track_id for t in pipe.tracker.tracks})
    out = pipe.infer("far", _geom("far"), image_width=W, now=now, detect=False, v_ego_kph=(v or 0.) * 3.6, observe=True)
    states.append(int(out.state))
  return states, track, pipe


@pytest.mark.parametrize("sign", [lit_sign, dark_sign])
def test_pipeline_never_publishes_a_sign(sign):
  states, track, pipe = _drive(sign(16.))
  assert set(states) == {int(S.none)} and not pipe.last_red_likely
  assert {c for _, c, _ in track.votes} == {int(L.OFF)} and track.red_confirmed_s is None
  assert pipe.probe.lookalikes == {7: int(L.RED)}


def test_pipeline_reads_an_amber_light_as_yellow():
  states, track, pipe = _drive(amber_lamp(7.))
  assert int(S.red) not in states and not pipe.last_red_likely
  assert {c for _, c, _ in track.votes} == {int(L.YELLOW)}


@pytest.mark.parametrize("cls", [L.RED_LEFT, L.RED_YELLOW])
def test_only_a_lone_red_can_turn_yellow(cls):
  _, track, _ = _drive(amber_lamp(7.), seconds=1., cls=cls)
  assert {c for _, c, _ in track.votes} == {int(cls)}


@pytest.mark.parametrize("v", [8., 25.])
def test_pipeline_keeps_a_real_red(v):
  states, track, pipe = _drive(red_lamp(7.), v=v)
  assert states[2:] == [int(S.red)] * 28 and not pipe.probe.lookalikes
  assert {c for _, c, _ in track.votes} == {int(L.RED)}


@pytest.mark.parametrize("v", [0., 5., None])
def test_nothing_is_lifted_when_slow_or_unknown(v):
  states, _, pipe = _drive(lit_sign(16.), seconds=1., v=v)
  assert states[-1] == int(S.red) and not pipe.probe.lookalikes


@pytest.mark.parametrize("picture", [lit_sign(16.), amber_lamp(7.)])
def test_a_red_that_is_on_is_never_lifted(picture):
  """Another light's green could take its place at once."""
  _, _, pipe = _drive(red_lamp(7.), seconds=1.)
  states, track, _ = _drive(picture, seconds=2., pipe=pipe, start=51.)
  assert set(states) == {int(S.red)} and not pipe.probe.lookalikes
  assert {c for _, c, _ in track.votes} == {int(L.RED)}


def test_a_sign_is_forgotten_once_the_picture_shows_something_else():
  _, track, pipe = _drive(lit_sign(16.), seconds=.5)
  assert track.sign_s is not None
  _drive(red_lamp(7.), seconds=.1, pipe=pipe, start=50.5)
  assert track.sign_s is None


def test_half_a_second_without_the_sign_is_no_red():
  """12-30 14:35:27: one of eleven photos of a "50" sign misses it."""
  pipe, states = None, []
  for i in range(20):
    more, _, pipe = _drive(red_lamp(7.) if 6 <= i <= 11 else lit_sign(16.), seconds=.1, pipe=pipe, start=50. + .1 * i)
    states += more
    assert not pipe.last_red_likely
  assert set(states) == {int(S.none)}


def test_one_look_at_a_sign_does_not_hold_back_a_likely_red():
  _, _, pipe = _drive(lit_sign(16.), seconds=.1)
  _drive(red_lamp(7.), seconds=.1, pipe=pipe, start=50.1)
  assert pipe.last_red_likely


@pytest.mark.parametrize("looks,first_red", [(1, 2), (2, 3), (4, 6), (8, 7), (20, 7)])
def test_a_red_lamp_after_a_sign_is_taken_up_within_a_second(looks, first_red):
  """10-26 20:22 and 11-15 19:10: the box of a sign moved to the signal beside it."""
  _, _, pipe = _drive(lit_sign(16.), seconds=.1 * looks)
  states, track, _ = _drive(red_lamp(7.), seconds=1., pipe=pipe, start=50. + .1 * looks)
  assert states == [int(S.none)] * first_red + [int(S.red)] * (10 - first_red)
  assert not track.sign_times    # never lifts the red that is on


def test_a_picture_is_requested_for_a_recognised_sign():
  _, track, pipe = _drive(lit_sign(16.), seconds=.3)
  pipe.probe.detect = True    # a full picture was converted
  history = observations.History()
  row = history.observe(pipe.probe, frame_id=1, tracks=[track], geom=_geom("far"), selected=7, state=0, strict=True,
                        exposure=50.2, skipped=0, dropped=0)
  vote, = row["votes"]
  assert (vote["cls"], vote["read_as"], vote["request"]) == (int(L.OFF), int(L.RED), "first")
  assert history.wants_image(row, 50.2)


def test_a_sign_is_remembered_while_it_leaves_the_view():
  sign = lit_sign(16.)
  _, track, pipe = _drive(sign, seconds=.5)
  top = _geom("far").y0
  gone = CX - 13., top - 8., CX + 40., top + 14.
  states, track, _ = _drive(sign, seconds=1.4, box=gone, pipe=pipe, start=50.5)
  assert set(states) == {int(S.none)}
  # An unknown light at the edge of the view is still a red.
  _, track, pipe = _drive(sign, seconds=1., box=gone)
  assert {c for _, c, _ in track.votes} == {int(L.RED)}


class Scores:
  """Stands in for the picture network."""
  def __init__(self, *scores):
    self.scores, self.calls = list(scores), 0

  def looks(self, view, boxes, geom):
    self.calls += 1
    return [self.scores.pop(0) if len(self.scores) > 1 else self.scores[0]] * len(boxes)


def _pipe(*scores, cls=L.RED):
  return pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(cls), prob=.95), board_net=Scores(*scores))


@pytest.mark.parametrize("score,red", [(-3., True), (.9, True), (1.1, False), (5., False), (None, True)])
@pytest.mark.parametrize("cls", [L.RED, L.RED_LEFT])
def test_the_picture_network_keeps_a_red_from_starting(cls, score, red):
  states, track, pipe = _drive(red_lamp(7.), v=9., cls=cls, pipe=_pipe(score, cls=cls))
  assert (states[2] != int(S.none)) == red and (set(states[2:]) == {int(S.none)}) != red
  assert not pipe.last_red_likely and {c for _, c, _ in track.votes} == {int(cls)}


@pytest.mark.parametrize("v,scores,first", [(20., (3.9, -1.4, 3.), None), (20., (3.9, -1.4, -4.), 2), (20., (.4,), None), (20., (2., -2.5, -1.), 2),
                                            (20., (-1.,), 2), (20., (-1., 1.6, 1.6), None), (20., (-.14, 3., -2.7), 2), (20., (-1., -1., None), 2), (20., (-1., .5, None), 5),
                                            (13., (3.9, -1.4, 3.), 2), (13., (.4,), 2), (13., (-1., -1., 2.5), 2)])
def test_a_fast_car_waits_until_the_pictures_speak_for_a_signal(v, scores, first):
  """12-29 21:48:38: one picture of the truck looked like a signal. A third is taken at once. In a town such a red counts at once."""
  states = _drive(red_lamp(7.), v=v, seconds=1.5, pipe=_pipe(*scores))[0]
  assert (states.index(int(S.red)) if int(S.red) in states else None) == first


@pytest.mark.parametrize("truck_s", [99., .15])
def test_a_truck_lamp_does_not_hide_the_signal_behind_it(truck_s):
  """Neither when the red starts nor later, whether its own light stays red or goes out."""
  now, lights = 50., [tracker.Track(track_id=i, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=box, view="far", focal_px=FOCAL)
                      for i, box in ((1, _box(22)), (2, (CX - 9., HORIZON - 71., CX + 9., HORIZON - 64.5)))]
  pipe = _pipe(-4.)
  pipe._relocalize = lambda *a, **k: setattr(pipe, "_verified_ids", {1, 2})
  pipe.board_net.looks = lambda view, boxes, geom: [5. if box[3] - box[1] > 10. else -4. for box in boxes]
  pipe.tracker.tracks, odo, (y, uv) = lights, tracker.EgoOdometry(), _paint(**red_lamp(7.))
  pipe.ego = tracker.EgoFrame(odo=odo, focal_px=FOCAL, foe_x=W / 2, foe_y=HORIZON, image_w=W, image_h=H)
  data = np.concatenate((y.ravel(), uv.ravel()))
  followed, classify = [], pipe.classifier.classify

  def out_after_a_while(crops_input):
    logits = classify(crops_input)
    if now > 50. + truck_s:
      logits[[track.track_id for track in pipe._classify_order()].index(1)] = [0.] * 7 + [9.]
    return logits
  pipe.classifier.classify = out_after_a_while
  for i in range(40):
    now = 50. + .1 * i
    odo.update(now, 20., 0.)
    for track in lights:
      track.anchor_box, track.anchor_s, track.anchor_psi, track.last_frame = track.box, odo.s, odo.psi, pipe.frame_idx
    pipe.preprocess.capture_nv12(data, W, H, W, W * H, _geom("far"))
    pipe.capture_luma(y, W)
    state = int(pipe.infer("far", _geom("far"), image_width=W, now=now, detect=False, v_ego_kph=72.).state)
    followed.append((state, pipe.last_track_id))
  assert followed[3:] == [(int(S.red), 2)] * 37 and lights[0].held
  assert lights[0].votes[-1][1] == int(L.RED if truck_s > 9. else L.OFF)


def test_the_picture_network_is_not_asked_when_slow():
  pipe = _pipe(5.)
  assert _drive(red_lamp(7.), v=5., seconds=1., pipe=pipe)[0][-1] == int(S.red) and pipe.board_net.calls == 0


@pytest.mark.parametrize("v,scores", [(9., (-3., -3., -3., 2.4)), (9., (-3., -3., -3., 5., 5., 5., .9)), (8., (-3., -3., -3., 5.))])
def test_doubts_do_not_end_a_red(v, scores):
  pipe = _pipe(*scores)
  states, track, _ = _drive(red_lamp(7.), v=v, pipe=pipe)
  assert states[2:] == [int(S.red)] * 28 and not track.held
  assert pipe.board_net.calls == 7 and not track.proven(52.9)   # it goes on looking: this red is no reason to brake early


@pytest.mark.parametrize("cls,before", [(L.RED, None), (L.RED_LEFT, None), (L.RED, L.YELLOW)])
def test_four_sure_looks_end_a_red(cls, before):
  """12-23 19:41, 12-29 21:48: the lamps of a truck, taken for a signal by the first pictures."""
  pipe = _pipe(-3., -3., 4., cls=before or cls)
  if before:
    assert _drive(red_lamp(7.), v=9., seconds=.7, pipe=pipe, start=49.3)[0][-1] == int(S.yellow)
    pipe.classifier.cls, pipe.board_net = int(cls), Scores(-3., -3., 4.)
  states, track, _ = _drive(red_lamp(7.), v=9., seconds=6., pipe=pipe)
  red = [state in (int(S.red), int(S.redLeft)) for state in states]
  end = red.index(True) + red[red.index(True):].index(False)
  assert 20 <= end <= 27 and not any(red[end:]) and states[-1] == int(S.none) and track.held and not pipe.last_red_likely


@pytest.mark.parametrize("v,scores,end", [(20., (None, None, None, 4.), 5), (13., (None, None, None, 4.), 14), (20., (-3., -3., 4.), 21),
                                          (20., (None, None, None, 4., .9, 4., 4., .9), None), (20., (-3., -3., 4., 4., -4.), None),
                                          (20., (None, None, None, -.4, 1.2, 2.6, -3.2), None)])
def test_a_fast_car_drops_a_red_once_the_pictures_surely_speak_against_it(v, scores, end):
  """The last one is the signal of K5 10-24 18:43:07 in the rain."""
  states = _drive(red_lamp(7.), v=v, seconds=2.6, pipe=_pipe(*scores))[0]
  assert states[2:end] == [int(S.red)] * len(states[2:end]) and states[-1] == int(S.none if end else S.red)


def _lamp(i):
  return tracker.Track(track_id=i, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=_box(22), view="far", focal_px=FOCAL)


@pytest.mark.parametrize("first,end", [((None, None, None), 7), ((-3., -3.), 21)])
def test_the_lamps_of_a_truck_do_not_hand_on_a_red(first, end):
  """K5 12-25 18:50:16: fifteen lamps, each followed for .1 to 1 s, kept one red for 10 s. One that looked like a signal keeps it for 2 s."""
  pipe = _pipe(*first, 4.)
  states = []
  for i in range(7):
    pipe.tracker.tracks = [_lamp(10 + i)]
    states += _drive(red_lamp(7.), v=25., seconds=.4, pipe=pipe, start=50. + .4 * i)[0]
  assert states[2:end] == [int(S.red)] * (end - 2) and set(states[end:]) == {int(S.none)}


def test_a_light_that_never_gave_the_red_does_not_end_it():
  """PAL 12-14 13:39:28: the scores of a candidate ended the red of the light beside it."""
  pipe = _drive(red_lamp(7.), v=20., seconds=1., pipe=_pipe(-4.))[2]
  other = _lamp(8)
  other.looks.extend((50.5 + .1 * i, 4.) for i in range(4))
  pipe.tracker.tracks.append(other)
  pipe.last_track_id, machine = 8, pipe.machine
  assert _drive(red_lamp(7.), v=20., seconds=.1, pipe=pipe, start=51.)[0] == [int(S.red)] and pipe.machine is machine


def test_time_alone_does_not_end_a_red():
  light = _lamp(7)
  light.looks.extend([(50., -4.), (51., 3.), (51.5, 3.)])
  assert not any(tracker.no_signal([light], now) for now in (51.5, 51.9, 52.1, 52.4))
  light.looks.append((52.1, 3.))
  assert not tracker.no_signal([light], 52.1) and not tracker.no_signal([], 52.1)
  light.looks.append((52.6, 3.))
  assert tracker.no_signal([light], 52.6)


def test_two_lights_looked_at_in_the_same_frame():
  truck, light = _lamp(1), _lamp(2)
  truck.looks.extend((50. + .1 * i, 3.5) for i in range(4))
  light.looks.append((50.3, 2.9))
  assert not tracker.no_signal([truck, light], 50.3) and not tracker.no_signal([light, truck], 50.3)


@pytest.mark.parametrize("signal,ends,ends_later", [((2.9,), False, True), ((2.9, 2.9), True, True), ((1.5, -2.), False, False), ((-.1,), False, False)])
def test_the_light_in_view_must_show_by_itself_that_it_is_none(signal, ends, ends_later):
  """The lamps of a truck gave the red first, then the signal behind it: one bad picture of the signal must not end the red."""
  truck, light = _lamp(1), _lamp(2)
  truck.looks.extend([(50., 3.5), (50.5, 3.4)])
  light.looks.extend((51. + .1 * i, score) for i, score in enumerate(signal))
  assert tracker.no_signal([truck, light], 51.2) == ends
  truck.looks.append((51.2, 3.5))   # a third picture of the truck decides, unless the light behind it looks like a signal
  assert tracker.no_signal([truck, light], 51.2) == ends_later


def test_a_weak_red_beside_the_truck_goes_on():
  """The strict rules are for a red out of nothing: a signal read with .5 to .6 counts right after the lamps of the truck."""
  pipe, now, state = _pipe(-3., -3., 4.), 50., S.none
  while state != S.none or now < 50.5:
    state, now = _drive(red_lamp(7.), v=20., seconds=.1, pipe=pipe, start=now)[0][0], now + .1
  assert now < 52.5 and not pipe.red_vote_onset_strict


def test_a_signal_is_taken_up_after_the_red_of_a_truck_ended():
  pipe = _pipe(-3., -3., 4.)
  assert _drive(red_lamp(7.), v=9., pipe=pipe)[0][-1] == int(S.none)
  pipe.board_net, pipe.tracker.tracks = Scores(-4.), []
  assert _drive(red_lamp(7.), v=9., seconds=1., pipe=pipe, start=53.)[0].index(int(S.red)) == 2


@pytest.mark.parametrize("scores,first", [((9., -3.), 2), ((-3., 9., -3.), 2), ((-1., 9., 9.), 2), ((4., 4., -3.), 11)])
def test_a_red_is_taken_up_soon_after_wrong_scores(scores, first):
  """One wrong look decides nothing; after two at the very start the red comes 1.1 s after the first vote."""
  assert _drive(red_lamp(7.), v=9., pipe=_pipe(*scores))[0].index(int(S.red)) == first


@pytest.mark.parametrize("scores,red", [((2.4,), True), ((5., .9), True), ((5.,), False)])
def test_a_red_after_its_yellow_counts_unless_the_network_is_sure(scores, red):
  _, _, pipe = _drive(red_lamp(7.), v=9., seconds=1., pipe=_pipe(*scores, cls=L.YELLOW))
  assert pipe.machine.state == S.yellow
  pipe.classifier.cls = int(L.RED)
  assert (int(S.red) in _drive(red_lamp(7.), v=9., seconds=1., pipe=pipe, start=51.)[0]) == red


def test_doubtful_pictures_do_not_end_the_red_after_a_yellow_at_speed():
  """K5 12-26 15:26:38: a signal among many signs, scores .4, 1.4, 2.4."""
  _, _, pipe = _drive(red_lamp(7.), v=20., seconds=1., pipe=_pipe(.4, 1.4, 2.4, cls=L.YELLOW))
  assert pipe.machine.state == S.yellow
  pipe.classifier.cls, pipe.board_net = int(L.RED), Scores(.4, 1.4, 2.4)
  states = _drive(red_lamp(7.), v=20., seconds=2.5, pipe=pipe, start=51.)[0]
  assert set(states[states.index(int(S.red)):]) == {int(S.red)}


def test_the_yellow_of_one_light_says_nothing_about_another():
  _, track, pipe = _drive(red_lamp(7.), v=9., seconds=1., pipe=_pipe(5., cls=L.YELLOW))
  assert pipe.machine.state == S.yellow and track.was_yellow
  pipe.classifier.cls, pipe.tracker.tracks = int(L.RED), []
  assert int(S.red) not in _drive(red_lamp(7.), v=9., seconds=1., pipe=pipe, start=51.)[0]


def test_the_picture_network_holds_nothing_back_below_30_kph():
  """12-23 10:25:28 (clock of the car), 26 km/h: the red lamp was seen double, the network took it for something else."""
  pipe = _pipe(5.)
  assert set(_drive(red_lamp(7.), v=9., seconds=1., pipe=pipe)[0]) == {int(S.none)}
  assert _drive(red_lamp(7.), v=8., seconds=1., pipe=pipe, start=51.)[0][0] == int(S.red)


def test_the_picture_network_looks_at_few_lights_at_a_time():
  """Two looks at once, then one in half a second, the light we follow first. While the state is red only that one."""
  class Net(Scores):
    def looks(self, view, boxes, geom):
      self.calls += len(boxes[:2])
      asked.append(len(boxes))
      return ([5.] * len(boxes))[:2] + [None] * (len(boxes) - 2)
  asked, now = [], 50.
  pipe = pipeline.FramePipeline(None, None, classifier=object(), board_net=Net())
  tracks = pipe.tracker.tracks = [tracker.Track(track_id=i, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=_box(22), view="far",
                                                focal_px=FOCAL) for i in range(4)]
  pipe._look_for_lookalikes, pipe.last_track_id = True, 2
  for i in range(20):
    now = 50. + .1 * i
    for track in tracks:
      track.votes.append((now, int(L.RED), .95))
    pipe._score_reds([(track.track_id, track.box) for track in tracks], None, now)
    assert tracks[2].other(now) == (i > 0) and (i < 4 or all(track.other(now) for track in tracks))   # the third vote starts a red
  assert pipe.board_net.calls <= 20 and all(len(track.looks) >= 4 for track in tracks)
  pipe._look_for_lookalikes, calls = False, pipe.board_net.calls
  for i in range(10):
    pipe._score_reds([(track.track_id, track.box) for track in tracks], None, now + .5 + .1 * i)
  assert pipe.board_net.calls == calls + 2 and tracks[2].looks[-1][0] > now + .9 > tracks[1].looks[-1][0]


def test_a_picture_network_that_breaks_down_changes_nothing():
  pipe = pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(L.RED), prob=.95), board_net=object())
  assert _drive(red_lamp(7.), pipe=pipe)[0][2:] == [int(S.red)] * 28 and pipe.board_net is None


# -------------------------------------------------------------- proven signals
def _approach(pipe, height=4.4, start=90., v=15., seconds=3., gap=0., follow=False, wobble=0.):
  """A light `height` m above the camera, `start` m ahead; follow = it drives ahead of us."""
  pipe._relocalize = lambda *a, **k: setattr(pipe, "_verified_ids", {7})
  odo, y_uv = tracker.EgoOdometry(), _paint(**red_lamp(7.))
  pipe.ego = tracker.EgoFrame(odo=odo, focal_px=FOCAL, foe_x=W / 2, foe_y=HORIZON, image_w=W, image_h=H)
  data = np.concatenate((y_uv[0].ravel(), y_uv[1].ravel()))
  track = tracker.Track(track_id=7, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=_box(22), view="far", focal_px=FOCAL)
  pipe.tracker.tracks, proven = [track], []
  for i in range(round(seconds * 10)):
    now = 50. + .1 * i
    odo.update(now, v, 0.)
    cy = HORIZON - FOCAL * height / (start - (0. if follow else odo.s)) + wobble * (-1) ** i
    track.anchor_box = track.box = (CX - 30., cy - 11., CX + 30., cy + 11.)
    track.anchor_s, track.anchor_psi, track.last_frame = odo.s, odo.psi, pipe.frame_idx
    pipe.preprocess.capture_nv12(data, W, H, W, W * H, _geom("far"))
    pipe.capture_luma(y_uv[0], W)
    pipe.infer("far", _geom("far"), image_width=W, now=now, detect=False, v_ego_kph=v * 3.6, observe=True)
    proven.append(track.proven(now))
  return proven, track


@pytest.mark.parametrize("height", [3.2, 4.4, 6.])
@pytest.mark.parametrize("wobble", [0., 1.5])
def test_a_standing_signal_is_proven_within_two_seconds(height, wobble):
  proven, _ = _approach(_pipe(-4.), height, wobble=wobble)
  assert proven.index(True) <= 20 and proven[24]    # at 6 m it leaves the far view after that


@pytest.mark.parametrize("case", [dict(follow=True), dict(follow=True, wobble=1.5), dict(height=1.2), dict(height=14.), dict(v=3.)])
def test_lamps_that_do_not_come_closer_as_a_signal_are_not_proven(case):
  assert not any(_approach(_pipe(-4.), **case)[0])


@pytest.mark.parametrize("score", [-2.5, .5, 3., None])
def test_without_the_picture_of_a_signal_nothing_is_proven(score):
  proven, track = _approach(_pipe(score))
  assert track.standing(52.9) and not any(proven)


def test_without_the_network_nothing_is_proven():
  assert not any(_approach(pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=int(L.RED), prob=.95)))[0])


@pytest.mark.parametrize("inverse,standing", [([50., 49.2, 47.8, 47., 46.], True), ([10., 50., 12., 48., 6.], False)])
def test_scattered_votes_are_no_approach(inverse, standing):
  track = tracker.Track(track_id=1, first_frame=0, last_frame=0, cls=int(L.RED), score=.9, box=_box(22), view="far", focal_px=FOCAL)
  track.climb.extend((k * .25, k * 4., y) for k, y in enumerate(inverse))
  assert track.standing(1.) is standing


def test_a_proof_ends_with_the_looks():
  _, track = _approach(_pipe(-4.))
  assert track.proven(53.) and not track.proven(55.)


def test_real_yellow_with_doubtful_misread_red_still_confirms_its_following_red():
  # Opus B1 regression: one amber look misread as red during yellow with a doubtful
  # board_net score (0.4) sets held=True temporarily, but confirming yellow must still
  # mark was_yellow=True so the following real red is never deadlocked.
  pipe = _pipe(.4)
  seq = [L.GREEN] * 12 + [L.YELLOW, L.RED] + [L.YELLOW] * 9 + [L.RED] * 10
  states = []
  for i, cls in enumerate(seq):
    pipe.classifier.cls = int(cls)
    st, track, _ = _drive(red_lamp(7.), v=20., seconds=.1, pipe=pipe, start=50. + .1 * i)
    states.append(st[0])
  assert track.was_yellow is True
  assert int(S.red) in states[23:]
