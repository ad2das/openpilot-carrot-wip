"""Two equal red lamps on a warning gantry are not a signal (route 58b, 12-23 19:12).

Lamps are drawn into a full NV12 frame, so both views and the real conversion are used.
"""
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import backends, beacons, crops, pipeline, tracker

W, H, FOCAL, HORIZON = 1928, 1208, 2648.0, 600.0
RED, YELLOW, GREEN = int(tracker.LampClass.RED), int(tracker.LampClass.YELLOW), int(tracker.LampClass.GREEN)
# Y, U, V of lamps as the road camera shows them at night
RED_LAMP, YELLOW_LAMP, GREEN_LAMP = (105, 105, 215), (170, 60, 165), (150, 135, 60)
CX, CY = 964, 540


def _frame(lamps, night=20, softness=.8, glow=None):
  """lamps: (cx, cy, radius, colour). Returns (y, uv). Only the part around the lamps is drawn."""
  y0, x0 = CY - 80, CX - 120
  yy, xx = np.mgrid[y0:y0 + 160, x0:x0 + 320].astype(np.float32)
  planes = np.full((3, 160, 320), 128., np.float32)
  planes[0] = night
  if glow is not None:
    planes[0] += glow * (xx - CX + 100) / 200
    planes[2] += 60.
  for cx, cy, radius, colour in lamps:
    a = 1. / (1. + np.exp((np.hypot(xx - cx, yy - cy) - radius) / softness))
    planes += a * (np.array(colour, np.float32)[:, None, None] - planes)
  y = np.full((H, W), night, np.uint8)
  uv = np.full((H // 2, W), 128, np.uint8)
  y[y0:y0 + 160, x0:x0 + 320] = np.clip(planes[0], 0, 255)
  for k in (0, 1):
    uv[y0 // 2:y0 // 2 + 80, x0 + k:x0 + 320:2] = planes[k + 1].reshape(80, 2, 160, 2).mean(axis=(1, 3))
  return y, uv


def _geom(view):
  return pipeline.FramePipeline.geometry(view, HORIZON, W, H, FOCAL)


def _view(frame, view):
  pre = crops.FramePreprocessor()
  pre.capture_nv12(np.concatenate((frame[0].ravel(), frame[1].ravel())), W, H, W, W * H, _geom(view))
  return pre


def _box(h, cx=CX, cy=CY):
  """The box the detector draws: a housing of 2.4 heights starting at the left lamp."""
  return cx - .6 * h, cy - .5 * h, cx + 1.8 * h, cy + .5 * h


def _look(lamps, h, view="far", **kwargs):
  frame = _frame(lamps, **kwargs)
  return beacons.twin_lamps(frame[0], _view(frame, view), _box(h), _geom(view))


def _pair(h, spacing=.62, radius=.28, **second):
  r = max(1.6, radius * h)
  return [(CX, CY, r, RED_LAMP), (CX + spacing * h, CY + second.get("drop", 0.) * h, r * second.get("scale", 1.), second.get("colour", RED_LAMP))]


@pytest.mark.parametrize("view", ["far", "near"])
@pytest.mark.parametrize("h", [11, 14, 18, 24, 36])
def test_gantry_pair_is_recognised_from_the_first_look(h, view):
  assert _look(_pair(h), h, view)
  assert _look(_pair(h, spacing=1.1), h, view)


@pytest.mark.parametrize("view", ["far", "near"])
@pytest.mark.parametrize("h", [8, 11, 14, 18, 24, 36, 48])
def test_signals_are_kept(h, view):
  r = max(1.6, .3 * h)
  one = (CX, CY, r, RED_LAMP)
  assert not _look([one], h, view)
  # red with a green arrow, or with the yellow lamp of the same head
  assert not _look([one, (CX + 1.3 * h, CY, r, GREEN_LAMP)], h, view)
  assert not _look([one, (CX + .7 * h, CY, r, YELLOW_LAMP)], h, view)
  # the red lamp of the next head is a whole housing further on
  assert not _look([one, (CX + 2.6 * h, CY, r, RED_LAMP)], h, view)
  # two heads behind each other: one lower or smaller
  assert not _look(_pair(h, drop=.25), h, view)
  assert not _look(_pair(h, spacing=.8, scale=.55), h, view)


@pytest.mark.parametrize("view", ["far", "near"])
@pytest.mark.parametrize("h,spacing", [(11, .8), (14, .62), (18, .62), (24, .62), (24, 1.1), (36, .8)])
def test_colour_decides_when_the_shape_matches(h, spacing, view):
  """Same brightness, size and height as the gantry. Seen with a left arrow on 12-03 18:27 and 12-11 17:38."""
  ly = RED_LAMP[0]
  assert _look(_pair(h, spacing=spacing), h, view)
  assert not _look(_pair(h, spacing=spacing, colour=(ly, 135, 60)), h, view)
  assert not _look(_pair(h, spacing=spacing, colour=(ly, 60, 160)), h, view)
  assert not _look(_pair(h, spacing=spacing, colour=(ly, 175, 215)), h, view)


@pytest.mark.parametrize("view", ["far", "near"])
def test_dark_amber_beside_red_is_kept(view):
  """Real heads on 10-25 14:28 had an amber lamp at .66 of green to red, close to a washed-out red."""
  h, amber, washed = 24, (105, 90, 175), (125, 113, 185)
  for colour in (amber, washed):     # both lamps the same: the colour itself is accepted
    assert _look([(CX, CY, 7., colour), (CX + .8 * h, CY, 7., colour)], h, view)
  assert not _look([(CX, CY, 7., RED_LAMP), (CX + .8 * h, CY, 7., amber)], h, view)
  assert not _look([(CX, CY, 7., YELLOW_LAMP), (CX + .8 * h, CY, 7., YELLOW_LAMP)], h, view)


@pytest.mark.parametrize("view", ["far", "near"])
def test_black_pixels_do_not_break_the_frame(view):
  """Lit luma without colour, and lit odd rows and columns that the near view skips."""
  frame = _frame(_pair(16), night=0)
  frame[1][:] = 128
  assert not beacons.twin_lamps(frame[0], _view(frame, view), _box(16), _geom(view))
  frame[0][::2] = frame[0][:, ::2] = 0
  beacons.twin_lamps(frame[0], _view(frame, view), _box(16), _geom(view))
  view_, geom = _view((np.zeros_like(frame[0]), frame[1]), view), _geom(view)
  assert not beacons.twin_lamps(_frame(_pair(16))[0], view_, _box(16), geom)


def test_led_pattern_of_one_lamp_is_kept():
  h = 24
  for dark in (3, 5):
    frame = _frame([(CX, CY, 8., RED_LAMP)], softness=.4)
    frame[0][:, CX - dark // 2:CX + dark // 2 + 1] = 20   # two bright halves, but as high as they are wide
    assert not beacons.twin_lamps(frame[0], _view(frame, "far"), _box(h), _geom("far"))
  bars = _frame(_pair(h))
  bars[0][:] = 20
  bars[0][CY - 8:CY + 9, CX - 2:CX + 2] = bars[0][CY - 8:CY + 9, CX + 8:CX + 12] = 105
  assert not beacons.twin_lamps(bars[0], _view(bars, "far"), _box(h), _geom("far"))


def test_light_bar_and_wide_lamps_are_kept():
  h = 24
  bar = _frame(_pair(h))
  bar[0][:] = 20
  bar[0][CY - 4:CY + 5, CX - 6:CX + 21] = 100
  bar[0][CY - 4:CY + 5, CX - 6:CX] = bar[0][CY - 4:CY + 5, CX + 15:CX + 21] = 104
  assert not beacons.twin_lamps(bar[0], _view(bar, "far"), _box(h), _geom("far"))
  assert not _look(_pair(h, spacing=1.5, radius=.2), h)


def test_day_glare_and_text_are_not_judged():
  bright = [(x, y, r, (170, 105, 215)) for x, y, r, _ in _pair(16)]
  assert _look(bright, 16, night=50)
  assert not _look(bright, 16, night=75)
  faint = [(x, y, r, (70, 115, 180)) for x, y, r, _ in _pair(16)]
  assert _look(faint, 16)
  assert not _look(faint, 16, night=45)     # red haze around a close lamp
  assert not _look([], 16, glow=25.)
  assert not _look([(CX + i * 10, CY, 4., RED_LAMP) for i in range(5)], 16)
  # a speed sign or a plaque further away on the same gantry does not matter
  sign = CX + 3.2 * 16, CY, 9., (200, 128, 128)
  assert _look(_pair(16) + [sign], 16)


def test_boxes_outside_or_broken_are_ignored():
  frame = _frame(_pair(16))
  view, geom = _view(frame, "far"), _geom("far")
  for box in ((float("nan"),) * 4, (-5., CY - 8., 20., CY + 8.), (W - 20., CY - 8., W + 20., CY + 8.), (CX, -9., CX + 40., 7.),
              (CX, CY, CX, CY), (CX, CY, CX + 300., CY + 120.), (CX + 60., CY - 8., CX - 60., CY + 8.), (CX + 9., CY - 8., CX + 9., CY + 8.)):
    assert not beacons.twin_lamps(frame[0], view, box, geom)
  rng = np.random.default_rng(3)
  noise = rng.integers(0, 60, (H, W), np.uint8), rng.integers(0, 255, (H // 2, W), np.uint8)
  view = _view(noise, "near")
  for x, y, w, h in rng.uniform((-20, -20, 0, 0), (W, H, 200, 60), (400, 4)):
    beacons.twin_lamps(noise[0], view, (x, y, x + w, y + h), _geom("near"))


def test_the_pair_has_to_be_inside_the_box():
  """A brighter pair above or beside a signal must not be taken for that signal."""
  h = 24
  signal = CX, CY, 6., (58, 118, 160)
  for dx, dy in ((0, -22), (0, 22), (38, 0)):
    pair = [(CX + dx + i * 13, CY + dy, 5., RED_LAMP) for i in (0, 1)]
    frame = _frame([signal, *pair])
    view, geom = _view(frame, "far"), _geom("far")
    assert not beacons.twin_lamps(frame[0], view, _box(h), geom)
  pair = _frame(_pair(h))
  for dx, dy in ((5, 0), (-5, 0), (0, 5), (0, -5)):     # an inexact box around the pair is fine
    assert beacons.twin_lamps(pair[0], _view(pair, "far"), _box(h, CX + dx, CY + dy), _geom("far"))


def test_old_speed_or_yaw_is_not_used():
  odo = tracker.EgoOdometry()

  def straight(now):
    return odo.straight_at(now, 5., .05)

  assert not straight(0.)
  odo.update(1., 11., None)
  assert not straight(1.)
  odo.update(1.1, 11., .01)
  assert straight(1.1) and straight(1.5)
  for i in range(8):
    odo.update(1.2 + .1 * i, 11., None)     # livePose stopped: the odometry keeps the last yaw
  assert not straight(1.9)
  odo.update(1.9, None, .01)
  assert straight(1.9)
  odo.update(2.4, None, .01)     # carState stopped
  assert not straight(2.5)
  odo.update(2.6, 11., .06)
  assert not straight(2.6)


# ------------------------------------------------------------------ vote rules
def _track(votes, twins=()):
  t = tracker.Track(track_id=1, first_frame=0, last_frame=0, cls=0, score=1., box=(0., 0., 1., 1.), view="far", focal_px=1.)
  t.votes.extend(votes)
  t.twin_times.extend(twins)
  return t


def test_twin_looks_veto_red_and_yellow_only():
  now = 10.
  times = [now - .1 * i for i in range(8, -1, -1)]
  red = [(t, RED, .9) for t in times]
  assert _track(red).classifier_confirmed(now) == (RED, 1.)
  assert _track(red, times[::3]).classifier_confirmed(now) is None
  assert not _track(red, times[::3]).classifier_red_likely(now)
  assert _track([(t, YELLOW, .9) for t in times]).classifier_confirmed(now)[0] == YELLOW
  assert _track([(t, YELLOW, .9) for t in times], times[::3]).classifier_confirmed(now) is None
  green = [(t, GREEN, .9) for t in times]
  assert _track(green, times).classifier_confirmed(now) == _track(green).classifier_confirmed(now) == (GREEN, 1.)


def test_one_wrong_look_costs_a_new_red_a_single_vote():
  votes, confirmed = [], {False: None, True: None}
  for i in range(8):
    now = 1. + .1 * i
    votes.append((now, RED, .9))
    for wrong in confirmed:
      if confirmed[wrong] is None and _track(votes, [1.] if wrong else ()).classifier_confirmed(now, onset_strict=True):
        confirmed[wrong] = now
  assert confirmed[False] == pytest.approx(1.2)
  assert confirmed[True] == pytest.approx(1.3)


def test_looks_are_forgotten_soon():
  now = 10.
  times = [now - .1 * i for i in range(8, -1, -1)]
  red = [(t, RED, .9) for t in times]
  assert _track(red, times[:7]).twin(now)
  assert not _track(red, times[:4]).twin(now)     # the pair was seen until 0.5 s ago, for 0.4 s
  assert not _track(red, times[:3]).twin(now)
  assert _track(red[-2:], times[-1:]).twin(now) and not _track(red[-2:], times[-1:]).twin(now, 2)
  assert not _track(red).twin(now) and not _track([]).twin(now)


# -------------------------------------------------------------------- pipeline
def _drive(lamps, seconds=3., v=11., yaw=0., before=0., behind=False):
  """Published states while the classifier always says red, at 10 Hz, on a fixed box."""
  h = 16
  pipe = pipeline.FramePipeline(None, None, classifier=backends.StubClassifier(cls=RED, prob=.95))
  odo = tracker.EgoOdometry()
  pipe.ego = tracker.EgoFrame(odo=odo, focal_px=FOCAL, foe_x=W / 2, foe_y=HORIZON, image_w=W, image_h=H)
  track = tracker.Track(track_id=7, first_frame=0, last_frame=0, cls=RED, score=.9, box=_box(h), view="far", focal_px=FOCAL)
  pipe.tracker.tracks = [track]
  far = CX + 40, CY - 20, CX + 54, CY - 14     # 150 m away
  if behind:
    pipe.tracker.tracks.append(tracker.Track(track_id=8, first_frame=0, last_frame=0, cls=RED, score=.9, box=far, view="far", focal_px=FOCAL))
  states = []
  frames = {False: _frame(lamps), True: _frame([(CX, CY, .3 * h, RED_LAMP)])}
  data = {k: np.concatenate((f[0].ravel(), f[1].ravel())) for k, f in frames.items()}
  for i in range(round((seconds + before) * 10)):
    now = 50. + .1 * i
    single = i < before * 10
    odo.update(now, v, yaw)
    # keep the box where the lamps are drawn: this checks the vote rules, not the tracking
    for t, box in zip(pipe.tracker.tracks, (_box(h), far), strict=False):
      t.anchor_box, t.box, t.anchor_s, t.anchor_psi, t.last_frame = box, box, odo.s, odo.psi, pipe.frame_idx
    pipe.preprocess.capture_nv12(data[single], W, H, W, W * H, _geom("far"))
    pipe.capture_luma(frames[single][0], W)
    pipe._relocalize = lambda *a, **k: setattr(pipe, "_verified_ids", {7, 8})
    out = pipe.infer("far", _geom("far"), image_width=W, now=now, detect=False, v_ego_kph=v * 3.6, observe=True)
    states.append(int(out.state))
  return states, track, pipe


ONE, TWO = [(CX, CY, 4.8, RED_LAMP)], _pair(16)


def test_pipeline_never_publishes_the_gantry():
  states, track, pipe = _drive(TWO)
  assert set(states) == {int(tracker.SignalState.none)}
  assert len(track.twin_times) == 30 and pipe.probe.twins == {7}
  assert not pipe.last_red_likely and track.red_confirmed_s is None


def test_pipeline_keeps_a_real_red():
  states, track, _ = _drive(ONE)
  assert not track.twin_times
  assert states[2:] == [int(tracker.SignalState.red)] * 28


@pytest.mark.parametrize("v,yaw", [(0., 0.), (5., 0.), (11., .06), (11., -.06), (11., None)])
def test_pipeline_does_not_judge_when_slow_or_turning(v, yaw):
  states, track, _ = _drive(TWO, seconds=1., v=v, yaw=yaw)
  assert not track.twin_times
  assert states[-1] == int(tracker.SignalState.red)


def test_pipeline_does_not_lift_a_red_or_look_again():
  states, track, _ = _drive(TWO, seconds=3.5, before=1.)
  assert states[2:] == [int(tracker.SignalState.red)] * 43
  assert not track.twin_times


@pytest.mark.parametrize("change", ["red", "slow", "turn", "luma"])
def test_looks_are_dropped_at_once(change):
  """Also on a frame without a vote, and for a new track that takes over an active red."""
  _, track, pipe = _drive(TWO, seconds=1.)
  assert track.twin(50.9)
  now = 51.
  if change == "red":
    pipe.machine.state, pipe.machine.last_lamp_time = tracker.SignalState.red, now
  elif change == "luma":
    pipe.luma = None
  pipe.ego.odo.update(now, 5. if change == "slow" else 11., .06 if change == "turn" else 0.)
  pipe._relocalize = lambda *a, **k: setattr(pipe, "_verified_ids", set())
  pipe.infer("far", _geom("far"), image_width=W, now=now, detect=False, v_ego_kph=40.)
  assert not track.twin_times


def test_gantry_does_not_hide_the_red_behind_it():
  states, _, _ = _drive(TWO, seconds=1., behind=True)
  assert states[-1] == int(tracker.SignalState.red)
