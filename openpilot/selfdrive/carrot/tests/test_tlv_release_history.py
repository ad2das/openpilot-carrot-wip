"""Verify held-red release against the real tracker and frame pipeline."""
import pytest

from openpilot.selfdrive.carrot.tlv import backends, decode, pipeline
from openpilot.selfdrive.carrot.tlv.tracker import LampClass, SignalState, Track

GREEN, GREEN_LEFT, LEFT = LampClass.GREEN, LampClass.GREEN_LEFT, LampClass.LEFT
GEOM = pipeline.FramePipeline.geometry("far", 600.0, 1928, 1208, 2648.0)


def green_run(now):
  return [(now - 0.15 * k, GREEN, 0.9) for k in (3, 2, 1, 0)]


def track_with_votes(votes, track_id=1):
  tr = Track(track_id=track_id, first_frame=0, last_frame=0, cls=GREEN, score=0.9,
             box=(940.0, 50.0, 990.0, 90.0), view="far", focal_px=2648.0)
  tr.votes.extend(votes)
  return tr


def _step(pipe, now, left=False):
  return pipe.infer("far", GEOM, image_width=1928, now=now, detect=False, left_intent=left)


def _release_pipe(now, votes, *, red_time=0.0, pending=None, left=False):
  pipe = pipeline.FramePipeline(None, decode.PlaceholderDecoder(), classifier=backends.StubClassifier(cls=0, prob=0.9))
  pipe.machine.state = SignalState.red
  pipe.machine.conf = 0.75
  pipe.machine.last_lamp_time = pipe._last_red_confirm_s = now
  tr = track_with_votes(votes)
  tr.red_confirmed_s = red_time
  tr.inherit_pending_since = pending
  pipe.tracker.tracks = [tr]
  return pipe, _step(pipe, now, left)


@pytest.mark.parametrize("red_time,pending", [(None, None), (79.99, None), (201.0, None), (185.0, 199.8)])
def test_release_requires_usable_red_on_the_same_track(red_time, pending):
  pipe, out = _release_pipe(200.0, green_run(200.0), red_time=red_time, pending=pending)
  assert not out.released and out.state == SignalState.red
  assert pipe.release_track_id == -1


def test_release_loses_red_history_at_window_end_even_if_green_run_is_intact():
  pipe, out = _release_pipe(200.0, green_run(200.0), red_time=80.0)
  assert out.released
  assert not _step(pipe, 200.01).released
  assert pipe.release_track_id == -1


def test_release_rechecks_reidentified_credit_while_sticky():
  pipe, out = _release_pipe(100.0, green_run(100.0), red_time=90.0, pending=99.9)
  assert not out.released
  tr = pipe.tracker.tracks[0]
  tr.inherit_pending_since = None
  assert _step(pipe, 100.05).released
  tr.red_confirmed_s = None
  assert not _step(pipe, 100.1).released


def test_other_track_with_a_complete_green_run_cannot_borrow_red():
  pipe, out = _release_pipe(100.0, green_run(100.0))
  assert out.released
  other = track_with_votes(green_run(100.1), track_id=2)
  pipe.tracker.tracks = [other]
  switched = _step(pipe, 100.1)
  assert switched.track_id == 2 and not switched.released


@pytest.mark.parametrize("classes,left,expected", [
  ([LEFT, LEFT, LEFT, GREEN], False, False),
  ([LEFT] * 4, False, False),
  ([GREEN, GREEN_LEFT, GREEN, GREEN_LEFT], False, True),
  ([GREEN] * 4, True, False),
  ([LEFT, GREEN_LEFT, LEFT, LEFT], True, True),
])
def test_entire_release_run_must_permit_the_movement(classes, left, expected):
  votes = [(t, c, p) for (t, _, p), c in zip(green_run(100.0), classes, strict=True)]
  pipe, out = _release_pipe(100.0, votes, left=left)
  assert out.released == expected
  if left and expected:
    pipe.tracker.tracks[0].votes.clear()
    assert not _step(pipe, 100.05).released


@pytest.mark.parametrize("cls", [LEFT, int(LampClass.YELLOW)])
def test_conflicting_colour_ends_sticky_release(cls):
  pipe, out = _release_pipe(100.0, green_run(100.0))
  assert out.released
  pipe.tracker.tracks[0].votes.append((100.05, cls, 0.95))
  assert not _step(pipe, 100.05).released


def test_track_cannot_initiate_release_from_an_old_run():
  _, out = _release_pipe(100.0, green_run(98.0))
  assert not out.released
  # Inside the 1.6 s window, but no fresh green at the decision point.
  _, out = _release_pipe(100.0, green_run(99.65))
  assert not out.released


@pytest.mark.parametrize("bad_time", [99.85, 99.84, 100.1, float("nan"), float("inf")])
def test_release_needs_four_distinct_ordered_observations(bad_time):
  votes = green_run(100.0)
  votes[-1] = (bad_time, GREEN, 0.9)
  _, out = _release_pipe(100.0, votes)
  assert not out.released


@pytest.mark.parametrize("bad_prob", [1.01, float("inf"), float("nan")])
def test_bad_probability_cannot_lift_the_hold(bad_prob):
  votes = green_run(100.0)
  votes[1] = (votes[1][0], GREEN, bad_prob)
  _, out = _release_pipe(100.0, votes)
  assert not out.released


@pytest.mark.parametrize("classes,state,straight,left", [
  ((GREEN, GREEN, GREEN_LEFT, GREEN_LEFT), SignalState.greenLeft, True, False),
  ((GREEN, GREEN, GREEN, GREEN_LEFT), SignalState.green, True, False),
  ((GREEN_LEFT,) * 4, SignalState.greenLeft, True, True),
  ((LEFT,) * 4, SignalState.left, False, True),
  ((GREEN_LEFT, LEFT, LEFT, GREEN_LEFT), SignalState.greenLeft, False, True),
  ((GREEN, GREEN, GREEN, LampClass.YELLOW), SignalState.green, False, False),
])
def test_normal_go_needs_the_confirmed_movement(classes, state, straight, left):
  votes = [(t, cls, .9) for t, cls in zip((99., 99.3, 99.7, 100.), classes, strict=True)]
  pipe, _ = _release_pipe(100., votes)
  pipe.last_state = state
  tr = pipe.tracker.tracks[0]
  assert pipe.current_go_evidence(tr, 100., False) is straight
  assert pipe.current_go_evidence(tr, 100., True) is left
  pipe.interrupt_release(100.)
  assert not pipe.current_go_evidence(tr, 100., left)


def test_normal_go_rechecks_the_oldest_vote_between_publications():
  pipe, _ = _release_pipe(100., [(t, GREEN, .9) for t in (98.45, 99., 99.5, 100.)])
  tr = pipe.tracker.tracks[0]
  pipe.last_state = SignalState.green
  assert pipe.current_go_evidence(tr, 100., False)
  assert not pipe.current_go_evidence(tr, 100.1, False)


def test_short_interruption_requires_four_new_greens_without_forgetting_red():
  pipe, out = _release_pipe(100.0, green_run(100.0), red_time=99.0)
  assert out.released
  tr = pipe.tracker.tracks[0]
  pipe.interrupt_release(100.01)
  assert not _step(pipe, 100.02).released
  assert tr.red_confirmed_s == 99.0
  # Mix pre- and post-pause votes across the normal green confirmation span.
  for i in range(1, 5):
    now = 100.0 + i * 0.08
    tr.votes.append((now, GREEN, 0.9))
    pipe._update_release(tr, now, False)
    assert pipe.last_released == (i == 4)


def test_normal_green_must_come_from_the_current_track_and_after_resume():
  pipe, _ = _release_pipe(100.0, green_run(100.0), red_time=99.0)
  tr = pipe.tracker.tracks[0]
  pipe.interrupt_release(100.01)
  for i in range(1, 5):
    now = 100.0 + i * 0.22
    tr.votes.append((now, GREEN, 0.9))
    out = _step(pipe, now)
    assert out.state == (SignalState.green if i == 4 else SignalState.red)
    assert pipe.confirmed_go_track_id == (tr.track_id if i == 4 else -1)
  other = track_with_votes([], track_id=2)
  other.red_confirmed_s = 99.
  pipe.tracker.tracks = [other]
  out = _step(pipe, 101.0)
  assert out.state == SignalState.green and out.track_id == 2
  assert pipe.confirmed_go_track_id == -1


# A pair of heads (12-29 22:13): the followed one was only 60-79 % sure of its green, the other one 92-97 %.
FAINT = [(99.55, GREEN, 0.65), (99.7, GREEN, 0.78), (99.85, GREEN, 0.79), (100.0, GREEN, 0.69)]
BESIDE = (1060.0, 50.0, 1110.0, 90.0)


def _pair(followed, other, *, other_red=99.4, box=BESIDE, left=False, kph=0.0):
  pipe, _ = _release_pipe(99.4, [], red_time=99.4)
  red = [(99.4, LampClass.RED, 0.9)]
  tr, head = track_with_votes(red + followed), track_with_votes(red + other, track_id=2)
  tr.red_confirmed_s, head.red_confirmed_s, head.box = 99.4, other_red, box
  pipe.tracker.tracks = [tr, head]
  return pipe, pipe.infer("far", GEOM, image_width=1928, now=100.0, detect=False, left_intent=left, v_ego_kph=kph)


def test_the_sure_head_vouches_for_the_faint_one_that_stays_the_followed_one():
  pipe, out = _pair(FAINT, green_run(100.0))
  assert out.released and out.track_id == pipe.release_track_id == 1
  assert out.state == SignalState.red  # only the hold ends, the colour still needs its own confirmation
  # The vote that allows a start now is the one of the sure head.
  assert pipe.release_votes(pipe.tracker.tracks[0], 100.0, False)[1] == (100.0, GREEN, 0.9)


@pytest.mark.parametrize("followed", [
  [(99.55, LampClass.RED, 0.9), *FAINT[1:]],     # still red within the run
  [*FAINT[:3], (100.0, LampClass.RED, 0.5)],
  [*FAINT[:3], (100.0, LampClass.OFF, 0.9)],
  [*FAINT[:3], (100.0, LEFT, 0.9)],              # an arrow is red for straight on
  [*FAINT[:3], (100.0, GREEN, 0.59)],            # hardly a green
  FAINT[1:],                                     # too few looks
  [(t - 0.35, c, p) for t, c, p in FAINT],       # no fresh look
  [(t - 0.05, c, p) for t, c, p in FAINT],       # not the look of the other head
])
def test_the_followed_head_must_be_green_itself(followed):
  _, out = _pair(followed, green_run(100.0))
  assert not out.released and out.track_id == 1


@pytest.mark.parametrize("kwargs", [
  {"other_red": None}, {"other_red": 99.0}, {"other_red": 99.8}, {"other_red": -30.0},  # did not leave red together
  {"box": (1060.0, 115.0, 1110.0, 155.0)},  # another bar
  {"box": (1060.0, 58.0, 1085.0, 78.0)},    # half the size: the next junction
  {"box": (1400.0, 50.0, 1450.0, 90.0)},    # too far to the side
  {"left": True}, {"kph": 5.0}, {"kph": None},
])
def test_only_the_other_head_of_the_pair_at_a_stop_vouches(kwargs):
  _, out = _pair(FAINT, green_run(100.0), **kwargs)
  assert not out.released and out.track_id == 1


def test_a_faint_head_does_not_vouch():
  _, out = _pair(FAINT, FAINT)
  assert not out.released


def test_a_pause_asks_for_new_greens_of_both_heads():
  pipe, out = _pair(FAINT, green_run(100.0))
  assert out.released
  pipe.interrupt_release(100.01)
  tr, head = pipe.tracker.tracks
  for k in range(1, 5):
    now = 100.01 + 0.15 * k
    tr.votes.append((now, GREEN, 0.65))
    head.votes.append((now, GREEN, 0.9))
    out = pipe.infer("far", GEOM, image_width=1928, now=now, detect=False, v_ego_kph=0.0)
    assert out.released == (k == 4)


@pytest.mark.parametrize("own", [FAINT, green_run(100.0)])  # vouched for, or released on its own (12-14 14:05)
def test_the_followed_light_never_changes_during_the_start(own):
  pipe, out = _pair(own, green_run(100.0))
  tr, head = pipe.tracker.tracks
  for k, (cls, p) in enumerate(((GREEN, 0.68), (LampClass.OFF, 0.9), (GREEN, 0.5)), 1):
    tr.votes.append((100.0 + 0.15 * k, cls, p))
    head.votes.append((100.0 + 0.15 * k, GREEN, 0.92))
    out = pipe.infer("far", GEOM, image_width=1928, now=100.0 + 0.15 * k, detect=False, v_ego_kph=2.0 * k)
    assert out.released and out.track_id == 1
  pipe.tracker.tracks = [tr]                       # the other head leaves the picture
  assert pipe.infer("far", GEOM, image_width=1928, now=100.5, detect=False, v_ego_kph=8.0).released
  tr.votes.append((100.6, LampClass.RED, 0.6))     # its own red ends it at once
  assert not pipe.infer("far", GEOM, image_width=1928, now=100.6, detect=False, v_ego_kph=8.0).released
