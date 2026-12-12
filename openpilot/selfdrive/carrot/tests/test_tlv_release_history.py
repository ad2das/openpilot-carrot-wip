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
