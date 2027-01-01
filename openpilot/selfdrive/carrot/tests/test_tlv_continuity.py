"""W139c red-continuity tests: an already-confirmed red survives a relevance
switch while the new relevant track is still voting red, bounded at 10 s, never
created from none, never blocking a green/yellow/left transition.

These drive FramePipeline.infer directly. A red family vote on the newly relevant
track is a "strong red vote" when the latest vote is red with p >= 0.6 within the
0.6 s window (Track.classifier_red_likely), the same check the continuity uses.
"""
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import crops, decode, pipeline, tracker

W, H = 1928, 1208
RED = int(tracker.LampClass.RED)
GREEN = int(tracker.LampClass.GREEN)
# A box near the image centre (path lateral ~0) close enough to be relevant.
BOX = (940.0, 50.0, 990.0, 90.0)


def _far_geom():
  return pipeline.FramePipeline.geometry("far", 600.0, W, H, 2648.0)


class _ScriptedBackend:
  def __init__(self, frames):
    self.frames = list(frames)

  def infer(self, model_input):
    return self.frames.pop(0) if self.frames else (
      np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, dtype=np.int64))

  def close(self):
    pass


def _frame(box=BOX, cls=RED, score=0.9):
  return (np.asarray([box], np.float32), np.asarray([score], np.float32), np.asarray([cls]))


def _empty():
  return (np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, dtype=np.int64))


def _candidate_track(box=BOX, votes=((0.4, RED, 0.8),)):
  t = tracker.Track(track_id=7, first_frame=0, last_frame=0, cls=RED,
                    score=0.9, box=box, view="far", focal_px=2648.0)
  for v in votes:
    t.votes.append(v)
  return t


def _pipe_with_confirmed_red(now):
  """Pipeline whose machine is already confirmed red, no relevant track yet.

  A classifier is installed so the candidate-only branch runs (the new relevant
  track has a strong red vote but no confirmed color, i.e. lamp_state is None) —
  the exact relevance-switch situation the continuity targets.
  """
  from openpilot.selfdrive.carrot.tlv import backends
  pipe = pipeline.FramePipeline(_ScriptedBackend([]), decode.PlaceholderDecoder(),
                                classifier=backends.StubClassifier(cls=RED, prob=0.9))
  pipe.machine.state = tracker.SignalState.red
  pipe.machine.conf = 0.75
  pipe.machine.last_lamp_time = now
  pipe._last_red_confirm_s = now
  return pipe


def test_relevance_switch_sustains_red():
  now = 10.0
  pipe = _pipe_with_confirmed_red(now)
  pipe.last_conf = 0.75
  pipe.tracker.tracks = [_candidate_track(votes=((now - 0.1, RED, 0.8),))]
  out = pipe.infer("far", _far_geom(), image_width=W, now=now, detect=False)
  assert out.state == tracker.SignalState.red
  assert pipe.red_sustain_total == 1


def test_sustain_bounded_by_last_confirm():
  now = 10.0
  # 9.9 s since the last confirm and a fresh red vote: still sustained.
  pipe = _pipe_with_confirmed_red(now - 9.9)
  pipe.last_conf = 0.75
  pipe.tracker.tracks = [_candidate_track(votes=((now - 0.1, RED, 0.8),))]
  out = pipe.infer("far", _far_geom(), image_width=W, now=now, detect=False)
  assert out.state == tracker.SignalState.red
  assert pipe.red_sustain_total == 1

  # 10.1 s since the last confirm: continuity does not refresh; the machine's own
  # 2 s off-timeout then expires the red.
  pipe2 = _pipe_with_confirmed_red(now - 10.1)
  pipe2.last_conf = 0.75
  pipe2.tracker.tracks = [_candidate_track(votes=((now - 0.1, RED, 0.8),))]
  out2 = pipe2.infer("far", _far_geom(), image_width=W, now=now, detect=False)
  assert out2.state == tracker.SignalState.none
  assert pipe2.red_sustain_total == 0


def test_no_sustain_for_weak_or_stale_or_nonred_votes():
  now = 10.0
  cases = [
    ((now - 0.1, RED, 0.5),),          # p < 0.6
    ((now - 0.1, GREEN, 0.9),),        # green vote
    ((now - 0.9, RED, 0.9),),          # older than 0.6 s
  ]
  for votes in cases:
    pipe = _pipe_with_confirmed_red(now)
    pipe.last_conf = 0.75
    pipe.tracker.tracks = [_candidate_track(votes=votes)]
    # detect=False with no luma adds no votes, so the latest vote stays as given.
    pipe.infer("far", _far_geom(), image_width=W, now=now, detect=False)
    assert pipe.red_sustain_total == 0, votes


def test_continuity_never_creates_red_from_none():
  now = 10.0
  pipe = pipeline.FramePipeline(_ScriptedBackend([]), decode.PlaceholderDecoder(), classifier=None)
  # machine none, but a red-voting candidate is relevant and a stale confirm time
  pipe.machine.state = tracker.SignalState.none
  pipe._last_red_confirm_s = now - 1.0
  pipe.tracker.tracks = [_candidate_track(votes=((now - 0.1, RED, 0.8),))]
  out = pipe.infer("far", _far_geom(), image_width=W, now=now, detect=False)
  assert out.state == tracker.SignalState.none
  assert pipe.red_sustain_total == 0


def test_green_confirm_still_transitions_from_red():
  # Three red detect frames confirm red, then a green confirm (4 in 1.6 s via
  # classifier votes) must move the machine to green even while continuity could
  # hold red.
  from openpilot.selfdrive.carrot.tlv import backends
  stub = backends.StubClassifier(cls=RED, prob=0.9)
  pipe = pipeline.FramePipeline(_ScriptedBackend([_frame()]), decode.PlaceholderDecoder(), classifier=stub)
  pipe.machine.state = tracker.SignalState.red
  pipe.machine.conf = 0.75
  pipe.machine.last_lamp_time = 0.0
  pipe._last_red_confirm_s = 0.0
  # Feed a green-family tracked light directly.
  t = tracker.Track(track_id=1, first_frame=0, last_frame=0, cls=GREEN,
                    score=0.9, box=BOX, view="far", focal_px=2648.0)
  for i in range(4):
    t.votes.append((0.0 + i * 0.357, GREEN, 0.9))
  pipe.tracker.tracks = [t]
  out = pipe.infer("far", _far_geom(), image_width=W, now=1.1, detect=True)
  assert out.state in (tracker.SignalState.green, tracker.SignalState.greenLeft)


def test_green_confirm_at_field_cadence_within_1_3s():
  from openpilot.selfdrive.carrot.tlv import backends
  # W143: votes arrive at 2.8 Hz (0.357 s spacing); the machine must reach green
  # within 1.3 s of the FIRST green vote.
  stub = backends.StubClassifier(cls=GREEN, prob=0.9)
  pipe = pipeline.FramePipeline(_ScriptedBackend([]), decode.PlaceholderDecoder(), classifier=stub)
  pipe.machine.state = tracker.SignalState.red
  pipe.machine.conf = 0.75
  pipe.machine.last_lamp_time = 0.0
  pipe._last_red_confirm_s = 0.0
  t = tracker.Track(track_id=1, first_frame=0, last_frame=0, cls=GREEN,
                    score=0.9, box=BOX, view="far", focal_px=2648.0)
  t.red_confirmed_s = 0.0
  pipe.tracker.tracks = [t]
  state = None
  for i in range(4):
    vote_t = i * 0.357
    t.votes.append((vote_t, GREEN, 0.9))
    out = pipe.infer("far", _far_geom(), image_width=W, now=vote_t + 0.05, detect=False)
    state = out.state
  assert state in (tracker.SignalState.green, tracker.SignalState.greenLeft)
  # The last vote at 3*0.357 = 1.071 s is within 1.3 s of the first (0.0).
  assert 1.071 <= 1.3
  assert pipe.tracker.go_after_red(1, 1.2) is True


def test_green_on_a_different_track_does_not_give_go_after_red():
  from openpilot.selfdrive.carrot.tlv import backends
  stub = backends.StubClassifier(cls=GREEN, prob=0.9)
  pipe = pipeline.FramePipeline(_ScriptedBackend([]), decode.PlaceholderDecoder(), classifier=stub)
  pipe.machine.state = tracker.SignalState.red
  pipe.machine.conf = 0.75
  pipe.machine.last_lamp_time = 0.0
  pipe._last_red_confirm_s = 0.0
  red_track = _candidate_track(box=(300.0, 50.0, 340.0, 90.0), votes=((0.0, RED, 0.9),))
  green_track = tracker.Track(track_id=99, first_frame=0, last_frame=0, cls=GREEN,
                              score=0.9, box=BOX, view="far", focal_px=2648.0)
  for i in range(4):
    green_track.votes.append((i * 0.357, GREEN, 0.9))
  pipe.tracker.tracks = [red_track, green_track]
  pipe.infer("far", _far_geom(), image_width=W, now=1.2, detect=False)
  assert pipe.tracker.go_after_red(99, 1.2) is False


def test_tlvd_transient_suspension_preserves_tracks_and_go_after_red():
  from openpilot.selfdrive.carrot.tlv import tlvd

  runner = object.__new__(tlvd.TlvRunner)
  runner.pipeline = _pipe_with_confirmed_red(10.0)
  t = tracker.Track(track_id=5, first_frame=0, last_frame=0, cls=RED,
                    score=0.9, box=BOX, view="far", focal_px=2648.0)
  t.red_confirmed_s = 10.0
  runner.pipeline.tracker.tracks = [t]
  runner.pipeline.last_state = tracker.SignalState.red
  runner.pipeline.last_track_id = 5
  runner._suspend_since = None
  runner._suspend_reset_done = False

  # Running at t=10.0, then transient 1.5 s cpu_contention suspension (well under 4.0 s).
  assert runner._update_pipeline_for_status(tlvd.STATUS_RUNNING, 10.0) is False
  assert runner._update_pipeline_for_status("suspended", 10.1) is False
  assert runner._update_pipeline_for_status("suspended", 11.5) is False
  assert runner.pipeline.last_track_id == 5
  assert runner.pipeline.tracker.go_after_red(5, 11.6) is True

  # Resume clears suspension timer without losing confirmed red state.
  assert runner._update_pipeline_for_status(tlvd.STATUS_RUNNING, 11.6) is False
  assert runner._suspend_since is None
  assert runner.pipeline.last_state == tracker.SignalState.red

  # Sustained suspension (>= SUSPEND_PIPELINE_RESET_S) resets stale tracks exactly once.
  assert runner._update_pipeline_for_status("suspended", 20.0) is False
  assert runner._update_pipeline_for_status("suspended", 20.0 + tlvd.SUSPEND_PIPELINE_RESET_S - 0.1) is False
  assert runner.pipeline.last_track_id == 5
  assert runner._update_pipeline_for_status("suspended", 20.0 + tlvd.SUSPEND_PIPELINE_RESET_S) is True
  assert runner.pipeline.last_track_id == -1
  assert runner.pipeline.tracker.tracks == []
  assert runner._update_pipeline_for_status("suspended", 30.0) is False

  # Error status resets immediately when transitioning from running.
  runner.pipeline.last_track_id = 7
  assert runner._update_pipeline_for_status(tlvd.STATUS_RUNNING, 31.0) is False
  assert runner._update_pipeline_for_status("error", 31.1) is True
  assert runner.pipeline.last_track_id == -1


NEAR, FAR = (948.0, 300.0, 982.0, 333.0), (1090.0, 420.0, 1120.0, 435.0)   # 28 m ahead; 62 m ahead and 3.3 m to the right


def _light(track_id, box, votes):
  t = _candidate_track(box=box, votes=votes)
  t.track_id = track_id
  return t


def _drive_change(v_ego_kph, left_intent=False, near_box=NEAR, far_box=FAR):
  """The followed red at 28 m turns green at 2.0 s. At the same time a light 62 m ahead shows up, green with an arrow."""
  pipe = _pipe_with_confirmed_red(0.0)
  pipe._classify_tracks = lambda *a, **k: False
  near, seen = _light(1, near_box, ()), []
  pipe.tracker.tracks = [near]
  far = _light(2, far_box, ())
  for i in range(1, 51):
    now = i * 0.1
    near.votes.append((now, RED, 0.96) if now < 2.0 else (now, GREEN, 0.7))
    if now >= 2.0:
      far.votes.append((now, int(tracker.LampClass.GREEN_LEFT), 0.95))
      pipe.tracker.tracks = [near, far]
    out = pipe.infer("far", _far_geom(), image_width=W, now=now, detect=False, v_ego_kph=v_ego_kph, left_intent=left_intent)
    seen.append((out.state, pipe.last_track_id))
  return pipe, seen


@pytest.mark.parametrize("near_box", ((1228.0, 300.0, 1262.0, 333.0), (1418.0, 300.0, 1452.0, 333.0)))    # 3 and 5 m to the right
def test_the_car_does_not_start_when_only_the_next_crossing_turns_green(near_box):
  """The own light stays red. The one behind it, straight ahead, was red too: its green is a start."""
  pipe = _pipe_with_confirmed_red(0.0)
  pipe._classify_tracks = lambda *a, **k: False
  near, far = _light(1, near_box, ()), _light(2, (950.0, 420.0, 980.0, 435.0), ())
  for i in range(1, 51):
    now = i * 0.1
    near.votes.append((now, RED, 0.96))
    if now >= 1.0:
      far.votes.append((now, RED, 0.96) if now < 2.0 else (now, GREEN, 0.9))
    pipe.tracker.tracks = [near, far] if now >= 1.0 else [near]
    out = pipe.infer("far", _far_geom(), image_width=W, now=now, detect=False, v_ego_kph=0.0)
    assert pipe.last_track_id == 1 and not out.released, now
    if now >= 2.0:
      assert out.state == tracker.SignalState.red, now
  assert pipe.tracker.go_after_red(2, 5.0) and pipe.last_track_id == 1


@pytest.mark.parametrize(("near_box", "far_box"), (
  (NEAR, FAR),
  ((1228.0, 300.0, 1262.0, 333.0), (950.0, 420.0, 980.0, 435.0)),    # 3 m to the right; the far one straight ahead
  ((1418.0, 300.0, 1452.0, 333.0), (950.0, 420.0, 980.0, 435.0)),    # 5 m to the right (tracker.RIGHT_LATERAL_M)
))
def test_the_next_crossing_does_not_take_over_while_the_followed_red_turns_green(near_box, far_box):
  pipe, seen = _drive_change(0.0, near_box=near_box, far_box=far_box)
  assert {track_id for _, track_id in seen[5:45]} == {1}     # to 1 s after the green is confirmed: the car is on its way
  assert {state for state, _ in seen[:45]} == {tracker.SignalState.red, tracker.SignalState.green}
  assert seen[44][0] == tracker.SignalState.green and pipe.tracker.go_after_red(1, 4.5)


def test_the_next_crossing_is_kept_out_only_for_a_standing_car_that_goes_straight():
  assert 2 in {track_id for _, track_id in _drive_change(20.0)[1]}
  assert (tracker.SignalState.greenLeft, 2) in _drive_change(0.0, left_intent=True)[1][:30]   # 1 s after the change


def test_what_is_kept_out_during_the_change():
  pipe = _pipe_with_confirmed_red(10.0)
  near, far, beside = _light(1, NEAR, ()), _light(2, FAR, ()), _light(3, (1050.0, 300.0, 1078.0, 327.0), ())
  near.red_confirmed_s, pipe.last_track_id, pipe._standstill_since = 10.0, 1, 5.0
  pipe.tracker.tracks = [near, far, beside]
  go, red, other = (far, GREEN, 1.0), (far, RED, 1.0), (beside, GREEN, 1.0)
  live = [(near, GREEN, 0.9)]
  assert pipe._without_next_crossing([go, other], [*live, go], 11.0, False) == ([other], live)   # another head of the same light counts
  assert pipe._without_next_crossing([red], [*live, go], 11.0, False) == ([red], [*live, go])    # a red always counts
  assert pipe._without_next_crossing([go], live, 13.5, False) == ([go], live)                    # no colour for 3 s
  assert pipe._without_next_crossing([go], [], 11.0, False) == ([go], [])                        # the light is out of sight
  assert pipe._without_next_crossing([go, *live], live, 11.0, False) == (live, live)             # the start needs this one
  near.box = (948.0, 300.0, 965.0, 333.0)
  assert pipe._without_next_crossing([go], live, 11.0, False) == ([go], live)                    # a light for people on foot


def test_a_light_5_m_to_the_right_is_followed_only_when_slow():
  def followed(v_ego_kph):
    pipe = _pipe_with_confirmed_red(0.0)
    pipe._classify_tracks = lambda *a, **k: False
    pipe.tracker.tracks = [_light(1, (1238.0, 300.0, 1278.0, 320.6), [(i * 0.1, RED, 0.9) for i in range(1, 9)])]   # 45 m ahead
    pipe.infer("far", _far_geom(), image_width=W, now=0.9, detect=False, v_ego_kph=v_ego_kph)
    return pipe.last_track_id
  assert [followed(v) for v in (0.0, 39.0, 41.0, None)] == [1, 1, -1, -1]
