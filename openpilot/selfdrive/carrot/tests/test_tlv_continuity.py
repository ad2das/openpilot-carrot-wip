"""W139c red-continuity tests: an already-confirmed red survives a relevance
switch while the new relevant track is still voting red, bounded at 10 s, never
created from none, never blocking a green/yellow/left transition.

These drive FramePipeline.infer directly. A red family vote on the newly relevant
track is a "strong red vote" when the latest vote is red with p >= 0.6 within the
0.6 s window (Track.classifier_red_likely), the same check the continuity uses.
"""
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import decode, pipeline, tracker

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


def test_the_next_crossing_is_kept_out_only_at_a_stop():
  assert 2 in {track_id for _, track_id in _drive_change(20.0)[1]}
  assert {track_id for _, track_id in _drive_change(0.0, left_intent=True)[1][5:45]} == {1}


def test_what_is_kept_out_during_the_change():
  pipe = _pipe_with_confirmed_red(10.0)
  near, far, beside = _light(1, NEAR, ()), _light(2, FAR, ()), _light(3, (1050.0, 300.0, 1078.0, 327.0), ())
  near.red_confirmed_s, pipe.last_track_id, pipe._standstill_since = 10.0, 1, 5.0
  pipe.tracker.tracks = [near, far, beside]
  go, red, other = (far, GREEN, 1.0), (far, RED, 1.0), (beside, GREEN, 1.0)
  view = {"image_width": W, "path_x": None, "path_y": None, "left_intent": False}

  def kept(confirmed, lights, now=11.0, v_ego_kph=0.0):
    pipe._own_reds = set()
    return pipe._without_next_crossing(confirmed, lights, lights, now, view, v_ego_kph)
  live = [(near, GREEN, 0.9)]
  assert kept([go, other], [*live, go]) == ([other], live, live)     # another head of the same light counts
  far.votes.append((10.9, RED, 0.9))
  assert kept([red], [*live, go]) == ([red], [*live, go], [*live, go])     # a red always counts
  far.votes.append((11.0, GREEN, 0.9))
  assert kept([red], [*live, go]) == ([], live, live)                # its newest look is green: the start would be next
  assert kept([go], live, now=13.5) == ([go], live, live)            # no colour for 3 s
  assert kept([go], live, v_ego_kph=15.0) == ([go], live, live)
  assert kept([go], live, v_ego_kph=None) == ([go], live, live)
  assert kept([go], []) == ([go], [], [])                            # the light is out of sight
  assert kept([go, *live], live) == (live, live, live)               # the start needs this one
  near.votes.extend((10.6 + i * 0.1, GREEN, 0.9) for i in range(4))
  assert kept([go, *live], live) == (live, live, live)               # the followed light has to start the car itself
  pipe.last_track_id = 3
  assert kept([go], live) == ([go], live, live)                      # another one that is surely green holds nothing back
  near.votes.append((11.0, GREEN, 0.6))
  assert kept([go], live) == ([], live, live)
  near.box = (948.0, 300.0, 965.0, 333.0)
  assert kept([go], live) == ([], live, live)                        # one look
  near.sizes.clear()
  assert kept([go], live) == ([go], live, live)                      # a light for people on foot


def test_what_holds_its_place_while_the_car_rolls():
  pipe = _pipe_with_confirmed_red(10.0)
  ahead, right, far = _light(1, NEAR, ()), _light(3, (1418.0, 300.0, 1452.0, 333.0), ()), _light(2, FAR, ())     # right: 5 m
  ahead.red_confirmed_s = right.red_confirmed_s = 10.0
  pipe.tracker.tracks = [ahead, right, far]
  view, go = {"image_width": W, "path_x": None, "path_y": None, "left_intent": False}, (far, GREEN, 1.0)

  def kept(own, standing, v_ego_kph):
    pipe._standstill_since = 5.0 if standing else None
    return pipe._without_next_crossing([go], [(own, RED, 0.9)], [], 10.1, view, v_ego_kph)[0]
  assert kept(ahead, False, 12.0) == [] and pipe._own_reds == set()     # only a light of the stop stays known (12-14 07:54)
  assert kept(right, False, 12.0) == [go]                               # a light of the other road in a turn (12-24 17:54)
  assert kept(right, True, 0.0) == [] and pipe._own_reds == {3}
  assert kept(right, False, 6.0) == [] and pipe._own_reds == {3}        # the car creeps forward
  assert kept(right, False, 16.0) == [go] and pipe._own_reds == set()


# Lights in metres, as the camera sees them: (to the right, ahead, colour over time, upright). The first one is the own light.
def _starts(lights, left_intent=False, v_ego_kph=lambda now: 0.0, until=6.0, looks=None, box=None, path=lambda now: ((), ())):
  """[(time, index of the light)] of every start signal, as tlvd publishes it (released or goAfterRed)."""
  pipe = _pipe_with_confirmed_red(-9.0)
  pipe.machine = tracker.SignalStateMachine()
  pipe._classify_tracks = lambda *a, **k: False
  tracks, starts = {}, []
  for i in range(1, round(until * 10) + 1):
    now = i * 0.1
    for n, (x, ahead, colour, upright) in enumerate(lights):
      vote = colour(now)
      if vote is None:
        continue
      if n not in tracks:
        high = 2648.0 * tracker.HOUSING_HEIGHT_M / ahead
        cx, wide = W / 2 + x / ahead * 2648.0, high * (0.5 if upright else 2.8)
        tracks[n] = _light(n + 1, (cx - wide / 2, 200.0, cx + wide / 2, 200.0 + high), ())
      if box is not None:       # (metres to the right, height, width) against the first look
        right, high, wide = box(n, now)
        high, wide = high * 2648.0 * tracker.HOUSING_HEIGHT_M / ahead, wide * 2.8 * 2648.0 * tracker.HOUSING_HEIGHT_M / ahead
        cx = W / 2 + (x + right) * 2648.0 / ahead
        tracks[n].box = (cx - wide / 2, 200.0, cx + wide / 2, 200.0 + high)
      if looks is not None:
        vote = looks(vote)
      if vote is not None:
        tracks[n].votes.append((now, int(vote), 0.95))
    pipe.tracker.tracks = list(tracks.values())
    path_x, path_y = path(now)
    out = pipe.infer("far", _far_geom(), image_width=W, path_x=path_x, path_y=path_y, now=now, detect=False, v_ego_kph=v_ego_kph(now),
                     left_intent=left_intent)
    light = pipe.tracker.track_by_id(pipe.last_track_id)
    if light is not None and pipe.tracker.go_after_red(light.track_id, now) and (
        (out.released and pipe.release_track_id == light.track_id and pipe.release_left_intent == left_intent)
        or (pipe.confirmed_go_track_id == light.track_id and pipe.current_go_evidence(light, now, left_intent))):
      starts.append((round(now, 1), light.track_id - 1))
  return starts


def _turns(go, at, since=0.0, red=RED):
  return lambda now: None if now < since else red if now < at else go


ARROW = int(tracker.LampClass.GREEN_LEFT)
OWN_X, NEXT_X, NEXT_AHEAD = (-3.5, -1.0, 1.0, 3.5, 5.5), (-3.0, 0.0, 3.0), (42.0, 62.0, 150.0)


@pytest.mark.parametrize("left_intent", (False, True))
@pytest.mark.parametrize("own_x", OWN_X)
@pytest.mark.parametrize("late", (0, 1, 2))      # both from the start; the own light appears later; the next crossing's one does
def test_no_start_at_the_next_crossing_while_the_own_light_is_red(own_x, late, left_intent):
  go = ARROW if left_intent else GREEN
  for x in NEXT_X:
    for ahead in NEXT_AHEAD:
      lights = [(own_x, 28.0, _turns(go, 99.0, since=1.0 if late == 1 else 0.0), False),
                (x, ahead, _turns(go, 3.0, since=1.0 if late == 2 else 0.0), False)]
      assert _starts(lights, left_intent) == [], (x, ahead)
      assert _starts(lights, left_intent, v_ego_kph=lambda now: 6.0 if 2.5 <= now < 3.5 else 0.0) == [], (x, ahead, "the car creeps")


@pytest.mark.parametrize(("own_x", "left_intent"), [(x, left) for x in OWN_X for left in (False, True) if x < 4.0 or not left])
def test_the_own_green_starts_the_car_beside_the_light_of_the_next_crossing(own_x, left_intent):
  go = ARROW if left_intent else GREEN
  for x in NEXT_X:
    for ahead in NEXT_AHEAD:
      for at in (2.0, 3.0):      # the next crossing turns green before or together with the own light
        found = _starts([(own_x, 28.0, _turns(go, 3.0), False), (x, ahead, _turns(go, at), False)], left_intent)
        assert found and found[0] == (3.3, 0), (x, ahead, at, found[:1])
    # A red that stays counts: nearer than 120 m it can hold the car. A farther one does not.
    found = _starts([(own_x, 28.0, _turns(go, 3.0), False), (x, 150.0, _turns(go, 99.0), False)], left_intent)
    assert found and found[0][0] <= 4.6 and found[0][1] == 0, (x, found[:1])


def test_a_misread_look_does_not_open_the_way_for_the_next_crossing():
  # One green look and a red is not confirmed for 1.2 s. Once a second: never again.
  own = (1.0, 28.0, lambda now: GREEN if round(now * 10) % 10 == 5 else RED, False)
  assert _starts([own, (0.0, 62.0, _turns(GREEN, 3.0), False)], until=12.0) == []
  # The own light was never confirmed when the next crossing turns green.
  own = (1.9, 16.0, lambda now: GREEN if now < 0.55 and round(now * 10) in (2, 5) else RED, False)
  assert _starts([own, (-0.8, 41.0, _turns(GREEN, 1.05), False)]) == []


def test_a_farther_red_counts_when_the_followed_one_is_out_of_reach():
  pipe = _pipe_with_confirmed_red(10.0)
  near, far = _light(1, NEAR, [(10.0, RED, 0.9)]), _light(2, FAR, [(10.0, RED, 0.9)])
  near.red_confirmed_s, pipe.last_track_id, pipe._standstill_since, pipe._slow = 10.0, 1, 5.0, True
  pipe.tracker.tracks = [near, far]
  view, lights = {"image_width": W, "path_x": None, "path_y": None, "left_intent": False}, [(near, RED, 0.9), (far, RED, 0.9)]
  for left, followed in ((948.0, 1), (1418.0, 1), (1800.0, 2)):     # straight ahead, 5 m and 9 m to the right
    near.box, pipe._own_reds = (left, 300.0, left + 34.0, 333.0), {1}
    confirmed, kept, _ = pipe._without_next_crossing(lights, lights, [], 10.1, view, 0.0)
    assert pipe._select_relevant(confirmed, kept, view)[0].track_id == followed, left


def test_one_odd_box_does_not_open_the_way_for_the_next_crossing():
  for i in range(33, 50):     # from the fourth green look on
    def narrow(n, now, i=i):  # the own light cut off at the side, once higher than wide
      return 0.0, 1.0, 1.0 if n else 0.38 if round(now * 10) == i else 0.4
    def size(n, now, i=i):    # 25 and 42 m ahead, the boxes 12 % off at the same look
      return 0.0, 1.0 if round(now * 10) != i else 1.12 if n else 0.88, 1.0
    def low(n, now, i=i):
      return 0.0, 1.0 if n or round(now * 10) != i else 0.78, 1.0
    for ahead, box in ((55.0, narrow), (42.0, size), (42.0, low)):
      assert _starts([(3.0, 25.0, _turns(GREEN, 99.0), False), (0.0, ahead, _turns(GREEN, 3.0), False)], box=box) == [], (i, ahead)


def test_the_own_light_is_known_at_its_second_red():
  # Measured at a standstill: one light in ten moves by 1 m or more to the side.
  def own(now):
    return GREEN if 3.0 <= now < 6.0 else RED
  def ahead(now):
    return GREEN if 3.0 <= now < 6.0 or now >= 9.0 else RED
  def drift(n, now):
    return 0.0 if n else min(1.0, max(0.0, now - 4.5)), 1.0, 1.0
  found = _starts([(5.5, 25.0, own, False), (0.0, 55.0, ahead, False)], until=12.0, box=drift)
  assert found and found[0] == (3.3, 0) and found[-1][0] < 6.5, found[-3:]


def _swung(since, until=99.0):
  """12-29 20:10: waiting to turn left, the path 18 m to the left at 32 m."""
  return lambda now: ((0.0, 10.0, 32.0, 60.0), (0.0, -2.0, -18.0, -40.0)) if since <= now < until else ((), ())


@pytest.mark.parametrize("since", (0.0, 2.0, 3.0, 3.3))
def test_the_own_red_counts_when_the_path_swings_to_the_left(since):
  for own_x in (4.4, 7.0):
    for x in (-15.0, -18.0, -36.0):    # a light of the other road, beside the swung path
      lights = [(own_x, 32.0, _turns(ARROW, 99.0), False), (x, 55.0, _turns(ARROW, 3.0), False)]
      assert _starts(lights, left_intent=True, path=_swung(since)) == [], (own_x, x)


def test_a_red_of_the_other_road_beside_the_swung_path_is_not_remembered():
  for x in (-7.0, -9.0, -11.0):
    for own_x in (0.0, 2.0):
      lights = [(own_x, 32.0, _turns(ARROW, 3.0), False), (x, 20.0, _turns(ARROW, 99.0), False)]
      found = _starts(lights, left_intent=True, path=_swung(0.5, 1.5))
      assert found and found[0] == (3.3, 0), (own_x, x, found[:1])


def test_the_own_red_in_the_left_turn_lane_drifts_over_the_limit():
  for own_x, drift in ((-3.5, -0.9), (-3.9, -0.3), (7.5, 1.0)):
    lights = [(own_x, 36.0, _turns(ARROW, 99.0), False), (-1.0, 65.0, _turns(ARROW, 4.0), False)]

    def moved(n, now, drift=drift):
      return drift * min(max(now - 2.0, 0.0) / 2.0, 1.0) if n == 0 else 0.0, 1.0, 1.0
    assert _starts(lights, left_intent=True, until=8.0, box=moved, path=_swung(0.0)) == [], (own_x, drift)


@pytest.mark.parametrize("left_intent", (False, True))
def test_how_far_a_known_red_may_be_to_the_side(left_intent):
  # Waiting to turn left: a red of the other road that was followed before the blinker came on. Going straight on the path can bend away from the own light.
  for right, near in ((-7.0, False), (-5.5, True), (8.5, True), (10.0, False)):
    pipe, ahead = _pipe_with_confirmed_red(10.0), 36.0
    high, cx = 2648.0 * tracker.HOUSING_HEIGHT_M / ahead, W / 2 + right * 2648.0 / ahead
    own, go = _light(4, (cx - 1.4 * high, 300.0, cx + 1.4 * high, 300.0 + high), ()), (_light(2, FAR, ()), ARROW, 1.0)
    own.red_confirmed_s, pipe._own_reds, pipe._standstill_since = 10.0, {4}, 5.0
    pipe.tracker.tracks = [own, go[0]]
    view = {"image_width": W, "path_x": None, "path_y": None, "left_intent": left_intent}
    assert (pipe._without_next_crossing([go], [(own, RED, 0.9)], [], 10.1, view, 0.0)[0] == []) == (near or not left_intent), right


def test_the_own_light_in_a_bend():
  # Going straight on the path counts: 12-26 10:17 the own light 10 m to the right at 45 m, and on the path.
  path = (0.0, 45.0, 90.0), (0.0, 10.0, 30.0)
  for own_x in (6.5, 13.0, 14.5):
    assert _starts([(own_x, 45.0, _turns(GREEN, 99.0), False), (30.0, 90.0, _turns(GREEN, 3.0), False)], path=lambda now: path) == [], own_x


def test_an_own_red_far_ahead_counts():
  # One recorded stop in ten is at a light 60 to 80 m ahead.
  for own_x in (-3.5, 3.5, 5.5):
    for ahead in (62.0, 78.0):
      assert _starts([(own_x, ahead, _turns(GREEN, 99.0), False), (0.0, 150.0, _turns(GREEN, 3.0), False)]) == [], (own_x, ahead)


def test_the_own_light_is_known_when_its_number_changes():
  pipe = _pipe_with_confirmed_red(10.0)
  own, go = _light(4, (1418.0, 300.0, 1452.0, 333.0), ()), (_light(2, FAR, ()), GREEN, 1.0)     # 5 m to the right
  own.red_confirmed_s, pipe._own_reds, pipe._standstill_since = 10.0, {1}, None
  pipe.tracker.tracks = [own, go[0]]
  view = {"image_width": W, "path_x": None, "path_y": None, "left_intent": False}
  for inherited_from, known in (((), False), ((7,), False), ((1,), True)):
    own.inherited_from, pipe._own_reds = inherited_from, {1}
    kept = pipe._without_next_crossing([go], [(own, RED, 0.9)], [], 10.1, view, 6.0)[0]      # the car creeps forward
    assert (kept == []) == known and (4 in pipe._own_reds) == known, inherited_from


def test_no_light_is_known_after_a_reset():
  pipe = _pipe_with_confirmed_red(10.0)
  pipe._own_reds = {1}
  pipe.reset()
  assert pipe._own_reds == set()


def test_two_heads_of_one_crossing_start_the_car_at_once():
  # 12-14 07:54: the near head 24 m ahead on the left, the followed one 36 m ahead. 12-14 14:10: one on the right, cut off by the edge.
  for near_x in (-3.9, 5.5):
    for lag in (0.0, 0.2, 0.4):
      found = _starts([(near_x, 24.0, _turns(GREEN, 3.0 + lag), False), (0.0, 36.0, _turns(GREEN, 3.0), False)])
      assert found and found[0][0] <= 3.5 + lag, (near_x, lag, found[:1])


def test_a_light_for_people_on_foot_gives_no_start_at_the_own_red():
  for x in (-2.0, 0.5, 3.0):
    for ahead in (15.0, 22.0, 40.0, 60.0):
      assert _starts([(1.0, 28.0, _turns(GREEN, 99.0), False), (x, ahead, _turns(GREEN, 3.0), True)]) == [], (x, ahead)


def test_made_up_stops():
  """Two to four lights at random places, misread and missed looks, an arrival: never a start at another light while the own one is red."""
  for seed in range(120):
    r = np.random.default_rng(seed)
    left_intent = bool(r.random() < 0.3)
    go = ARROW if left_intent else GREEN
    ahead, at = r.uniform(12.0, 40.0), r.choice((99.0, r.uniform(3.0, 6.0)))
    lights = [(r.uniform(-3.5, 5.5), ahead, _turns(go, at), False)]
    for _ in range(r.integers(1, 4)):
      since = r.choice((0.0, r.uniform(0.0, 3.0)))
      lights.append((r.uniform(-3.9, 3.9), ahead * r.uniform(1.5, 4.0), _turns(r.choice((GREEN, ARROW)), since + r.uniform(1.0, 6.0), since), False))
    missed, misread, arrival = r.choice((0.0, 0.1, 0.3)), r.choice((0.0, 0.03)), r.choice((0.0, r.uniform(0.3, 2.0)))

    def looks(vote, r=r, missed=missed, misread=misread):
      u = r.random()
      return None if u < missed else r.choice((RED, GREEN, ARROW)) if u > 1.0 - misread else vote
    found = _starts(lights, left_intent, v_ego_kph=lambda now, arrival=arrival: 12.0 if now < arrival else 0.0, until=9.0, looks=looks)
    assert [f for f in found if f[0] < at and f[1] != 0] == [], seed


def test_a_light_5_m_to_the_right_is_followed_only_when_slow():
  def followed(v_ego_kph):
    pipe = _pipe_with_confirmed_red(0.0)
    pipe._classify_tracks = lambda *a, **k: False
    pipe.tracker.tracks = [_light(1, (1238.0, 300.0, 1278.0, 320.6), [(i * 0.1, RED, 0.9) for i in range(1, 9)])]   # 45 m ahead
    pipe.infer("far", _far_geom(), image_width=W, now=0.9, detect=False, v_ego_kph=v_ego_kph)
    return pipe.last_track_id
  assert [followed(v) for v in (0.0, 39.0, 41.0, None)] == [1, 1, -1, -1]
