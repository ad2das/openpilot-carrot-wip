"""Waiting to turn left: the heads hang over the lanes to the right, outside the corridor of the driving path."""
import pytest

from test_tlv_reid_inherit import _reid_child, _reid_setup

from openpilot.selfdrive.carrot.tlv import backends, decode, pipeline
from openpilot.selfdrive.carrot.tlv.tracker import HOUSING_HEIGHT_M, EgoFrame, EgoOdometry, LampClass, SignalState, Track

RED, GREEN, LEFT, GREEN_LEFT, RED_LEFT, OFF = (LampClass.RED, LampClass.GREEN, LampClass.LEFT, LampClass.GREEN_LEFT,
                                               LampClass.RED_LEFT, LampClass.OFF)
GEOM = pipeline.FramePipeline.geometry("far", 600.0, 1928, 1208, 2648.0)
STEP = 0.1
STRAIGHT = ((), ())
TURNING = ([0.0, 10.0, 30.0], [0.0, -2.0, -20.0])


class Stop:
  """Heads at (metres to the right, metres ahead)."""

  def __init__(self, *heads, ahead_x: float = 964.0) -> None:
    self.ahead_x = ahead_x
    self.pipe = pipeline.FramePipeline(None, decode.PlaceholderDecoder(), classifier=backends.StubClassifier(cls=0, prob=0.9))
    self.pipe._classify_tracks = lambda *a, **k: False
    self.pipe._relocalize = lambda *a, **k: None
    self.pipe.ego = EgoFrame(odo=EgoOdometry(), focal_px=2648.0, foe_x=ahead_x, foe_y=600.0, image_w=1928, image_h=1208)
    self.now = 100.0
    for i, (lateral, distance) in enumerate(heads):
      height = 2648.0 * HOUSING_HEIGHT_M / distance
      self.pipe.tracker.tracks.append(Track(track_id=i + 1, first_frame=0, last_frame=0, cls=RED, score=0.9, box=(0, 0, 1, 1),
                                            view="far", focal_px=2648.0))
      self.move(i + 1, lateral, distance, height)

  def move(self, track_id: int, lateral: float, distance: float, height: float | None = None) -> None:
    height = height or 2648.0 * HOUSING_HEIGHT_M / distance
    x = self.ahead_x + lateral / distance * 2648.0
    self.pipe.tracker.track_by_id(track_id).box = (x - 1.4 * height, 150.0, x + 1.4 * height, 150.0 + height)

  def look(self, *classes, kph: float | None = 0.0, left: bool = True, n: int = 1, path=STRAIGHT):
    for _ in range(n):
      self.now += STEP
      self.pipe.tracker.record_votes(self.now, [(track.track_id, cls, 0.95)
                                               for track, cls in zip(self.pipe.tracker.tracks, classes, strict=True) if cls is not None])
      out = self.pipe.infer("far", GEOM, image_width=1928, now=self.now, detect=False, left_intent=left, v_ego_kph=kph,
                            path_x=path[0], path_y=path[1])
    return out

  def approach(self, *others, n: int = 12):
    """The car comes to a stop for head 1, straight ahead until then."""
    self.move(1, 3.0, 45.0)
    return self.look(RED, *others, kph=20.0, n=n)


def stopped(lateral=4.2, distance=34.0, *others, colours=(), ahead_x=964.0):
  stop = Stop((3.0, 45.0), *others, ahead_x=ahead_x)
  assert stop.approach(*colours).state == SignalState.red
  stop.move(1, lateral, distance)
  return stop


@pytest.mark.parametrize(("lateral", "distance", "left", "followed"), (
  (4.2, 34.0, True, True),     # 12-29 20:11
  (6.5, 42.0, True, True),     # 12-21 12:25
  (8.5, 34.0, True, False),
  (-4.5, 34.0, True, False),   # left of a lane for turning left: not ours
  (6.0, 60.0, True, False),    # the next crossing (12-19 14:09, 12-23 19:14)
  (4.2, 34.0, False, True),    # going straight: tracker.RIGHT_LATERAL_M
  (6.5, 42.0, False, False),
))
def test_which_red_a_car_waiting_to_turn_left_goes_on_with(lateral, distance, left, followed):
  out = stopped(lateral, distance).look(RED, left=left, n=30)
  assert (out.track_id, out.state) == ((1, SignalState.red) if followed else (-1, SignalState.none))


@pytest.mark.parametrize(("ahead_x", "lateral", "followed"), (
  (849.0, 6.5, True), (849.0, 8.5, False),      # K5, the camera looks 2.5 degrees to the right: 7.0 m from the middle of the picture
  (1079.0, 7.5, True), (1079.0, 8.5, False),    # as much to the left: 9.0 m
))
def test_the_heads_on_the_right_count_from_where_the_car_heads(ahead_x, lateral, followed):
  assert (stopped(lateral, ahead_x=ahead_x).look(RED, n=30).track_id == 1) == followed


def test_only_a_red_that_stopped_the_car_goes_on():
  assert Stop((4.2, 34.0)).look(RED, n=40).track_id == -1
  # 12-21 12:24: 5 s between the last look on the way and the head at the stop.
  for gap, followed in ((50, True), (110, False)):
    stop = stopped(12.0)
    assert stop.look(None, n=gap).track_id == -1
    stop.move(1, 6.5, 42.0)
    assert (stop.look(RED, n=12).track_id == 1) == followed


@pytest.mark.parametrize(("lateral", "followed"), ((-0.3, True), (-1.5, False)))
def test_the_head_straight_ahead_stays_when_the_path_swings_to_the_left(lateral, followed):
  # 12-30 10:10: 0.2 m left of the heading
  assert (stopped(lateral, 30.0).look(RED, n=30, path=TURNING).track_id == 1) == followed


@pytest.mark.parametrize("shown", (GREEN, GREEN_LEFT, LEFT, RED_LEFT))
def test_a_head_that_is_not_red_is_never_taken_up(shown):
  stop = Stop((3.0, 45.0), (6.5, 40.0))
  stop.approach(shown)
  stop.move(1, 12.0, 34.0)
  out = stop.look(RED, shown, n=60)
  assert (out.track_id, out.state) == (-1, SignalState.none)


def test_an_unconfirmed_light_on_the_path_comes_first():
  stop = Stop((3.0, 45.0), (6.5, 40.0), (0.5, 34.0))
  stop.approach(RED, OFF)
  stop.move(1, 12.0, 34.0)
  out = stop.look(RED, RED, RED)
  assert out.track_id == 3


def test_an_arrow_further_on_does_not_end_our_red():
  # The light we follow and another one, both on the right; also when the path swings to the left.
  for path in (STRAIGHT, TURNING):
    stop = stopped(4.2, 30.0, (7.8, 50.0), colours=(GREEN_LEFT,))
    for _ in range(40):
      out = stop.look(RED, GREEN_LEFT, path=path)
      assert (out.track_id, out.state, out.released) == (1, SignalState.red, False)


def test_a_red_beside_it_does_not_take_over_from_the_arrow():
  stop = stopped(4.3, 34.0, (6.8, 34.0), colours=(RED,))
  stop.look(RED, RED, n=20)
  for n in range(1, 25):
    out = stop.look(GREEN_LEFT, RED)
    assert (out.track_id, out.released or out.state == SignalState.greenLeft) == (1, n >= 4), n


def test_the_arrow_ends_the_red_and_stays_followed_while_the_car_sets_off():
  stop = stopped()
  assert stop.look(RED, n=30).state == SignalState.red
  assert stop.look(GREEN_LEFT, n=4).released
  for kph in (2.0, 6.0, 12.0, 19.0):
    out = stop.look(GREEN_LEFT, kph=kph, n=5, path=TURNING)
    assert out.track_id == 1
  assert out.state == SignalState.greenLeft
  assert stop.look(GREEN_LEFT, kph=21.0, path=TURNING).track_id == -1
  assert stop.look(GREEN_LEFT, kph=12.0, path=TURNING).track_id == -1


@pytest.mark.parametrize("red", (RED, RED_LEFT))
def test_a_red_does_not_stop_a_car_that_is_already_turning(red):
  stop = stopped()
  stop.look(RED, n=30)
  stop.look(GREEN_LEFT, n=20)
  stop.look(GREEN_LEFT, kph=12.0, n=5)
  assert stop.look(red, kph=14.0).track_id == -1
  assert stop.look(red, kph=14.0, n=30).state == SignalState.none
  # Waiting for a gap in the middle of the crossing.
  assert stop.look(red, kph=3.0, n=30).state == SignalState.none


@pytest.mark.parametrize("red", (RED, RED_LEFT))
def test_the_light_turning_red_does_not_stop_a_car_waiting_in_the_crossing(red):
  stop = stopped()
  stop.look(RED, n=30)
  stop.look(GREEN_LEFT, n=20)
  stop.look(GREEN_LEFT, kph=8.0, n=5)
  assert stop.look(GREEN_LEFT, kph=3.5, n=5).track_id == 1
  for _ in range(40):
    out = stop.look(red, kph=3.5)
    assert out.track_id == -1 and out.state in (SignalState.greenLeft, SignalState.none)


def test_the_red_of_the_way_there_is_over_once_the_driver_has_set_off():
  stop = stopped(12.0, 34.0, (6.5, 34.0), colours=(OFF,))
  stop.look(RED, OFF, n=10)
  stop.look(RED, OFF, kph=15.0, n=10)
  assert stop.look(RED, RED, kph=3.5, n=20).track_id == -1


def test_a_red_does_not_hold_a_car_that_the_driver_sets_off():
  stop = stopped()
  assert stop.look(RED, n=30).track_id == 1
  assert stop.look(RED, kph=6.0).track_id == -1


def test_the_green_of_the_other_lanes_does_not_release_a_left_turn():
  stop = stopped()
  stop.look(RED, n=30)
  for _ in range(40):
    assert not stop.look(GREEN).released


@pytest.mark.parametrize(("before", "run", "says"), (
  ((), (GREEN_LEFT,) * 4, GREEN_LEFT),
  ((GREEN,), (GREEN_LEFT,) * 4, GREEN_LEFT),         # 12-22 07:53: one weak look between the red and the arrow
  ((GREEN,) * 23, (GREEN_LEFT,) * 4, LEFT),          # 12-16 16:42: a plain green misread, green again after it
  ((), (LEFT, LEFT, LEFT, GREEN_LEFT), LEFT),        # straight on may still be red
))
def test_only_a_green_with_an_arrow_right_after_the_red_can_start_a_left_turn_early(before, run, says):
  stop = stopped()
  stop.look(RED, n=30)
  for cls in (*before, *run):
    stop.look(cls)
  release = stop.pipe.release_votes(stop.pipe.tracker.track_by_id(1), stop.now, True)
  assert release is not None and release[1][1] == says


def test_a_red_well_behind_the_one_that_stopped_the_car_is_not_ours():
  # The own head left the picture at the top 15 m away.
  for distance, followed in ((28.0, True), (50.0, False)):
    stop = Stop((0.5, 15.0), (6.5, distance))
    stop.look(RED, RED, kph=20.0, n=12)
    stop.move(1, 12.0, 15.0)
    assert (stop.look(RED, RED, n=5).track_id == 2) == followed


def test_a_head_behind_the_reach_does_not_come_in_with_a_nearer_one():
  stop = Stop((0.5, 20.0), (7.0, 34.0), (2.0, 44.0))
  stop.look(RED, OFF, OFF, kph=20.0, n=12)
  stop.move(1, 12.0, 20.0)
  assert stop.look(RED, RED, RED, n=20, path=TURNING).track_id == 2


def test_the_nearest_heads_come_first():
  stop = Stop((3.0, 45.0), (2.0, 50.0), (5.5, 34.0), (6.5, 33.0))
  stop.look(RED, OFF, OFF, OFF, kph=20.0, n=12)
  stop.move(1, 12.0, 34.0)
  assert stop.look(RED, RED, RED, RED, n=20, path=TURNING).track_id == 3


def test_nothing_is_taken_up_in_the_crossing_after_an_early_start():
  stop = stopped(4.2, 34.0, (6.5, 40.0), colours=(OFF,))
  stop.look(RED, OFF, n=30)
  assert stop.look(GREEN_LEFT, OFF, n=4).released      # not confirmed yet
  stop.look(GREEN_LEFT, OFF, kph=6.0)
  stop.move(1, 12.0, 20.0)
  stop.look(OFF, RED, kph=12.0, n=20)
  for kph in (3.0, 0.0):
    out = stop.look(OFF, RED, kph=kph, n=20)
    assert out.track_id == -1


def test_an_own_light_that_comes_into_view_takes_over_at_once():
  stop = stopped(5.0, 34.0, (12.0, 30.0), colours=(OFF,))
  assert stop.look(RED, OFF, n=20).track_id == 1
  stop.move(2, 0.5, 30.0)
  assert stop.look(RED, RED).track_id == 2             # not confirmed yet


def test_a_head_that_drifts_out_of_reach_leaves_the_far_lights_as_before():
  stop = stopped(5.0, 34.0, (1.0, 150.0), colours=(RED,))
  assert stop.look(RED, RED, n=20).track_id == 1
  stop.move(1, 9.0, 34.0)
  assert stop.look(RED, RED).track_id == 2


def swung(*others, colours=(), lateral=3.0, distance=40.0):
  """Stopped at the red of head 1. The model wants to go and the path swings to the left just as its arrow comes on
  (01-01 16:27: 14 m at 40 m), and nothing is on the path any more."""
  stop = stopped(lateral, distance, *others, colours=colours)
  assert stop.look(RED, *colours).track_id == 1
  return stop


def test_the_arrow_starts_the_car_when_the_path_swings_away_in_the_same_look():
  stop = swung()
  assert stop.look(GREEN_LEFT, n=3, path=TURNING).track_id == -1
  out = stop.look(GREEN_LEFT, path=TURNING)
  assert (out.released, out.track_id, out.state) == (True, 1, SignalState.red)
  # The red is still shown for a moment. It must not come back while the car sets off.
  for kph in (0.0, 1.0, 3.0, 6.0, 8.0):
    out = stop.look(OFF if kph == 3.0 else GREEN_LEFT, n=2, kph=kph, path=TURNING)
    assert (out.released, out.track_id) == (True, 1)
  out = stop.look(GREEN_LEFT, kph=10.0, n=10, path=TURNING)
  assert (out.released, out.track_id, out.state) == (False, -1, SignalState.none)


@pytest.mark.parametrize(("shown", "prob", "kwargs"), (
  (GREEN, 0.95, {}),                    # oncoming cars have green, too
  (RED_LEFT, 0.95, {}),
  (GREEN_LEFT, 0.7, {}),
  (GREEN_LEFT, 0.95, {"left": False}),
  (GREEN_LEFT, 0.95, {"kph": 6.0}),     # only a car that stands
))
def test_nothing_else_starts_it(shown, prob, kwargs):
  stop = swung()
  for _ in range(15):
    stop.pipe.tracker.tracks[0].votes.append((stop.now + STEP, shown, prob))
    assert not stop.look(None, path=TURNING, **kwargs).released


def test_the_arrow_of_a_light_that_was_not_followed_starts_nothing():
  stop = swung((5.0, 41.0), colours=(RED,))
  assert not any(stop.look(OFF, GREEN_LEFT, path=TURNING).released for _ in range(15))


@pytest.mark.parametrize("other", ((6.0, 41.0), (-6.0, 30.0), (12.0, 70.0)))
def test_no_start_beside_the_path_while_another_light_in_sight_is_red(other):
  stop = swung(other, colours=(RED,))
  assert not any(stop.look(GREEN_LEFT, RED, path=TURNING).released for _ in range(15))
  assert not any(stop.look(GREEN_LEFT, RED if i % 5 else OFF, path=TURNING).released for i in range(15))


def test_one_look_at_another_red_is_enough_to_wait():
  stop = swung((6.0, 41.0), colours=(OFF,))
  assert not stop.look(GREEN_LEFT, OFF, n=3, path=TURNING).released
  assert not stop.look(GREEN_LEFT, RED, path=TURNING).released
  assert not stop.look(GREEN_LEFT, OFF, path=TURNING).released
  # Once the competing red has aged out, a new red beside the path does not stop an ongoing release.
  assert stop.look(GREEN_LEFT, OFF, n=12, path=TURNING).released
  assert stop.look(GREEN_LEFT, RED, n=3, path=TURNING).released


def test_a_light_on_the_new_path_comes_first():
  stop = swung((-20.0, 40.0), colours=(OFF,))
  out = stop.look(GREEN_LEFT, OFF, n=8, path=([0.0, 40.0], [0.0, -20.0]))
  assert (out.released, out.track_id) == (False, 2)


def test_the_arrow_of_the_next_crossing_starts_nothing_past_our_own_red():
  """Ours is nearer, beside the path, and was red until now. Its look in between shows yellow."""
  stop = swung((6.0, 22.0), colours=(OFF,))
  stop.look(RED, RED, n=14, path=TURNING)
  assert not any(stop.look(GREEN_LEFT, LampClass.YELLOW, path=TURNING).released for _ in range(18))


def test_the_arrow_starts_nothing_before_the_car_has_stood():
  stop = Stop((3.0, 45.0))
  assert stop.approach().state == SignalState.red
  stop.move(1, 3.0, 40.0)
  assert not any(stop.look(GREEN_LEFT, kph=8.0, path=TURNING).released for _ in range(15))


@pytest.mark.parametrize("before", (RED, OFF))
def test_a_red_on_the_new_path_ends_the_start(before):
  """A confirmed one, and one that has shown red only once."""
  stop = swung((-8.0, 40.0), colours=(OFF,))
  assert stop.look(GREEN_LEFT, OFF, n=4, path=TURNING).released
  assert stop.look(GREEN_LEFT, before, n=13, path=TURNING).released
  out = stop.look(GREEN_LEFT, RED, path=([0.0, 40.0], [0.0, -8.0]))
  assert (out.released, out.track_id) == (False, 2)


def test_a_start_on_the_path_goes_on_when_the_path_swings_away():
  stop = swung()
  assert stop.look(GREEN_LEFT, n=4).released
  out = stop.look(GREEN_LEFT, kph=2.0, path=TURNING)
  assert (out.released, out.track_id) == (True, 1)
  # A start on the path ends the stop, as before.
  assert stop.look(RED, n=30, path=TURNING).state == SignalState.none


@pytest.mark.parametrize("back", (0, 3))
def test_our_red_holds_again_a_car_that_did_not_set_off(back):
  stop = swung()
  assert stop.look(GREEN_LEFT, n=6, path=TURNING).released
  for _ in range(back):
    stop.look(GREEN_LEFT)   # the path comes back for a moment
  stop.look(GREEN_LEFT, n=15 - back, path=TURNING)
  out = stop.look(RED, n=14, path=TURNING)
  assert (out.track_id, out.state, out.released) == (1, SignalState.red, False)


def test_no_other_red_is_taken_up_while_our_arrow_is_on():
  stop = swung((5.0, 41.0), colours=(OFF,))
  assert stop.look(GREEN_LEFT, OFF, n=6, path=TURNING).released
  for shown, n in ((GREEN_LEFT, 20), (OFF, 10)):
    out = stop.look(shown, RED, n=n, path=TURNING)
    assert (out.track_id, out.state) == (-1, SignalState.none)
  # A stale arrow no longer hides the remaining red.
  out = stop.look(OFF, RED, n=10, path=TURNING)
  assert (out.track_id, out.state) == (2, SignalState.red)


@pytest.mark.parametrize(("crept", "lateral", "distance", "holds"), (
  (0.0, 3.0, 40.0, True), (0.0, 3.0, 44.0, True), (0.0, 5.0, 52.0, True),
  (20.0, 3.0, 20.0, True), (20.0, 3.0, 24.0, True),  # ours under a new number, the car has crept on
  (20.0, 3.0, 28.0, False), (20.0, 3.0, 36.0, False), (38.0, 3.0, 30.0, False),   # the next crossing
))
def test_after_the_start_only_our_own_light_holds_a_car_that_creeps(crept, lateral, distance, holds):
  stop = swung((20.0, 90.0), colours=(OFF,))
  assert stop.look(GREEN_LEFT, OFF, n=6, path=TURNING).released
  stop.pipe.tracker.tracks.pop(0)
  stop.pipe.ego.odo.s += crept
  stop.look(OFF, n=18, kph=4.0, path=TURNING)
  stop.move(2, lateral, distance)
  out = stop.look(RED, n=14, kph=4.0, path=TURNING)
  assert (out.state == SignalState.red) == holds


def test_the_next_red_that_is_followed_is_a_new_stop():
  stop = swung((5.0, 52.0), colours=(OFF,))
  assert stop.look(GREEN_LEFT, OFF, n=6, path=TURNING).released
  assert stop.look(RED, OFF, n=14).track_id == 1
  assert stop.pipe._left_cue_id == -1
  # An on-path release of the new stop clears _left_red just as before.
  assert stop.look(GREEN_LEFT, OFF, n=4).released
  stop.look(GREEN_LEFT, OFF)
  assert stop.pipe._left_red is None
  stop.pipe.tracker.tracks.pop(0)
  assert stop.look(RED, n=14, path=TURNING).track_id == -1


def test_continuation_rejects_straight_release_and_non_crossing_heads():
  # A straight-ahead release cannot be continued off-path when left intent turns on.
  stop = swung()
  assert stop.look(GREEN_LEFT, left=False, n=4).released
  assert not stop.look(GREEN_LEFT, left=True, path=TURNING).released
  # A far (>55 m) or upright head released on-path cannot be continued beside the path.
  for far, upright in ((True, False), (False, True)):
    stop = Stop((1.0, 60.0 if far else 40.0))
    if upright:
      t = stop.pipe.tracker.tracks[0]
      t.box = (t.cx - 5.0, 150.0, t.cx + 5.0, 173.0)
    assert stop.look(RED, kph=20.0, n=12).state == SignalState.red
    assert stop.look(GREEN_LEFT, kph=0.0, n=4).released
    assert not stop.look(GREEN_LEFT, kph=0.0, path=TURNING).released


def test_cue_excluded_from_near_or_weak_cannot_hide_another_red():
  # Cue track excluded from near (cls=OFF) must not block picking up a real red.
  stop = swung((5.0, 41.0), colours=(OFF,))
  assert stop.look(GREEN_LEFT, OFF, n=6, path=TURNING).released
  stop.pipe.tracker.tracks[0].cls = OFF
  out = stop.look(GREEN_LEFT, RED, n=14, path=TURNING)
  assert (out.track_id, out.state) == (2, SignalState.red)
  # Weak arrow vote on the cue track (prob < GREEN_RELEASE_PROB) must not hide another red.
  stop = swung((5.0, 41.0), colours=(OFF,))
  assert stop.look(GREEN_LEFT, OFF, n=6, path=TURNING).released
  stop.look(OFF, RED, n=14, path=TURNING)
  assert stop.pipe._left_light_id == -1
  for _ in range(4):
    stop.pipe.tracker.tracks[0].votes.append((stop.now + STEP, LEFT, 0.3))
    out = stop.look(None, RED, path=TURNING)
  assert (out.track_id, out.state) == (2, SignalState.red)


def test_confirmed_competing_head_survives_a_single_arrow_flicker():
  stop = swung((6.0, 41.0), colours=(GREEN,))
  # Head 2 is confirmed GREEN, then flickers once to LEFT: _competing_light sees
  # latest=LEFT and no red, so only the `confirmed` check catches the competing green.
  stop.look(GREEN_LEFT, GREEN, n=3, path=TURNING)
  assert not stop.look(GREEN_LEFT, LEFT, path=TURNING).released


def test_cue_id_clears_on_green_confirmed_and_interrupt():
  stop = swung()
  assert stop.look(GREEN_LEFT, n=6, path=TURNING).released
  assert stop.pipe._left_cue_id == 1
  stop.pipe.interrupt_release(stop.now)
  assert stop.pipe._left_cue_id == -1
  stop = swung()
  assert stop.look(GREEN_LEFT, n=6, path=TURNING).released
  assert stop.look(GREEN_LEFT, n=15).state == SignalState.greenLeft
  assert stop.pipe._left_cue_id == -1 and stop.pipe._left_red is None


def test_a_new_picture_source_forgets_the_start():
  stop = swung()
  assert stop.look(GREEN_LEFT, n=6, path=TURNING).released
  stop.pipe.reset()
  assert stop.pipe._left_cue_id == -1 and stop.pipe._left_red is None


@pytest.mark.parametrize(("right", "distance"), ((3., 147.), (3., 55.1), (8.1, 40.), (-4.1, 40.)))
def test_beside_release_stays_at_our_crossing(right, distance):
  stop = swung()
  stop.move(1, right, distance)
  assert not stop.look(GREEN_LEFT, n=4, path=TURNING).released


@pytest.mark.parametrize(("age", "distance"), ((10.1, 40.), (0., 147.)))
def test_beside_release_needs_a_recent_nearby_red(age, distance):
  stop = swung()
  stop.pipe._left_red = (stop.now - age, distance, 1, 0.)
  assert not stop.look(GREEN_LEFT, n=4, path=TURNING).released


def test_an_upright_housing_cannot_release_beside_the_path():
  stop = swung()
  track = stop.pipe.tracker.tracks[0]
  track.box = (track.cx - 5., 150., track.cx + 5., 173.)
  assert not stop.look(GREEN_LEFT, n=4, path=TURNING).released


@pytest.mark.parametrize("other", (GREEN, LampClass.YELLOW))
@pytest.mark.parametrize("confirmed", (True, False))
def test_competing_straight_phase_blocks_first_release(other, confirmed):
  stop = swung((6., 41.), colours=(other if confirmed else OFF,))
  stop.look(GREEN_LEFT, other if confirmed else OFF, n=3, path=TURNING)
  assert not stop.look(GREEN_LEFT, other, path=TURNING).released


@pytest.mark.parametrize("flicker", (OFF, LampClass.YELLOW, GREEN, LEFT))
def test_competing_red_survives_a_single_flicker(flicker):
  stop = swung((6., 41.), colours=(OFF,))
  stop.look(GREEN_LEFT, OFF, n=2, path=TURNING)
  stop.look(GREEN_LEFT, RED, path=TURNING)
  assert not stop.look(GREEN_LEFT, flicker, path=TURNING).released
  assert stop.look(GREEN_LEFT, GREEN_LEFT, n=4, path=TURNING).released


@pytest.mark.parametrize("kph", (20., 25., None))
def test_continuation_needs_known_low_speed(kph):
  stop = swung()
  assert stop.look(GREEN_LEFT, n=4, path=TURNING).released
  assert not stop.look(GREEN_LEFT, kph=kph, path=TURNING).released


def test_beside_release_reports_its_support_and_yields_to_a_new_candidate():
  stop = swung((-8., 40.), colours=(OFF,))
  stop.pipe.tracker.tracks[0].det_times.append(stop.now)
  assert stop.look(GREEN_LEFT, OFF, n=4, path=TURNING).released
  assert stop.pipe.last_relevant_det_support == 1
  out = stop.look(GREEN_LEFT, OFF, path=([0., 40.], [0., -8.]))
  assert (out.track_id, out.released, stop.pipe.last_relevant_det_support) == (2, False, 0)


@pytest.mark.parametrize("settled", (True, False))
def test_only_settled_reidentified_red_can_release_beside_path(settled):
  stop = swung()
  child = stop.pipe.tracker.tracks[0]
  child.track_id, child.inherited_from = 2, (1,)
  child.votes.clear()
  if not settled:
    child.inherit_pending_since = stop.now
  for _ in range(4):
    child.votes.append((stop.now + STEP, GREEN_LEFT, 0.95))
    out = stop.look(None, path=TURNING)
  assert out.released == settled
  assert out.track_id == (2 if settled else -1)


def test_weak_left_vote_cannot_hide_a_reconfirmed_red():
  stop = swung()
  assert stop.look(GREEN_LEFT, n=4, path=TURNING).released
  track = stop.pipe.tracker.tracks[0]
  track.votes.clear()
  for i in reversed(range(4)):
    track.votes.append((stop.now - i * STEP, RED, 0.95))
  track.votes.append((stop.now + STEP, LEFT, 0.3))
  out = stop.look(None, path=TURNING)
  assert (out.track_id, out.state, out.released) == (1, SignalState.red, False)


def test_reidentification_keeps_plain_green_history_until_red_is_confirmed_again():
  tracker, odo, pred, parent = _reid_setup()
  for t in (0.05, 0.1, 0.15):
    tracker.record_votes(t, [(parent.track_id, GREEN, 0.5)])
  child = _reid_child(tracker, odo, pred)
  assert child.plain_green_after_red == 3
  tracker.record_votes(0.2, [(child.track_id, RED, 0.9)])
  assert tracker.go_after_red(child.track_id, 0.2)
  assert child.plain_green_after_red == 3
  tracker.note_red_confirmations(0.3, [(child, RED_LEFT, 1.)])
  assert child.plain_green_after_red == 0


@pytest.mark.parametrize("case", (
  "clean", "short", "duplicate", "weak", "late", "interrupted", "detector_only", "graded", "other", "no_red",
  "plain", "bare", "weak_bare", "red", "yellow", "off", "latest_left", "stale",
))
def test_confirmed_green_arrow_evidence(case):
  stop = swung()
  stop.look(GREEN_LEFT, n=20)
  pipe = stop.pipe
  track = pipe.tracker.tracks[0]
  assert pipe.green_arrow_ok(track, stop.now)
  track.votes.clear()
  times = [-0.9, -0.6, -0.3, 0.]
  if case == "short":
    times = [-0.5, -0.4, -0.3, 0.]
  elif case == "duplicate":
    times[1] = times[0]
  elif case == "late":
    times[0] = -1.7
  elif case == "interrupted":
    pipe._release_after = stop.now - 0.8
  elif case == "detector_only":
    pipe.classifier = None
  elif case == "graded":
    pipe.last_red_likely = True
  elif case == "other":
    pipe.confirmed_go_track_id = 2
  elif case == "no_red":
    track.red_confirmed_s = None
  before = {"plain": (GREEN, 0.95), "bare": (LEFT, 0.95), "weak_bare": (LEFT, 0.5),
            "red": (RED, 0.95), "yellow": (LampClass.YELLOW, 0.95)}
  if case in before:
    track.votes.append((stop.now - 1., *before[case]))
  for i, offset in enumerate(times):
    track.votes.append((stop.now + offset, GREEN_LEFT, 0.7 if case == "weak" and i == 1 else 0.95))
  if case in ("off", "latest_left"):
    track.votes.append((stop.now, OFF if case == "off" else LEFT, 0.95))
  assert pipe.green_arrow_ok(track, stop.now + (0.31 if case == "stale" else 0.)) == (case == "clean")


def test_reappearing_own_red_clears_next_crossing_cue_and_holds_red():
  # Layer 2 F1 regression (unseen own red + r5): car stops while own red (30 m, 3 m right)
  # is occluded so next crossing (48 m, 1 m right) latches as cue on a swung path, then own
  # appears as RED -> _without_next_crossing drops the far cue, immediately falls back to
  # own red, and still starts cleanly once own gets its own arrow (r5).
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  # Own light unseen when stopping: next crossing is followed as red first.
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, n=14).track_id == nxt.track_id
  # Path swings and next crossing gets an arrow -> cue latches on next.
  out = stop.look(GREEN_LEFT, n=5, path=TURNING)
  assert out.released and stop.pipe._left_cue_id == nxt.track_id
  # Own light returns as RED while next keeps showing GREEN_LEFT.
  stop.pipe.tracker.tracks = [own, nxt]
  for i in range(60):
    out = stop.look(RED, GREEN_LEFT, path=TURNING)
    if i >= 2:
      assert (out.track_id, out.state, out.released) == (own.track_id, SignalState.red, False)
  assert stop.pipe._left_cue_id == -1 and stop.pipe._left_light_id == own.track_id
  out = stop.look(GREEN_LEFT, GREEN_LEFT, n=4, path=TURNING)
  assert (out.track_id, out.released) == (own.track_id, True)


@pytest.mark.parametrize("left,expected_id", [(True, 1), (False, -1)])
def test_dropped_cue_same_frame_fallback_respects_left_intent(left, expected_id):
  # Same-frame confirmed return of a closer red that causes _without_next_crossing
  # to drop the active cue must fall back immediately only when left intent is active.
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  stop.pipe.tracker.tracks = [nxt]
  stop.look(RED, n=14)
  assert stop.look(GREEN_LEFT, n=5, path=TURNING).released
  # Pre-populate own with fresh confirmed RED votes so it confirms on the very first frame it reappears.
  stop.pipe._own_reds.add(own.track_id)
  own.votes.clear()
  for k in range(4):
    own.votes.append((stop.now - (3 - k) * STEP, RED, 0.95))
  stop.pipe.tracker.tracks = [own, nxt]
  out = stop.look(RED, GREEN_LEFT, kph=0.0, left=left, path=TURNING)
  assert stop.pipe._left_cue_id == -1
  assert stop.pipe._left_light_id == expected_id
  if expected_id == 1:
    assert (out.track_id, out.state, out.released) == (1, SignalState.red, False)


def test_dropped_cue_keeps_existing_left_light_lock():
  # When _left_light_id is already locked to a left-lane red while _without_next_crossing
  # drops the active cue, the post-filter fallback must keep that sticky lock.
  stop = Stop((1.0, 48.0), (6.0, 34.0), (5.0, 23.0))
  nxt, head_a, head_b = stop.pipe.tracker.tracks
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, n=14).track_id == nxt.track_id
  assert stop.look(GREEN_LEFT, n=5, path=TURNING).released
  assert stop.pipe._left_cue_id == nxt.track_id
  for t in (head_a, head_b):
    t.votes.clear()
    for k in range(4):
      t.votes.append((stop.now - (3 - k) * STEP, RED, 0.95))
  stop.pipe._left_light_id = head_a.track_id
  stop.pipe.tracker.tracks = [nxt, head_a, head_b]
  out = stop.look(GREEN_LEFT, RED, RED, kph=0.0, left=True, path=TURNING)
  assert stop.pipe._left_cue_id == -1
  assert stop.pipe._left_light_id == head_a.track_id
  assert (out.track_id, out.state) == (head_a.track_id, SignalState.red)


def test_first_light_guard_blocks_far_next_crossing_cue_and_allows_own_arrow():
  # Layer 1 guard (Opus R2-1/R2-2 + r5): once own red (30 m) has been followed while
  # standing, a covered-own handoff to a >1.4x farther next crossing (48 m) must not
  # start beside the path; when own returns it holds red and starts on its own arrow.
  for far_first in (False, True):
    stop = Stop((1.0, 30.0), (2.0, 48.0))
    own, nxt = stop.pipe.tracker.tracks
    if far_first:
      stop.pipe.tracker.tracks = [nxt]
      assert stop.look(RED, n=14).track_id == nxt.track_id
      stop.pipe.tracker.tracks = [own, nxt]
    assert stop.look(RED, RED, n=20).track_id == own.track_id
    stop.pipe.tracker.tracks = [nxt]
    assert stop.look(RED, n=14).track_id == nxt.track_id
    out = stop.look(GREEN_LEFT, n=8, path=TURNING)
    assert not out.released and stop.pipe._left_cue_id == -1
    stop.pipe.tracker.tracks = [own, nxt]
    for i in range(20):
      out = stop.look(RED, GREEN_LEFT, path=TURNING)
      if i >= 2:
        assert (out.track_id, out.state, out.released) == (own.track_id, SignalState.red, False)
    out = stop.look(GREEN_LEFT, GREEN_LEFT, n=4, path=TURNING)
    assert (out.track_id, out.released) == (own.track_id, True)


@pytest.mark.parametrize(("nxt_distance", "allowed"), ((41.5, True), (42.5, False)))
def test_first_light_guard_distance_boundary_and_reid(nxt_distance, allowed):
  # PAIR_MAX_SIZE (1.4x) boundary on 30 m own red: 40 m (1.33x) allowed, 43 m (1.43x) blocked.
  stop = Stop((1.0, 30.0), (2.0, nxt_distance))
  own, nxt = stop.pipe.tracker.tracks
  assert stop.look(RED, RED, n=20).track_id == own.track_id
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, n=14).track_id == nxt.track_id
  assert stop.look(GREEN_LEFT, n=5, path=TURNING).released == allowed
  if not allowed:
    nxt.track_id, nxt.inherited_from = 9, (2,)
    nxt.votes.clear()
    for _ in range(5):
      nxt.votes.append((stop.now + STEP, GREEN_LEFT, 0.95))
      out = stop.look(None, path=TURNING)
    assert not out.released


@pytest.mark.parametrize("reid", (False, True))
def test_first_light_guard_never_blocks_same_track_or_its_reid_child(reid):
  # Box-size jitter on the same first light (or its settled re-ID child) must never
  # block its own beside-path start even if its estimated distance exceeds 1.4x.
  stop = Stop((3.0, 25.0))
  own = stop.pipe.tracker.tracks[0]
  assert stop.look(RED, n=14).track_id == own.track_id
  stop.move(own.track_id, 3.0, 38.0)
  own.sizes.clear()
  if reid:
    own.track_id, own.inherited_from = 2, (1,)
    own.votes.clear()
    for _ in range(4):
      own.votes.append((stop.now + STEP, GREEN_LEFT, 0.95))
      out = stop.look(None, path=TURNING)
    assert out.released and out.track_id == 2
  else:
    assert stop.look(GREEN_LEFT, n=4, path=TURNING).released


def test_first_light_guard_ignores_rolling_approach_and_upright_pedestrian_light():
  # Approaching under a near head (15 m) at 20 km/h before stopping under a far head
  # (28 m, 1.87x) of the same crossing must not poison _left_first_red.
  stop = Stop((0.5, 15.0), (3.0, 28.0))
  near_head, far_head = stop.pipe.tracker.tracks
  assert stop.look(RED, RED, kph=20.0, n=12).track_id == near_head.track_id
  stop.pipe.tracker.tracks = [far_head]
  assert stop.look(RED, kph=0.0, n=14).track_id == far_head.track_id
  assert stop.look(GREEN_LEFT, kph=0.0, n=4, path=TURNING).released
  # An upright pedestrian housing (12 m, high > wide) followed while standing must not
  # set _left_first_red and block a real horizontal head (35 m).
  stop = Stop((0.5, 12.0), (3.0, 35.0))
  ped, own = stop.pipe.tracker.tracks
  ped.box = (ped.cx - 8.0, 150.0, ped.cx + 8.0, 182.0)
  stop.pipe.tracker.tracks = [ped]
  assert stop.look(RED, kph=0.0, n=14).track_id == ped.track_id
  assert stop.pipe._left_first_red is None
  stop.pipe.tracker.tracks = [own]
  assert stop.look(RED, kph=0.0, n=14).track_id == own.track_id
  assert stop.look(GREEN_LEFT, kph=0.0, n=4, path=TURNING).released


@pytest.mark.parametrize("clear_by", ("reset", "rolling", "on_path_release", "green_confirmed", "no_signal"))
def test_first_light_guard_clears_between_stops(clear_by):
  stop = Stop((3.0, 20.0), (3.0, 45.0))
  near_light, far_light = stop.pipe.tracker.tracks
  stop.pipe.tracker.tracks = [near_light]
  assert stop.look(RED, kph=0.0, n=14).track_id == near_light.track_id
  assert stop.pipe._left_first_red is not None
  if clear_by == "reset":
    stop.pipe.reset()
  elif clear_by == "rolling":
    stop.look(RED, kph=6.0)
  elif clear_by == "on_path_release":
    assert stop.look(GREEN_LEFT, kph=0.0, n=4).released
    stop.look(GREEN_LEFT, kph=0.0)
  elif clear_by == "green_confirmed":
    # Release beside the path so _left_cue_id != -1 and _update_left_light keeps
    # _left_first_red intact until green_confirmed explicitly clears it.
    assert stop.look(GREEN_LEFT, kph=0.0, n=4, path=TURNING).released
    assert stop.pipe._left_cue_id == near_light.track_id and stop.pipe._left_first_red is not None
    assert stop.look(GREEN_LEFT, kph=0.0, n=15, path=STRAIGHT).state == SignalState.greenLeft
  elif clear_by == "no_signal":
    stop.pipe.ego.odo.update(stop.now - 1.0, 10.0, 0.0)
    stop.pipe.ego.odo.update(stop.now, 10.0, 0.0)
    stop.pipe.ego.odo.update(stop.now + STEP, 10.0, 0.0)
    near_light.looks.extend((stop.now + STEP - 0.1 * k, 4.0) for k in (3, 2, 1, 0))
    stop.look(RED, kph=0.0)
    stop.pipe.ego = EgoFrame(odo=EgoOdometry(), focal_px=2648.0, foe_x=964.0, foe_y=600.0, image_w=1928, image_h=1208)
  assert stop.pipe._left_first_red is None
  stop.pipe.tracker.tracks = [far_light]
  assert stop.look(RED, kph=0.0, n=14).track_id == far_light.track_id
  assert stop.look(GREEN_LEFT, kph=0.0, n=4, path=TURNING).released


def test_first_light_guard_captures_nearest_visible_red_after_approach_and_tracks_creep():
  # Opus e6 / g2_approach: braking 30 -> 0 km/h with both reds in sight lets the straight-ahead
  # next crossing (48 m, 1 m right) stay followed even at standstill. _left_first_red must still
  # capture the visible closer own-lane red (30 m, 3 m right) and block next on a swung path.
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  prof = [30.0 - 0.75 * i for i in range(40)]
  tot = sum(prof) / 36.0
  for kph in prof + [0.0] * 20:
    stop.pipe.ego.odo.update(stop.now + STEP, kph / 3.6, 0.0)
    ds = stop.pipe.ego.odo.s - tot
    stop.move(own.track_id, 3.0, max(6.0, 30.0 - ds))
    stop.move(nxt.track_id, 1.0, max(6.0, 48.0 - ds))
    out = stop.look(RED, RED, kph=kph)
  assert out.track_id == nxt.track_id
  assert stop.pipe._left_first_red is not None and stop.pipe._left_first_red[1] == own.track_id
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, kph=0.0, n=14).track_id == nxt.track_id
  assert not stop.look(GREEN_LEFT, kph=0.0, n=8, path=TURNING).released

  # Opus g1 Part B: creeping 8 m at 3.5 km/h (< 5 km/h) while own is occluded closes next
  # from 48 m to 40 m, but subtracting travelled distance keeps own at 22 m (limit 30.8 m < 40 m).
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  assert stop.look(RED, RED, kph=0.0, n=20).track_id == own.track_id
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, kph=0.0, n=14).track_id == nxt.track_id
  for _ in range(82):
    stop.pipe.ego.odo.update(stop.now + STEP, 3.5 / 3.6, 0.0)
    stop.move(nxt.track_id, 1.0, max(6.0, 48.0 - stop.pipe.ego.odo.s))
    stop.look(RED, kph=3.5)
  assert stop.pipe.ego.odo.s >= 7.5
  assert not stop.look(GREEN_LEFT, kph=0.0, n=8, path=TURNING).released

  # Creep distance floor (max(6.0, ...)): after creeping 18 m past a 20 m red (< 5 km/h),
  # floor stays 6.0 m (1.4x = 8.4 m), so 7.5 m releases while 10.0 m stays blocked.
  for dist, allowed in ((7.5, True), (10.0, False)):
    stop = Stop((3.0, 20.0), (3.0, dist))
    own, other = stop.pipe.tracker.tracks
    stop.pipe.tracker.tracks = [own]
    assert stop.look(RED, kph=0.0, n=14).track_id == own.track_id
    stop.pipe.ego.odo.s += 18.0
    stop.pipe.tracker.tracks = [other]
    assert stop.look(RED, kph=0.0, n=14).track_id == other.track_id
    assert stop.look(GREEN_LEFT, kph=0.0, n=5, path=TURNING).released == allowed


def test_first_light_guard_median_blinker_track_id_and_interrupt():
  # 1) Median height (track.sizes) filters a single noisy 15 m spike on a 30 m own red,
  #    so a 40 m (1.33x <= 1.4x) peer still releases (last-look 15 m would falsely block it).
  stop = Stop((1.0, 30.0), (2.0, 40.0))
  own, nxt = stop.pipe.tracker.tracks
  assert stop.look(RED, RED, kph=0.0, n=14).track_id == own.track_id
  stop.move(own.track_id, 1.0, 15.0)
  assert stop.look(RED, RED, kph=0.0).track_id == own.track_id
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, kph=0.0, n=14).track_id == nxt.track_id
  assert stop.look(GREEN_LEFT, kph=0.0, n=5, path=TURNING).released

  # 2) Release-side check uses median height of the releasing track rather than stale _left_red[1]:
  #    nxt is 40 m while red (<= 42 m), then settles at 45 m (> 42 m) when turning GREEN_LEFT.
  stop = Stop((1.0, 30.0), (2.0, 40.0))
  own, nxt = stop.pipe.tracker.tracks
  assert stop.look(RED, RED, kph=0.0, n=14).track_id == own.track_id
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, kph=0.0, n=14).track_id == nxt.track_id
  stop.move(nxt.track_id, 2.0, 45.0)
  nxt.sizes.clear()
  assert not stop.look(GREEN_LEFT, kph=0.0, n=5, path=TURNING).released

  # 3) Guard captures without blinker (left=False) and still blocks after blinker turns on.
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  assert stop.look(RED, RED, kph=0.0, left=False, n=20).track_id == own.track_id
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, kph=0.0, left=True, n=14).track_id == nxt.track_id
  assert not stop.look(GREEN_LEFT, kph=0.0, left=True, n=6, path=TURNING).released

  # 4) Tightening _left_first_red from far (48 m, id 2) to near (30 m, id 1) updates track_id to 1
  #    so track 1 itself keeps same-track immunity under later box jitter (30 m -> 45 m).
  stop = Stop((1.0, 30.0), (2.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, kph=0.0, n=14).track_id == nxt.track_id
  stop.pipe.tracker.tracks = [own, nxt]
  assert stop.look(RED, RED, kph=0.0, n=14).track_id == own.track_id
  assert stop.pipe._left_first_red is not None and stop.pipe._left_first_red[1] == own.track_id
  stop.pipe.tracker.tracks = [own]
  stop.move(own.track_id, 1.0, 45.0)
  own.sizes.clear()
  assert stop.look(GREEN_LEFT, kph=0.0, n=4, path=TURNING).released

  # 5) interrupt_release() and _without_next_crossing cue drop keep _left_first_red intact.
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  assert stop.look(RED, RED, kph=0.0, n=14).track_id == own.track_id
  stop.pipe.interrupt_release(stop.now)
  assert stop.pipe._left_first_red is not None and stop.pipe._left_first_red[1] == own.track_id
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  stop.pipe.tracker.tracks = [nxt]
  assert stop.look(RED, kph=0.0, n=14).track_id == nxt.track_id
  assert stop.look(GREEN_LEFT, kph=0.0, n=5, path=TURNING).released
  stop.pipe._own_reds.add(own.track_id)
  own.votes.clear()
  for k in range(4):
    own.votes.append((stop.now - (3 - k) * STEP, RED, 0.95))
  stop.pipe.tracker.tracks = [own, nxt]
  stop.look(RED, GREEN_LEFT, kph=0.0, left=False, path=TURNING)
  assert stop.pipe._left_cue_id == -1 and stop.pipe._left_first_red is not None
