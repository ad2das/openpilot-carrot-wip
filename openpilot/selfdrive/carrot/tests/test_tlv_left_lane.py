"""Waiting to turn left: the heads hang over the lanes to the right, outside the corridor of the driving path."""
import pytest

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

  def look(self, *classes, kph: float = 0.0, left: bool = True, n: int = 1, path=STRAIGHT):
    for _ in range(n):
      self.now += STEP
      for track, cls in zip(self.pipe.tracker.tracks, classes, strict=True):
        if cls is not None:
          track.votes.append((self.now, cls, 0.95))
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
