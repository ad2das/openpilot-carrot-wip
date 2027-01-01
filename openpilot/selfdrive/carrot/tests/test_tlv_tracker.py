"""Tests for the pure carrot TLV tracker / state machine / relevant selection."""
import math

import pytest

from openpilot.selfdrive.carrot.tlv.tracker import (
  RELEVANT_MAX_DISTANCE_M,
  Detection,
  EgoOdometry,
  LampClass,
  SignalState,
  SignalStateMachine,
  Track,
  TrafficLightTracker,
  estimate_distance_m,
  iou,
  lamp_state_for,
  lateral_offset_m,
  match_score,
  path_lateral_m,
  select_relevant,
  select_relevant_tiered,
  track_distance_m,
)

BOX = (100.0, 50.0, 140.0, 90.0)
BOX_SHIFTED = (104.0, 52.0, 144.0, 92.0)


def det(cls=LampClass.RED, score=0.8, box=BOX):
  return Detection(cls=int(cls), score=score, x1=box[0], y1=box[1], x2=box[2], y2=box[3])


def test_iou_and_match_score():
  assert iou(BOX, BOX) == 1.0
  assert iou(BOX, (200.0, 200.0, 240.0, 240.0)) == 0.0
  assert match_score(BOX, BOX) == 1.0
  assert match_score(BOX, BOX_SHIFTED) > 0.0
  assert match_score(BOX, (1000.0, 1000.0, 1040.0, 1040.0)) == 0.0


def test_track_persists_across_views():
  t = TrafficLightTracker()
  matches = t.update(0, [det()], "far", 2648.0)
  assert len(matches) == 1
  first_id = matches[0][1]
  t.update(1, [det(box=BOX_SHIFTED)], "near", 2648.0)
  assert len(t.tracks) == 1
  assert t.tracks[0].track_id == first_id
  assert t.tracks[0].view == "near"
  assert t.tracks[0].hits == 2


def test_red_confirmation_is_3_of_4():
  t = TrafficLightTracker()
  for frame in range(3):
    t.update(frame, [det(LampClass.RED)], "far", 2648.0)
  assert t.tracks[0].confirmed(2) == (int(LampClass.RED), 0.75)
  # A miss inside the 4-frame window still confirms: frames 0,1,3.
  t2 = TrafficLightTracker()
  for frame, dets in ((0, [det(LampClass.RED)]), (1, [det(LampClass.RED)]), (2, []), (3, [det(LampClass.RED)])):
    t2.update(frame, dets, "far", 2648.0)
  assert t2.confirmed(3)[0][1] == int(LampClass.RED)
  # Only 2 of the last 4 frames is not enough.
  t3 = TrafficLightTracker()
  for frame, dets in ((0, [det(LampClass.RED)]), (1, [det(LampClass.RED)]), (2, []), (3, [])):
    t3.update(frame, dets, "far", 2648.0)
  assert t3.confirmed(3) == []


def test_green_confirmation_is_6_of_8():
  t = TrafficLightTracker()
  for frame in range(5):
    t.update(frame, [det(LampClass.GREEN)], "far", 2648.0)
  assert t.confirmed(4) == []
  t.update(5, [det(LampClass.GREEN)], "far", 2648.0)
  confirmed = t.confirmed(5)
  assert len(confirmed) == 1
  assert confirmed[0][1] == int(LampClass.GREEN)
  assert confirmed[0][2] == 0.75  # 6/8


def test_track_dropped_after_misses():
  t = TrafficLightTracker(max_misses=3)
  t.update(0, [det()], "far", 2648.0)
  for frame in range(1, 5):
    t.update(frame, [], "far", 2648.0)
  assert t.tracks == []


def test_lamp_state_mapping():
  assert lamp_state_for(LampClass.RED) == SignalState.red
  assert lamp_state_for(LampClass.RED_YELLOW) == SignalState.red
  assert lamp_state_for(LampClass.RED_LEFT) == SignalState.redLeft
  assert lamp_state_for(LampClass.GREEN) == SignalState.green
  assert lamp_state_for(LampClass.GREEN_LEFT) == SignalState.greenLeft
  assert lamp_state_for(LampClass.LEFT) == SignalState.left
  assert lamp_state_for(LampClass.OFF) is None


def test_state_machine_korean_order():
  m = SignalStateMachine(off_timeout_s=2.0)
  assert m.update(0.0, SignalState.red, 0.75) == (SignalState.red, 0.75)
  # Red cannot jump to yellow; the order is green -> yellow -> red.
  assert m.update(0.1, SignalState.yellow, 0.7) == (SignalState.red, 0.75)
  # Red -> green is the normal start trigger.
  assert m.update(0.2, SignalState.green, 0.75) == (SignalState.green, 0.75)
  # W81: green -> red is accepted even without a yellow frame (perception can
  # miss the yellow phase; a confirmed red must not be vetoed by a stale green).
  assert m.update(0.3, SignalState.red, 0.75) == (SignalState.red, 0.75)
  # Back to green, then the normal green -> yellow -> red order still works.
  assert m.update(0.4, SignalState.green, 0.75) == (SignalState.green, 0.75)
  assert m.update(0.5, SignalState.yellow, 0.7) == (SignalState.yellow, 0.7)
  assert m.update(0.6, SignalState.red, 0.75) == (SignalState.red, 0.75)
  # Red -> left / redLeft are allowed by spec.
  assert m.update(0.7, SignalState.left, 0.75) == (SignalState.left, 0.75)
  assert m.update(0.8, SignalState.red, 0.75) == (SignalState.red, 0.75)
  assert m.update(0.9, SignalState.redLeft, 0.75) == (SignalState.redLeft, 0.75)
  # The red family rejects yellow; only green -> yellow -> red is legal.
  assert m.update(1.0, SignalState.yellow, 0.7) == (SignalState.redLeft, 0.75)


def test_state_machine_steady_green_ends_a_yellow():
  # 12-26 15:29:51: the yellow of a light already passed held for 18 s under the next green one.
  for go in (SignalState.green, SignalState.greenLeft, SignalState.left):
    m = SignalStateMachine()
    m.update(0.0, SignalState.yellow, 0.7)
    for t in (1.0, 1.4, 1.9):
      assert m.update(t, go, 0.8) == (SignalState.yellow, 0.7)
    assert m.update(2.0, go, 0.8) == (go, 0.8)
    assert m.update(2.1, SignalState.yellow, 0.7) == (SignalState.yellow, 0.7)
    assert m.update(2.2, go, 0.8)[0] == SignalState.yellow   # the time starts again


def test_state_machine_short_green_does_not_end_a_yellow():
  m = SignalStateMachine()
  m.update(0.0, SignalState.yellow, 0.7)
  for t in (1.0, 2.0, 3.0):   # broken by the yellow each time
    assert m.update(t, SignalState.green, 0.8)[0] == SignalState.yellow
    assert m.update(t + 0.9, SignalState.yellow, 0.7)[0] == SignalState.yellow
  assert m.update(4.0, SignalState.green, 0.8)[0] == SignalState.yellow
  assert m.update(4.5, None)[0] == SignalState.yellow   # no vote: the time starts again
  assert m.update(5.1, SignalState.green, 0.8)[0] == SignalState.yellow
  assert m.update(5.9, SignalState.left, 0.8)[0] == SignalState.yellow   # the arrow alone: also
  assert m.update(6.8, SignalState.left, 0.8)[0] == SignalState.yellow
  assert m.update(6.85, SignalState.red, 0.8)[0] == SignalState.red


def test_state_machine_green_with_and_without_the_arrow_is_one_light():
  m = SignalStateMachine()
  m.update(0.0, SignalState.yellow, 0.7)
  for t, go in ((1.0, SignalState.green), (1.4, SignalState.greenLeft), (1.8, SignalState.green)):
    assert m.update(t, go, 0.8)[0] == SignalState.yellow
  assert m.update(2.0, SignalState.greenLeft, 0.8)[0] == SignalState.greenLeft


def test_state_machine_green_to_red_without_yellow():
  # W81 incident (187_06484, night): the classifier confirmed RED at 0.9998 but
  # the state machine stayed green because the yellow frame was never seen.
  m = SignalStateMachine(off_timeout_s=2.0)
  assert m.update(0.0, SignalState.green, 0.75) == (SignalState.green, 0.75)
  assert m.update(0.1, SignalState.red, 0.9998) == (SignalState.red, 0.9998)
  # The same rule covers the left-arrow phase: greenLeft -> redLeft.
  m2 = SignalStateMachine(off_timeout_s=2.0)
  assert m2.update(0.0, SignalState.greenLeft, 0.75) == (SignalState.greenLeft, 0.75)
  assert m2.update(0.1, SignalState.redLeft, 0.9998) == (SignalState.redLeft, 0.9998)


def test_state_machine_timeout_to_none():
  m = SignalStateMachine(off_timeout_s=2.0)
  m.update(0.0, SignalState.red, 0.75)
  assert m.state == SignalState.red
  assert m.update(1.9, None)[0] == SignalState.red
  assert m.update(2.1, None) == (SignalState.none, 0.0)


def test_estimate_distance_and_lateral():
  assert math.isclose(estimate_distance_m(35.0, 2648.0), 2648.0 * 0.35 / 35.0)
  assert estimate_distance_m(0.0, 2648.0) == float("inf")
  assert math.isclose(lateral_offset_m(1928 / 2, 1928, 2648.0, 30.0), 0.0)
  assert lateral_offset_m(1928 / 2 + 100, 1928, 2648.0, 26.48) > 0.0
  assert path_lateral_m(20.0, (), ()) == 0.0
  assert math.isclose(path_lateral_m(20.0, [0.0, 10.0, 30.0], [0.0, -1.0, 1.0]), 0.0)


def make_confirmed_track(box, cls=LampClass.GREEN, focal=2648.0):
  t = TrafficLightTracker()
  for frame in range(8):
    t.update(frame, [det(cls, box=box)], "far", focal)
  confirmed = t.confirmed(7)
  assert len(confirmed) == 1
  return confirmed


def test_select_relevant_prefers_path_center():
  # Track A: right in front (centre x = image centre). Track B: off to the side.
  center_box = (944.0, 400.0, 984.0, 440.0)
  side_box = (1500.0, 400.0, 1540.0, 440.0)
  confirmed = make_confirmed_track(center_box) + make_confirmed_track(side_box)
  chosen = select_relevant(
    confirmed, 8, image_width=1928, path_x=(0.0, 10.0, 30.0, 60.0), path_y=(0.0, 0.0, 0.0, 0.0), left_intent=False,
  )
  assert chosen is not None
  assert abs(chosen[0].cx - 964.0) < 1.0
  # A track far off the path is ignored.
  assert select_relevant(
    make_confirmed_track(side_box), 8, image_width=1928,
    path_x=(0.0, 30.0), path_y=(0.0, 0.0), left_intent=False,
  ) is None


def test_select_relevant_measures_from_the_heading():
  # The K5 camera looks 2.5 degrees to the right: the car heads for column 849, 115 px left of the middle.
  # 100 m ahead (9.4 px tall): a light over our lane, and one 4.3 m to the right.
  ours = make_confirmed_track((840.0, 400.0, 858.0, 409.4))
  right = make_confirmed_track((955.0, 400.0, 973.0, 409.4))
  kwargs = dict(image_width=1928, path_x=(0.0, 150.0), path_y=(0.0, 0.0), left_intent=False)
  assert select_relevant(ours + right, 8, **kwargs)[0] is right[0][0]
  assert select_relevant(ours + right, 8, **kwargs, ahead_x=849.0)[0] is ours[0][0]
  assert select_relevant(right, 8, **kwargs, ahead_x=849.0) is None


def test_lights_of_the_own_road_hang_up_to_6_m_to_the_right():
  # 45 m ahead (20.6 px tall), 5 m to the right: the car is in the left lane of a wide road.
  def light(right_m, distance_m=45.0):
    h, cx = 2648.0 * 0.35 / distance_m, 964.0 + right_m * 2648.0 / distance_m
    return make_confirmed_track((cx - h, 300.0, cx + h, 300.0 + h), cls=LampClass.RED)
  kwargs = dict(image_width=1928, path_x=(0.0, 150.0), path_y=(0.0, 0.0), left_intent=False)
  assert select_relevant_tiered(light(5.0), 8, **kwargs, right_side=True) is not None
  assert select_relevant_tiered(light(5.0), 8, **kwargs) is None                                     # not at speed
  assert select_relevant_tiered(light(5.0), 8, **{**kwargs, "left_intent": True}, right_side=True) is None   # _left_lane_heads
  assert select_relevant_tiered(light(-5.0), 8, **kwargs, right_side=True) is None                   # oncoming traffic
  assert select_relevant_tiered(light(7.0), 8, **kwargs, right_side=True) is None
  assert select_relevant_tiered(light(5.0, 80.0), 8, **kwargs, right_side=True) is None
  go = [(light(5.0)[0][0], LampClass.GREEN, 1.0)]
  assert select_relevant_tiered(go, 8, **kwargs, right_side=True) is None                            # maybe of another road
  go[0][0].red_confirmed_s = 1.0
  assert select_relevant_tiered(go, 8, **kwargs, right_side=True) is not None
  go[0][0].inherit_pending_since = 1.0
  assert select_relevant_tiered(go, 8, **kwargs, right_side=True) is None                            # the red of another track so far
  far = [(light(2.0, 139.0)[0][0], LampClass.GREEN, 1.0)]
  assert select_relevant_tiered(far, 8, near_candidates=light(7.0), **kwargs, right_side=True) is not None
  assert select_relevant_tiered(far, 8, near_candidates=light(5.0), **kwargs, right_side=True) is None
  other = [(light(5.0)[0][0], LampClass.GREEN, 1.0)]
  assert select_relevant_tiered(far + other, 8, near_candidates=other, **kwargs, right_side=True)[0] is far[0][0]   # its colour is known
  red = light(0.0, 139.0)
  for near in (light(5.0), other):
    assert select_relevant_tiered(red + other, 8, near_candidates=near, **kwargs, right_side=True)[0] is red[0][0]  # a red always counts
  assert select_relevant_tiered(far + light(-3.5, 150.0), 8, near_candidates=light(5.0), **kwargs, right_side=True) is None   # beside the road
  ahead, right = light(2.0), light(5.0)
  assert select_relevant_tiered(ahead + right, 8, **kwargs, right_side=True)[0] is ahead[0][0]
  assert select_relevant_tiered(right, 8, near_candidates=ahead, **kwargs, right_side=True) is None  # its colour is not known yet


def test_select_relevant_left_intent_prefers_arrow():
  plain_box = (944.0, 400.0, 984.0, 440.0)        # on the path
  arrow_box = (1100.0, 400.0, 1140.0, 440.0)      # ~1.2 m right of the path
  plain = make_confirmed_track(plain_box, cls=LampClass.GREEN)
  arrow = make_confirmed_track(arrow_box, cls=LampClass.GREEN_LEFT)
  without_intent = select_relevant(
    plain + arrow, 8, image_width=1928, path_x=(0.0, 30.0), path_y=(0.0, 0.0), left_intent=False,
  )
  assert without_intent is not None and abs(without_intent[0].cx - 964.0) < 1.0
  with_intent = select_relevant(
    plain + arrow, 8, image_width=1928, path_x=(0.0, 30.0), path_y=(0.0, 0.0), left_intent=True,
  )
  assert with_intent is not None
  assert with_intent[1] == int(LampClass.GREEN_LEFT)


def _track_with_votes(votes, cls=LampClass.RED, box=BOX):
  t = TrafficLightTracker()
  t.update(0, [det(cls, box=box)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  for when, vote_cls, prob in votes:
    t.record_votes(when, [(track.track_id, int(vote_cls), prob)])
  return t, track


def test_classifier_votes_confirm_red_by_time():
  t, track = _track_with_votes([(0.0, LampClass.RED, 0.9), (0.2, LampClass.RED, 0.9)])
  assert track.classifier_confirmed(0.2) is None  # two votes are not enough
  t.record_votes(0.4, [(track.track_id, int(LampClass.RED), 0.9)])
  assert track.classifier_confirmed(0.4) == (int(LampClass.RED), 1.0)
  # Votes age out of the red window: no fresh votes, no confirmation.
  assert track.classifier_confirmed(1.2) is None


def test_classifier_red_confirm_uses_the_1_2s_window():
  # W121 L1b: three red votes spread over 1.0 s (t=0, 0.5, 1.0) confirm at
  # now=1.0; the 0.6 s window would have seen only the last vote.
  t, track = _track_with_votes([(0.0, LampClass.RED, 0.9), (0.5, LampClass.RED, 0.9)])
  t.record_votes(1.0, [(track.track_id, int(LampClass.RED), 0.9)])
  assert track.classifier_confirmed(1.0) == (int(LampClass.RED), 1.0)
  # At 1.25 the t=0 vote has aged out (strict >): only the 0.5 and 1.0 votes
  # remain inside the window, so there is no confirmation.
  assert track.classifier_confirmed(1.25) is None


def test_classifier_green_veto_uses_the_confirm_window():
  # One green vote anywhere inside the 1.2 s window blocks red confirmation
  # even though three red votes are present (W121 L1b window change).
  t, track = _track_with_votes([(0.0, LampClass.RED, 0.9), (0.5, LampClass.RED, 0.9)])
  t.record_votes(0.3, [(track.track_id, int(LampClass.GREEN), 0.9)])
  t.record_votes(1.0, [(track.track_id, int(LampClass.RED), 0.9)])
  assert track.classifier_confirmed(1.0) is None


def test_classifier_green_vote_blocks_red_confirmation():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.RED)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  red, green = int(LampClass.RED), int(LampClass.GREEN)
  t.record_votes(0.0, [(track.track_id, red, 0.9)])
  t.record_votes(0.2, [(track.track_id, red, 0.9)])
  t.record_votes(0.4, [(track.track_id, green, 0.8)])
  assert track.classifier_confirmed(0.4) is None
  # Once the green ages out of the 1.2 s confirm window (at now >= 1.6), three
  # fresh reds confirm; two fresh reds are not enough.
  t.record_votes(1.2, [(track.track_id, red, 0.9)])
  t.record_votes(1.4, [(track.track_id, red, 0.9)])
  assert track.classifier_confirmed(1.6) is None
  t.record_votes(1.7, [(track.track_id, red, 0.9)])
  assert track.classifier_confirmed(1.7) == (red, 1.0)


def test_classifier_green_needs_four_votes_in_1_6s_with_span():
  # W143: 4 green votes inside 1.6 s spanning >= 0.6 s confirm.
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.GREEN)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  green = int(LampClass.GREEN)
  for i, when in enumerate((0.0, 0.3, 0.6, 0.9)):
    t.record_votes(when, [(track.track_id, green, 0.8)])
  assert track.classifier_confirmed(0.9) == (green, 1.0)
  # Three votes are not enough.
  t3 = TrafficLightTracker()
  t3.update(0, [det(LampClass.GREEN)], "far", 2648.0, now=0.0)
  tr3 = t3.tracks[0]
  for when in (0.0, 0.3, 0.6):
    t3.record_votes(when, [(tr3.track_id, green, 0.8)])
  assert tr3.classifier_confirmed(0.6) is None
  # Four votes spanning only 0.3 s are not enough.
  t4 = TrafficLightTracker()
  t4.update(0, [det(LampClass.GREEN)], "far", 2648.0, now=0.0)
  tr4 = t4.tracks[0]
  for when in (0.0, 0.1, 0.2, 0.3):
    t4.record_votes(when, [(tr4.track_id, green, 0.8)])
  assert tr4.classifier_confirmed(0.3) is None


def test_classifier_green_rejects_red_family_in_window():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.GREEN)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  green, red = int(LampClass.GREEN), int(LampClass.RED)
  for when in (0.0, 0.3, 0.6, 0.9):
    t.record_votes(when, [(track.track_id, green, 0.8)])
  t.record_votes(1.0, [(track.track_id, red, 0.9)])
  assert track.classifier_confirmed(1.0) is None


def test_classifier_green_left_tie_uses_latest_vote():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.GREEN)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  green, green_left = int(LampClass.GREEN), int(LampClass.GREEN_LEFT)
  for when, cls in ((0.0, green), (0.3, green), (0.6, green_left), (0.9, green_left)):
    t.record_votes(when, [(track.track_id, cls, 0.9)])
  assert track.classifier_confirmed(0.9) == (green_left, 1.0)


def test_classifier_left_group_confirms_left():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.LEFT)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  left = int(LampClass.LEFT)
  for when in (0.0, 0.3, 0.6, 0.9):
    t.record_votes(when, [(track.track_id, left, 0.9)])
  assert track.classifier_confirmed(0.9) == (left, 1.0)


def test_classifier_yellow_still_needs_six_votes_in_1_2s():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.YELLOW)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  yellow = int(LampClass.YELLOW)
  for i in range(5):
    t.record_votes(i * 0.2, [(track.track_id, yellow, 0.9)])
  assert track.classifier_confirmed(0.8) is None
  t.record_votes(1.0, [(track.track_id, yellow, 0.9)])
  assert track.classifier_confirmed(1.0) == (yellow, 1.0)


def test_classifier_red_likely_uses_latest_strong_vote():
  t, track = _track_with_votes([(0.0, LampClass.RED, 0.9)])
  assert track.classifier_red_likely(0.2) is True
  assert track.classifier_red_likely(0.7) is False  # vote older than the window
  t.record_votes(1.0, [(track.track_id, int(LampClass.RED), 0.5)])  # weak vote
  assert track.classifier_red_likely(1.0) is False
  t.record_votes(1.2, [(track.track_id, int(LampClass.GREEN), 0.9)])  # latest is green
  assert track.classifier_red_likely(1.2) is False


def test_votes_keep_a_track_alive_beyond_misses():
  plain = TrafficLightTracker(max_misses=2)
  plain.update(0, [det()], "far", 2648.0, now=0.0)
  for frame in range(1, 6):
    plain.update(frame, [], "far", 2648.0, now=0.05 * frame)
  assert plain.tracks == []  # no votes: the plain miss budget applies

  voted = TrafficLightTracker(max_misses=2)
  voted.update(0, [det()], "far", 2648.0, now=0.0)
  track_id = voted.tracks[0].track_id
  for frame in range(1, 6):
    voted.update(frame, [], "far", 2648.0, now=0.05 * frame)
    voted.record_votes(0.05 * frame, [(track_id, int(LampClass.RED), 0.9)])
  assert len(voted.tracks) == 1 and voted.tracks[0].track_id == track_id
  # Vote expiry eventually drops a stale track that the detector lost.
  for frame in range(6, 30):
    voted.update(frame, [], "far", 2648.0, now=0.05 * frame)
  assert voted.tracks == []


def test_confirm_track_prefers_red_and_keeps_the_detector_belt():
  t = TrafficLightTracker()
  for frame in range(6):
    t.update(frame, [det(LampClass.GREEN)], "far", 2648.0, now=0.1 * frame)
  track = t.tracks[0]
  # No classifier votes: the detector M-of-N belt behaves like today.
  result = t.confirm_track(track, 5, 0.5, use_classifier=True)
  assert result is not None and result[0] == int(LampClass.GREEN)
  # Three red votes override a green detector history (safety first).
  for i in range(3):
    t.record_votes(1.0 + 0.2 * i, [(track.track_id, int(LampClass.RED), 0.9)])
  assert t.confirm_track(track, 5, 1.4, use_classifier=True) == (int(LampClass.RED), 1.0)
  # The classifier-less path is byte-identical to the detector belt.
  assert t.confirm_track(track, 5, 1.4, use_classifier=False) == (int(LampClass.GREEN), 0.75)


# ---------------------------------------------------------------------------
# W74D (B2): same-track goAfterRed window
# ---------------------------------------------------------------------------

OTHER_BOX = (600.0, 300.0, 640.0, 340.0)


def test_go_after_red_same_track_red_confirmed_then_green():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.RED)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  t.note_red_confirmations(0.0, [(track, int(LampClass.RED), 1.0)])
  assert t.go_after_red(track.track_id, 0.5) is True


def test_go_after_red_other_tracks_green_is_false():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.RED)], "far", 2648.0, now=0.0)
  t.update(1, [det(LampClass.GREEN, box=OTHER_BOX)], "far", 2648.0, now=0.05)
  assert len(t.tracks) == 2
  red_track = next(track for track in t.tracks if track.cx < 500.0)
  green_track = next(track for track in t.tracks if track.cx >= 500.0)
  t.note_red_confirmations(0.05, [(red_track, int(LampClass.RED), 1.0)])
  assert t.go_after_red(red_track.track_id, 1.0) is True
  assert t.go_after_red(green_track.track_id, 1.0) is False


def test_go_after_red_without_prior_red_is_false():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.GREEN)], "far", 2648.0, now=0.0)
  assert t.go_after_red(t.tracks[0].track_id, 0.0) is False
  assert t.go_after_red(123456, 0.0) is False  # unknown track id


def test_go_after_red_window_is_120s():
  t = TrafficLightTracker()
  t.update(0, [det(LampClass.RED)], "far", 2648.0, now=0.0)
  track = t.tracks[0]
  # redLeft is red-family: it also refreshes the window (Korean left phase).
  t.note_red_confirmations(10.0, [(track, int(LampClass.RED_LEFT), 1.0)])
  assert t.go_after_red(track.track_id, 130.0) is True    # exactly 120 s
  assert t.go_after_red(track.track_id, 130.001) is False  # beyond the window


# ---------------------------------------------------------------------------
# W101: odometry-decayed track distance and the relevance gate
# ---------------------------------------------------------------------------

def box_at(distance_m, *, focal=2648.0, cx=964.0, top=300.0):
  """Full-frame box whose height encodes distance_m; centred on the path."""
  h = focal * 0.35 / distance_m
  return (cx - 0.5 * h, top, cx + 0.5 * h, top + h)


def _track_at(distance_m, *, focal=2648.0, anchor_s=0.0):
  track = Track(track_id=1, first_frame=0, last_frame=0, cls=int(LampClass.RED), score=0.9,
                box=box_at(distance_m, focal=focal), view="far", focal_px=focal)
  track.anchor_box = track.box
  track.anchor_s = anchor_s
  return track


def test_track_distance_m_decays_with_ego_travel():
  track = _track_at(150.0)
  odo = EgoOdometry()
  # No odometry (or no travel yet): the stale anchor estimate.
  assert track_distance_m(track, None) == pytest.approx(150.0, rel=0.02)
  assert track_distance_m(track, odo) == pytest.approx(150.0, rel=0.02)
  odo.s = 40.0
  assert track_distance_m(track, odo) == pytest.approx(110.0, rel=0.02)
  # Negative travel (anchor ahead of the odometer) clamps to zero.
  odo.s = -5.0
  assert track_distance_m(track, odo) == pytest.approx(150.0, rel=0.02)


def test_track_distance_m_inf_for_unusable_anchor_box():
  track = _track_at(150.0)
  track.anchor_box = (900.0, 300.0, 940.0, 300.4)  # height < 0.5 px
  odo = EgoOdometry()
  odo.s = 40.0
  assert track_distance_m(track, odo) == float("inf")


def test_anchor_refreshes_on_every_matched_detection():
  t = TrafficLightTracker()
  odo = EgoOdometry()
  t.update(0, [det(LampClass.RED, box=box_at(150.0))], "far", 2648.0, now=0.0,
           anchor=(odo.s, odo.psi, 0.0))
  track = t.tracks[0]
  assert track.anchor_box == pytest.approx(box_at(150.0))
  assert track.anchor_s == pytest.approx(0.0)
  odo.s = 40.0
  t.update(1, [det(LampClass.RED, box=box_at(110.0))], "far", 2648.0, now=2.0,
           anchor=(odo.s, odo.psi, 2.0))
  assert len(t.tracks) == 1
  assert track.anchor_box == pytest.approx(box_at(110.0))
  assert track.anchor_s == pytest.approx(40.0)
  assert track_distance_m(track, odo) == pytest.approx(110.0, rel=0.02)


def test_select_relevant_gate_uses_odometry():
  track = _track_at(150.0)
  entry = [(track, int(LampClass.RED), 0.75)]
  kwargs = dict(image_width=1928, path_x=(0.0, 200.0), path_y=(0.0, 0.0), left_intent=False)
  # Stale 150 m estimate: outside the 120 m gate without odometry.
  assert select_relevant(entry, 0, **kwargs) is None
  odo = EgoOdometry()
  odo.s = 40.0  # 150 - 40 = 110 m -> inside the gate
  chosen = select_relevant(entry, 0, **kwargs, odo=odo)
  assert chosen is not None and chosen[0] is track


def test_select_relevant_default_gate_is_the_module_constant():
  import inspect
  assert (inspect.signature(select_relevant).parameters["max_distance_m"].default
          == RELEVANT_MAX_DISTANCE_M)
  # Behavioural bound: a stale 130 m track is out of the default gate; only
  # odometry travel (130 - 30 = 100 m) brings it in.
  track = _track_at(130.0)
  entry = [(track, int(LampClass.RED), 0.75)]
  kwargs = dict(image_width=1928, path_x=(0.0, 200.0), path_y=(0.0, 0.0), left_intent=False)
  assert select_relevant(entry, 0, **kwargs) is None
  odo = EgoOdometry()
  odo.s = 30.0
  assert select_relevant(entry, 0, **kwargs, odo=odo) is not None


# --- W139c: detector support for the fast-road phantom gate -------------------

def test_det_support_counts_matches_and_creation():
  t = TrafficLightTracker()
  t.update(0, [det()], "far", 2648.0, now=100.0)   # creation counts
  t.update(1, [det(box=BOX_SHIFTED)], "far", 2648.0, now=101.0)
  track = t.tracks[0]
  assert track.det_support(101.0) == 2
  assert track.det_support(100.5) == 1             # creation only


def test_det_support_excludes_older_than_window():
  from openpilot.selfdrive.carrot.tlv.tracker import DET_SUPPORT_WINDOW_S
  t = TrafficLightTracker()
  t.update(0, [det()], "far", 2648.0, now=100.0)
  t.update(10, [det(box=BOX_SHIFTED)], "far", 2648.0, now=100.0 + DET_SUPPORT_WINDOW_S + 0.1)
  track = t.tracks[0]
  assert track.det_support(100.0 + DET_SUPPORT_WINDOW_S + 0.1) == 1


def test_det_support_appends_nothing_when_now_is_none():
  t = TrafficLightTracker()
  t.update(0, [det()], "far", 2648.0)              # now=None
  t.update(1, [det(box=BOX_SHIFTED)], "far", 2648.0)
  assert list(t.tracks[0].det_times) == []
  assert t.tracks[0].det_support(0.0) == 0