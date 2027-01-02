"""A left turn from a stop, from the message of the lights to the start: CarrotServ.update_navi and CarrotPlanner._update_carrot_man.

The lane is unknown when the blinker comes on only after the stop (01-01: three of three left turns, all started with the gas)."""
from types import SimpleNamespace

import pytest

from test_tlv_fusion import frozen_clock, gate_sm, planner_for_gate, tlv_message  # noqa: F401
from test_tlv_left_lane import STEP, STRAIGHT, TURNING, Stop
from test_tlv_relevant_box import _make_publish_runner
from test_tlv_top_exit import PublishSM, _car_state, publish_serv

import openpilot.selfdrive.carrot.carrot_functions as carrot_functions
import openpilot.selfdrive.carrot.carrot_man_input as carrot_man_input
import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
from openpilot.selfdrive.carrot.carrot_functions import XState
from openpilot.selfdrive.carrot.tlv.tracker import LampClass, SignalState

RED, GREEN, RED_LEFT, GREEN_LEFT, LEFT, OFF = (int(c) for c in (LampClass.RED, LampClass.GREEN, LampClass.RED_LEFT, LampClass.GREEN_LEFT,
                                                                LampClass.LEFT, LampClass.OFF))


class Car:
  """Stands at a red with the left blinker on since the stop. The model is ready to go unless told otherwise."""

  def __init__(self, monkeypatch) -> None:
    self.now = 100.0
    for module in (carrot_serv, carrot_functions, carrot_man_input):
      monkeypatch.setattr(module.time, "monotonic", lambda: self.now)
    self.serv, self.sent = publish_serv(monkeypatch)
    monkeypatch.setattr(self.serv.params, "get", lambda key: str({"TrafficLightDetectMode": 2, "CarrotTlvStopGo": 1}.get(key, 0)))
    self.planner = planner_for_gate(stop_sign=False)
    self.planner.trafficState_carrot = self.planner.trafficState_carrot_src = 0
    self.look("red", RED, n=20)
    assert (self.planner.trafficState_carrot, self.planner.trafficState_carrot_src) == (1, 1)

  def look(self, state, vote, released=False, n=1, left=True, right=False, clear=True, gas=False) -> bool:
    """n looks of the lights (two updates of the car each). Has the car started?"""
    for _ in range(n):
      msg = tlv_message(state, conf=0.9, go_after_red=state not in ("red", "redLeft") or vote == RED_LEFT, vote=vote)
      msg.relevantVoteProb, msg.relevantVoteAgeMs, msg.relevantReleased = 0.95, 60, released
      msg.releaseMovement = "left" if released else "none"
      msg.greenArrow = left and vote == GREEN_LEFT and (released or state == "greenLeft")
      self.receive(msg, left, right, clear, gas)
    return self.planner.xState == XState.e2eCruise

  def receive(self, msg, left=True, right=False, clear=True, gas=False, valid=True, updated=True, v_ego=0.0):
    for fresh in (True, False):
      self.now += 0.05
      car = _car_state(v_ego=v_ego)
      car.leftBlinker, car.rightBlinker, car.gasPressed = left, right, gas
      sm = PublishSM(carrotTlv=msg, carState=car, selfdriveState=SimpleNamespace(distanceTraveled=0.),
                     longitudinalPlan=SimpleNamespace(trafficState=2 if clear else 1, xState=SimpleNamespace(raw=5)))
      sm.logMonoTime = dict.fromkeys(sm, int(self.now * 1e9))
      sm.updated["carrotTlv"] = fresh and updated
      sm.valid["carrotTlv"] = valid
      self.serv.update_navi("", sm, SimpleNamespace(send=lambda name, message: self.sent.update({name: message})), 0., [], [], 0.,
                            "gpsLocationExternal")
      self.planner.last_model_stop_sign = not clear
      if not clear:
        self.planner.model_stop_clear_since = None
      elif self.planner.model_stop_clear_since is None:
        self.planner.model_stop_clear_since = self.now
      sent = self.sent["carrotMan"].carrotMan
      sent.desiredSpeed = 60
      plan = gate_sm(sent, left=left, right=right, gas=gas)
      plan.recv_time["carrotMan"] = self.now
      self.planner._update_carrot_man(plan, v_ego, 60.0)
    return self.planner.xState == XState.e2eCruise


@pytest.mark.parametrize(("state", "released"), (("red", True), ("greenLeft", False)))
def test_green_and_arrow_at_once_start_the_car_in_any_lane(monkeypatch, state, released):
  assert Car(monkeypatch).look(state, GREEN_LEFT, released, n=3)


@pytest.mark.parametrize(("state", "vote", "released"), (
  ("red", LEFT, True), ("left", LEFT, False), ("redLeft", RED_LEFT, False),
  ("greenLeft", LEFT, False),           # the newest look shows the arrow alone
  ("redLeft", GREEN_LEFT, False), ("left", GREEN_LEFT, False),   # one look that differs
  ("greenLeft", GREEN, False), ("green", GREEN, False), ("red", GREEN, True),
))
def test_an_arrow_or_a_green_alone_start_nothing_when_the_lane_is_not_known(monkeypatch, state, vote, released):
  assert not Car(monkeypatch).look(state, vote, released, n=30)


@pytest.mark.parametrize("kw", ({"right": True}, {"clear": False}))
def test_the_other_conditions_of_a_start_stay(monkeypatch, kw):
  assert not Car(monkeypatch).look("greenLeft", GREEN_LEFT, n=10, **kw)


def test_a_dark_look_ends_the_permission(monkeypatch):
  car = Car(monkeypatch)
  assert not car.look("greenLeft", GREEN_LEFT, n=3, clear=False)
  assert not car.look("greenLeft", OFF, n=2)   # the model has to be clear for 0.6 s
  assert not car.look("greenLeft", OFF, n=8)


@pytest.mark.parametrize("between", (("red", RED), ("left", LEFT), ("redLeft", RED_LEFT)))
def test_the_permission_ends_with_the_lamps_that_gave_it(monkeypatch, between):
  car = Car(monkeypatch)
  assert not car.look("greenLeft", GREEN_LEFT, n=3, clear=False)
  assert not car.look(*between, n=12, clear=False)
  assert not car.look("left", OFF, n=20)


@pytest.mark.parametrize("reason", ("invalid", "none", "right", "expired"))
def test_pending_start_cannot_use_old_permission(monkeypatch, reason):
  car = Car(monkeypatch)
  assert not car.look("greenLeft", GREEN_LEFT, n=3, clear=False, right=reason == "right")
  assert car.sent["carrotMan"].carrotMan.tlvGreenArrow
  for _ in range(10):
    assert not car.receive(tlv_message("none", vote=OFF), valid=reason != "invalid", updated=reason != "expired")
  assert not car.sent["carrotMan"].carrotMan.tlvGreenArrow


def test_release_latch_without_a_fresh_combined_vote_loses_permission(monkeypatch):
  car = Car(monkeypatch)
  assert not car.look("red", RED, n=5, clear=False)
  assert not car.look("red", GREEN_LEFT, released=True)
  assert car.sent["carrotMan"].carrotMan.tlvGreenArrow
  # Must drop immediately on the next sample (before TLV_CUE_ACTIVE_S expires).
  assert not car.look("red", GREEN, released=True, n=1)
  assert car.serv.tlv_release_latched and not car.sent["carrotMan"].carrotMan.tlvGreenArrow
  assert not car.look("red", GREEN, released=True, n=9)
  assert car.serv.tlv_release_latched and not car.sent["carrotMan"].carrotMan.tlvGreenArrow


@pytest.mark.parametrize("case", ("early", "confirmed", "three", "evicted", "tie", "weak", "mixed"))
def test_late_blinker_from_classifier_votes_through_planner(monkeypatch, case):
  car = Car(monkeypatch)
  stop = Stop((1., 40.))
  stop.now = car.now
  runner, sent = _make_publish_runner(-1, None)
  runner.pipeline = stop.pipe
  runner._left_intent = lambda: True

  def publish(vote, prob=0.95, path=STRAIGHT):
    stop.pipe.tracker.record_votes(stop.now + 0.1, [(1, vote, prob)])
    stop.look(None, path=path)
    car.now = stop.now
    runner._publish("running", "")
    msg = sent[-1][1].carrotTlv
    started = car.receive(msg)
    return msg, started

  for _ in range(15):
    publish(RED)
  if case == "early":
    for _ in range(4):
      msg, started = publish(GREEN_LEFT, path=TURNING)
    assert msg.relevantReleased and str(msg.releaseMovement) == "left" and msg.greenArrow and started
    return

  # For the confirmation-only cases, deliver just the final arrow to the waiting car.
  for _ in range({"three": 3, "evicted": 23, "tie": 26}.get(case, 0)):
    assert not publish(GREEN)[1]
  votes = [GREEN_LEFT] * (40 if case == "evicted" else 20)
  if case == "tie":
    votes = [OFF] * 7 + [int(c) for c in "4422422244"]
  if case == "mixed":
    votes[-3] = LEFT
  for i, vote in enumerate(votes):
    prob = 0.42 if case in ("weak", "tie") and i == len(votes) - 1 else 0.95
    if case in ("confirmed", "mixed", "weak") and i < len(votes) - 1:
      stop.look(vote)
    else:
      msg, started = publish(vote, prob)
      if case != "confirmed":
        assert not msg.greenArrow and not started
  track = stop.pipe.tracker.tracks[0]
  assert stop.pipe.last_state == SignalState.greenLeft and msg.goAfterRed
  assert stop.pipe.green_arrow_ok(track, stop.now) == (case == "confirmed")
  assert msg.greenArrow == started == (case == "confirmed")
  if case == "evicted":
    assert all(cls == GREEN_LEFT for _, cls, _ in track.votes)
    assert stop.pipe.release_votes(track, stop.now, True)[1][1] == LEFT


@pytest.mark.parametrize(("state", "source", "lifetime", "expected"), (
  (3, 1, 0.3, True), (3, 1, -0.1, False), (3, 0, 0.3, False),
  (0, 0, 0.3, False), (1, 1, 0.3, False), (2, 1, 0.3, False), (4, 1, 0.3, False),
))
def test_arrow_publication_checks_final_state_source_and_deadline(monkeypatch, state, source, lifetime, expected):
  car = Car(monkeypatch)
  monkeypatch.setattr(car.serv, "_update_tlv_fusion", lambda _sm: None)
  monkeypatch.setattr(car.serv, "_update_cmd", lambda: None)
  car.serv.traffic_state, car.serv.traffic_state_src = state, source
  car.serv.tlv_green_arrow = True
  car.serv.tlv_green_arrow_until = car.now + lifetime
  car.receive(tlv_message("none"))
  assert car.sent["carrotMan"].carrotMan.tlvGreenArrow == expected


@pytest.mark.parametrize("case", ("off", "mixed", "stale", "before_turn", "before_turn_confirmed", "suspended", "straight", "straight_release"))
def test_daemon_requires_live_combined_release(monkeypatch, case):
  car = Car(monkeypatch)
  stop = Stop((1., 40.))
  stop.look(RED, n=15)
  if case == "before_turn_confirmed":
    out = stop.look(GREEN_LEFT, n=20)
    assert out.state == SignalState.greenLeft
  elif case == "straight_release":
    out = stop.look(GREEN_LEFT, left=False, n=4)
    assert out.released
  else:
    if case == "mixed":
      stop.look(LEFT, path=TURNING)
    out = stop.look(GREEN_LEFT, n=3 if case == "mixed" else 4, path=TURNING)
    assert out.released
    if case == "off":
      assert stop.look(OFF, path=TURNING).released
  runner, sent = _make_publish_runner(-1, None)
  runner.pipeline = stop.pipe
  runner._left_intent = lambda: case not in ("straight", "straight_release")
  runner._is_before_turn = lambda: case in ("before_turn", "before_turn_confirmed")
  car.now = stop.now + (0.31 if case == "stale" else 0.)
  runner._publish("suspended" if case == "suspended" else "running", "")
  msg = sent[-1][1].carrotTlv
  assert not msg.greenArrow
  if case == "mixed":
    assert msg.relevantVoteCls == LEFT
  if case == "off":
    assert msg.relevantReleased and str(msg.releaseMovement) == "none"
  if case == "straight_release":
    assert msg.relevantReleased and str(msg.releaseMovement) == "straight"


@pytest.mark.parametrize("pre_stop_blinker", (True, False))
def test_reappearing_own_red_publishes_red_and_veto_through_planner(monkeypatch, pre_stop_blinker):
  # Layer 2 F1 end-to-end regression (unseen own + r5): car stops while own red (30 m)
  # is occluded so next crossing (48 m) releases on a swung path; once own red appears,
  # CarrotServ and CarrotPlanner publish red and keep red_veto on every confirmed look,
  # then start cleanly once own gets its own arrow (both pre-stop and late blinker).
  car = Car(monkeypatch)
  car.planner.left_blinker_pre_stop = pre_stop_blinker
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  runner, sent = _make_publish_runner(-1, None)
  runner.pipeline = stop.pipe
  runner._left_intent = lambda: True
  runner._is_before_turn = lambda: False

  def step(tracks, classes, path=STRAIGHT, clear=True):
    stop.pipe.tracker.tracks = tracks
    stop.now = car.now - STEP
    stop.look(*classes, path=path)
    runner._publish("running", "")
    msg = sent[-1][1].carrotTlv
    car.receive(msg, left=True, clear=clear)
    return car.sent["carrotMan"].carrotMan

  # Own red occluded when stopping; next crossing is followed red first.
  for _ in range(14):
    step([nxt], (RED,), path=STRAIGHT, clear=False)
  for _ in range(5):
    step([nxt], (GREEN_LEFT,), path=TURNING, clear=True)
  red_published = 0
  red_veto = 0
  for i in range(60):
    cm = step([own, nxt], (RED, GREEN_LEFT), path=TURNING, clear=True)
    if i >= 3:
      red_published += int(cm.trafficState == 1 and cm.trafficStateSrc == 1)
      red_veto += int(bool(car.planner.tlv_red_veto))
  assert red_published == 57 and red_veto == 57
  # Own arrow arrives -> planner starts cleanly (r5).
  started = False
  for _ in range(15):
    step([own, nxt], (GREEN_LEFT, GREEN_LEFT), path=TURNING, clear=True)
    if car.planner.xState == XState.e2eCruise:
      started = True
      break
  assert started


@pytest.mark.parametrize("pre_stop_blinker", (True, False))
@pytest.mark.parametrize("delay_looks", (15, 25))
def test_first_light_guard_blocks_e4_false_start_and_acceleration_through_planner(monkeypatch, pre_stop_blinker, delay_looks):
  # Opus R2-2 / e4 end-to-end regression: own red (30 m) seen while standing, then
  # covered while next crossing (48 m) turns GREEN_LEFT on a swung path. Even if the
  # car would accelerate at 1.2 m/s^2 on a planner start and own red returns 1.5-2.5 s
  # later, the first-light guard blocks the false start so speed stays 0 km/h and red
  # + veto stay active until own gets its own arrow.
  car = Car(monkeypatch)
  car.planner.left_blinker_pre_stop = pre_stop_blinker
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  runner, sent = _make_publish_runner(-1, None)
  runner.pipeline = stop.pipe
  runner._left_intent = lambda: True
  runner._is_before_turn = lambda: False

  v_mps = 0.0
  false_started = False

  def step(tracks, classes, path=STRAIGHT, clear=True):
    nonlocal v_mps, false_started
    stop.pipe.tracker.tracks = tracks
    stop.now = car.now - STEP
    stop.pipe.ego.odo.update(stop.now, v_mps, 0.0)
    dist_s = stop.pipe.ego.odo.s
    if own in tracks:
      stop.move(own.track_id, 3.0, max(6.0, 30.0 - dist_s))
    if nxt in tracks:
      stop.move(nxt.track_id, 1.0, max(6.0, 48.0 - dist_s))
    stop.look(*classes, kph=v_mps * 3.6, path=path)
    runner._publish("running", "")
    msg = sent[-1][1].carrotTlv
    started = car.receive(msg, left=True, clear=clear, v_ego=v_mps)
    cm = car.sent["carrotMan"].carrotMan
    if started:
      false_started = True
    if false_started:
      v_mps = max(0.0, v_mps - 0.2) if cm.trafficState == 1 else min(7.0, v_mps + 0.12)
    return cm

  for _ in range(20):
    step([own, nxt], (RED, RED), path=STRAIGHT, clear=False)
  for _ in range(14):
    step([nxt], (RED,), path=STRAIGHT, clear=False)
  for _ in range(delay_looks):
    step([nxt], (GREEN_LEFT,), path=TURNING, clear=True)
  assert not false_started and v_mps == 0.0
  red_published = 0
  red_veto = 0
  for i in range(40):
    cm = step([own, nxt], (RED, GREEN_LEFT), path=TURNING, clear=True)
    if i >= 3:
      red_published += int(cm.trafficState == 1 and cm.trafficStateSrc == 1)
      red_veto += int(bool(car.planner.tlv_red_veto))
  assert not false_started and v_mps == 0.0
  assert red_published == 37 and red_veto == 37
  own_started = False
  for _ in range(15):
    step([own, nxt], (GREEN_LEFT, GREEN_LEFT), path=TURNING, clear=True)
    if car.planner.xState == XState.e2eCruise:
      own_started = True
      break
  assert own_started


@pytest.mark.parametrize(("nxt_distance", "blocked_by_guard"), ((48.0, True), (38.0, False)))
def test_e5_similar_size_vs_far_next_crossing_boundary_through_planner(monkeypatch, nxt_distance, blocked_by_guard):
  # Opus e5 boundary regression: on a swung path after standing at a 30 m own red,
  # a 48 m (>1.4x) next-crossing arrow is blocked by the guard (0 false starts,
  # 38/38 red published on own return, starts only on own arrow), while a 38 m
  # (1.27x <= PAIR_MAX_SIZE) head stays within the same-crossing size tolerance.
  car = Car(monkeypatch)
  car.planner.left_blinker_pre_stop = True
  stop = Stop((3.0, 30.0), (1.0, nxt_distance))
  own, nxt = stop.pipe.tracker.tracks
  runner, sent = _make_publish_runner(-1, None)
  runner.pipeline = stop.pipe
  runner._left_intent = lambda: True
  runner._is_before_turn = lambda: False

  def step(tracks, classes, path=STRAIGHT, clear=True):
    stop.pipe.tracker.tracks = tracks
    stop.now = car.now - STEP
    stop.look(*classes, path=path)
    runner._publish("running", "")
    msg = sent[-1][1].carrotTlv
    started = car.receive(msg, left=True, clear=clear)
    return car.sent["carrotMan"].carrotMan, started

  for _ in range(20):
    step([own, nxt], (RED, RED), path=STRAIGHT, clear=False)
  for i in range(14):
    step([nxt], (RED,), path=STRAIGHT, clear=i >= 7)
  false_start = False
  for _ in range(5):
    _, started = step([nxt], (GREEN_LEFT,), path=TURNING, clear=True)
    false_start |= started
  assert false_start == (not blocked_by_guard)
  red_published = 0
  for i in range(40):
    cm, _ = step([own, nxt], (RED, GREEN_LEFT), path=TURNING, clear=True)
    if i >= 2:
      red_published += int(cm.trafficState == 1 and cm.trafficStateSrc == 1)
  if blocked_by_guard:
    assert red_published == 38
    own_go = sum(1 for _ in range(40) if step([own, nxt], (GREEN_LEFT, GREEN_LEFT), path=TURNING, clear=True)[0].trafficState == 3)
    assert own_go >= 35


@pytest.mark.parametrize("pre_stop_blinker", (True, False))
def test_first_light_guard_blocks_e6_approach_false_start_through_planner(monkeypatch, pre_stop_blinker):
  # Opus R3 / e6 end-to-end regression: braking 30 -> 0 km/h with both reds in sight lets
  # the straight-ahead next crossing (48 m, 1 m right) stay followed at standstill while
  # own red (30 m, 3 m right) is also visible. Capturing the nearest visible own-lane red
  # prevents a false start on next's arrow and holds red + veto until own's arrow arrives.
  car = Car(monkeypatch)
  car.planner.left_blinker_pre_stop = pre_stop_blinker
  stop = Stop((3.0, 30.0), (1.0, 48.0))
  own, nxt = stop.pipe.tracker.tracks
  runner, sent = _make_publish_runner(-1, None)
  runner.pipeline = stop.pipe
  runner._left_intent = lambda: True
  runner._is_before_turn = lambda: False

  prof = [30.0 - 0.75 * i for i in range(40)]
  tot = sum(prof) / 36.0
  v_mps = 0.0
  false_started = False

  def step(tracks, classes, kph, path=STRAIGHT, clear=True, check_start=False):
    nonlocal v_mps, false_started
    stop.pipe.tracker.tracks = tracks
    stop.now = car.now - STEP
    stop.pipe.ego.odo.update(stop.now + STEP, kph / 3.6, 0.0)
    ds = stop.pipe.ego.odo.s - tot
    if own in tracks:
      stop.move(own.track_id, 3.0, max(6.0, 30.0 - ds))
    if nxt in tracks:
      stop.move(nxt.track_id, 1.0, max(6.0, 48.0 - ds))
    stop.look(*classes, kph=kph, path=path)
    runner._publish("running", "")
    msg = sent[-1][1].carrotTlv
    started = car.receive(msg, left=True, clear=clear, v_ego=kph / 3.6)
    cm = car.sent["carrotMan"].carrotMan
    if check_start and started:
      false_started = True
    if false_started:
      v_mps = max(0.0, v_mps - 0.2) if cm.trafficState == 1 else min(7.0, v_mps + 0.12)
    return cm

  for kph in prof + [0.0] * 20:
    step([own, nxt], (RED, RED), kph=kph, path=STRAIGHT, clear=False)
  assert stop.pipe.last_track_id == nxt.track_id
  assert stop.pipe._left_first_red is not None and stop.pipe._left_first_red[1] == own.track_id
  for i in range(30):
    step([nxt], (RED,), kph=0.0, path=STRAIGHT, clear=i >= 23)
  for _ in range(15):
    step([nxt], (GREEN_LEFT,), kph=v_mps * 3.6, path=TURNING, clear=True, check_start=True)
  assert not false_started and v_mps == 0.0
  red_published = 0
  red_veto = 0
  for i in range(40):
    cm = step([own, nxt], (RED, GREEN_LEFT), kph=v_mps * 3.6, path=TURNING, clear=True, check_start=True)
    if i >= 3:
      red_published += int(cm.trafficState == 1 and cm.trafficStateSrc == 1)
      red_veto += int(bool(car.planner.tlv_red_veto))
  assert not false_started and v_mps == 0.0
  assert red_published == 37 and red_veto == 37
  own_started = False
  for _ in range(15):
    step([own, nxt], (GREEN_LEFT, GREEN_LEFT), kph=0.0, path=TURNING, clear=True)
    if car.planner.xState == XState.e2eCruise:
      own_started = True
      break
  assert own_started
