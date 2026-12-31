"""A light before the crossing where the route turns left: a plain green there is a go (12-30 10:43)."""
from collections import defaultdict
from types import SimpleNamespace

import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.carrot import carrot_serv
from openpilot.selfdrive.carrot.carrot_functions import TrafficState, XState
from openpilot.selfdrive.carrot.tests.test_tlv_fusion import FakeSM, carrot_man_message, gate_sm, planner_for_gate, tlv_message
from openpilot.selfdrive.carrot.tests.test_tlv_green_release import _fast_publish, _fast_serv, _fast_sm
from openpilot.selfdrive.carrot.tests.test_tlv_recorder import FakeParams
from openpilot.selfdrive.carrot.tests.test_tlv_relevant_box import _make_publish_runner
from openpilot.selfdrive.carrot.tlv import tlvd
from openpilot.selfdrive.carrot.tlv.before_turn import BeforeTurn
from openpilot.selfdrive.carrot.tlv.tracker import HOUSING_HEIGHT_M, LampClass

FOCAL, WIDTH = 2648.0, 1928.0


def box(distance, side=0.0, y=100.0, tall=1.0):
  height, x = tall * FOCAL * HOUSING_HEIGHT_M / distance, 0.5 * WIDTH + side / distance * FOCAL
  return (x - 40.0, y, x + 40.0, y + height)


def look(rule, now, route=125.0, light=26.0, v=0.0, track=1, vote=LampClass.RED, fused=0.0, beyond=66.0, beyond_side=2.0, **kw):
  others = [] if beyond is None else [box(beyond, beyond_side, y=250.0)]
  followed = kw.get("box", None if light is None else box(light, kw.get("side", 0.0)))
  return rule.update(now, route_m=route, v_ego=v, track_id=track if followed is not None else -1, box=followed, range_m=fused,
                     vote=int(vote), others=kw.get("others", others), focal_px=FOCAL, ahead_x=kw.get("ahead_x", 0.5 * WIDTH))


def waiting(seconds=1.5, rule=None, start=100.0, dt=0.1, **kw):
  """The car stands at a red. Returns the rule and the time of the last look."""
  rule, now = rule or BeforeTurn(), start
  for i in range(round(seconds / dt)):
    now = start + (i + 1) * dt
    look(rule, now, **kw)
  return rule, now


@pytest.mark.parametrize(("route", "light", "kw", "before"), (
  (125, 26, {}, True),                               # 12-30 10:43
  (151, 34, {"beyond": 64}, True),                   # 12-08 08:46
  (190, 38, {"beyond": None}, False),                # 11-30 12:09, no second light seen: the driver starts
  (137, 62, {"beyond": 120}, False),                 # 12-19 14:17, a queue at the light of the turn
  (107, 39, {}, False),                              # 12-12 17:48, the glow at night makes the lamp look near
  (128, 49, {}, False),                              # 12-12 17:59
  (46, 37, {}, False),                               # 12-28 07:44
  (125, 26, {"fused": 48.0}, False),                 # a tall box looks near, the map of the road says farther
  (125, 26, {"beyond": 130}, False),                 # the second light is beyond the turn as well
  (125, 26, {"beyond": 32}, False),                  # the other head of the same light
  (125, 26, {"beyond_side": 12.0}, False),           # a light of another road
  (125, 26, {"others": [box(66, 2.0, y=20.0)]}, False),    # small and higher up: not farther away
  (125, 26, {"side": 6.0}, False),                   # a head followed only because the car waits to turn left
  (125, 26, {"vote": LampClass.RED_LEFT}, False),    # it has an arrow of its own
  (125, 26, {"vote": LampClass.LEFT}, False),
  (125, 26, {"vote": LampClass.GREEN_LEFT}, True),
  (125, 26, {"v": -0.002}, True),                    # vEgo of a standing car
  (125, 26, {"v": 1.0}, False),                      # creeping in a queue
  (125, 26, {"v": 3.0}, False),
  (125, 26, {"v": float("nan")}, False),
  (128, 37, {"beyond": 115}, False),                 # 12-12 17:56, at night: 85 m away in truth
  (None, 26, {}, False),
  (125, None, {}, False),
))
def test_which_light_stands_before_the_turn(route, light, kw, before):
  assert waiting(route=route, light=light, **kw)[0].on == before


@pytest.mark.parametrize(("side", "beyond_side", "before"), (
  (0.0, 2.0, True), (-3.5, 2.0, True), (4.5, 2.0, False),     # from the middle of the picture: -4.6 and 3.4 m
  (0.0, -7.0, True), (0.0, 9.0, False),                       # -9.9 and 6.1 m
))
def test_the_sides_count_from_where_the_car_heads(side, beyond_side, before):
  # The camera of the K5 looks 2.5 degrees to the right: the car heads for column 849.
  def seen(b):
    return b[0] - 115.0, b[1], b[2] - 115.0, b[3]
  kw = {"ahead_x": 849.0, "box": seen(box(26.0, side)), "others": [seen(box(66.0, beyond_side, y=250.0))]}
  assert waiting(**kw)[0].on == before


def test_the_detector_passes_the_calibrated_heading():
  run = tlvd.TlvRunner(FakeParams({"CarrotTlvBackend": "null"}))
  run._live_camera, run._calib_rpy, seen = False, [0.0, 0.0, -0.0433], []
  run._update_horizon = lambda: 600.0
  run._update_before_turn = lambda now, focal, ahead_x: seen.append(ahead_x)
  width, height = 1928, 1208
  run._process_frame(SimpleNamespace(width=width, height=height, data=bytes(width * height * 3 // 2), stride=width, uv_offset=width * height, frame_id=1),
                     kind="detect", v_ego_kph=0.0)
  assert seen == [pytest.approx(849.3, abs=0.1)]


def test_it_needs_a_second_of_looks():
  rule, now = waiting(0.9)
  assert not rule.on
  assert waiting(0.3, rule, now)[0].on
  rule = BeforeTurn()
  assert not look(rule, 100.0) and not look(rule, 102.9)


def test_the_second_light_must_be_seen_five_times():
  rule, now = waiting(3.0, beyond=None)
  rule, now = waiting(0.4, rule, now)
  assert not rule.on
  assert waiting(0.1, rule, now)[0].on
  assert waiting(0.5, rule, now + 0.1, beyond=None)[0].on      # it need not stay in sight


def test_a_route_distance_80_m_too_long_is_not_enough():
  """11-30 12:10: the light of the turn itself, 126 m on the route instead of 46."""
  assert not waiting(5.0, route=126.0, light=30.0, beyond=None)[0].on


@pytest.mark.parametrize("kw", ({"route": None}, {"v": 3.0}, {"v": 3.0, "light": None}, {"vote": LampClass.RED_LEFT}, {"light": 60.0, "track": 2}))
def test_what_ends_it_at_once(kw):
  rule, now = waiting()
  assert rule.on
  assert not look(rule, now + 0.1, **kw)


def test_two_odd_looks_do_not_end_it():
  rule, now = waiting()
  assert waiting(0.2, rule, now, route=80.0)[0].on
  assert waiting(0.1, rule, now + 0.2)[0].on
  assert waiting(0.2, rule, now + 0.3, route=80.0)[0].on
  assert not waiting(0.1, rule, now + 0.5, route=80.0)[0].on


def test_it_outlasts_a_short_loss_of_the_light():
  rule, now = waiting()
  assert waiting(2.8, rule, now, light=None)[0].on
  assert not look(rule, now + 3.2)


def test_the_other_head_of_the_same_light_counts():
  rule, now = waiting()
  assert look(rule, now + 0.1, track=2, light=30.0)


@pytest.mark.parametrize(("kw", "held"), (
  ({}, True), ({"track_id": 3}, True), ({"track_id": -1, "box": None}, True), ({"track_id": 3, "box": box(60.0)}, False),
  ({"v_ego": 2.9}, True), ({"v_ego": 3.0}, False), ({"vote": int(LampClass.RED_LEFT)}, False), ({"vote": int(LampClass.LEFT)}, False)))
def test_it_goes_by_the_light_the_vote_and_the_speed_of_now(kw, held):
  rule, _ = waiting()
  assert rule.holds(**{"v_ego": 0.0, "track_id": 1, "box": box(28.0), "vote": int(LampClass.GREEN), **kw}) == held


def test_a_little_negative_speed_does_not_end_it():
  rule, now = waiting()
  assert look(rule, now + 0.1, v=-2.03e-3)       # 12-30 10:41:39


def test_a_rolling_car_keeps_it_but_does_not_collect_looks():
  rule, now = waiting(0.9)
  rule, now = waiting(3.0, rule, now, v=1.0)
  assert not rule.on
  rule, now = waiting(0.3, rule, now)
  assert rule.on
  assert waiting(3.0, rule, now, v=2.9)[0].on


def runner(route=125.0, atc="atc left", blinker=False, v=0.0, light=26.0, votes=(LampClass.RED,)):
  """A TlvRunner with only what the rule reads."""
  track = SimpleNamespace(track_id=1, box=box(light), votes=[(0.0, int(cls), 0.9) for cls in votes], proven=lambda now: False)
  second = SimpleNamespace(track_id=2, box=box(66.0, 2.0, y=250.0), votes=[(0.0, int(LampClass.RED), 0.9)] * 2)
  run = tlvd.TlvRunner.__new__(tlvd.TlvRunner)
  run.wide_green = tlvd.widecam.WideGreen()
  run.before_turn, run._range_m = BeforeTurn(), 0.0
  run.sm = FakeSM(carState=SimpleNamespace(leftBlinker=blinker, vEgo=v), carrotMan=SimpleNamespace(atcType=atc, xDistToTurn=route))
  run.sm.seen = defaultdict(bool, carState=True, carrotMan=True)
  tracks = SimpleNamespace(tracks=[track, second], track_by_id=lambda tid: track if tid == 1 else None)
  run.pipeline = SimpleNamespace(tracker=tracks, last_track_id=1, last_relevant_box=track.box)
  return run


def looks(run, seconds=1.5, start=100.0):
  for i in range(round(seconds / 0.1)):
    run._update_before_turn(start + 0.1 * (i + 1), FOCAL, 0.5 * WIDTH)
  return run


@pytest.mark.parametrize(("kw", "left"), (
  ({}, False),                          # before the turn: go by the light for going straight
  ({"atc": "turn left"}, True),
  ({"atc": "turn left prepare"}, False),
  ({"atc": ""}, False),
  ({"blinker": True}, True),
  ({"v": 5.0}, True),
  ({"route": 60.0}, True),
  ({"votes": (LampClass.RED_LEFT,)}, True),
  ({"votes": ()}, False),
))
def test_the_detector_does_not_wait_for_an_arrow_before_the_turn(kw, left):
  assert looks(runner(**kw))._left_intent() == left


def test_off_votes_make_no_second_light():
  run = runner()
  run.pipeline.tracker.tracks[1].votes = [(0.0, int(LampClass.OFF), 0.9)] * 5 + [(0.0, int(LampClass.RED), 0.9)]
  assert looks(run)._left_intent()


def test_the_detector_turns_to_the_arrow_with_the_next_light():
  run = looks(runner())
  assert not run._left_intent()
  run.pipeline.last_track_id, run.pipeline.last_relevant_box = 2, box(66.0)
  assert run._left_intent()


def test_a_message_without_a_new_picture_goes_by_the_route_of_now():
  run = looks(runner())
  assert run._is_before_turn() and not run._left_intent()
  run.sm["carrotMan"].atcType = "turn left"
  assert not run._is_before_turn() and run._left_intent()
  run.sm["carrotMan"].atcType = ""
  assert not run._is_before_turn() and not run._left_intent()
  run.sm["carrotMan"].atcType = "atc left"
  run.sm["carState"].leftBlinker = True
  assert not run._is_before_turn() and run._left_intent()


def test_a_runner_without_the_rule_waits_for_the_arrow():
  run = runner()
  del run.before_turn
  assert run._left_intent()


@pytest.mark.parametrize(("atc", "status", "track_id", "before"), (
  ("atc left", tlvd.STATUS_RUNNING, 1, True), ("turn left", tlvd.STATUS_RUNNING, 1, False), ("", tlvd.STATUS_RUNNING, 1, False),
  ("atc left", tlvd.STATUS_SUSPENDED, 1, False), ("atc left", tlvd.STATUS_RUNNING, -1, False)))
def test_the_message_says_it_for_a_followed_light_only(atc, status, track_id, before):
  base, sent = _make_publish_runner(track_id, box(26.0), votes=[(0.0, int(LampClass.RED), 0.9)])
  run = looks(runner())
  base.sm, base.before_turn, base._range_m = run.sm, run.before_turn, 0.0
  base.sm["carrotMan"].atcType = atc
  base._publish(status, "")
  assert sent[-1][1].carrotTlv.beforeTurn == before


@pytest.fixture
def clock(monkeypatch):
  now = [100.0]
  monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: now[0])
  return now


def message(state, before, **kw):
  msg = tlv_message(state, conf=0.9, **kw)
  msg.beforeTurn = before
  return msg


@pytest.mark.parametrize(("before", "left", "state"), ((True, False, 2), (False, False, 1), (True, True, 1)))
def test_a_plain_green_is_a_go_only_before_the_turn(clock, before, left, state):
  serv = _fast_serv()
  serv.atcType = "atc left"
  for _ in range(3):
    _fast_publish(serv, clock, message("red", before), ts=1, atc="atc left", left=left)
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  for _ in range(5):
    _fast_publish(serv, clock, message("green", before, go_after_red=before and not left), atc="atc left", left=left)
  assert (serv.traffic_state == 2) == (state == 2)
  assert serv.tlv_before_turn == (before and not left)


@pytest.mark.parametrize(("state", "vote"), (("green", 2), ("greenLeft", 4)))
def test_a_go_from_before_the_turn_does_not_outlive_the_route(clock, state, vote):
  serv = _fast_serv()
  serv.atcType = "atc left"
  for _ in range(3):
    _fast_publish(serv, clock, message("red", True), ts=1, atc="atc left")
  serv.atcType = "turn left"
  for _ in range(3):
    _fast_publish(serv, clock, message(state, True, go_after_red=True), atc="turn left")
    assert serv.traffic_state == 1 and not serv.tlv_before_turn


@pytest.mark.parametrize(("change", "state"), (
  ({}, 2), ({"before": False}, 0), ({"atc": "turn left"}, 0), ({"left": True}, 0), ({"alive": False}, 0), ({"atc": ""}, 2)))
def test_the_go_ends_with_the_answer(clock, change, state):
  serv = _fast_serv()
  serv.atcType = "atc left"
  for color in ("red",) * 3 + ("green",) * 5:
    _fast_publish(serv, clock, message(color, True, go_after_red=color == "green"), ts=1, atc="atc left")
  assert (serv.traffic_state, serv.traffic_state_src) == (2, 1)
  serv.atcType = change.get("atc", "atc left")
  sm = _fast_sm(message("green", change.get("before", True), go_after_red=change.get("before", True)), ts=1, atc=serv.atcType,
                left=change.get("left", False))
  sm.updated["carrotTlv"] = sm.alive["carrotTlv"] = change.get("alive", True)
  clock[0] += 0.05
  serv._update_tlv_fusion(sm)
  assert serv.traffic_state == state


@pytest.mark.parametrize("lead", (False, True))
def test_a_long_green_before_the_turn_leaves_the_stop_as_it_was(clock, lead):
  """3 s of plain green and a model that wants to stop, then the route says "turn left": only the arrow starts the car."""
  serv, planner = _fast_serv(), planner_for_gate(stop_sign=True)
  planner.trafficState = TrafficState.green
  radar = SimpleNamespace(leadOne=SimpleNamespace(status=lead, dRel=8.0), leadTwo=SimpleNamespace(status=False, dRel=0.0))
  model = SimpleNamespace(leadsV3=[SimpleNamespace(prob=float(lead))])

  def drive(color, atc, before, go, seconds):
    serv.atcType = atc
    for _ in range(round(seconds / 0.05)):
      _fast_publish(serv, clock, message(color, before, go_after_red=go), ts=1, atc=atc)
      man = carrot_man_message(state=serv.traffic_state, src=serv.traffic_state_src, atc_type=atc, x_dist=50)
      man.tlvBeforeTurn = serv.tlv_before_turn
      sm = gate_sm(man, radar=radar)
      sm["modelV2"] = model
      sm.recv_time = defaultdict(lambda: clock[0])
      planner._update_carrot_man(sm, 0.0, 60.0)

  drive("red", "atc left", True, False, 1.0)
  drive("green", "atc left", True, True, 3.0)
  assert planner.xState == XState.e2eStopped
  planner.last_model_stop_sign, planner.model_stop_clear_since = False, clock[0] - 0.55     # it clears just now
  drive("green", "turn left", False, False, 5.0)
  assert planner.xState == XState.e2eStopped and not planner._model_green_start_allowed()
  drive("left", "turn left", False, True, 0.5)
  assert planner.xState == XState.e2eCruise


@pytest.mark.parametrize("change", ("status", "alive"))
def test_an_answer_of_a_dead_detector_does_not_count(clock, change):
  serv = _fast_serv()
  serv.atcType = "atc left"
  _fast_publish(serv, clock, message("red", True), ts=1, atc="atc left")
  assert serv.tlv_before_turn
  sm = _fast_sm(message("red", True), ts=1, atc="atc left")
  if change == "alive":
    sm.updated["carrotTlv"] = sm.alive["carrotTlv"] = False
  else:
    sm = _fast_sm(message("red", False, status="suspended"), ts=1, atc="atc left")
  clock[0] += 3.2
  serv._update_tlv_fusion(sm)
  assert not serv.tlv_before_turn


@pytest.mark.parametrize("before", (False, True))
def test_the_car_starts_on_a_plain_green_before_the_turn(clock, before):
  planner = planner_for_gate(stop_sign=False)
  for state in (1, 2):
    man = carrot_man_message(state=state, src=1, atc_type="atc left", x_dist=125)
    man.tlvBeforeTurn = before
    planner._update_carrot_man(gate_sm(man), 0.0, 60.0)
    assert planner.carrot_stay_stop == (not before)
  assert (planner.xState == XState.e2eCruise) == before
  # The next light is 35 m ahead at the nearest: it must be able to stop the car again soon.
  assert planner.traffic_starting_count == (2.0 / DT_MDL if before else 0)


def test_the_model_must_agree_before_the_turn(clock):
  planner = planner_for_gate(stop_sign=True)
  for state in (1, 2, 2):
    man = carrot_man_message(state=state, src=1, atc_type="atc left", x_dist=125)
    man.tlvBeforeTurn = True
    planner._update_carrot_man(gate_sm(man), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


@pytest.mark.parametrize("v_kph", (0.0, 1.3))
def test_the_red_holds_the_car_again_when_the_turn_counts_again(clock, v_kph):
  """Plain green, the model still wants to stop, then the route says that this is the light of the turn."""
  planner = planner_for_gate(stop_sign=True)
  planner.trafficState = TrafficState.green
  for state, flag in ((1, True), (2, True), (2, True), (0, False), (0, False)):
    clock[0] += 0.1
    man = carrot_man_message(state=state, src=int(state > 0), atc_type="atc left", x_dist=125)
    man.tlvBeforeTurn = flag
    planner._update_carrot_man(gate_sm(man), v_kph if flag else 0.0, 60.0)
    assert planner.tlv_red_veto == (state != 2)
  assert not planner._model_green_start_allowed()


def test_the_model_may_start_the_car_on_that_green(clock):
  planner = planner_for_gate(stop_sign=True)
  planner.trafficState = TrafficState.green
  for state in (1, 2):
    clock[0] += 0.1
    man = carrot_man_message(state=state, src=1, atc_type="atc left", x_dist=125)
    man.tlvBeforeTurn = True
    planner._update_carrot_man(gate_sm(man), 0.0, 60.0)
  assert planner._model_green_start_allowed() and not planner.carrot_stay_stop
