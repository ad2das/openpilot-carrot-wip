from types import SimpleNamespace
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper


def make_car_state(left_blinker=False):
  return SimpleNamespace(
    canValid=True,
    leftBlinker=left_blinker,
    rightBlinker=False,
    vEgo=20.0,
    aEgo=0.0,
    trailerConnected=False,
    steeringTorque=0.0,
    steeringPressed=False,
  )


class TestDesireHelperDriverIntent:
  def setup_method(self):
    self.helper = DesireHelper()
    self.helper._update_params_periodic = lambda: None
    self.helper._process_sides = lambda car, model, radar: None
    self.helper._check_desire_state = lambda model, car, maneuver: None
    self.helper.laneChangeNeedTorque = 0
    self.helper.laneChangeBsd = 0
    self.helper.laneLineCheck = 0

    side = self.helper.left
    side.lane_available = True
    side.edge_available = False
    side.dist_to_edge_far = 2.0
    side.lane_change_available_geom = True
    side.lane_change_available = True
    side.side_object_detected = False
    side.bsd_hold_counter = 0
    side.lane_line_info_mod = 0
    side.lane_line_info_edge_detect = False
    side.lane_change_available_released = False
    side.lane_available_trigger = False
    side.lane_appeared = False
    side.lane_exist_count.counter = 10

    self.carrot_man = SimpleNamespace(
      atcType="fork left",
      carrotCmdIndex=0,
      carrotCmd="",
      carrotArg="",
    )

  def update(self, left_blinker=False, lateral_active=True):
    self.helper.update(
      make_car_state(left_blinker),
      SimpleNamespace(),
      lateral_active,
      0.1,
      self.carrot_man,
      SimpleNamespace(),
    )

  def test_driver_blinker_rearms_lane_change_while_atc_desire_is_already_active(self):
    # The first ATC frame is intentionally ignored when its type changes.
    self.update()

    # ATC keeps the combined desire high while lateral control leaves the FSM off.
    self.update(lateral_active=False)
    assert self.helper.prev_desire_enabled
    assert self.helper.lane_change_state == log.LaneChangeState.off

    # A new physical blinker request must be treated as fresh driver intent even
    # though the combined ATC/driver desire has no rising edge.
    self.update(left_blinker=True)
    assert self.helper.lane_change_state == log.LaneChangeState.preLaneChange

    self.update(left_blinker=True)
    assert self.helper.lane_change_state == log.LaneChangeState.laneChangeStarting

  def test_atc_desire_alone_does_not_rearm_lane_change(self):
    self.update()
    self.update(lateral_active=False)

    self.update()

    assert self.helper.lane_change_state == log.LaneChangeState.off

  @pytest.mark.parametrize('block', ['inactive', 'can', 'speed', 'trailer'])
  def test_bluetooth_lane_request_rejected_by_existing_gates(self, block):
    state = make_car_state()
    state.canValid = block != 'can'
    state.vEgo = 0 if block == 'speed' else 20
    state.trailerConnected = block == 'trailer'
    self.carrot_man.atcType = ''
    seen = []
    self.helper.bluetooth_commands = SimpleNamespace(read=lambda allowed: seen.append(allowed))
    self.helper.update(state, SimpleNamespace(), block != 'inactive', .1, self.carrot_man, SimpleNamespace())
    assert seen == [False]
    assert self.helper.lane_change_state == log.LaneChangeState.off

  def test_bluetooth_lane_request_does_not_skip_blindspot(self):
    self.carrot_man.atcType = ''
    self.helper.laneChangeBsd = 1
    self.helper.left.bsd_hold_counter = 10
    self.helper.left.lane_change_available = False
    self.helper.bluetooth_commands = SimpleNamespace(read=lambda allowed: 'laneLeft' if allowed else None)
    self.update()
    self.update()
    assert self.helper.lane_change_state != log.LaneChangeState.laneChangeStarting


class AtcCase:
  def setup_method(self):
    self.helper = DesireHelper()
    self.helper._update_params_periodic = lambda: None
    self.helper._check_desire_state = lambda model, car, maneuver: None
    self.helper.laneChangeNeedTorque = 0
    self.helper.laneChangeBsd = 0
    self.helper.laneLineCheck = 0
    self.helper.bluetooth_commands = SimpleNamespace(read=lambda allowed: None)
    self.carrot_man = SimpleNamespace(atcType="none", carrotCmdIndex=0, carrotCmd="", carrotArg="")

  def step(self, atc, torque=0.0, blinker="", n=1, v_kph=72.0, model=None, radar=None, line=0, blindspot=False):
    self.carrot_man.atcType = atc
    for _ in range(n):
      car = make_car_state(blinker == "left")
      car.rightBlinker = blinker == "right"
      car.vEgo = v_kph / 3.6
      car.steeringTorque, car.steeringPressed = torque, torque != 0.0
      car.leftLaneLine = car.rightLaneLine = line
      car.leftBlindspot = car.rightBlindspot = blindspot
      self.helper.update(car, model or SimpleNamespace(), True, 0.1, self.carrot_man, radar or SimpleNamespace())
    return self.helper.lane_change_state


class TestAtcAloneStartsOnlyIntoAnOpeningLane(AtcCase):
  """ATC takes an exit by itself, but not the road shoulder (12-30: twice on one drive, no lane on the right)."""
  START = log.LaneChangeState.laneChangeStarting

  def drive(self, widths, atc="fork right", prob=0.8, lead=None, **kw):
    """One model frame per width (own line to road edge on the side of the ATC request). True: a lane change started."""
    def line(y):
      return SimpleNamespace(y=[y] * 33)

    sign = 1.0 if atc.endswith("right") else -1.0
    empty = SimpleNamespace(status=False)
    radar = SimpleNamespace(leadLeft=lead or empty, leadRight=lead or empty, leadsLeft=[], leadsRight=[])
    for w in widths:
      own, edge = 1.8 * sign, (1.8 + (w[0] if isinstance(w, tuple) else w)) * sign
      lines, edges = [line(-5.2), line(-1.8), line(1.8), line(5.2)], [line(-6.0), line(6.0)]
      i = 2 if sign > 0 else 1
      lines[i], edges[i - 1] = line(own), line(edge)
      p = prob if not isinstance(w, tuple) else w[1]
      probs = [0.0, p, p, 0.0]                             # no lane line is seen beyond the own lane
      model = SimpleNamespace(laneLines=lines, laneLineProbs=probs, roadEdges=edges)
      if self.step(atc, model=model, radar=radar, **kw) == self.START:
        return True
    return False

  EXIT = [1.2] * 60 + [1.2 + 0.06 * k for k in range(40)] + [3.6] * 40       # 1.2 m, then 3.6 m two seconds later

  @pytest.mark.parametrize("atc", ["fork right", "atc right", "turn right"])
  def test_takes_an_exit_lane_that_opens(self, atc):
    assert self.drive(self.EXIT, atc)
    assert self.helper.desire == log.Desire.laneChangeRight

  def test_does_not_wait_long(self):
    assert not self.drive(self.EXIT[:80])
    assert self.drive(self.EXIT[80:100])                   # started before the lane has its full width

  @pytest.mark.parametrize("atc", ["fork right", "atc right", "turn right"])
  @pytest.mark.parametrize("widths", [
    [2.4, 2.6, 2.6, 2.5, 2.5, 2.6, 2.7],                   # 12-30 14:19:15, 0.6 s apart: a shoulder
    [2.3, 2.7, 2.3, 2.2, 2.3, 2.8, 3.2],                   # 12-30 14:19:40
    [2.45, 2.55] * 6,                                      # crosses the 2.5 m limit again and again
  ])
  def test_stays_off_a_shoulder(self, atc, widths):
    assert not self.drive([2.2] * 30 + [w for w in widths for _ in range(12)] + [2.6] * 60, atc)

  def test_stays_off_a_wide_shoulder_behind_a_clear_line(self):
    assert not self.drive(self.EXIT, prob=0.99)

  def test_a_slow_growth_is_no_exit(self):
    assert not self.drive([1.5 + 0.005 * k for k in range(400)])

  def test_a_single_wrong_edge_is_no_exit(self):
    widths = [1.2, 1.2, 3.4, 3.4] * 30                     # the edge jumps to and fro
    assert not self.drive([2.6 if k % 40 else 1.0 for k in range(200)])
    assert not self.drive([1.2] * 40 + widths[:4] + [1.2] * 40)

  @pytest.mark.parametrize("widths", [
    [1.8] * 20 + [2.4] * 65 + [2.9] * 65 + [2.05] * 3 + [2.9] * 40,   # a dip in the edge beside a wide shoulder
    [2.9] * 40 + [2.0] * 8 + [2.9] * 40,
  ])
  def test_a_short_dip_is_no_narrow_road(self, widths):
    assert not self.drive(widths)

  def test_a_lane_change_starts_the_history_again(self):
    # The lines swap while the car crosses one, and behind it is the shoulder.
    def crossing():
      assert self.drive(self.EXIT)
      self.drive([(1.0, 0.1)] * 20)
      self.helper.lane_change_state = log.LaneChangeState.off
      self.helper.prev_desire_enabled = False

    crossing()
    assert not self.helper.right.edge_median_queue
    assert not self.drive([2.9] * 100)

  def test_not_in_slow_town_traffic(self):
    assert not self.drive(self.EXIT, v_kph=54.0)
    assert self.drive(self.EXIT, v_kph=56.0)

  @pytest.mark.parametrize("line_check", [0, 1, 2])
  @pytest.mark.parametrize("atc", ["fork right", "turn right"])
  @pytest.mark.parametrize("kw", [
    {"blindspot": True},
    {"lead": SimpleNamespace(status=True, dRel=3.0, vLead=20.0, vRel=0.0, radarTrackId=1)},
    {"line": 20},                                          # yellow line
    {"line": 11},                                          # solid line
  ])
  def test_nothing_may_be_in_the_way(self, kw, atc, line_check):
    self.helper.laneLineCheck = line_check
    assert not self.drive(self.EXIT, atc, **kw)

  @pytest.mark.parametrize("atc", ["fork left", "atc left", "turn left"])
  def test_left_is_left_to_the_driver(self, atc):
    assert not self.drive(self.EXIT, atc)


class TestAtcAloneStarts(AtcCase):
  def setup_method(self):
    super().setup_method()
    self.helper._process_sides = lambda car, model, radar: None

  def side(self, name, opening):
    side = getattr(self.helper, name)
    side.lane_available = side.edge_available = True
    side.dist_to_edge = side.dist_to_edge_far = 2.7
    side.lane_change_available_geom = side.lane_change_available = side.lane_change_available_released = True
    side.lane_available_trigger = side.lane_appeared = True
    side.side_object_detected = False
    side.bsd_hold_counter = 0
    side.lane_line_info_mod = 0
    side.lane_line_info_edge_detect = True
    side.lane_exist_count.counter = -50
    side.lane_opening = opening
    return side

  @pytest.mark.parametrize("line_check", [0, 1, 2])
  @pytest.mark.parametrize("atc", ["fork right", "atc right", "turn right", "fork left", "atc left", "turn left"])
  def test_a_free_width_alone_starts_nothing(self, atc, line_check):
    self.helper.laneLineCheck = line_check
    side = self.side(atc.split()[1], False)
    side.lane_change_available_geom = line_check != 2      # with 2 a solid line can be crossed on request
    self.helper.auto_lane_change_enable = True
    for _ in range(100):
      self.helper.maneuver_type = "lane_change"
      assert self.step(atc) in (log.LaneChangeState.off, log.LaneChangeState.preLaneChange)

  @pytest.mark.parametrize("atc,sign", [("fork right", -1), ("atc right", -1), ("fork left", 1), ("atc left", 1)])
  def test_wheel_push_still_starts(self, atc, sign):
    self.side(atc.split()[1], False)
    self.step(atc, n=3)
    assert self.step(atc, 200.0 * sign) == log.LaneChangeState.laneChangeStarting

  def test_driver_blinker_still_starts(self):
    self.side("right", False)
    self.step("fork right", n=3)
    assert self.step("fork right", blinker="right", n=2) == log.LaneChangeState.laneChangeStarting

  @pytest.mark.parametrize("atc,name", [("fork right", "right"), ("turn left", "left")])
  def test_remote_command_still_starts(self, atc, name):
    self.side(name, False)
    self.step(atc, n=3)
    self.helper.bluetooth_commands = SimpleNamespace(read=lambda allowed: "lane" + name.capitalize())
    assert self.step(atc, n=3) == log.LaneChangeState.laneChangeStarting

  def start_alone(self):
    side = self.side("right", True)
    self.step("fork right", n=3)
    self.helper.auto_lane_change_enable = True
    assert self.step("fork right") == log.LaneChangeState.laneChangeStarting
    return side

  @pytest.mark.parametrize("blinker", ["", "left"])
  def test_counter_steer_cancels_after_the_request_turned_to_canceled(self, blinker):
    self.start_alone()
    self.step("fork right", n=10)
    # carrot_serv sees the same torque first: the request is already "canceled" in this frame
    assert self.step("fork right canceled", 200.0, blinker=blinker) == log.LaneChangeState.off
    assert self.helper.desire == log.Desire.none
    if not blinker:
      assert self.step("fork right canceled", n=20) == log.LaneChangeState.off

  def test_torque_to_the_same_side_does_not_cancel(self):
    self.start_alone()
    assert self.step("fork right canceled", -200.0) == log.LaneChangeState.laneChangeStarting

  def test_the_driver_may_straighten_the_wheel_in_a_lane_change_of_his_own(self):
    # Started by a wheel push or a remote command: as before, only the blinker state of that moment counts.
    self.side("right", False)
    self.step("fork right", n=3)
    assert self.step("fork right", -200.0) == log.LaneChangeState.laneChangeStarting
    assert self.step("fork right canceled", 200.0) == log.LaneChangeState.laneChangeStarting

  def test_side_is_forgotten_with_the_lane_change(self):
    self.start_alone()
    assert self.helper.atc_alone_side != 0
    self.step("fork right canceled", 200.0)
    self.step("none")
    assert self.helper.atc_alone_side == 0
