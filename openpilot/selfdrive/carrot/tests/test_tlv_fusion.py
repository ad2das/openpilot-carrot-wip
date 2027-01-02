"""Fusion tests: carrot_serv mode gating (0/1 byte-identical) and the carrotTlv
green gate in carrot_functions.

On a PC the fork's Cython modules (params_pyx, msgq) and fcntl are not built, so
this module installs minimal import shims when those imports are missing. On a
device the shims are no-ops and the tests run against the real modules.
"""
import collections
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest


def _install_pc_shims() -> None:
  """Stub Unix-only/Cython modules when running on a PC; no-ops on a device."""

  def stub(name: str, attrs: dict) -> None:
    try:
      __import__(name)
      return
    except ImportError:
      pass
    module = types.ModuleType(name)
    for key, value in attrs.items():
      setattr(module, key, value)
    sys.modules[name] = module

  stub("fcntl", {"LOCK_EX": 2, "LOCK_NB": 4, "LOCK_SH": 1, "LOCK_UN": 8,
                 "flock": lambda *a, **k: None, "ioctl": lambda *a, **k: 0, "fcntl": lambda *a, **k: 0})
  stub("termios", {"tcgetattr": lambda *a, **k: [], "tcsetattr": lambda *a, **k: None,
                   "tcflush": lambda *a, **k: None, "tcsendbreak": lambda *a, **k: None,
                   "TCSANOW": 0, "TCSADRAIN": 1, "TCSAFLUSH": 2, "TCIFLUSH": 0, "TCOFLUSH": 1,
                   "TCIOFLUSH": 2, "B9600": 0, "B115200": 0, "B38400": 0, "ISIG": 0, "ICANON": 0})
  stub("serial", {"Serial": type("Serial", (), {}), "EIGHTBITS": 8, "PARITY_NONE": "N",
                  "PARITY_EVEN": "E", "STOPBITS_ONE": 1})
  stub("setproctitle", {"getproctitle": lambda: "", "setproctitle": lambda *a, **k: None})

  class _ZmqSock:
    def setsockopt(self, *a, **k):
      pass

    def connect(self, *a, **k):
      pass

    def send(self, *a, **k):
      pass

    def close(self, *a, **k):
      pass

  class _ZmqContext:
    def socket(self, *a, **k):
      return _ZmqSock()

    def term(self):
      pass

  class _ZmqAgain(Exception):
    pass

  stub("zmq", {"Context": _ZmqContext, "PUSH": 1, "LINGER": 2, "NOBLOCK": 4,
               "error": types.SimpleNamespace(Again=_ZmqAgain)})

  try:
    import msgq
  except ImportError:
    msgq = types.ModuleType("msgq")

    class _IpcError(Exception):
      pass

    for name in ("Context", "Poller", "SubSocket", "PubSocket", "SocketEventHandle"):
      setattr(msgq, name, type(name, (), {}))
    msgq.IpcError = _IpcError
    msgq.MultiplePublishersError = _IpcError
    for name in ("fake_event_handle", "drain_sock_raw", "toggle_fake_events", "set_fake_prefix",
                 "get_fake_prefix", "delete_fake_prefix", "wait_for_one_event"):
      setattr(msgq, name, lambda *args, **kwargs: None)
    sys.modules["msgq"] = msgq

  try:
    import openpilot.common.params_pyx  # noqa: F401
  except ImportError:
    params_pyx = types.ModuleType("openpilot.common.params_pyx")

    class _Params:
      def __init__(self, *a, **k):
        self._store = {}

      def get(self, key, return_default=False, default=None, **k):
        return self._store.get(key, default)

      def get_bool(self, key, **k):
        return bool(self._store.get(key, False))

      def get_int(self, key, **k):
        try:
          return int(self._store.get(key, 0))
        except (TypeError, ValueError):
          return 0

      def get_float(self, key, **k):
        try:
          return float(self._store.get(key, 0.0))
        except (TypeError, ValueError):
          return 0.0

      def put(self, key, value, **k):
        self._store[key] = value

      def put_bool(self, key, value, **k):
        self._store[key] = bool(value)

      def put_nonblocking(self, key, value, **k):
        self._store[key] = value

      def remove(self, key, **k):
        self._store.pop(key, None)

      def check_key(self, key):
        return True

    params_pyx.Params = _Params
    params_pyx.ParamKeyFlag = type("ParamKeyFlag", (), {"PERSISTENT": 1, "CLEAR_ON_MANAGER_START": 2,
                                                        "CLEAR_ON_OFFROAD_TRANSITION": 4, "CLEAR_ON_IGNITION_ON": 8})
    params_pyx.ParamKeyType = type("ParamKeyType", (), {"BOOL": 1, "INT": 2, "FLOAT": 3, "STRING": 4, "JSON": 5, "BYTES": 6})
    params_pyx.UnknownKeyName = type("UnknownKeyName", (Exception,), {})
    sys.modules["openpilot.common.params_pyx"] = params_pyx


_install_pc_shims()

from openpilot.cereal import log
from openpilot.common.filter_simple import MyMovingAverage
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.carrot import carrot_functions
from openpilot.selfdrive.carrot.carrot_functions import (
  CarrotPlanner,
  TLV_A4_APPROACH_WINDOW_FRAMES,
  TLV_COAST_MAX_MOVING_FRAMES,
  TLV_COAST_MAX_MOVING_S,
  TLV_GAS_COOLDOWN_FRAMES,
  TLV_RED_HOLD_FRAMES,
  XState,
)
from openpilot.selfdrive.carrot.carrot_serv import CarrotServ
from openpilot.selfdrive.carrot.driving_mode import DrivingMode
from openpilot.selfdrive.carrot.tlv_green_override import GreenHold

BOX = (900.0, 400.0, 940.0, 440.0)


class FakeSM(dict):
  def __init__(self, **services):
    super().__init__(**services)
    self.seen = dict.fromkeys(services, True)
    self.valid = dict.fromkeys(services, True)
    self.alive = dict.fromkeys(services, True)
    self.updated = dict.fromkeys(services, True)
    self.recv_time = dict.fromkeys(services, 100.0)
    self.logMonoTime = dict.fromkeys(services, int(time.monotonic() * 1e9))


def tlv_message(state: str = "green", conf: float = 0.75, status: str = "running", box=BOX,
                go_after_red: bool = False, rel_id: int = 1, rel_box=BOX, vote: int | None = None,
                green_arrow: bool = False, early_yellow: bool = False):
  msg = log.Event.new_message()
  msg.init("carrotTlv")
  t = msg.carrotTlv
  t.status = status
  t.state = state
  t.stateConf = conf
  t.relevantTrackId = rel_id
  t.relevantVoteCls = {"red": 0, "yellow": 1, "green": 2, "redLeft": 3, "greenLeft": 4, "left": 6}.get(state, -1) if vote is None else vote
  t.goAfterRed = go_after_red
  t.greenArrow = green_arrow
  t.earlyYellow = early_yellow
  # W138: the fusion follows relevantBox, not dets[0]; dets is kept so tests can
  # prove the two are independent.
  t.relevantBox.x1, t.relevantBox.y1, t.relevantBox.x2, t.relevantBox.y2 = rel_box
  t.init("dets", 1)
  d = t.dets[0]
  d.cls = 2
  d.score = conf
  d.x1, d.y1, d.x2, d.y2 = box
  return t


def make_serv(detect_mode: int) -> CarrotServ:
  serv = CarrotServ.__new__(CarrotServ)
  serv.traffic_light_q = collections.deque(maxlen=20)
  serv.traffic_light_count = -1
  serv.traffic_state = 0
  serv.traffic_state_src = 0
  serv.tlv_detect_mode = detect_mode
  serv.tlv_detect_mode_poll = 0.0
  serv.tlv_det_support = 0
  serv.tlv_hold_until = 0.0
  serv.carrotCmdIndex = 0
  serv.carrotCmdIndex_last = 0
  serv.carrotCmd = ""
  serv.carrotArg = ""
  serv.params = SimpleNamespace(get_int=lambda key, _mode=detect_mode: _mode if key == "TrafficLightDetectMode" else 0)
  return serv


def snapshot(serv: CarrotServ):
  return serv.traffic_state, serv.traffic_state_src, serv.traffic_light_count, list(serv.traffic_light_q)


def _replay_detect(serv: CarrotServ) -> None:
  for color, cnf in (("Red Light", 0.9), ("Red Light", 0.9), ("Green Light", 0.8)):
    serv.traffic_light(0.5, 0.5, color, cnf)


def test_mode0_ignores_carrotTlv_and_mode1_feeds_like_mode2():
  def replay(mode, with_tlv):
    serv = make_serv(mode)
    if with_tlv:
      serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
      serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("redLikely")))
      serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green")))
    _replay_detect(serv)
    return snapshot(serv)

  baseline = replay(0, False)
  assert replay(0, True) == baseline
  # W129: TrafficLightDetectMode 1 and 2 both run the vision feed; the
  # stop-only vs stop-go distinction is enforced downstream (carrot_functions).
  assert replay(1, True) == replay(2, True)
  assert baseline[0] == 2  # the DETECT green trigger still works


def test_mode2_red_likely_is_graded_not_a_confirmed_color():
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("redLikely", conf=0.8)))
  assert (serv.traffic_state, serv.traffic_state_src) == (4, 1)
  assert serv.traffic_light_count == 5
  assert list(serv.traffic_light_q) == []  # graded state is not a color latch
  # A confirmed red message overrides the grade through the existing path.
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", conf=0.75)))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", conf=0.75)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  # Weak graded confidence is ignored entirely.
  weak = make_serv(2)
  weak._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("redLikely", conf=0.2)))
  assert snapshot(weak) == (0, 0, -1, [])


def test_first_confirmed_red_after_a_suspected_one_leaves_no_gap():
  def feed(serv, *states):
    seen = []
    for state in states:
      serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message(state, conf=0.75, go_after_red=True)))
      seen.append((serv.traffic_state, serv.traffic_state_src))
    return seen
  assert feed(make_serv(2), "redLikely", "red", "red") == [(4, 1), (4, 1), (1, 1)]
  assert feed(make_serv(2), "redLikely", "redLeft", "redLeft") == [(4, 1), (4, 1), (1, 1)]
  assert feed(make_serv(2), "red", "red") == [(0, 0), (1, 1)]  # as before without a suspected red
  assert feed(make_serv(2), "redLikely", "green") == [(4, 1), (0, 0)]
  serv = make_serv(2)
  serv.traffic_state, serv.traffic_state_src = 4, 1
  serv.traffic_light(0.5, 0.5, "Red Light", 0.9)  # a red that does not come from the camera
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


@pytest.mark.parametrize("vote_cls, blinker, atc, state", [
  (3, True, "", 0), (3, False, "turn left", 0),  # red with the left arrow lit, turning left: that is a go
  (3, False, "", 4), (3, False, "turn right", 4),
  (0, True, "", 4), (5, True, "", 4),
])
def test_a_suspected_red_with_a_left_arrow_does_not_slow_a_left_turn(vote_cls, blinker, atc, state):
  serv = make_serv(2)
  serv.atcType = atc
  msg = tlv_message("redLikely", conf=0.9)
  msg.relevantVoteCls = vote_cls
  serv._update_tlv_fusion(FakeSM(carrotTlv=msg, carState=SimpleNamespace(leftBlinker=blinker)))
  assert (serv.traffic_state, serv.traffic_state_src) == (state, int(state != 0))


def test_mode2_feed_red_then_green_uses_existing_trigger_logic():
  serv = make_serv(2)
  # traffic_light() latches a color only once the same spot repeats.
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", conf=0.75)))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", conf=0.75)))
  assert serv.traffic_state == 1
  assert serv.traffic_state_src == 1
  assert serv.traffic_light_count == 5
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", conf=0.75, go_after_red=True)))
  assert serv.traffic_state == 2
  assert serv.traffic_state_src == 1


def test_mode2_green_without_go_after_red_keeps_previous_and_fresh_stays_off():
  # Same-track green (W74D B2): a green from a light NOT confirmed red within
  # 120 s must not feed the confirmed-colour path.
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", conf=0.75)))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", conf=0.75)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  # goAfterRed False keeps the previous red: a stored 0 would kill the edge.
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", conf=0.75)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  # goAfterRed True still fires the existing red->green trigger.
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", conf=0.75, go_after_red=True)))
  assert (serv.traffic_state, serv.traffic_state_src) == (2, 1)
  # A fresh serv with no prior red stays off for a gated green.
  fresh = make_serv(2)
  fresh._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", conf=0.75)))
  assert snapshot(fresh) == (0, 0, -1, [])


def test_mode2_left_arrow_uses_left_turn_path():
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("greenLeft", go_after_red=True),
                                 carState=SimpleNamespace(leftBlinker=True)))
  assert serv.traffic_state == 3
  assert serv.traffic_state_src == 1


def test_tlv_state_color_maps_every_state_and_intent():
  from openpilot.selfdrive.carrot.carrot_serv import tlv_state_color
  cases = {
    (0, False): None, (0, True): None,
    (1, False): "Red Light", (1, True): "Red Light",
    (2, False): "Yellow Light", (2, True): "Yellow Light",
    (3, False): "Green Light", (3, True): "Green Light",
    (4, False): "Red Light", (4, True): "Left turn",
    (5, False): "Red Light", (5, True): "Left turn",
    (6, False): "Green Light", (6, True): "Left turn",
    (7, False): None, (7, True): None,  # graded redLikely is not a color
  }
  for (state, intent), color in cases.items():
    assert tlv_state_color(state, intent) == color, (state, intent)


def test_mode2_left_phase_intent_from_carstate_and_atctype():
  # redLeft + left blinker -> Left turn -> left path (state 3)
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("redLeft", go_after_red=True),
                                 carState=SimpleNamespace(leftBlinker=True)))
  assert serv.traffic_state == 3
  # greenLeft + carrotMan atcType intent (same definition tlvd uses)
  serv2 = make_serv(2)
  serv2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("greenLeft", go_after_red=True),
                                  carrotMan=SimpleNamespace(atcType="atc left")))
  assert serv2.traffic_state == 3
  # "turn left" atcType also counts
  serv3 = make_serv(2)
  serv3._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv3._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv3._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("left", go_after_red=True),
                                  carrotMan=SimpleNamespace(atcType="turn left")))
  assert serv3.traffic_state == 3


def test_mode2_left_phases_without_intent_are_straight_phases():
  # redLeft without intent -> Red Light: stays red
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("redLeft")))
  assert serv.traffic_state == 1
  # greenLeft without intent -> Green Light: the red->green edge fires
  serv2 = make_serv(2)
  serv2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("greenLeft", go_after_red=True)))
  assert serv2.traffic_state == 2
  # bare left arrow without intent -> Red Light (straight is not allowed)
  serv3 = make_serv(2)
  serv3._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv3._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv3._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("left")))
  assert serv3.traffic_state == 1


def test_tlv_hold_keeps_src1_state_across_a_05s_carrotTlv_gap(monkeypatch):
  # W143: a src-1 TLV state is held by wall time (0.8 s), not loop count, so the
  # ~0.4 s tlvd inference gaps cannot drop trafficState while TLV red is active.
  import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
  clock = [100.0]
  monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: clock[0])
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  assert serv.traffic_state == 1 and serv.traffic_state_src == 1
  # 20 Hz loop stepping 0.05 s with no new carrotTlv: still held at 0.6 s.
  for _ in range(12):
    clock[0] += 0.05
    serv._update_cmd()
  assert serv.traffic_state == 1 and serv.traffic_state_src == 1
  # At 0.85 s the hold has expired: state drops to none.
  clock[0] += 0.25
  serv._update_cmd()
  assert serv.traffic_state == 0 and serv.traffic_state_src == 0


def test_navi_detect_path_still_expires_after_five_loops(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
  clock = [100.0]
  monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: clock[0])
  serv = make_serv(2)
  serv._handle_detect_command("Red Light,0.5,0.5,0.9")
  assert serv.traffic_state_src == 0 and serv.traffic_light_count == 5
  for _ in range(5):
    serv._update_cmd()
  assert serv.traffic_light_count == 0  # 5 loops of validity, no wall-time hold
  serv._update_cmd()
  assert serv.traffic_light_count == -1
  assert serv.traffic_state == 0


def test_hold_keeps_tlv_det_support_while_held(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
  clock = [100.0]
  monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: clock[0])
  serv = make_serv(2)
  msg = tlv_message("red")
  msg.relevantDetSupport = 3
  serv._update_tlv_fusion(FakeSM(carrotTlv=msg))
  serv._update_tlv_fusion(FakeSM(carrotTlv=msg))
  assert serv.tlv_det_support == 3
  for _ in range(8):
    clock[0] += 0.05
    serv._update_cmd()
  assert serv.traffic_state == 1 and serv.tlv_det_support == 3


def test_tlv_detect_mode_is_cached_and_refreshed_at_most_once_per_second(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
  calls = []

  def fake_get_int(key):
    calls.append(key)
    return 0

  serv = CarrotServ.__new__(CarrotServ)
  serv.traffic_light_q = collections.deque(maxlen=20)
  serv.traffic_light_count = -1
  serv.traffic_state = 0
  serv.traffic_state_src = 0
  serv.tlv_detect_mode = 2
  serv.tlv_detect_mode_poll = 0.0
  serv.params = SimpleNamespace(get_int=fake_get_int)
  clock = [200.0]
  monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: clock[0])
  sm = FakeSM(carrotTlv=tlv_message("green"))
  serv._update_tlv_fusion(sm)
  serv._update_tlv_fusion(sm)
  # W-FGO2 (E2d) polls CarrotTlvStopGo in the same 1 s block, right after
  # TrafficLightDetectMode, so the cached list holds both keys and neither
  # is re-read inside the second.
  assert calls == ["TrafficLightDetectMode", "CarrotTlvStopGo"]
  clock[0] += 2.0
  serv._update_tlv_fusion(sm)
  assert calls == ["TrafficLightDetectMode", "CarrotTlvStopGo"] * 2


def test_mode2_ignores_bad_or_inactive_tlv_messages():
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", status="suspended")))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", conf=0.2)))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("none")))
  empty = log.Event.new_message()
  empty.init("carrotTlv")
  empty.carrotTlv.status = "running"
  empty.carrotTlv.state = "green"
  empty.carrotTlv.stateConf = 0.75
  empty.carrotTlv.relevantTrackId = -1
  empty.carrotTlv.init("dets", 0)
  serv._update_tlv_fusion(FakeSM(carrotTlv=empty.carrotTlv))
  assert snapshot(serv) == (0, 0, -1, [])


# ---------------------------------------------------------------------------
# W138: fusion follows relevantBox, not dets[0]; the message must be valid.
# ---------------------------------------------------------------------------

def test_fusion_uses_relevant_box_not_dets0():
  serv = make_serv(2)
  # red confirmed with the relevant box far from dets[0]; the recorded position
  # must be the relevantBox centre, not the unrelated detection.
  rel = (900.0, 400.0, 940.0, 440.0)      # centre (920, 420)
  det0 = (100.0, 600.0, 140.0, 640.0)     # centre (120, 640)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", box=det0, rel_box=rel)))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", box=det0, rel_box=rel)))
  assert serv.traffic_state == 1
  assert (serv.traffic_light_q[-1][0], serv.traffic_light_q[-1][1]) == (920.0 / 1928.0, 420.0 / 1208.0)


def test_fusion_returns_when_relevant_track_missing():
  serv = make_serv(2)
  base = snapshot(serv)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_id=-1)))
  assert snapshot(serv) == base


def test_fusion_returns_when_relevant_box_degenerate():
  serv = make_serv(2)
  base = snapshot(serv)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_box=(0.0, 0.0, 0.0, 0.0))))
  assert snapshot(serv) == base


def test_fusion_requires_valid_message():
  serv = make_serv(2)
  base = snapshot(serv)
  msg = tlv_message("red")
  sm = FakeSM(carrotTlv=msg)
  sm.valid["carrotTlv"] = False
  serv._update_tlv_fusion(sm)
  assert snapshot(serv) == base


def test_fusion_accepts_running_message_without_dets():
  # W138: the len(dets) == 0 gate is dropped; a running message with a valid
  # relevantBox feeds the fusion even when dets is empty (relevant track had no
  # detector match this frame).
  serv = make_serv(2)
  msg = log.Event.new_message()
  msg.init("carrotTlv")
  t = msg.carrotTlv
  t.status = "running"
  t.state = "red"
  t.stateConf = 0.75
  t.relevantTrackId = 1
  t.relevantBox.x1, t.relevantBox.y1, t.relevantBox.x2, t.relevantBox.y2 = BOX
  t.init("dets", 0)
  serv._update_tlv_fusion(FakeSM(carrotTlv=t))
  serv._update_tlv_fusion(FakeSM(carrotTlv=t))
  assert serv.traffic_state == 1


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_man_input as carrot_man_input
  monkeypatch.setattr(carrot_man_input.time, "monotonic", lambda: 100.0)


def carrot_man_message(state: int = 2, src: int = 1, speed: int = 60,
                       atc_type: str = "", x_dist: int = 0, det_support: int = 0):
  msg = log.Event.new_message()
  msg.init("carrotMan")
  msg.carrotMan.desiredSpeed = speed
  msg.carrotMan.trafficState = state
  msg.carrotMan.trafficStateSrc = src
  msg.carrotMan.tlvDetSupport = det_support
  msg.carrotMan.atcType = atc_type
  msg.carrotMan.activeCarrot = 0
  msg.carrotMan.xDistToTurn = x_dist
  return msg.carrotMan


def planner_for_gate(stop_sign: bool) -> CarrotPlanner:
  planner = CarrotPlanner.__new__(CarrotPlanner)
  # The skeleton skips __init__: give the start rule the mode it reads (2 is the
  # __init__ default, so these gate tests keep their stop&go behaviour).
  planner.trafficLightDetectMode = 2
  planner.trafficState_carrot = 1
  planner.trafficState_carrot_src = 1
  planner.soft_hold_active = 0
  planner.xState = XState.e2eStopped
  planner.carrot_stay_stop = False
  planner.last_model_stop_sign = stop_sign
  planner.traffic_starting_count = 0
  planner.tlv_standstill_hold_frames = 0
  planner.tlv_hold_run = False
  planner.tlv_gas_cooldown_frames = 0
  planner.coast_cap_active = False
  planner.left_blinker_pre_stop = False
  planner.left_blinker_off_frames = 0
  planner.a4_frame = 0
  planner.a4_approach = collections.deque(maxlen=TLV_A4_APPROACH_WINDOW_FRAMES + 5)
  planner.a4_stop_frame = None
  planner.a4_approach_median = None
  planner.a4_standstill_dists = collections.deque(maxlen=200)
  planner.a4_standstill_ok_frames = 0
  planner.a4_lane_ok = False
  planner.tlv_coast_moving_frames = 0
  planner.tlv_coast_stop_sign_seen = False
  planner.tlv_coast_released = False
  # WLF2: the lead-follow latch state (this skeleton skips CarrotPlanner.__init__).
  planner.lead_follow_active = False
  planner.lead_follow_arm_frames = 0
  planner.lead_follow_d_stop = None
  planner.lead_follow_d_prev = 0.0
  planner.tlv_veto_active = False
  planner.tlv_veto_started = 0.0
  planner.tlv_red_confirmed_at = None
  planner.tlv_log_veto_t = -1e9
  planner.tlv_log_clear_t = -1e9
  planner.tlv_log_coast_t = -1e9
  # W143: model-clear timer. A model that is already clear has been clear for
  # long enough unless a test explicitly simulates the transition.
  planner.model_stop_clear_since = None if stop_sign else time.monotonic() - 10.0
  planner.tlv_green_chime_done = False
  # W-GREENFIX1: the front-of-queue TLV green override state.
  planner.tlv_green_hold = GreenHold()
  planner.tlv_green_override_logged = False
  planner.add_event = lambda *_a, **_k: None
  return planner


def gate_sm(carrot_man, left=False, right=False, gas=False, enabled=True, model=None, radar=None):
  services = {
    'carrotMan': carrot_man,
    'carState': SimpleNamespace(leftBlinker=left, rightBlinker=right, gasPressed=gas),
    'selfdriveState': SimpleNamespace(enabled=enabled),
  }
  if model is not None:
    services['modelV2'] = model
  if radar is not None:
    services['radarState'] = radar
  return FakeSM(**services)


def test_tlv_green_holds_start_while_model_signals_stop():
  planner = planner_for_gate(stop_sign=True)
  assert planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eStopped
  assert planner.trafficState_carrot == 1  # held so the edge can fire later


def test_tlv_green_starts_once_both_cues_agree():
  planner = planner_for_gate(stop_sign=True)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0)
  planner.last_model_stop_sign = False
  planner.model_stop_clear_since = time.monotonic() - 2.0  # clear for good
  assert planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eCruise
  assert planner.traffic_starting_count == 10.0 / DT_MDL
  assert planner.trafficState_carrot == 2


def test_navi_green_trigger_is_unchanged_even_with_model_stop():
  # src == 0 keeps the pre-existing red->green trigger byte-identical.
  planner = planner_for_gate(stop_sign=True)
  assert planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=0)), 20.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eCruise
  assert planner.trafficState_carrot == 2


def test_tlv_left_holds_start_while_model_signals_stop():
  planner = planner_for_gate(stop_sign=True)
  assert planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 20.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eStopped
  assert planner.trafficState_carrot == 1  # held so the edge can fire later


def test_tlv_left_starts_once_both_cues_agree():
  planner = planner_for_gate(stop_sign=True)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 20.0, 60.0)
  planner.last_model_stop_sign = False
  planner.model_stop_clear_since = time.monotonic() - 2.0  # clear for good
  assert planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 20.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eCruise
  assert planner.traffic_starting_count == 10.0 / DT_MDL
  assert planner.trafficState_carrot == 3


def test_navi_left_trigger_is_unchanged_even_with_model_stop():
  # src == 0 keeps the pre-existing red->left trigger byte-identical.
  planner = planner_for_gate(stop_sign=True)
  assert planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=0), left=True), 20.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eCruise
  assert planner.trafficState_carrot == 3


def test_tlv_green_decay_leaves_normal_behavior():
  planner = planner_for_gate(stop_sign=True)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0)
  assert planner.trafficState_carrot == 1
  # tlv trigger decays to none before the model cue clears.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 20.0, 60.0)
  assert planner.trafficState_carrot == 0
  assert planner.xState == XState.e2eStopped


def test_red_likely_grade_holds_start_edge_for_green():
  # Confirmed red (1) -> graded redLikely (4) -> green (2): the grade must
  # hold 1 so the red->green edge still fires.
  planner = planner_for_gate(stop_sign=False)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=4, src=1)), 20.0, 60.0)
  assert planner.trafficState_carrot == 1  # grade held, not stored
  assert planner.carrot_stay_stop is False
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert planner.traffic_starting_count == 10.0 / DT_MDL
  assert planner.trafficState_carrot == 2


def test_red_likely_to_green_without_confirmed_red_does_not_start():
  # 0 -> 4 -> 2: the grade is not a confirmed red, so no start edge.
  planner = planner_for_gate(stop_sign=False)
  planner.trafficState_carrot = 0
  planner._update_carrot_man(gate_sm(carrot_man_message(state=4, src=1)), 20.0, 60.0)
  assert planner.trafficState_carrot == 0
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0)
  assert planner.xState == XState.e2eStopped
  assert planner.trafficState_carrot == 2


def test_red_likely_grade_holds_start_edge_for_left():
  # 1 -> 4 -> 3 with left intent: same hold for the red->left edge; 4 is not
  # in [1, 2], so the left-blinker stay-stop branch is untouched.
  planner = planner_for_gate(stop_sign=False)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=4, src=1), left=True), 20.0, 60.0)
  assert planner.trafficState_carrot == 1
  assert planner.carrot_stay_stop is False
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 20.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert planner.traffic_starting_count == 10.0 / DT_MDL
  assert planner.trafficState_carrot == 3


def test_red_likely_grade_never_overwrites_confirmed_state():
  # 0 -> 4 alone leaves the confirmed state untouched (the grade is not red).
  planner = planner_for_gate(stop_sign=False)
  planner.trafficState_carrot = 0
  planner._update_carrot_man(gate_sm(carrot_man_message(state=4, src=1)), 20.0, 60.0)
  assert planner.trafficState_carrot == 0
  assert planner.xState == XState.e2eStopped
  # 4 is not in (2, 3): the grade alone cannot create tlv_start_disagrees
  # (src 1 + model stop sign) either.
  stopped = planner_for_gate(stop_sign=True)
  stopped._update_carrot_man(gate_sm(carrot_man_message(state=4, src=1)), 20.0, 60.0)
  assert stopped.trafficState_carrot == 1  # held, no store, no start
  assert stopped.xState == XState.e2eStopped


# ---------------------------------------------------------------------------
# Graded redLikely -> coast (mode 2 only)
# ---------------------------------------------------------------------------

def accel_planner(detect_mode: int = 2) -> CarrotPlanner:
  planner = CarrotPlanner.__new__(CarrotPlanner)
  planner.trafficLightDetectMode = detect_mode
  planner.myDrivingMode = DrivingMode.Normal
  planner.myHighModeFactor = 1.2
  planner.mySafeFactor = 1.0
  for index in range(7):
    setattr(planner, f"cruiseMaxVals{index}", 1.6)
  planner.tlv_red_active = False
  planner.last_model_start_sign = False
  planner.last_model_stop_sign = False
  planner.coast_cap_active = False
  planner.tlv_gas_cooldown_frames = 0
  planner.tlv_standstill_hold_frames = 0
  planner.trafficState_carrot = 0
  planner.trafficState_carrot_src = 0
  planner.carrot_stay_stop = False
  planner.tlv_coast_moving_frames = 0
  planner.tlv_coast_stop_sign_seen = False
  planner.tlv_coast_released = False
  planner.lead_follow_active = False
  planner.lead_follow_arm_frames = 0
  planner.lead_follow_d_stop = None
  planner.lead_follow_d_prev = 0.0
  planner.tlv_veto_active = False
  planner.tlv_veto_started = 0.0
  planner.tlv_red_confirmed_at = None
  planner.tlv_log_veto_t = -1e9
  planner.tlv_log_clear_t = -1e9
  planner.tlv_log_coast_t = -1e9
  planner.model_stop_sign_t = None
  planner.tlv_fast_gate_open = False
  planner._fast_gate_ep_start = 0.0
  planner._fast_gate_started_slow = False
  planner._fast_gate_applied = False
  planner._fast_gate_opened_by = None
  planner._raw_red_prev = False
  planner._fast_gate_last_red_t = None
  return planner


def test_red_active_reader_requires_fresh_tlv_source():
  planner = CarrotPlanner.__new__(CarrotPlanner)
  assert planner._read_tlv_red_active(FakeSM(carrotMan=carrot_man_message(state=4, src=1))) is True
  # W74D fix: a confirmed red (state 1, src 1) must also read as active.
  assert planner._read_tlv_red_active(FakeSM(carrotMan=carrot_man_message(state=1, src=1))) is True
  assert planner._read_tlv_red_active(FakeSM(carrotMan=carrot_man_message(state=4, src=0))) is False
  assert planner._read_tlv_red_active(FakeSM(carrotMan=carrot_man_message(state=1, src=0))) is False
  assert planner._read_tlv_red_active(FakeSM(carrotMan=carrot_man_message(state=2, src=1))) is False
  assert planner._read_tlv_red_active(FakeSM(carrotMan=carrot_man_message(state=3, src=1))) is False
  stale = FakeSM(carrotMan=carrot_man_message(state=4, src=1))
  stale.recv_time['carrotMan'] = 50.0  # frozen clock at 100.0 -> 50 s old
  assert planner._read_tlv_red_active(stale) is False
  assert planner._read_tlv_red_active(FakeSM()) is False


def test_coast_cap_stays_on_across_a_05s_tlv_gap_while_moving(monkeypatch):
  # W143: while the held src-1 state keeps carrotMan.trafficState at 1, the
  # moving counter must keep accumulating across a carrotTlv gap instead of
  # resetting every second.
  import openpilot.selfdrive.carrot.carrot_functions as carrot_functions
  monkeypatch.setattr(carrot_functions.time, "monotonic", lambda: 100.0)
  planner = accel_planner(2)
  for _ in range(10):
    planner.tlv_red_active = planner._read_tlv_red_active(FakeSM(carrotMan=carrot_man_message(state=1, src=1)))
    planner._update_coast_cap(22.2)
  assert planner.coast_cap_active is True
  assert planner.tlv_coast_moving_frames == 10


def test_coast_cap_ignores_model_start_sign_and_requires_mode2():
  # W74D follow-up: startSign is True while cruising toward a red the model has
  # not noticed (model_v ~ 17-22 m/s), so it must not release the cap.
  planner = accel_planner(2)
  planner.tlv_red_active = True
  planner.last_model_start_sign = True
  planner._update_coast_cap(22.2)
  assert planner.coast_cap_active is True
  planner.last_model_start_sign = False
  planner._update_coast_cap(22.2)
  assert planner.coast_cap_active is True
  for mode in (0, 1):
    legacy = accel_planner(mode)
    legacy.tlv_red_active = True
    legacy._update_coast_cap(22.2)
    assert legacy.coast_cap_active is False
  idle = accel_planner(2)
  idle._update_coast_cap(22.2)
  assert idle.coast_cap_active is False  # no red active


def test_highway_red_with_model_start_sign_keeps_cap_on():
  # Regression for the Claude-found defect: 80 km/h, model_v ~ 22 m/s makes
  # startSign True; the cap must still engage toward a TLV-confirmed red.
  planner = accel_planner(2)
  planner.tlv_red_active = planner._read_tlv_red_active(
    FakeSM(carrotMan=carrot_man_message(state=1, src=1)))
  planner.last_model_start_sign = True
  planner._update_coast_cap(80.0 / 3.6)
  assert planner.coast_cap_active is True


def test_coast_cap_survives_promotion_from_graded_to_confirmed_red():
  # W74D fix scenario: 80 km/h, red confirmed about 110 m out before
  # supercombo arms its stopSign. 4 -> 1 must not open a cap-off gap frame.
  planner = accel_planner(2)
  for state in (4, 1):
    planner.tlv_red_active = planner._read_tlv_red_active(
      FakeSM(carrotMan=carrot_man_message(state=state, src=1)))
    planner._update_coast_cap(22.2)
    assert planner.tlv_red_active is True
    assert planner.coast_cap_active is True


def test_confirmed_red_cap_stays_on_at_standstill_with_model_start_sign():
  planner = accel_planner(2)
  planner.tlv_red_active = planner._read_tlv_red_active(
    FakeSM(carrotMan=carrot_man_message(state=1, src=1)))
  assert planner.tlv_red_active is True
  planner.last_model_start_sign = True
  planner._update_coast_cap(0.0)
  assert planner.coast_cap_active is True  # no creeping into the red


def test_confirmed_red_cap_only_mode2():
  for mode in (0, 1):
    planner = accel_planner(mode)
    planner.tlv_red_active = planner._read_tlv_red_active(
      FakeSM(carrotMan=carrot_man_message(state=1, src=1)))
    assert planner.tlv_red_active is True
    planner._update_coast_cap(22.2)
    assert planner.coast_cap_active is False


def test_non_tlv_confirmed_red_keeps_cap_off():
  planner = accel_planner(2)
  planner.tlv_red_active = planner._read_tlv_red_active(
    FakeSM(carrotMan=carrot_man_message(state=1, src=0)))
  assert planner.tlv_red_active is False
  planner._update_coast_cap(22.2)
  assert planner.coast_cap_active is False


def test_confirmed_red_cap_gas_cooldown_and_rearm():
  planner = accel_planner(2)
  planner.tlv_red_active = planner._read_tlv_red_active(
    FakeSM(carrotMan=carrot_man_message(state=1, src=1)))
  planner._update_coast_cap(0.0)
  assert planner.coast_cap_active is True
  planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=True))
  planner._update_coast_cap(0.0)
  assert planner.coast_cap_active is False  # suppressed during the cooldown
  for _ in range(TLV_GAS_COOLDOWN_FRAMES):
    planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=False))
    planner._update_coast_cap(0.0)
  assert planner.tlv_gas_cooldown_frames == 0
  assert planner.coast_cap_active is True  # re-armed while still confirmed red


def test_coast_timeout_releases_after_12s_moving_without_stop_sign(monkeypatch):
  events = []
  monkeypatch.setattr(carrot_functions, 'cloudlog',
                      SimpleNamespace(event=lambda name, **kw: events.append((name, kw))))
  planner = accel_planner(2)
  planner.tlv_red_active = True
  planner.tlv_red_confirmed_at = 90.0  # frozen clock at 100.0 -> 10 s old
  for _ in range(TLV_COAST_MAX_MOVING_FRAMES):
    planner._update_coast_cap(22.2)
    assert planner.coast_cap_active is True
  planner._update_coast_cap(22.2)
  assert planner.tlv_coast_released is True
  assert planner.coast_cap_active is False
  timeouts = [e for e in events if e[0] == 'tlv_coast_timeout']
  assert len(timeouts) == 1
  assert timeouts[0][1]['v_ego'] == 22.2
  assert timeouts[0][1]['moving_s'] >= TLV_COAST_MAX_MOVING_S
  assert timeouts[0][1]['red_age_s'] == pytest.approx(10.0)
  # Latched: stays released while the red persists, no repeated events.
  for _ in range(50):
    planner._update_coast_cap(22.2)
    assert planner.coast_cap_active is False
  assert len([e for e in events if e[0] == 'tlv_coast_timeout']) == 1
  # Leaving (1, 4) and coming back re-arms a fresh window.
  planner.tlv_red_active = False
  planner._update_coast_cap(22.2)
  assert planner.tlv_coast_released is False
  planner.tlv_red_active = True
  planner._update_coast_cap(22.2)
  assert planner.coast_cap_active is True


def test_coast_timeout_never_releases_when_stop_sign_seen(monkeypatch):
  events = []
  monkeypatch.setattr(carrot_functions, 'cloudlog',
                      SimpleNamespace(event=lambda name, **kw: events.append((name, kw))))
  planner = accel_planner(2)
  planner.tlv_red_active = True
  for i in range(TLV_COAST_MAX_MOVING_FRAMES + 80):
    planner.last_model_stop_sign = (i == 5)  # stopSign arms within the window
    planner._update_coast_cap(22.2)
    assert planner.coast_cap_active is True
  assert planner.tlv_coast_released is False
  assert [e for e in events if e[0] == 'tlv_coast_timeout'] == []


def test_coast_cap_standstill_holds_indefinitely(monkeypatch):
  events = []
  monkeypatch.setattr(carrot_functions, 'cloudlog',
                      SimpleNamespace(event=lambda name, **kw: events.append((name, kw))))
  planner = accel_planner(2)
  planner.tlv_red_active = True
  planner.last_model_start_sign = True
  for _ in range(TLV_COAST_MAX_MOVING_FRAMES + 60):
    planner._update_coast_cap(0.0)
    assert planner.coast_cap_active is True
  assert planner.tlv_coast_released is False
  assert [e for e in events if e[0] == 'tlv_coast_timeout'] == []


def test_coast_cap_zeroes_accel_and_never_adds_braking():
  planner = accel_planner()
  base = planner.get_carrot_accel(10.0)
  assert base > 0.0
  planner.coast_cap_active = True
  assert planner.get_carrot_accel(10.0) == 0.0
  # Only the upper bound moves: no braking request is created here.
  assert planner.get_carrot_accel(0.0) == 0.0
  legacy = accel_planner(1)
  assert legacy.coast_cap_active is False
  assert legacy.get_carrot_accel(10.0) == pytest.approx(base)


def test_check_model_stopping_records_start_sign():
  def fresh_planner() -> CarrotPlanner:
    planner = CarrotPlanner.__new__(CarrotPlanner)
    planner.xStopFilter = MyMovingAverage(3)
    planner.xStopFilter2 = MyMovingAverage(15)
    planner.vFilter = MyMovingAverage(10)
    planner.stopSignCount = 0
    planner.startSignCount = 0
    planner.trafficState = None
    planner.last_model_stop_sign = True
    planner.last_model_start_sign = False
    planner.model_stop_clear_since = None
    return planner

  go = fresh_planner()
  v_go = np.zeros(75, dtype=np.float64)
  v_go[-1] = 10.0  # model velocity implies a start
  go.check_model_stopping(0.0, v_go, 0.1, 0.0, 15.0, np.zeros_like(v_go), 100.0)
  assert go.last_model_start_sign is True

  stop = fresh_planner()
  v_stop = np.zeros(75, dtype=np.float64)
  stop.check_model_stopping(0.0, v_stop, 0.1, 0.0, 15.0, np.zeros_like(v_stop), 100.0)
  assert stop.last_model_start_sign is False
  assert stop.last_model_stop_sign is True


# ---------------------------------------------------------------------------
# W74D (A): TLV red->left start policy
# ---------------------------------------------------------------------------

def test_tlv_left_route_near_allows_start_without_blinker():
  planner = planner_for_gate(stop_sign=False)
  sm = gate_sm(carrot_man_message(state=3, src=1, atc_type="turn left", x_dist=50))
  assert planner._update_carrot_man(sm, 0.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eCruise
  assert planner.traffic_starting_count == 10.0 / DT_MDL
  assert planner.trafficState_carrot == 3


def test_tlv_left_route_far_away_does_not_start():
  planner = planner_for_gate(stop_sign=False)
  sm = gate_sm(carrot_man_message(state=3, src=1, atc_type="turn left", x_dist=200))
  assert planner._update_carrot_man(sm, 0.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eStopped


def test_tlv_left_blinker_before_stop_allows_start():
  planner = planner_for_gate(stop_sign=False)
  # Blinker already on while moving primes the pre-stop condition.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1), left=True), 20.0, 60.0)
  assert planner.left_blinker_pre_stop is True
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert planner.trafficState_carrot == 3


def test_tlv_left_blinker_after_stop_without_lane_signal_does_not_start():
  planner = planner_for_gate(stop_sign=False)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1)), 20.0, 60.0)
  assert planner.left_blinker_pre_stop is False
  sm = gate_sm(carrot_man_message(state=3, src=1), left=True)  # blinker on only after the stop
  planner._update_carrot_man(sm, 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


@pytest.mark.parametrize(("left", "right", "starts"), ((True, False, True), (True, True, False), (False, False, False)))
def test_green_and_arrow_at_once_need_the_blinker_but_no_lane(left, right, starts):
  planner = planner_for_gate(stop_sign=False)
  message = carrot_man_message(state=3, src=1, atc_type="turn left", x_dist=200)   # too far to count
  message.tlvGreenArrow = True
  planner._update_carrot_man(gate_sm(message, left=left, right=right), 0.0, 60.0)
  assert (planner.xState == XState.e2eCruise) is starts


def test_tlv_left_blinker_off_gap_over_half_second_does_not_start():
  planner = planner_for_gate(stop_sign=False)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1), left=True), 20.0, 60.0)
  assert planner.left_blinker_pre_stop is True
  for _ in range(11):  # 11 * 0.05 s = 0.55 s > 0.5 s off-gap while stopped
    planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1)), 0.0, 60.0)
  assert planner.left_blinker_pre_stop is False
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


def test_tlv_left_right_blinker_vetoes_route_left():
  planner = planner_for_gate(stop_sign=False)
  sm = gate_sm(carrot_man_message(state=3, src=1, atc_type="turn left", x_dist=50), right=True)
  planner._update_carrot_man(sm, 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


# ---------------------------------------------------------------------------
# W74D (B1): standstill red hold survives unknown
# ---------------------------------------------------------------------------

def test_tlv_red_hold_survives_unknown_then_green_starts():
  planner = planner_for_gate(stop_sign=False)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1)), 0.0, 60.0)
  assert (planner.trafficState_carrot, planner.trafficState_carrot_src) == (1, 1)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)
  assert planner.trafficState_carrot == 1  # held through the unknown
  assert planner.tlv_standstill_hold_frames == TLV_RED_HOLD_FRAMES
  for _ in range(100):
    planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)
  assert planner.trafficState_carrot == 1
  assert planner.tlv_standstill_hold_frames == TLV_RED_HOLD_FRAMES - 100
  # A (same-track) green still fires the red->green start edge.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 0.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert planner.traffic_starting_count == 10.0 / DT_MDL
  assert planner.trafficState_carrot == 2


def test_tlv_red_hold_expires_after_120s_and_no_late_start():
  planner = planner_for_gate(stop_sign=False)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1)), 0.0, 60.0)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)  # armed
  for _ in range(TLV_RED_HOLD_FRAMES - 1):
    planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)
  assert planner.trafficState_carrot == 1  # still held at 2400 state-0 frames
  assert planner.tlv_standstill_hold_frames == 1
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)
  assert planner.tlv_standstill_hold_frames == 0
  assert planner.trafficState_carrot == 0  # 120 s elapsed: hold ends, no re-arm
  # A green now cannot create a start edge: the red has been dropped.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped
  assert planner.trafficState_carrot == 2


def test_tlv_red_hold_gas_clears_and_does_not_rearm():
  planner = planner_for_gate(stop_sign=False)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1)), 0.0, 60.0)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)
  assert planner.tlv_standstill_hold_frames == TLV_RED_HOLD_FRAMES
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0), gas=True), 0.0, 60.0)
  assert planner.tlv_standstill_hold_frames == 0
  assert planner.trafficState_carrot == 0
  # Still unknown and stopped: this run does not re-arm after the gas.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)
  assert planner.tlv_standstill_hold_frames == 0
  assert planner.trafficState_carrot == 0


# ---------------------------------------------------------------------------
# W74D (B3): gas override cooldown
# ---------------------------------------------------------------------------

def test_gas_cooldown_suppresses_and_rearms_the_red_active_cap():
  planner = accel_planner(2)
  planner.coast_cap_active = True
  planner.tlv_red_active = True
  planner.last_model_start_sign = False
  planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=True))
  assert planner.tlv_gas_cooldown_frames == TLV_GAS_COOLDOWN_FRAMES
  assert planner.coast_cap_active is False
  planner._update_coast_cap(0.0)
  assert planner.coast_cap_active is False  # suppressed during the cooldown
  for _ in range(TLV_GAS_COOLDOWN_FRAMES - 1):
    planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=False))
    planner._update_coast_cap(0.0)
  assert planner.tlv_gas_cooldown_frames == 1
  assert planner.coast_cap_active is False
  planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=False))
  planner._update_coast_cap(0.0)
  assert planner.tlv_gas_cooldown_frames == 0
  assert planner.coast_cap_active is True  # rearmed 10 s after release


@pytest.mark.parametrize("stored, since_confirmed_s, overrides", [
  (0, None, False), (0, 6.0, False),
  (0, 1.0, True),    # the same red, back after a gap
  (1, 60.0, True),   # held at the stop line with the light out of the picture, then a suspected look at it
])
def test_gas_on_a_suspected_red_overrides_only_a_red_the_driver_knows(monkeypatch, stored, since_confirmed_s, overrides):
  monkeypatch.setattr(carrot_functions.time, "monotonic", lambda: 1000.0)
  planner = accel_planner(2)
  planner.tlv_fast_gate_open, planner._fast_gate_last_red_t = False, None
  planner.trafficState_carrot = planner.trafficState_carrot_src = stored
  planner.tlv_confirmed_red_t = 1000.0 - since_confirmed_s if since_confirmed_s is not None else -1e9
  planner.tlv_red_active = planner._apply_fast_gate(True, None, 0.0)
  planner._update_coast_cap(0.0)
  assert planner.coast_cap_active is True
  planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=True))
  assert planner.tlv_gas_cooldown_frames == (TLV_GAS_COOLDOWN_FRAMES if overrides else 0)


def test_gas_during_tlv_red_suppresses_edges_for_10s():
  planner = planner_for_gate(stop_sign=False)
  # TLV red with left intent arms the src-1 stay-stop (a TLV control effect).
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1), left=True), 0.0, 60.0)
  assert planner.carrot_stay_stop is True
  planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=True))
  assert planner.tlv_gas_cooldown_frames == TLV_GAS_COOLDOWN_FRAMES
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1), left=True), 0.0, 60.0)
  assert planner.carrot_stay_stop is False  # suppressed during the cooldown
  # A green edge inside the cooldown is consumed (stored) but must not start.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped
  assert planner.trafficState_carrot == 2
  for _ in range(TLV_GAS_COOLDOWN_FRAMES):
    planner._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=False))
  assert planner.tlv_gas_cooldown_frames == 0
  # The consumed edge cannot start later.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped
  assert planner.trafficState_carrot == 2


# ---------------------------------------------------------------------------
# W74D: non-TLV (src 0) regression table
# ---------------------------------------------------------------------------

def test_non_tlv_src0_transitions_unchanged():
  cases = [
    # (state, left, right, exp_state, exp_started, exp_stay_stop)
    (1, True, False, 1, False, True),
    (2, False, False, 2, True, False),
    (3, True, True, 3, True, False),   # src 0 never used the right-blinker veto
    (2, True, False, 2, False, True),  # left intent: stay-stop, no green start
    (0, False, False, 0, False, False),
  ]
  for state, left, right, exp_state, exp_started, exp_stay_stop in cases:
    planner = planner_for_gate(stop_sign=False)
    planner.trafficState_carrot_src = 0  # the confirmed red came from navi (src 0)
    sm = gate_sm(carrot_man_message(state=state, src=0), left=left, right=right)
    planner._update_carrot_man(sm, 0.0, 60.0)
    assert planner.trafficState_carrot == exp_state, (state, left, right)
    assert (planner.xState == XState.e2eCruise) is exp_started, (state, left, right)
    assert planner.carrot_stay_stop is exp_stay_stop, (state, left, right)


# ---------------------------------------------------------------------------
# W74D (A4): left blinker turned on after stopping, leftmost two lanes
# ---------------------------------------------------------------------------

def _a4_model(edge_y: float, std: float = 0.3):
  edge = SimpleNamespace(x=np.array([0.0, 5.0, 10.0]), y=np.array([0.0, edge_y, 0.0]))
  return SimpleNamespace(roadEdges=[edge], roadEdgeStds=np.array([std, 0.5]))


def _run_a4_stop(planner: CarrotPlanner, approach_y: float, stop_y: float, std: float = 0.3,
                 approach_frames: int = 65, stop_frames: int = 25) -> None:
  for _ in range(approach_frames):
    planner._update_a4_lane_tracking(_a4_model(approach_y, std), 20.0)
  for _ in range(stop_frames):
    planner._update_a4_lane_tracking(_a4_model(stop_y, std), 0.0)


def test_a4_blinker_after_stop_starts_in_leftmost_lane():
  planner = planner_for_gate(stop_sign=False)
  _run_a4_stop(planner, 1.7, 1.7)
  assert planner.a4_lane_ok is True
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert planner.traffic_starting_count == 10.0 / DT_MDL
  assert planner.trafficState_carrot == 3


def test_a4_blinker_after_stop_starts_in_the_second_lane():
  planner = planner_for_gate(stop_sign=False)
  _run_a4_stop(planner, 5.1, 5.1)
  assert planner.a4_lane_ok is True
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eCruise


def test_a4_third_lane_does_not_start():
  planner = planner_for_gate(stop_sign=False)
  _run_a4_stop(planner, 8.5, 8.5)
  assert planner.a4_lane_ok is False
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


def test_a4_high_edge_std_does_not_start():
  planner = planner_for_gate(stop_sign=False)
  _run_a4_stop(planner, 1.7, 1.7, std=0.9)
  assert planner.a4_lane_ok is False
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


def test_a4_approach_standstill_disagreement_does_not_start():
  planner = planner_for_gate(stop_sign=False)
  _run_a4_stop(planner, 1.7, 5.3)
  assert planner.a4_lane_ok is False
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


def test_a4_missing_model_does_not_start():
  planner = planner_for_gate(stop_sign=False)
  for _ in range(65):
    planner._update_a4_lane_tracking(None, 20.0)
  for _ in range(25):
    planner._update_a4_lane_tracking(SimpleNamespace(), 0.0)
  assert planner.a4_lane_ok is False
  planner._update_carrot_man(gate_sm(carrot_man_message(state=3, src=1), left=True), 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


def test_a4_right_blinker_still_blocks():
  planner = planner_for_gate(stop_sign=False)
  _run_a4_stop(planner, 1.7, 1.7)
  assert planner.a4_lane_ok is True
  sm = gate_sm(carrot_man_message(state=3, src=1), left=True, right=True)
  planner._update_carrot_man(sm, 0.0, 60.0)
  assert planner.xState == XState.e2eStopped


# ---------------------------------------------------------------------------
# W74D follow-up (Claude review): start-veto measurement events
# ---------------------------------------------------------------------------

def _record_events(monkeypatch):
  events = []
  monkeypatch.setattr(carrot_functions, 'cloudlog',
                      SimpleNamespace(event=lambda name, **kw: events.append((name, kw))))
  return events


def test_tlv_start_veto_logs_one_event_per_blocked_edge(monkeypatch):
  events = _record_events(monkeypatch)
  planner = planner_for_gate(stop_sign=True)
  planner.tlv_red_confirmed_at = 97.0  # frozen clock at 100.0 -> 3 s old
  model = SimpleNamespace(position=SimpleNamespace(x=np.array([0.0, 5.0, 42.0])),
                          velocity=SimpleNamespace(x=np.array([12.0, 15.0, 22.0])))
  radar = SimpleNamespace(leadOne=SimpleNamespace(status=True, dRel=30.5))
  sm = gate_sm(carrot_man_message(state=2, src=1), model=model, radar=radar)
  for _ in range(3):
    planner._update_carrot_man(sm, 0.0, 60.0)
  vetoes = [e for e in events if e[0] == 'tlv_start_veto']
  assert len(vetoes) == 1  # one per blocked edge, not per frame
  fields = vetoes[0][1]
  assert fields['state_in'] == 2
  assert fields['v_ego'] == 0.0
  assert fields['model_x'] == 42.0
  assert fields['model_v'] == 22.0
  assert fields['lead_d_rel'] == 30.5
  assert fields['left_intent'] is False
  assert fields['red_age_s'] == pytest.approx(3.0)
  assert planner.xState == XState.e2eStopped  # the start is still vetoed
  # The model stop cue clears: the held start fires once and is logged.
  planner.last_model_stop_sign = False
  planner.model_stop_clear_since = time.monotonic() - 2.0
  planner._update_carrot_man(sm, 0.0, 60.0)
  cleared = [e for e in events if e[0] == 'tlv_start_veto_cleared']
  assert len(cleared) == 1
  assert cleared[0][1]['delay_s'] >= 0.0
  assert planner.xState == XState.e2eCruise


def test_tlv_start_veto_logs_left_edge_once(monkeypatch):
  events = _record_events(monkeypatch)
  planner = planner_for_gate(stop_sign=True)
  sm = gate_sm(carrot_man_message(state=3, src=1, atc_type="turn left", x_dist=50))
  for _ in range(2):
    planner._update_carrot_man(sm, 0.0, 60.0)
  vetoes = [e for e in events if e[0] == 'tlv_start_veto']
  assert len(vetoes) == 1
  assert vetoes[0][1]['state_in'] == 3
  assert vetoes[0][1]['left_intent'] is True
  planner.last_model_stop_sign = False
  planner.model_stop_clear_since = time.monotonic() - 2.0
  planner._update_carrot_man(sm, 0.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert len([e for e in events if e[0] == 'tlv_start_veto_cleared']) == 1


def test_tlv_start_veto_rate_limited_within_2s(monkeypatch):
  events = _record_events(monkeypatch)
  planner = planner_for_gate(stop_sign=True)
  sm = gate_sm(carrot_man_message(state=2, src=1))
  planner._update_carrot_man(sm, 0.0, 60.0)
  assert [e[0] for e in events if e[0] == 'tlv_start_veto'] == ['tlv_start_veto']
  # The edge decays, then a new blocked edge appears inside the 2 s window.
  planner._update_carrot_man(gate_sm(carrot_man_message(state=0, src=0)), 0.0, 60.0)
  assert planner.tlv_veto_active is False
  planner._update_carrot_man(sm, 0.0, 60.0)
  assert planner.tlv_veto_active is True
  assert [e[0] for e in events if e[0] == 'tlv_start_veto'] == ['tlv_start_veto']  # second event suppressed


# ---------------------------------------------------------------------------
# W143: sustained model-clear requirement for TLV starts
# ---------------------------------------------------------------------------

def test_tlv_green_edge_with_model_clear_05s_still_vetoed():
  planner = planner_for_gate(stop_sign=False)
  planner.model_stop_clear_since = time.monotonic() - 0.5
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0)
  assert planner.xState == XState.e2eStopped
  assert planner.trafficState_carrot == 1  # the blocked edge keeps holding red


def test_tlv_green_edge_with_model_clear_065s_triggers():
  planner = planner_for_gate(stop_sign=False)
  planner.model_stop_clear_since = time.monotonic() - 0.65
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert planner.trafficState_carrot == 2


def test_model_stop_flicker_resets_the_clear_timer(monkeypatch):
  planner = planner_for_gate(stop_sign=False)
  planner.vFilter = MyMovingAverage(10)
  planner.stopSignCount = 0
  planner.startSignCount = 0
  planner.model_stop_clear_since = time.monotonic() - 0.6
  clock = [time.monotonic()]
  monkeypatch.setattr(carrot_functions.time, "monotonic", lambda: clock[0])
  # A model stop frame resets the timer to None.
  planner.check_model_stopping(0.0, np.array([0.0] * 70 + [0.0]), 0.0, 0.0, 10.0,
                               np.zeros(70), 100.0)
  assert planner.model_stop_clear_since is None
  # Two clear frames 0.3 s later restart it; the edge is still vetoed at 0.6 s.
  clock[0] += 0.3
  planner.check_model_stopping(0.0, np.array([0.0] * 70 + [0.0]), 0.0, 0.0, 60.0,
                               np.zeros(70), 100.0)
  assert planner.model_stop_clear_since is not None
  clock[0] += 0.4
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 20.0, 60.0)
  assert planner.xState == XState.e2eStopped


def test_navi_start_is_unaffected_by_the_model_clear_guard():
  planner = planner_for_gate(stop_sign=True)
  planner.model_stop_clear_since = None
  assert planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=0)), 20.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eCruise
  assert planner.trafficState_carrot == 2


def test_model_clear_guard_logs_one_veto_per_blocked_edge(monkeypatch):
  events = _record_events(monkeypatch)
  planner = planner_for_gate(stop_sign=False)
  planner.model_stop_clear_since = time.monotonic() - 0.2
  sm = gate_sm(carrot_man_message(state=2, src=1))
  for _ in range(3):
    planner._update_carrot_man(sm, 0.0, 60.0)
  assert len([e for e in events if e[0] == 'tlv_start_veto']) == 1
  assert planner.xState == XState.e2eStopped


# ---------------------------------------------------------------------------
# W144: "green light" chime while the model guard holds a TLV start
# ---------------------------------------------------------------------------

def _record_chime(monkeypatch):
  chimes = []
  events = []
  monkeypatch.setattr(carrot_functions, 'cloudlog',
                      SimpleNamespace(event=lambda name, **kw: events.append((name, kw))))
  monkeypatch.setattr(carrot_functions, 'EventName',
                      SimpleNamespace(trafficSignChanged='trafficSignChanged'))
  return chimes, events


def _chime_planner(stop_sign: bool, monkeypatch):
  planner = planner_for_gate(stop_sign)
  chimes = []
  planner.add_event = lambda ev: chimes.append(ev)
  return planner, chimes


def test_blocked_green_chimes_once_even_when_the_edge_persists(monkeypatch):
  _chimes, events = _record_chime(monkeypatch)
  planner, chimes = _chime_planner(True, monkeypatch)
  planner.tlv_red_confirmed_at = time.monotonic() - 2.0
  sm = gate_sm(carrot_man_message(state=2, src=1))
  for _ in range(60):  # 3 s at 20 Hz
    planner._update_carrot_man(sm, 0.0, 60.0)
  assert chimes == ['trafficSignChanged']
  assert planner.xState == XState.e2eStopped  # never starts the car
  logged = [e for e in events if e[0] == 'tlv_green_chime']
  assert len(logged) == 1
  assert logged[0][1]['state_in'] == 2
  assert logged[0][1]['red_age_s'] == pytest.approx(2.0, abs=0.2)


def test_no_chime_when_the_start_fires(monkeypatch):
  _chimes, events = _record_chime(monkeypatch)
  planner, chimes = _chime_planner(False, monkeypatch)
  planner.model_stop_clear_since = time.monotonic() - 2.0
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1)), 0.0, 60.0)
  assert planner.xState == XState.e2eCruise
  assert chimes == []
  assert [e for e in events if e[0] == 'tlv_green_chime'] == []


def test_no_chime_when_moving_gas_disengaged_or_in_cooldown(monkeypatch):
  _chimes, _events = _record_chime(monkeypatch)
  sm = gate_sm(carrot_man_message(state=2, src=1))
  # Moving: standstill is required.
  planner, chimes = _chime_planner(True, monkeypatch)
  planner._update_carrot_man(sm, 20.0, 60.0)
  assert chimes == []
  # Gas pressed.
  planner, chimes = _chime_planner(True, monkeypatch)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1), gas=True), 0.0, 60.0)
  assert chimes == []
  # Disengaged.
  planner, chimes = _chime_planner(True, monkeypatch)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=1), enabled=False), 0.0, 60.0)
  assert chimes == []
  # Gas cooldown.
  planner, chimes = _chime_planner(True, monkeypatch)
  planner.tlv_gas_cooldown_frames = 5
  planner._update_carrot_man(sm, 0.0, 60.0)
  assert chimes == []


def test_a_new_red_episode_chimes_again(monkeypatch):
  _chimes, _events = _record_chime(monkeypatch)
  planner, chimes = _chime_planner(True, monkeypatch)
  sm_green = gate_sm(carrot_man_message(state=2, src=1))
  planner._update_carrot_man(sm_green, 0.0, 60.0)
  assert len(chimes) == 1
  planner._update_carrot_man(sm_green, 0.0, 60.0)
  assert len(chimes) == 1
  # The car moves off (the episode ends), which resets the latch.
  planner._update_carrot_man(sm_green, 5.0, 60.0)
  assert planner.tlv_green_chime_done is False
  # A new red episode with a blocked green edge chimes again.
  planner._update_carrot_man(sm_green, 0.0, 60.0)
  assert len(chimes) == 2


def test_navi_source_does_not_chime(monkeypatch):
  _chimes, events = _record_chime(monkeypatch)
  planner, chimes = _chime_planner(True, monkeypatch)
  planner._update_carrot_man(gate_sm(carrot_man_message(state=2, src=0)), 0.0, 60.0)
  assert chimes == []
  assert [e for e in events if e[0] == 'tlv_green_chime'] == []


@pytest.mark.parametrize("state, src", [(1, 1), (0, 0)])  # the fusion still holds the red, or only the planner does (B1)
def test_a_wide_green_chimes_once_and_never_starts_the_car(monkeypatch, state, src):
  _chimes, events = _record_chime(monkeypatch)
  planner, chimes = _chime_planner(False, monkeypatch)     # the driving model would go, too
  planner.model_stop_clear_since = time.monotonic() - 5.0
  planner._update_carrot_man(gate_sm(carrot_man_message(state=1, src=1)), 0.0, 60.0)
  message = carrot_man_message(state=state, src=src)
  assert chimes == []
  message.tlvWideGreen = True
  before = planner.xState
  for _ in range(60):
    assert planner._update_carrot_man(gate_sm(message), 0.0, 60.0) == (60.0, planner.carrot_stay_stop)
  assert chimes == ['trafficSignChanged']
  assert planner.xState == before == XState.e2eStopped and planner.trafficState_carrot == 1 and planner.traffic_starting_count == 0
  assert [kw["wide"] for name, kw in events if name == 'tlv_green_chime'] == [True]


@pytest.mark.parametrize("held, v_kph, sm", [
  ((1, 1), 20.0, {}), ((1, 1), 0.0, {"gas": True}), ((1, 1), 0.0, {"enabled": False}), ((1, 0), 0.0, {}), ((0, 0), 0.0, {}),
  ((1, 1), 0.0, {"left": True}),
])
def test_no_wide_chime_without_a_held_red_of_the_camera(monkeypatch, held, v_kph, sm):
  _record_chime(monkeypatch)
  planner, chimes = _chime_planner(True, monkeypatch)
  planner.trafficState_carrot, planner.trafficState_carrot_src = held
  message = carrot_man_message(state=0, src=0)
  message.tlvWideGreen = True
  planner._update_carrot_man(gate_sm(message, **sm), v_kph, 60.0)
  assert chimes == []


def test_no_wide_chime_while_the_road_camera_may_see_a_red(monkeypatch):
  _record_chime(monkeypatch)
  planner, chimes = _chime_planner(True, monkeypatch)
  planner.trafficState_carrot = planner.trafficState_carrot_src = 1
  message = carrot_man_message(state=4, src=1)
  message.tlvWideGreen = True
  planner._update_carrot_man(gate_sm(message), 0.0, 60.0)
  assert chimes == []


# ---------------------------------------------------------------------------
# W139c: tlvDetSupport pass-through
# ---------------------------------------------------------------------------

def test_fusion_publishes_det_support_through():
  serv = make_serv(2)
  msg = tlv_message("red", rel_id=1)
  msg.relevantDetSupport = 3
  serv._update_tlv_fusion(FakeSM(carrotTlv=msg))
  assert serv.tlv_det_support == 3
  # graded redLikely (state 7) also carries it
  serv = make_serv(2)
  graded = tlv_message("redLikely", conf=0.75, rel_id=1)
  graded.relevantDetSupport = 2
  serv._update_tlv_fusion(FakeSM(carrotTlv=graded))
  assert serv.tlv_det_support == 2


def test_det_support_is_zero_on_every_rejecting_path():
  # no relevant track
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_id=-1)))
  assert serv.tlv_det_support == 0
  # degenerate relevant box
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_box=(0.0, 0.0, 0.0, 0.0))))
  assert serv.tlv_det_support == 0
  # low conf red
  serv = make_serv(2)
  msg = tlv_message("red", conf=0.1)
  msg.relevantDetSupport = 5
  serv._update_tlv_fusion(FakeSM(carrotTlv=msg))
  assert serv.tlv_det_support == 0
  # not running
  serv = make_serv(2)
  msg = tlv_message("red", status="suspended")
  msg.relevantDetSupport = 5
  serv._update_tlv_fusion(FakeSM(carrotTlv=msg))
  assert serv.tlv_det_support == 0


# ---------------------------------------------------------------------------
# W139c: fast-road phantom gate (carrot_functions)
# ---------------------------------------------------------------------------

def _gate_planner(v_ego_mps, det_support, model_stop_age_s=None):
  planner = accel_planner(2)
  planner.model_stop_sign_t = (100.0 - model_stop_age_s) if model_stop_age_s is not None else None
  sm = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=det_support))
  raw = planner._read_tlv_red_active(sm)
  planner.tlv_red_active = raw and planner._apply_fast_gate(raw, sm, v_ego_mps) if raw else (
    planner._apply_fast_gate(False, sm, v_ego_mps) and False)
  planner._update_coast_cap(v_ego_mps)
  return planner


def test_fast_gate_below_threshold_is_ungated():
  # 20 m/s < 22.2: byte-identical cap behaviour (cap on with raw red).
  planner = _gate_planner(20.0, det_support=0)
  assert planner.coast_cap_active is True


def test_fast_gate_high_speed_needs_support_or_model():
  # 25 m/s, support 1, no model stop -> no cap.
  planner = _gate_planner(25.0, det_support=1)
  assert planner.coast_cap_active is False
  # support 2 -> cap.
  planner = _gate_planner(25.0, det_support=2)
  assert planner.coast_cap_active is True


def test_fast_gate_model_stop_window():
  # model stop 2.9 s ago -> cap; 3.1 s ago -> no cap (support 0).
  planner = _gate_planner(25.0, det_support=0, model_stop_age_s=2.9)
  assert planner.coast_cap_active is True
  planner = _gate_planner(25.0, det_support=0, model_stop_age_s=3.1)
  assert planner.coast_cap_active is False


def test_fast_gate_latches_after_support_drops():
  planner = accel_planner(2)
  sm = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=2))
  planner.tlv_red_active = planner._read_tlv_red_active(sm)
  planner.tlv_red_active = planner._apply_fast_gate(True, sm, 25.0)
  assert planner.tlv_fast_gate_open is True
  # support falls back to 0; the latch keeps the gate open.
  sm2 = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=0))
  assert planner._apply_fast_gate(True, sm2, 25.0) is True


def test_fast_gate_resets_when_red_ends(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_functions as cf
  clock = [100.0]
  monkeypatch.setattr(cf.time, "monotonic", lambda: clock[0])
  planner = accel_planner(2)
  sm = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=2))
  planner._apply_fast_gate(True, sm, 25.0)
  assert planner.tlv_fast_gate_open is True
  clock[0] += 0.6
  planner._apply_fast_gate(False, sm, 25.0)   # red absent >= 0.5 s
  assert planner.tlv_fast_gate_open is False
  # A new red episode at high speed with no support is gated again.
  sm0 = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=0))
  assert planner._apply_fast_gate(True, sm0, 25.0) is False


def test_fast_gate_episode_started_slow_is_never_gated():
  planner = accel_planner(2)
  # Episode begins at 20 m/s (< 22.2): started_slow latches.
  sm = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=0))
  assert planner._apply_fast_gate(True, sm, 20.0) is True
  # Speed rises to 25 m/s with no support: still ungated.
  assert planner._apply_fast_gate(True, sm, 25.0) is True

def test_fast_gate_survives_brief_red_flicker(monkeypatch):
  # W139c review: a ~0.1-0.2 s raw-red flicker inside one real red must NOT drop
  # the latched cap or re-arm the gate (CHECKPOINT 1b 18:47:59 / 19:13:13).
  import openpilot.selfdrive.carrot.carrot_functions as cf
  clock = [100.0]
  monkeypatch.setattr(cf.time, "monotonic", lambda: clock[0])
  planner = accel_planner(2)
  sm = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=2))

  def run(raw, v=25.0):
    # exact update() wiring
    if raw:
      return planner._apply_fast_gate(True, sm, v)
    planner._apply_fast_gate(False, sm, v)
    return False

  assert run(True) is True            # gate opens (det support)
  assert planner.tlv_fast_gate_open is True
  clock[0] += 0.1
  assert run(False) is False          # 0.1 s flicker: gate stays latched/open
  assert planner.tlv_fast_gate_open is True
  clock[0] += 0.1
  assert run(True) is True            # red returns; same episode
  assert planner.tlv_fast_gate_open is True
  # A support-less new sample does not close the latch.
  sm0 = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=0))
  assert planner._apply_fast_gate(True, sm0, 25.0) is True


def test_fast_gate_resets_after_long_red_absence(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_functions as cf
  clock = [100.0]
  monkeypatch.setattr(cf.time, "monotonic", lambda: clock[0])
  planner = accel_planner(2)
  sm = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=2))
  assert planner._apply_fast_gate(True, sm, 25.0) is True
  clock[0] += 0.6
  assert planner._apply_fast_gate(False, sm, 25.0) is False
  assert planner.tlv_fast_gate_open is False   # reset after >= 0.5 s
  # New episode with no support is gated again.
  sm0 = FakeSM(carrotMan=carrot_man_message(state=1, src=1, det_support=0))
  assert planner._apply_fast_gate(True, sm0, 25.0) is False

def _yellow_clock(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
  clock = [100.0]
  monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: clock[0])
  return clock


def test_flashing_amber_without_green_never_feeds_a_stop(monkeypatch):
  # Route 471 (10-22): a flashing amber read as a steady TLV yellow became trafficState 1
  # (yellow = stop) and the car braked at -1.73 m/s^2. A yellow that never followed a green
  # of the same light must not feed traffic_light().
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  for _ in range(60):  # 6 s of yellow at 10 Hz
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow")))
    clock[0] += 0.1
  assert snapshot(serv) == (0, 0, -1, [])


def test_green_then_yellow_of_same_light_still_stops(monkeypatch):
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green")))
  clock[0] += 1.5  # green -> yellow transition gap
  for _ in range(30):  # a 3 s yellow phase keeps the stop while the run continues
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow")))
    clock[0] += 0.1
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)


def test_yellow_after_stale_or_other_green_is_ignored(monkeypatch):
  clock = _yellow_clock(monkeypatch)
  stale = make_serv(2)
  stale._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green")))
  clock[0] += 3.5
  for _ in range(10):
    stale._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", rel_id=2)))
    clock[0] += 0.1
  assert stale.traffic_state == 0
  other = make_serv(2)
  other._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", rel_id=2, rel_box=(100.0, 100.0, 140.0, 140.0))))
  clock[0] += 0.5
  for _ in range(10):
    other._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow")))
    clock[0] += 0.1
  assert other.traffic_state == 0


def test_the_green_of_a_light_already_passed_does_not_make_an_amber_a_stop(monkeypatch):
  # 12-24 17:12:09: the state was still green from the last light while the followed one was a
  # flashing amber. Its yellow then counted as that green changing: a stop for 14.6 s.
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", rel_id=1)))
  for vote in (-1, 1, 7, 1):   # the amber is new: its first message carries no vote
    clock[0] += 0.4
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", rel_id=2, rel_box=(100, 500, 140, 540), vote=vote)))
  for _ in range(20):
    clock[0] += 0.1
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", rel_id=2, rel_box=(100, 500, 140, 540))))
  assert serv.traffic_state == 0


@pytest.mark.parametrize("new_id_at", [99, 4])
def test_a_near_light_may_move_while_its_yellow_is_confirmed(monkeypatch, new_id_at):
  # 72 km/h, 45 -> 23 m before the light: the yellow needs 6 votes and the light climbs a quarter of the picture.
  # Its track can get a new number in that time.
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", rel_box=(950, 300, 990, 320))))
  for k in range(1, 12):
    clock[0] += 0.1
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", vote=1, rel_id=1 + (k >= new_id_at),
                                                            rel_box=(950, 300 - 25 * k, 990, 320 - 25 * k))))
  for _ in range(5):
    clock[0] += 0.1
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", rel_id=1 + (12 >= new_id_at), rel_box=(950, 5, 990, 25))))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)


def test_a_yellow_counts_when_that_light_itself_was_green(monkeypatch):
  # K5 12-25 19:22:35: two lights of one crossing are followed in turn, the yellow comes from the first one.
  clock = _yellow_clock(monkeypatch)
  for gap, stop in ((8.0, (1, 1)), (11.0, (0, 0))):
    serv = make_serv(2)
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", rel_id=8)))
    clock[0] += gap
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", rel_id=1, rel_box=(100, 100, 140, 140))))
    for _ in range(5):
      clock[0] += 0.1
      serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", rel_id=8)))
    assert (serv.traffic_state, serv.traffic_state_src) == stop


def test_a_pause_of_the_detector_ends_the_green_of_a_track_number(monkeypatch):
  # Track numbers start again after a pause: the next number 1 is another light, here a flashing amber.
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green")))
  for _ in range(9):
    clock[0] += 0.5
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("none", status="suspended")))
  for _ in range(5):
    clock[0] += 0.1
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", rel_box=(100, 500, 140, 540))))
  assert serv.traffic_state == 0


def test_a_look_at_the_green_behind_the_crossing_keeps_the_yellow(monkeypatch):
  # K5 12-25 23:56:18, 30 m before the line: the far green light was followed for 0.9 s, then the near one turned red.
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green")))
  for vote in (1, 1) + (2,) * 9 + (1, 1):
    clock[0] += 0.1
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", vote=vote)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1) and serv.tlv_hold_until == pytest.approx(clock[0] + 0.8)


def test_yellow_run_ends_after_a_gap(monkeypatch):
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green")))
  clock[0] += 0.5
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow")))
  assert serv._tlv_yellow_after_green(clock[0] + 0.5, 920 / 1928.0, 420 / 1208.0)
  # 4 s later: green is stale and the run has a > 1 s gap -> a new yellow is rejected.
  assert not serv._tlv_yellow_after_green(clock[0] + 4.5, 920 / 1928.0, 420 / 1208.0)


# ---------------------------------------------------------------------------
# W-GREENFIX1: front-of-queue TLV green start when the model stop cue is spurious
# ---------------------------------------------------------------------------

# The autouse frozen_clock pins carrot_man_input.time.monotonic (the same module
# object) at 100.0, and get_carrot_man rejects a carrotMan older than 1.0 s. The
# gate keeps its own clock and republishes carrotMan every tick, like the live
# 20 Hz publisher does.
GREEN_TICK_S = 0.05


def _green_run(planner, clock, seconds, model=None, radar=None, state=2, src=1, v_ego_kph=0.0):
  """Tick _update_carrot_man every GREEN_TICK_S up to `seconds`, returning
  {rounded dt: (xState, trafficState_carrot)}."""
  sm = gate_sm(carrot_man_message(state=state, src=src), model=model, radar=radar)
  out = {}
  n = int(round(seconds / GREEN_TICK_S))
  for i in range(n + 1):
    dt = round(i * GREEN_TICK_S, 2)
    clock[0] = 100.0 + dt
    sm.recv_time['carrotMan'] = clock[0]
    planner._update_carrot_man(sm, v_ego_kph, 60.0)
    out[dt] = (planner.xState, planner.trafficState_carrot)
  return out


def _green_plan(monkeypatch, stop_sign=True):
  planner = planner_for_gate(stop_sign=stop_sign)
  clock = [100.0]
  monkeypatch.setattr(carrot_functions.time, "monotonic", lambda: clock[0])
  return planner, clock


def _no_lead_radar():
  return SimpleNamespace(leadOne=SimpleNamespace(status=False, dRel=0.0),
                         leadTwo=SimpleNamespace(status=False, dRel=0.0))


def _clear_model(prob=0.01):
  return SimpleNamespace(leadsV3=[SimpleNamespace(prob=prob)])


def test_green_override_starts_after_15s_with_nothing_ahead(monkeypatch):
  planner, clock = _green_plan(monkeypatch)
  states = _green_run(planner, clock, 5.0, model=_clear_model(0.01), radar=_no_lead_radar())
  assert states[1.4][0] == XState.e2eStopped
  assert states[1.55][0] == XState.e2eCruise
  assert states[1.55][1] == 2


def test_green_override_blocked_by_radar_lead_inside_30m(monkeypatch):
  planner, clock = _green_plan(monkeypatch)
  radar = SimpleNamespace(leadOne=SimpleNamespace(status=True, dRel=25.0),
                          leadTwo=SimpleNamespace(status=False, dRel=0.0))
  states = _green_run(planner, clock, 5.0, model=_clear_model(0.01), radar=radar)
  assert all(states[t][0] == XState.e2eStopped for t in states)


def test_green_override_blocked_by_model_lead_prob(monkeypatch):
  planner, clock = _green_plan(monkeypatch)
  states = _green_run(planner, clock, 5.0, model=_clear_model(0.36), radar=_no_lead_radar())
  assert all(states[t][0] == XState.e2eStopped for t in states)


def test_green_override_needs_standstill(monkeypatch):
  planner, clock = _green_plan(monkeypatch)
  states = _green_run(planner, clock, 5.0, model=_clear_model(0.01), radar=_no_lead_radar(),
                      v_ego_kph=5.0)
  assert all(states[t][0] == XState.e2eStopped for t in states)


def test_green_override_hold_restarts_after_a_gap(monkeypatch):
  planner, clock = _green_plan(monkeypatch)
  model, radar = _clear_model(0.01), _no_lead_radar()
  sm_green = gate_sm(carrot_man_message(state=2, src=1), model=model, radar=radar)
  sm_none = gate_sm(carrot_man_message(state=0, src=1), model=model, radar=radar)

  def tick(sm, dt):
    clock[0] = 100.0 + dt
    sm.recv_time['carrotMan'] = clock[0]
    planner._update_carrot_man(sm, 0.0, 60.0)

  for i in range(21):                      # green for 1.00 s (since = 100.00)
    tick(sm_green, round(i * GREEN_TICK_S, 2))
  for i in range(8):                       # a 0.40 s break at 1.05 .. 1.40 s
    tick(sm_none, round(1.05 + i * GREEN_TICK_S, 2))
  assert planner.xState == XState.e2eStopped
  for i in range(30):                      # green again from 1.45 s (since = 101.45)
    tick(sm_green, round(1.45 + i * GREEN_TICK_S, 2))
  assert clock[0] == pytest.approx(102.90, abs=0.001)
  assert planner.xState == XState.e2eStopped  # 1.45 s since the restart
  tick(sm_green, 2.95)
  assert planner.xState == XState.e2eCruise    # 1.50 s after the restart, not the 1.00 s run
  assert planner.trafficState_carrot == 2


def test_green_override_ignores_navi_source(monkeypatch):
  # src == 0 keeps the pre-existing red->green trigger byte-identical: the start
  # fires on the first tick, not after the 1.5 s hold.
  planner = planner_for_gate(stop_sign=True)
  clock = [100.0]
  monkeypatch.setattr(carrot_functions.time, "monotonic", lambda: clock[0])
  sm = gate_sm(carrot_man_message(state=2, src=0), model=_clear_model(0.01), radar=_no_lead_radar())
  sm.recv_time['carrotMan'] = clock[0]
  assert planner._update_carrot_man(sm, 0.0, 60.0) == (60.0, False)
  assert planner.xState == XState.e2eCruise
  assert planner.trafficState_carrot == 2


def test_green_override_missing_services_never_overrides(monkeypatch):
  planner, clock = _green_plan(monkeypatch)
  states = _green_run(planner, clock, 5.0)  # no modelV2 / radarState
  assert all(states[t][0] == XState.e2eStopped for t in states)


# ---------------------------------------------------------------------------
# W-HOLE1: a held src-1 red must survive a tlvd suspension (H1), a lost
# relevant track (H2) and the 20-entry queue gap that follows it (H3).
# ---------------------------------------------------------------------------

NEW_BOX = (300.0, 600.0, 340.0, 640.0)   # a light at a different spot on screen


def _hole_clock(monkeypatch):
  import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
  clock = [100.0]
  monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: clock[0])
  return clock


def _slow_car_state(v: float = 1.2, gas: bool = False):
  return SimpleNamespace(vEgo=v, gasPressed=gas, leftBlinker=False, rightBlinker=False)


def _hold_red(serv: CarrotServ) -> None:
  """Two accepted running red frames: traffic_state = 1, src 1, hold armed.

  The first frame is a first sighting: it only lands in traffic_light_q, so it
  computes 0/0 (same as 6e3 226.94 in the log). The second one matches it.
  """
  for _ in range(2):
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red"),
                                   carState=_slow_car_state()))


def _step(serv: CarrotServ, clock, seconds: float, sm_factory, dt: float = 0.05) -> None:
  """Drive the 20 Hz loop (count/hold block + fusion) for `seconds`."""
  for _ in range(int(round(seconds / dt))):
    clock[0] += dt
    serv._update_cmd()
    serv._update_tlv_fusion(sm_factory())


def test_h1d_suspension_does_not_hold_a_red_at_speed(monkeypatch):
  # The holes are stop-line holes (6e1 0.33, 6e3 <= 1.74 m/s). At speed a held
  # red would brake for a light the car no longer sees, so H1 is slow-gated.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 1.2, lambda: FakeSM(carrotTlv=tlv_message("red", status="suspended"),
                                         carState=_slow_car_state(10.0)))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h1a_suspension_keeps_a_held_red(monkeypatch):
  # 6e1 168.95-170.09: tlvd suspended itself for 1.15 s and published status=suspended;
  # the fusion used to drop the confirmed red after TLV_HOLD_S.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  _step(serv, clock, 1.2, lambda: FakeSM(carrotTlv=tlv_message("red", status="suspended"),
                                         carState=_slow_car_state()))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  # The next running red continues the same red (no 0/0 tick in between).
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red"), carState=_slow_car_state()))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)


def test_h1b_suspension_longer_than_the_cap_still_drops(monkeypatch):
  # The hold is capped at TLV_SUSPEND_HOLD_MAX_S (3.0 s) + TLV_HOLD_S (0.8 s).
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 3.4, lambda: FakeSM(carrotTlv=tlv_message("red", status="suspended"),
                                         carState=_slow_car_state()))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  _step(serv, clock, 0.6, lambda: FakeSM(carrotTlv=tlv_message("red", status="suspended"),
                                         carState=_slow_car_state()))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h1c_suspension_never_extends_a_held_green(monkeypatch):
  # Only a held red (1) or redLikely (4) is extended; a held green keeps the old
  # TLV_HOLD_S expiry.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", go_after_red=True),
                                 carState=_slow_car_state()))
  assert (serv.traffic_state, serv.traffic_state_src) == (2, 1)
  _step(serv, clock, 1.0, lambda: FakeSM(carrotTlv=tlv_message("green", status="suspended"),
                                         carState=_slow_car_state()))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h2a_relevant_loss_keeps_a_held_red_while_slow(monkeypatch):
  # 6e3 226.05-227.0: tlvd kept saying red at conf 1.00 but lost the relevant
  # track; the 6e3 box y1 was 147-174 px, so the top-exit hold cannot cover it.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 2.5, lambda: FakeSM(carrotTlv=tlv_message("red", rel_id=-1),
                                         carState=_slow_car_state(1.2)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)


def test_h2b_relevant_loss_does_not_hold_a_moving_red(monkeypatch):
  # TLV_REL_LOSS_MAX_MPS = 3.0: above it the old 0.8 s expiry applies.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 1.2, lambda: FakeSM(carrotTlv=tlv_message("red", rel_id=-1),
                                         carState=_slow_car_state(5.0)))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h2c_relevant_loss_does_not_hold_through_gas(monkeypatch):
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 1.2, lambda: FakeSM(carrotTlv=tlv_message("red", rel_id=-1),
                                         carState=_slow_car_state(1.2, gas=True)))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h2d_relevant_loss_without_a_red_frame_does_not_hold(monkeypatch):
  # tlvd says none: the red is over, so the loss hold must not extend it.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 1.2, lambda: FakeSM(carrotTlv=tlv_message("none", conf=0.0, rel_id=-1),
                                         carState=_slow_car_state(1.2)))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h3d_red_reacquired_at_a_new_spot_does_not_hold_at_speed(monkeypatch):
  # Same slow gate as H1/H2: re-acquiring a red at a new spot is a stop-line
  # behaviour, not a moving one.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 1.5, lambda: FakeSM(carrotTlv=tlv_message("red", rel_id=-1),
                                         carState=_slow_car_state(10.0)))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_id=15, rel_box=NEW_BOX),
                                 carState=_slow_car_state(10.0)))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h3a_red_reacquired_at_a_new_spot_after_a_queue_gap_stays_red(monkeypatch):
  # The 20-entry traffic_light_q covers ~1 s, so the first red after the gap finds
  # no match and used to compute 0 even though the fusion held the red.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 1.5, lambda: FakeSM(carrotTlv=tlv_message("red", rel_id=-1),
                                         carState=_slow_car_state(1.2)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_id=15, rel_box=NEW_BOX),
                                 carState=_slow_car_state(1.2)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)


def test_h3b_first_sighting_red_with_no_queue_match_is_still_ignored():
  # No held red: H3 must not invent a red, the first-sighting rule is unchanged.
  serv = make_serv(2)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_id=15, rel_box=NEW_BOX),
                                 carState=_slow_car_state(1.2)))
  assert (serv.traffic_state, serv.traffic_state_src) == (0, 0)


def test_h3c_red_to_green_edge_still_fires_after_a_queue_gap(monkeypatch):
  # H3 re-appends the re-acquired red, so the existing red->green trigger still
  # finds the same spot and publishes the start.
  clock = _hole_clock(monkeypatch)
  serv = make_serv(2)
  _hold_red(serv)
  _step(serv, clock, 1.5, lambda: FakeSM(carrotTlv=tlv_message("red", rel_id=-1),
                                         carState=_slow_car_state(1.2)))
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", rel_id=15, rel_box=NEW_BOX),
                                 carState=_slow_car_state(1.2)))
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", go_after_red=True, rel_id=15,
                                                       rel_box=NEW_BOX),
                                 carState=_slow_car_state(1.2)))
  assert (serv.traffic_state, serv.traffic_state_src) == (2, 1)


def test_tlv_left_intent_reads_self_atctype_and_keeps_left_state_and_det_support(monkeypatch):
  # #17: _tlv_left_intent reads self.atcType when carrotMan is absent from SubMaster.
  serv = make_serv(2)
  serv.atcType = "turn left"
  sm_no_cm = FakeSM(carrotTlv=tlv_message("redLeft", go_after_red=True))
  assert serv._tlv_left_intent(sm_no_cm) is True

  # #18: consecutive "Left turn" frames keep state 3 instead of downgrading to green (2).
  serv.traffic_light(0.5, 0.5, "Red Light", 0.9, src=1)
  serv.traffic_light(0.5, 0.5, "Left turn", 0.9, src=1)
  assert serv.traffic_state == 3
  serv.traffic_light(0.5, 0.5, "Left turn", 0.9, src=1)
  assert serv.traffic_state == 3

  # #19: non-updated 20 Hz ticks preserve tlv_det_support while held.
  serv2 = make_serv(2)
  msg = tlv_message("red", rel_id=1)
  msg.relevantDetSupport = 4
  serv2._update_tlv_fusion(FakeSM(carrotTlv=msg))
  assert serv2.tlv_det_support == 4
  stale_tick = FakeSM(carrotTlv=msg)
  stale_tick.updated["carrotTlv"] = False
  serv2._update_tlv_fusion(stale_tick)
  assert serv2.tlv_det_support == 4


@pytest.mark.parametrize("reason", (
  "unseen", "dead", "invalid", "suspended", "disabled", "highway", "lost", "empty", "graded", "none", "red", "redLeft",
  "weak", "no_credit", "expired", "before_turn", "no_arrow", "straight", "unlatch", "clear",
))
def test_green_arrow_requires_current_tlv_left_go(reason, frozen_clock):
  serv = make_serv(2)
  car = SimpleNamespace(vEgo=0., gasPressed=False, brakePressed=False, leftBlinker=True, rightBlinker=False)
  msg = tlv_message("greenLeft", go_after_red=True, green_arrow=True)
  sm = FakeSM(carrotTlv=msg, carState=car)
  for _ in range(2):
    serv._update_tlv_fusion(sm)
  assert serv.tlv_green_arrow and serv.tlv_green_arrow_until > 100.
  if reason in ("unseen", "dead", "invalid"):
    {"unseen": sm.seen, "dead": sm.alive, "invalid": sm.valid}[reason]["carrotTlv"] = False
  elif reason == "suspended":
    msg.status = "suspended"
  elif reason == "disabled":
    serv.tlv_detect_mode = 0
  elif reason == "highway":
    serv.tlv_highway_gate = True
  elif reason == "lost":
    msg.relevantTrackId = -1
  elif reason == "empty":
    msg.relevantBox.x2 = msg.relevantBox.x1
  elif reason in ("graded", "none", "red", "redLeft"):
    msg.state = "redLikely" if reason == "graded" else reason
    msg.relevantVoteCls = 7
  elif reason == "weak":
    msg.stateConf = 0.1
  elif reason == "no_credit":
    msg.goAfterRed = False
  elif reason == "expired":
    msg.relevantVoteAgeMs = 301
  elif reason == "before_turn":
    msg.beforeTurn = True
  elif reason == "no_arrow":
    msg.greenArrow = False
  elif reason == "straight":
    car.leftBlinker = False
  elif reason == "unlatch":
    serv._release_unlatch()
  elif reason == "clear":
    serv._clear_tlv_red()
  if reason not in ("unlatch", "clear"):
    serv._update_tlv_fusion(sm)
  assert (serv.tlv_green_arrow, serv.tlv_green_arrow_until) == (False, 0.)


def _accepted_yellow(monkeypatch):
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  for color in ("green", "yellow", "yellow"):
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message(color, early_yellow=(color == "yellow"))))
    clock[0] += .1
  assert serv.tlv_yellow and (serv.traffic_state, serv.traffic_state_src) == (1, 1)
  return serv, clock


def test_normal_single_head_yellow_leaves_tlv_yellow_false(monkeypatch):
  clock = _yellow_clock(monkeypatch)
  serv = make_serv(2)
  for color in ("green", "yellow", "yellow"):
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message(color, early_yellow=False)))
    clock[0] += .1
  assert (serv.traffic_state, serv.traffic_state_src) == (1, 1) and not serv.tlv_yellow


@pytest.mark.parametrize("reason", ["normal_yellow", "red", "redLikely", "highway", "clear", "go", "navi"])
def test_tlv_yellow_clear(monkeypatch, reason):
  serv, clock = _accepted_yellow(monkeypatch)
  if reason == "clear":
    serv._clear_tlv_red()
  elif reason == "navi":
    serv.traffic_light(0.5, 0.5, "Red Light", 0.9, src=0)
  elif reason == "normal_yellow":
    # Without a prior queued green, base needs 2 single-head yellow messages for state 1,
    # so the first non-early yellow bridges 1 message and the second clears tlv_yellow.
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=False)))
    assert serv.tlv_yellow and (serv.traffic_state, serv.traffic_state_src) == (1, 1)
    clock[0] += .1
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=False)))
  elif reason == "red":
    # When early yellow had no queue match, base also needs 2 messages if the light jumps straight
    # to red; the first red bridges 1 message and the second clears tlv_yellow.
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", early_yellow=True)))
    assert serv.tlv_yellow and (serv.traffic_state, serv.traffic_state_src) == (1, 1)
    assert not serv.tlv_early_yellow and not serv.tlv_early_yellow_bridge
    clock[0] += .1
    serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red", early_yellow=True)))
  else:
    color = "redLikely" if reason == "redLikely" else "green" if reason == "go" else "yellow"
    sm = FakeSM(carrotTlv=tlv_message(color, go_after_red=True, early_yellow=(reason == "highway")))
    if reason == "highway":
      monkeypatch.setattr(serv, "_update_tlv_highway_gate", lambda *args: True)
    serv._update_tlv_fusion(sm)
  assert not serv.tlv_yellow
  if reason != "redLikely":
    assert not serv.tlv_early_yellow
  if reason == "normal_yellow":
    assert (serv.traffic_state, serv.traffic_state_src) == (1, 1)


def test_tlv_early_yellow_bridge_and_e2e_handoff(monkeypatch):
  """D1: bridge exactly 1 single-head yellow message iff the first early yellow had no queue match."""
  import openpilot.selfdrive.carrot.carrot_functions as cf
  import openpilot.selfdrive.carrot.carrot_serv as carrot_serv
  from openpilot.selfdrive.carrot.tlv import backends, decode, pipeline, tracker
  from openpilot.selfdrive.carrot.tlv_stop_tiers import TierIn, TlvStopTiers

  # 1. Queue-exact unit check: prior queued green (go_after_red=True) must NOT bridge;
  #    a 1-frame redLikely flicker between early yellow and single-head yellow MUST still bridge 1 message.
  clock = _yellow_clock(monkeypatch)
  serv_go = make_serv(2)
  serv_go._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", go_after_red=True)))
  clock[0] += .1
  serv_go._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=True)))
  assert (serv_go.traffic_state, serv_go.traffic_state_src) == (1, 1) and serv_go.tlv_yellow
  assert not serv_go.tlv_early_yellow_bridge
  clock[0] += .1
  serv_go._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=False)))
  assert (serv_go.traffic_state, serv_go.traffic_state_src) == (1, 1) and not serv_go.tlv_yellow

  # 1-frame redLikely flicker between early yellow and first single-head yellow still bridges 1 message.
  serv_rl, clock = _accepted_yellow(monkeypatch)
  serv_rl._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("redLikely")))
  assert serv_rl.traffic_state == carrot_serv.TLV_GRADED_TRAFFIC_STATE and not serv_rl.tlv_yellow
  clock[0] += .1
  serv_rl._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=False)))
  assert (serv_rl.traffic_state, serv_rl.traffic_state_src) == (1, 1) and serv_rl.tlv_yellow
  assert not serv_rl.tlv_early_yellow and not serv_rl.tlv_early_yellow_bridge
  clock[0] += .1
  serv_rl._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=False)))
  assert (serv_rl.traffic_state, serv_rl.traffic_state_src) == (1, 1) and not serv_rl.tlv_yellow

  # Direct earlyYellow -> red without a prior queued go bridges exactly 1 red message (not 2, and not on red with earlyYellow=True after bridge ends);
  # with a prior queued go, earlyYellow -> red clears immediately with no bridge.
  serv_dr, clock = _accepted_yellow(monkeypatch)
  serv_dr._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  assert (serv_dr.traffic_state, serv_dr.traffic_state_src) == (1, 1) and serv_dr.tlv_yellow
  assert not serv_dr.tlv_early_yellow and not serv_dr.tlv_early_yellow_bridge
  clock[0] += .1
  serv_dr._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  assert (serv_dr.traffic_state, serv_dr.traffic_state_src) == (1, 1) and not serv_dr.tlv_yellow

  serv_dr_go = make_serv(2)
  serv_dr_go._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", go_after_red=True)))
  clock[0] += .1
  serv_dr_go._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=True)))
  assert (serv_dr_go.traffic_state, serv_dr_go.traffic_state_src) == (1, 1) and serv_dr_go.tlv_yellow
  clock[0] += .1
  serv_dr_go._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("red")))
  assert (serv_dr_go.traffic_state, serv_dr_go.traffic_state_src) == (1, 1) and not serv_dr_go.tlv_yellow

  # Brief rejected yellow (_tlv_yellow_after_green False, e.g. shifted track) during early yellow
  # preserves the 1-message bridge when the track returns to single-head yellow within hold.
  serv_rej, clock = _accepted_yellow(monkeypatch)
  serv_rej._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", rel_id=9, rel_box=(100., 100., 140., 140.))))
  assert serv_rej.tlv_early_yellow and serv_rej.tlv_early_yellow_bridge
  clock[0] += .1
  serv_rej._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=False)))
  assert (serv_rej.traffic_state, serv_rej.traffic_state_src) == (1, 1) and serv_rej.tlv_yellow
  assert not serv_rej.tlv_early_yellow and not serv_rej.tlv_early_yellow_bridge
  clock[0] += .1
  serv_rej._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=False)))
  assert (serv_rej.traffic_state, serv_rej.traffic_state_src) == (1, 1) and not serv_rej.tlv_yellow

  # A green message that leaves traffic_state == 1 (e.g. queue dominated by prior yellow) must not bridge.
  serv_g, clock = _accepted_yellow(monkeypatch)
  monkeypatch.setattr(serv_g, "traffic_light", lambda *a, **k: setattr(serv_g, "traffic_state", 1))
  serv_g._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("green", go_after_red=True)))
  assert not serv_g.tlv_yellow and not serv_g.tlv_early_yellow

  # Stale tlv_early_yellow must never survive across an unrelated gap/red/none/highway/status change.
  serv_stale, clock = _accepted_yellow(monkeypatch)
  serv_stale._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("none")))
  assert not serv_stale.tlv_early_yellow and not serv_stale.tlv_early_yellow_bridge
  serv_stale2, clock = _accepted_yellow(monkeypatch)
  serv_stale2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("none", rel_id=-1)))
  assert serv_stale2.tlv_early_yellow  # 1-frame track loss inside hold preserves bridge
  clock[0] = serv_stale2.tlv_hold_until + .1
  serv_stale2._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("none", rel_id=-1)))
  assert not serv_stale2.tlv_early_yellow and not serv_stale2.tlv_early_yellow_bridge

  # 2. Full end-to-end chain (FramePipeline -> CarrotServ -> CarrotPlanner) matching Opus D1 repro:
  #    lifting carry-over gas around single-head yellow confirmation must match base's stop vs
  #    override outcome BOTH without and with a prior queued go.
  def run_chain(early_enabled: bool, go_before: bool, lift_offset: float):
    clk = [100.0]
    monkeypatch.setattr(carrot_serv.time, "monotonic", lambda: clk[0])
    monkeypatch.setattr(cf.time, "monotonic", lambda: clk[0])
    L = tracker.LampClass
    geom = pipeline.FramePipeline.geometry("far", 600., 1928, 1208, 2648.)
    pipe = pipeline.FramePipeline(None, decode.PlaceholderDecoder(), classifier=backends.StubClassifier(cls=0, prob=.9))
    pipe._classify_tracks = lambda *a, **k: False
    pipe._relocalize = lambda *a, **k: None
    if not early_enabled:
      pipe._turned_yellow = lambda confirmed, survivors, now: confirmed
    odo = tracker.EgoOdometry()
    pipe.ego = tracker.EgoFrame(odo=odo, focal_px=2648., foe_x=964., foe_y=600., image_w=1928, image_h=1208)
    t1 = tracker.Track(track_id=1, first_frame=0, last_frame=0, cls=L.GREEN, score=.95,
                       box=(944., 410., 984., 430.), view="far", focal_px=2648.)
    t2 = tracker.Track(track_id=2, first_frame=0, last_frame=0, cls=L.GREEN, score=.95,
                       box=(1024., 410., 1064., 430.), view="far", focal_px=2648.)
    pipe.tracker.tracks[:] = [t1, t2]

    # Track 1 (followed) turns yellow at t=0.8 s (single-head confirmed at t=1.3 s);
    # sibling track 2 turns yellow at t=0.7 s -> 3+3 sibling-bar early yellow at t=1.0 s (0.3 s earlier).
    outs = []
    for k in range(30):
      t = round(k * 0.1, 2)
      now = 100.0 + t
      c1 = L.GREEN if k < 8 else L.YELLOW if k < 20 else L.RED
      c2 = L.GREEN if k < 7 else L.YELLOW if k < 20 else L.RED
      t1.votes.append((now, c1, 0.95))
      t2.votes.append((now, c2, 0.95))
      out = pipe.infer("far", geom, image_width=1928, now=now, detect=False, left_intent=False,
                       v_ego_kph=50., path_x=(), path_y=())
      tr = pipe.tracker.track_by_id(out.track_id)
      vc = int(tr.votes[-1][1]) if tr is not None and tr.votes else -1
      outs.append((t, out, pipe.last_relevant_box, vc))

    if early_enabled:
      yh = next(t for t, o, _, _ in outs if o.early_yellow)
      yb = next(t for t, o, _, _ in outs if o.state == tracker.SignalState.yellow and not o.early_yellow)
      assert yh < yb
    else:
      yb = next(t for t, o, _, _ in outs if o.state == tracker.SignalState.yellow)

    serv = make_serv(2)
    p = planner_for_gate(False)
    p.trafficLightDetectMode = 2
    p.tlvStopGo = 1
    p.myDrivingMode = cf.DrivingMode.Normal
    p.tlv_tiers = TlvStopTiers()
    p._tlv_tier_in = TierIn
    p.tlv_red_active = False

    lift_t = round(yb + lift_offset, 2)
    overridden = False
    stopped = False
    for step_idx in range(2 * len(outs)):
      u = round(step_idx * 0.05, 2)
      clk[0] = 100.0 + u
      if step_idx % 2 == 0:
        _, out, box, vc = outs[step_idx // 2]
        st_name = "redLikely" if out.red_likely else out.state.name
        msg = tlv_message(st_name, conf=float(out.state_conf), rel_id=int(out.track_id) if box else -1,
                          rel_box=tuple(float(v) for v in box) if box else (920., 400., 960., 440.),
                          vote=vc, go_after_red=go_before and st_name in ("green", "greenLeft", "left"),
                          early_yellow=bool(out.early_yellow))
        msg.relevantDetSupport = 3
        msg.relevantRangeM = 30.
        sm_s = FakeSM(carrotTlv=msg)
        sm_s.logMonoTime["carrotTlv"] = int(clk[0] * 1e9) - 1
        serv._update_tlv_fusion(sm_s)
        serv._update_cmd()
      st, sr = serv.traffic_state, serv.traffic_state_src
      yel = bool(serv.tlv_yellow and st == 1 and sr == 1)
      cm = carrot_man_message(state=st, src=sr, det_support=3 if st == 1 else 0)
      cm.tlvYellow = yel
      gas = u < lift_t
      sm_p = gate_sm(cm, gas=gas)
      sm_p.recv_time["carrotMan"] = clk[0]
      cs = sm_p["carState"]
      cs.brakePressed, cs.steeringAngleDeg = False, 0.
      p._update_tlv_gas_cooldown(cs)
      p.tlv_red_active = st in (1, 4) and sr == 1
      p._update_coast_cap(13.9)
      p._update_tlv_stop_go(sm_p, cs, 13.9, False, 0., 50., 2.4, [60.], [13.9], p.tlv_red_active)
      overridden = overridden or p.tlv_tiers.gas_ep or p.tlv_gas_cooldown_frames > 0
      stopped = stopped or bool(p.tlv_stop_committed or p.tlv_soft_active)
    return overridden, stopped

  for lift_offset, expected in ((-0.05, (False, True)), (0.05, (False, True)), (0.10, (False, True)),
                                (0.15, (True, False)), (0.20, (True, False))):
    assert run_chain(False, False, lift_offset) == expected
    assert run_chain(True, False, lift_offset) == expected
  for lift_offset, expected in ((-0.05, (False, True)), (0.05, (True, False)), (0.10, (True, False))):
    assert run_chain(False, True, lift_offset) == expected
    assert run_chain(True, True, lift_offset) == expected


@pytest.mark.parametrize("reason", ["suspended", "invalid", "unseen", "dead", "off", "weak_redLikely", "lost_rel"])
def test_tlv_yellow_kept_while_yellow_stop_is_held(monkeypatch, reason):
  """A held yellow must not be mislabeled as a confirmed red across suspensions, missing boxes, or rejected redLikely."""
  serv, _ = _accepted_yellow(monkeypatch)
  serv.tlv_hole_slow = True
  if reason == "lost_rel":
    sm = FakeSM(carrotTlv=tlv_message("none", rel_id=-1))
  elif reason == "weak_redLikely":
    sm = FakeSM(carrotTlv=tlv_message("redLikely", conf=0.1))
  else:
    sm = FakeSM(carrotTlv=tlv_message("yellow", status="suspended" if reason == "suspended" else "running"))
    if reason in ("invalid", "dead", "unseen"):
      getattr(sm, {"invalid": "valid", "dead": "alive", "unseen": "seen"}[reason])["carrotTlv"] = False
    if reason == "off":
      serv.tlv_detect_mode = 0
  serv._update_tlv_fusion(sm)
  assert serv.traffic_state == 1 and serv.traffic_state_src == 1 and serv.tlv_yellow


def test_yellow_carry_gas_handoff_and_fresh_override(monkeypatch):
  from openpilot.selfdrive.carrot.tlv_stop_tiers import TierIn, TlvStopTiers
  clock = _yellow_clock(monkeypatch)

  def make_p(mode=2, lead_follow=False):
    p = planner_for_gate(False)
    p.trafficLightDetectMode = mode
    p.tlvStopGo = 1
    p.myDrivingMode = carrot_functions.DrivingMode.Normal
    p.tlv_tiers = TlvStopTiers()
    p._tlv_tier_in = TierIn
    p.tlv_red_active = False
    p.lead_follow_active = lead_follow
    p.hi_stop_red_frames = 200
    p.hi_stop_red_gap = 0
    p.hi_stop_model_frames = 200
    p.hi_stop_support_ok = True
    p._hi_stop_carrot_man = carrot_man_message(state=1, src=1, det_support=2)
    return p

  def tick(p, state, yellow, gas, v_ego=10.):
    cm = carrot_man_message(state=state, src=1 if state else 0, det_support=2 if state else 0)
    cm.tlvYellow = yellow
    sm = gate_sm(cm, gas=gas)
    sm.recv_time["carrotMan"] = clock[0]
    cs = sm["carState"]
    cs.brakePressed, cs.steeringAngleDeg = False, 0.
    p._update_tlv_gas_cooldown(cs)
    p.tlv_red_active = state in (1, 4)
    p._update_coast_cap(v_ego)
    p._update_tlv_stop_go(sm, cs, v_ego, p.lead_follow_active, 0., 50., 2.4, [60.], [v_ego], p.tlv_red_active)
    clock[0] += .05

  # Behind a lead car (no active red effect), holding carry-over gas from yellow into red must not arm 10 s cooldown.
  p_lead = make_p(mode=2, lead_follow=True)
  tick(p_lead, 0, False, True)
  tick(p_lead, 1, True, True)
  assert p_lead.tlv_yellow_carry_gas and not p_lead.coast_cap_active
  tick(p_lead, 1, False, True)
  assert not p_lead.tlv_yellow_carry_gas and p_lead.tlv_gas_cooldown_frames == 0 and p_lead.tlv_tiers.gas_ep

  # Lifting a carry-over foot during yellow immediately enables coast cap & stop with zero 1-tick lag;
  # pressing gas again 1 tick later immediately arms the 10 s cooldown.
  p_lift = make_p(mode=2, lead_follow=False)
  tick(p_lift, 0, False, True)
  tick(p_lift, 1, True, True)
  assert p_lift.tlv_yellow_carry_gas and not p_lift.coast_cap_active and p_lift.tlv_gas_cooldown_frames == 0
  # _update_coast_cap and _check_model_stopping_hi both respect tlv_yellow_carry_gas.
  p_lift._update_coast_cap(10.)
  assert not p_lift.coast_cap_active and p_lift.tlv_coast_moving_frames == 0
  assert not p_lift._check_model_stopping_hi(25., [25.] * 33, 0., 50., [0.] * 33, 100., 0.0)
  tick(p_lift, 1, True, False)
  assert not p_lift.tlv_yellow_carry_gas and p_lift.coast_cap_active and p_lift.tlv_stop_committed
  assert p_lift._check_model_stopping_hi(25., [25.] * 33, 0., 50., [0.] * 33, 100., 0.0)
  tick(p_lift, 1, True, True)
  assert p_lift.tlv_gas_cooldown_frames == carrot_functions.TLV_GAS_COOLDOWN_FRAMES and not p_lift.coast_cap_active
  assert not p_lift._check_model_stopping_hi(25., [25.] * 33, 0., 50., [0.] * 33, 100., 0.0)

  # Holding carry-over gas past YELLOW_CARRY_MAX_S OR into single-head yellow / confirmed red immediately arms 10 s cooldown and clears standstill hold.
  for end_by_red in (False, True):
    p_hold = make_p(mode=2, lead_follow=False)
    tick(p_hold, 0, False, True)
    tick(p_hold, 1, True, True)
    assert p_hold.tlv_yellow_carry_gas and p_hold.tlv_gas_cooldown_frames == 0
    if end_by_red:
      p_hold.tlv_standstill_hold_frames = 5
      tick(p_hold, 1, False, True)
    else:
      for _ in range(80):
        tick(p_hold, 1, True, True)
        assert p_hold.tlv_yellow_carry_gas and p_hold.tlv_gas_cooldown_frames == 0
      p_hold.tlv_standstill_hold_frames = 5
      tick(p_hold, 1, True, True)
    assert not p_hold.tlv_yellow_carry_gas and p_hold.tlv_tiers.gas_ep
    assert p_hold.tlv_gas_cooldown_frames == carrot_functions.TLV_GAS_COOLDOWN_FRAMES
    assert p_hold.tlv_standstill_hold_frames == 0 and not p_hold.coast_cap_active

  # >= 82 km/h flicker: early yellow with carry-over gas neither triggers nor charges hi_stop_red_frames.
  p_hi = make_p(mode=2, lead_follow=False)
  p_hi.hi_stop_red_frames = 0
  p_hi.tlv_tiers.prev_gas = True
  p_hi.tlv_tiers.gas_ep = False
  p_hi.tlv_yellow_carry_gas = False
  cm_early = carrot_man_message(state=1, src=1, det_support=2)
  cm_early.tlvYellow = True
  p_hi._hi_stop_carrot_man = cm_early
  p_hi._hi_stop_gas_pressed = True
  assert not p_hi._check_model_stopping_hi(25., [25.] * 33, 0., 50., [0.] * 33, 100., 0.0)
  assert p_hi.hi_stop_red_frames == 0
  p_hi.hi_stop_red_frames = 200
  p_hi._hi_stop_gas_pressed = False
  assert p_hi._check_model_stopping_hi(25., [25.] * 33, 0., 50., [0.] * 33, 100., 0.0)
  p_hi._hi_stop_gas_pressed = True
  p_hi.tlv_tiers.gas_ep = True
  assert p_hi._check_model_stopping_hi(25., [25.] * 33, 0., 50., [0.] * 33, 100., 0.0)

  # Deliberate fresh gas press AFTER yellow arrives immediately arms 10 s cooldown (B4/B5/B6).
  p_fresh = make_p(mode=2, lead_follow=False)
  tick(p_fresh, 1, True, False)
  assert not p_fresh.tlv_yellow_carry_gas and p_fresh.tlv_stop_committed and p_fresh.coast_cap_active
  tick(p_fresh, 1, True, True)
  assert p_fresh.tlv_tiers.gas_ep and p_fresh.tlv_gas_cooldown_frames == carrot_functions.TLV_GAS_COOLDOWN_FRAMES
  assert not p_fresh.coast_cap_active and not p_fresh.tlv_stop_committed and not p_fresh.tlv_soft_active


def test_yellow_tail_until_expiry(monkeypatch):
  serv, clock = _accepted_yellow(monkeypatch)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("none", rel_id=-1)))
  assert serv.tlv_yellow and serv.traffic_state == 1
  clock[0] = serv.tlv_hold_until + .1
  for _ in range(7):
    serv._update_cmd()
  assert not serv.tlv_yellow and serv.traffic_state == 0


@pytest.mark.parametrize("state,src", [(0, 1), (2, 1), (1, 0)])
def test_unaccepted_yellow_never_marks_another_state(monkeypatch, state, src):
  serv, _ = _accepted_yellow(monkeypatch)
  serv.traffic_state, serv.traffic_state_src = state, src
  monkeypatch.setattr(serv, "traffic_light", lambda *args, **kwargs: None)
  serv._update_tlv_fusion(FakeSM(carrotTlv=tlv_message("yellow", early_yellow=True)))
  assert not serv.tlv_yellow


@pytest.mark.parametrize("state,src,expected", [(1, 1, True), (2, 1, False), (4, 1, False), (0, 0, False), (1, 0, False)])
def test_tlv_yellow_publish_requires_src1_red_state(monkeypatch, state, src, expected):
  from test_tlv_top_exit import PublishSM, _car_state, publish_serv
  assert CarrotServ.__new__(CarrotServ).tlv_yellow is False
  serv, sent = publish_serv(monkeypatch)
  monkeypatch.setattr(serv, "_update_tlv_fusion", lambda _sm: None)
  monkeypatch.setattr(serv, "_update_cmd", lambda: None)
  serv.traffic_state, serv.traffic_state_src, serv.tlv_yellow = state, src, True
  sm = PublishSM(carrotTlv=tlv_message("none"), carState=_car_state(v_ego=10.),
                 selfdriveState=SimpleNamespace(distanceTraveled=0.),
                 longitudinalPlan=SimpleNamespace(trafficState=1, xState=SimpleNamespace(raw=0)))
  serv.update_navi("", sm, SimpleNamespace(send=lambda name, msg: sent.update({name: msg})), 0., [], [], 0., "gpsLocationExternal")
  assert sent["carrotMan"].carrotMan.tlvYellow is expected


def test_yellow_carry_refreshes_running_cooldown_and_toggle_off_clears_flag():
  p = planner_for_gate(False)
  p.tlv_yellow_carry_gas = True
  p.tlv_gas_cooldown_frames = 1
  p._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=True))
  assert p.tlv_gas_cooldown_frames == carrot_functions.TLV_GAS_COOLDOWN_FRAMES
  # While carry-over gas is active and cooldown is 0, _update_tlv_gas_cooldown must NOT arm cooldown even if coast_cap_active is set.
  p.tlv_gas_cooldown_frames = 0
  p.coast_cap_active = True
  p._update_tlv_gas_cooldown(SimpleNamespace(gasPressed=True))
  assert p.tlv_gas_cooldown_frames == 0
  p.tlvStopGo = 0
  p._update_tlv_stop_go(None, None, 10., False, 0., 50., 2.4, [], [], False)
  assert not p.tlv_yellow_carry_gas


@pytest.mark.parametrize("status,state,red_likely,last_early,expected", [
  ("running", "yellow", False, True, True),
  ("running", "yellow", False, False, False),
  ("running", "yellow", True, True, False),
  ("running", "red", False, True, False),
  ("suspended", "yellow", False, True, False),
])
def test_tlvd_publish_early_yellow(status, state, red_likely, last_early, expected):
  from openpilot.selfdrive.carrot.tlv import tlvd, tracker
  d = tlvd.TlvRunner.__new__(tlvd.TlvRunner)
  d.last_view = "far"
  d.dropped = 0
  d.skipped_budget = 0
  d.budget = SimpleNamespace(credit=1.0, duty=0.1, estimate_ms=lambda *a: 1.0)
  d._frame_rate = lambda *a: 5.0
  d._ordered_dets = lambda: []
  d._is_before_turn = lambda: False
  d._left_intent = lambda: False
  d.wide_green = SimpleNamespace(go_s=-1e9)
  d.cars = SimpleNamespace(take=lambda: (0, [], 0.0, 0.0, 0.0, 0.0))
  sent = []
  d.pub = SimpleNamespace(send=lambda name, msg: sent.append(msg))
  d.pipeline = SimpleNamespace(
    infer_ms=1.0, proc_ms=1.0, tail_gated_total=0, last_track_id=-1, last_red_likely=red_likely,
    last_state=getattr(tracker.SignalState, state), last_conf=0.9, last_relevant_box=None,
    last_relevant_det_support=0, red_sustain_total=0, last_released=False, confirmed_go_track_id=-1,
    last_early_yellow=last_early, probe=None,
    tracker=SimpleNamespace(track_by_id=lambda _id: None),
  )
  d._publish(status, "")
  assert sent[-1].carrotTlv.earlyYellow is expected
