"""Cars in the far view, next to the traffic lights and never at their cost."""
from __future__ import annotations

import concurrent.futures
import hashlib
import os
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.carrot.tests import test_tlv_dsp_backend as dsp_tests
from openpilot.selfdrive.carrot.tests.test_tlv_relevant_box import _make_publish_runner
from openpilot.selfdrive.carrot.tlv import backends, cars, crops, resources, tlvd
from openpilot.selfdrive.carrot.tlv.decode import RawHeadDecoder

GEOM = crops.far_geometry(604.0, 1928, 1208, 2648.0)
PICTURE = np.zeros((1, 3, 320, 640), dtype=np.uint8)
CAR = (10.0, 20.0, 30.0, 40.0, 0.9)


@pytest.fixture
def network(tmp_path, monkeypatch):
  dlc = tmp_path / "cars.dlc"
  dlc.write_bytes(b"network")
  monkeypatch.setattr(cars.CarBackend, "dlc", str(dlc))
  monkeypatch.setattr(backends, "DSP_CACHE_ROOT", str(tmp_path / "cache"))
  monkeypatch.setattr(backends, "_dsp_shm_dir", lambda: str(tmp_path))
  return tmp_path


def _finder(server: str) -> cars.CarFinder:
  return cars.CarFinder(lambda: cars.CarBackend(server_cmd=server, command_prefix=[sys.executable]))


def _answer(finder: cars.CarFinder):
  concurrent.futures.wait([finder._look], timeout=5.0)
  return finder.take()


def _wait(finder: cars.CarFinder) -> None:
  finder._thread.submit(int).result(timeout=5.0)   # after everything handed to the thread before


def _heads(seed: int, cells: int):
  """Random boxes in `cells` cells of each level; the rest far below the limit."""
  rng = np.random.default_rng(seed)
  heads = []
  for height, width in ((40, 80), (20, 40), (10, 20)):
    score = np.full(height * width, -9.0, dtype=np.float32)
    score[rng.choice(height * width, cells, replace=False)] = rng.uniform(-2.0, 4.0, cells)
    heads += [rng.normal(0.0, 3.0, (1, 64, height, width)).astype(np.float32), score.reshape(1, 1, height, width)]
  return heads


@pytest.mark.parametrize("cells", [0, 3, 60])
def test_decoding_only_the_likely_cells_gives_the_boxes_of_the_full_decoder(cells):
  full = RawHeadDecoder(backends.DSP_HEAD_ORDER, score_threshold=cars.MIN_SCORE, iou_threshold=cars.OVERLAP, max_det=cars.MAX_BOXES)
  heads = _heads(cells, cells)
  expected = [(d.x1, d.y1, d.x2, d.y2, d.score) for d in full.decode(heads, "far")]
  assert np.array(cars.decode(heads)).reshape(-1, 5) == pytest.approx(np.array(expected).reshape(-1, 5), abs=1e-3)
  assert bool(expected) == bool(cells)


def test_a_look_is_published_once(network, monkeypatch):
  finder = _finder(dsp_tests._fake_server(network))
  finder.start(None)
  assert finder.state == f"on {hashlib.sha256(b'network').hexdigest()[:12]}"
  monkeypatch.setattr(cars, "decode", lambda heads: [CAR])
  finder.look(cars.time.monotonic(), PICTURE + np.uint8(9), GEOM, 77)
  frame, boxes, ms, *view = _answer(finder)
  assert frame == 77 and ms > 0.0 and view == [GEOM.x0, GEOM.y0, 9.0]
  assert boxes == [(10.0 + GEOM.x0, 20.0 + GEOM.y0, 30.0 + GEOM.x0, 40.0 + GEOM.y0, 0.9)]
  assert finder.take() == (0, [], 0.0, 0.0, 0.0, 0.0)
  finder.close()
  assert not [name for name in os.listdir(network) if name.startswith("tlv_cars_")]


def test_only_fast_and_a_few_times_a_second_and_with_time_left_in_the_tick():
  finder = cars.CarFinder()
  assert not finder.due(10.0, 100.0)   # off
  finder.on = True
  assert finder.due(10.0, 60.0) and not finder.due(10.0, 59.0)
  finder._server = SimpleNamespace(infer=lambda picture: _heads(0, 0))
  now = cars.time.monotonic()
  finder.look(now, PICTURE, GEOM, 1)
  assert _answer(finder)[0] == 1
  assert not finder.due(now + 0.3, 100.0) and finder.due(now + 0.39, 100.0)
  assert finder.due(now + 1.0, 100.0, tick_s=0.05) and not finder.due(now + 1.0, 100.0, tick_s=0.061)


def test_the_lights_do_not_wait_for_a_look():
  finder, go = cars.CarFinder(), threading.Event()
  seen = []

  def infer(picture):
    go.wait(5.0)
    seen.append(int(picture[0, 0, 0, 0]))
    return _heads(0, 0)

  finder.on = True
  finder._server = SimpleNamespace(infer=infer, close=lambda: seen.append("closed"))
  picture = np.full_like(PICTURE, 7)
  finder.look(cars.time.monotonic(), picture, GEOM, 1)
  picture[:] = 9                       # the workspace of the lights goes on
  assert finder.take() == (0, [], 0.0, 0.0, 0.0, 0.0) and not finder.due(20.0, 100.0)
  finder.close("memory", wait=False)   # does not wait either
  assert not seen and finder.take() == (0, [], 0.0, 0.0, 0.0, 0.0)
  go.set()
  _wait(finder)
  assert seen == [7, "closed"]


@pytest.mark.parametrize("ms, ends", [((70.0,), True), ((70.0,) + (20.0,) * 4, True), ((70.0,) + (20.0,) * 19, False), ((50.0,), False)])
def test_looks_that_often_take_longer_end_the_cars(network, ms, ends):
  finder = cars.CarFinder(lambda: SimpleNamespace(warmup=lambda: None, close=lambda: None, child_cpu_seconds=lambda: 0.0))
  finder.start(None)
  for i in range(300):
    if finder.on:
      finder._look = concurrent.futures.Future()
      finder._look.set_result((i + 1, [], ms[i % len(ms)], 0.0, 0.0, 0.0))
      assert finder.take()[0] == i + 1
  _wait(finder)
  assert finder.on != ends and finder._failures() == int(ends)


def test_earlier_failures_are_forgotten_after_many_good_looks(network, monkeypatch):
  monkeypatch.setattr(cars, "GOOD_LOOKS", 5)
  finder = _finder(dsp_tests._fake_server(network))
  finder.start(None)
  finder._failures(add=2)
  monkeypatch.setattr(cars, "decode", lambda heads: [])
  for left in (2, 2, 2, 2, 0):
    finder.look(cars.time.monotonic(), PICTURE, GEOM, 77)
    assert _answer(finder)[0] == 77
    _wait(finder)
    assert finder._failures() == left
  finder.close()


@pytest.mark.parametrize("fails", [False, True])
def test_a_look_takes_no_processor_time_from_the_lights(fails):
  finder = cars.CarFinder()
  clock = lambda: resources.os_cpu_seconds() - finder.cpu_seconds()

  def infer(picture):
    end = cars.time.thread_time() + 0.3
    while cars.time.thread_time() < end:
      pass
    return None if fails else _heads(0, 0)   # None: decode raises

  finder.on = True
  finder._server = SimpleNamespace(infer=infer, close=lambda: None)
  before = clock()
  finder.look(cars.time.monotonic(), PICTURE, GEOM, 1)
  assert _answer(finder)[0] == int(not fails) and finder.on != fails
  assert finder.cpu_seconds() >= 0.3 and clock() - before < 0.15


def test_the_processor_time_of_an_ended_server_does_not_count_twice():
  server = cars.CarBackend.__new__(cars.CarBackend)
  server._proc, server._reaped_cpu = SimpleNamespace(pid=1), 0.0

  def ended_meanwhile(pid):
    server._reaped_cpu += 18.0   # the thread has just finished with it
    return 18.0

  server._proc_cpu = ended_meanwhile
  assert server.child_cpu_seconds() == 18.0


def test_files_and_threads_that_fail_cost_the_lights_nothing(network, monkeypatch):
  finder, go = _finder(dsp_tests._fake_server(network, err_on=(2,))), threading.Event()
  finder.start(None)
  failures = finder._failures
  monkeypatch.setattr(finder, "_failures", lambda add=0: go.wait(5.0) and failures(add))
  finder.look(cars.time.monotonic(), PICTURE, GEOM, 77)
  assert _answer(finder)[0] == 0 and not finder.on and failures() == 0   # did not wait for the file
  go.set()
  _wait(finder)
  assert failures() == 1

  def none_left(*args):
    raise RuntimeError("can't start new thread")

  monkeypatch.setattr(finder._thread, "submit", none_left)
  finder.on = True
  finder.close("no thread")
  assert finder.state == "off: no thread"


def test_no_server_without_the_thread_that_ends_it(network, monkeypatch):
  def none_left(*args):
    raise RuntimeError("can't start new thread")

  def never():
    raise AssertionError
  finder = cars.CarFinder(never)
  monkeypatch.setattr(finder._thread, "submit", none_left)
  finder.start(None)
  assert finder.state == "off: can't start new thread" and not finder.lights_lost()


def test_the_server_ends_before_a_file_can_hang(network, monkeypatch):
  events = []
  finder = cars.CarFinder(lambda: SimpleNamespace(warmup=lambda: None, close=lambda: events.append("closed")))
  finder.start(None)
  monkeypatch.setattr(finder, "_failures", lambda add=0: events.append(add))
  assert finder.lights_lost(wait=True)
  assert events == ["closed", cars.MAX_FAILURES]


def test_a_look_that_waited_for_the_thread_is_not_made():
  finder, go = cars.CarFinder(), threading.Event()
  finder.on, finder._server = True, SimpleNamespace(infer=None)
  finder._later(go.wait, 5.0)
  finder.look(cars.time.monotonic(), PICTURE, GEOM, 5)
  cars.time.sleep(0.07)
  go.set()
  frame, boxes, ms, *_ = _answer(finder)
  assert frame == 0 and not boxes and ms > cars.SLOW_MS and list(finder._slow) == [True]


def test_a_look_held_up_anywhere_in_the_tick_is_not_made():
  finder = cars.CarFinder()
  finder.on, finder._server = True, SimpleNamespace(infer=None)
  runner, _ = _looking_runner(cars=finder)
  due = finder.due
  finder.due = lambda *args: due(*args) and not cars.time.sleep(0.07)   # after the time was asked
  runner._look_for_cars(tlvd.time.monotonic(), "detect")
  assert _answer(finder)[0] == 0 and finder.on


@pytest.mark.parametrize("server", [{"err_on": (2,)}, {"sleep_on": (2,)}])
def test_a_failed_look_ends_the_cars_without_a_detector_on_the_processor(network, monkeypatch, server):
  monkeypatch.setattr(cars.CarBackend, "frame_timeout_s", 0.3)
  finder = _finder(dsp_tests._fake_server(network, **server))
  finder.start(None)
  assert finder.on
  finder.look(cars.time.monotonic(), PICTURE, GEOM, 77)
  assert _answer(finder) == (0, [], 0.0, 0.0, 0.0, 0.0)
  assert not finder.on and finder.reason
  _wait(finder)
  assert finder._server._proc is None and finder._server._fallback is None
  assert not [name for name in os.listdir(network) if name.startswith("tlv_cars_")]


def test_three_failed_starts_end_the_attempts(network):
  server = dsp_tests._fake_server(network, ready=(1, 1))
  for _ in range(cars.MAX_FAILURES):
    finder = _finder(server)
    finder.start(None)
    assert not finder.on and "READY" in finder.reason
  finder = _finder(dsp_tests._fake_server(network))
  finder.start(None)
  assert finder.state == "off: failed before"
  (network / "cars.dlc").write_bytes(b"next network")
  finder.start(None)
  assert finder.on
  finder.close()


def test_three_drives_with_a_failed_look_end_the_attempts(network):
  for _ in range(cars.MAX_FAILURES):
    finder = _finder(dsp_tests._fake_server(network, err_on=(2,)))
    finder.start(None)
    assert finder.on
    finder.look(cars.time.monotonic(), PICTURE, GEOM, 77)
    _answer(finder)
    _wait(finder)
  finder.start(None)
  assert finder.state == "off: failed before"


@pytest.mark.parametrize("lights", [SimpleNamespace(active="cpu_fallback"), SimpleNamespace(), None])
def test_a_stall_that_hits_the_cars_before_the_lights_ends_them_for_good(network, lights):
  finder = _finder(dsp_tests._fake_server(network, err_on=(2,)))
  finder.start(None)
  runner, _ = _looking_runner(cars=finder)
  runner._look_for_cars(tlvd.time.monotonic(), "detect")
  _answer(finder)
  _wait(finder)
  assert not finder.on and finder._failures() == 1
  runner.backend = lights
  runner._look_for_cars(tlvd.time.monotonic(), "detect")
  _wait(finder)
  assert finder.state == "off: lights lost the DSP"
  assert finder._failures() == 1 + cars.MAX_FAILURES
  runner._look_for_cars(tlvd.time.monotonic(), "detect")
  _wait(finder)
  assert finder._failures() == 1 + cars.MAX_FAILURES   # once a drive


def test_lights_without_the_dsp_do_not_count_against_cars_that_never_ran(network):
  finder = _finder(dsp_tests._fake_server(network))
  finder.start(700 << 20)
  runner, _ = _looking_runner(cars=finder, backend=SimpleNamespace(active="cpu_fallback"))
  runner._look_for_cars(3.0, "detect")
  assert finder.state == "off: memory:700MB" and finder._failures() == 0


def test_the_bundled_network_is_the_one_in_the_readme():
  with open(cars.DLC, "rb") as f, open(os.path.join(os.path.dirname(cars.DLC), "README.md"), encoding="utf-8") as readme:
    assert f"`{os.path.basename(cars.DLC)}` (int8, sha256 {hashlib.sha256(f.read()).hexdigest()}," in readme.read()


def test_no_start_without_a_network_or_memory(network):
  def never():
    raise AssertionError
  finder = cars.CarFinder(never)
  finder.start(700 << 20)
  assert finder.state == "off: memory:700MB"
  (network / "cars.dlc").unlink()
  finder.start(None)
  assert finder.state == "off: no network"


@pytest.mark.parametrize("together, starts", [(True, True), (False, True), (False, False)])
def test_the_lights_get_the_dsp_back_when_they_fail_beside_the_cars(network, monkeypatch, together, starts):
  events = []

  class Server:
    def warmup(self):
      events.append("cars start")
      if not starts:
        raise backends.BackendError("no READY line")

    def close(self):
      events.append("cars end")

    def child_cpu_seconds(self):
      return 0.0

  class Lights(dsp_tests._Nop):
    fallback_reason = ""

    def __init__(self, name):
      super().__init__(name)
      self.active = "dsp" if together or "cpu_fallback" in events else "cpu_fallback"
      events.append(self.active)

  finders = []

  class Finder(cars.CarFinder):
    def __init__(self):
      super().__init__(Server)
      finders.append(self)

  monkeypatch.setattr(cars, "CarFinder", Finder)
  monkeypatch.setattr(backends, "make_backend", lambda name, path="", decoder=None: (Lights(name), None))
  monkeypatch.setattr(backends, "make_classifier", lambda name, path="": dsp_tests._Nop("cls"))
  monkeypatch.setattr(tlvd, "_host_is_tici", lambda: True)
  monkeypatch.setattr(tlvd.resources, "read_mem_available_bytes", lambda path: None)
  runner = tlvd.TlvRunner(dsp_tests._Params({"CarrotTlvBackend": "dsp"}))
  assert runner.backend.active == "dsp" and runner.runtime_name == "dsp"
  assert [e for e in events if starts or e != "cars end"] == (
    ["cars start", "dsp"] if together else ["cars start", "cpu_fallback"] + ["cars end"] * starts + ["dsp"])
  assert runner.cars.on == together
  before = runner.budget._cpu_clock()
  runner.cars._find_s += 100.0
  assert -100.1 < runner.budget._cpu_clock() - before < -90.0
  if together:   # and later in the drive
    runner.backend.active = "cpu_fallback"
    runner._look_for_cars(1.0, None)
    assert not runner.cars.on
    _wait(runner.cars)
    assert events[-1] == "cars end"
  events.clear()
  assert tlvd.TlvRunner(dsp_tests._Params({"CarrotTlvBackend": "dsp"})).cars.state == "off: failed before"
  assert "cars start" not in events


def test_lights_that_cannot_even_be_built_beside_the_cars_are_built_again_without_them(network, monkeypatch):
  events = []
  server = SimpleNamespace(warmup=lambda: events.append("cars start"), close=lambda: events.append("cars end"), child_cpu_seconds=lambda: 0.0)

  def classifier(name, path=""):
    if "cars end" not in events:
      raise RuntimeError("no memory")
    return dsp_tests._Nop("cls")

  class Lights(dsp_tests._Nop):
    active, fallback_reason = "dsp", ""

  finder = cars.CarFinder
  monkeypatch.setattr(cars, "CarFinder", lambda: finder(lambda: server))
  monkeypatch.setattr(backends, "make_backend", lambda name, path="", decoder=None: (Lights(name), None))
  monkeypatch.setattr(backends, "make_classifier", classifier)
  monkeypatch.setattr(tlvd, "_host_is_tici", lambda: True)
  monkeypatch.setattr(tlvd.resources, "read_mem_available_bytes", lambda path: None)
  runner = tlvd.TlvRunner(dsp_tests._Params({"CarrotTlvBackend": "dsp"}))
  assert events == ["cars start", "cars end"]
  assert runner.runtime_name == "dsp" and not runner.backend_error and not runner.cars.on


def _looking_runner(**changes):
  runner = tlvd.TlvRunner.__new__(tlvd.TlvRunner)
  runner.wide_green = tlvd.widecam.WideGreen()
  looks = []
  runner.cars = SimpleNamespace(on=True, due=lambda now, kph, tick_s: kph >= 60.0, look=lambda *args: looks.append(args),
                                close=lambda reason, wait: looks.append((reason, wait)))
  runner.backend = SimpleNamespace(active="dsp")
  runner._mem, runner._mem_available = SimpleNamespace(suspend_reason=None), None
  runner.last_view, runner._geom, runner._last_camera_id = "far", GEOM, 42
  runner._status = lambda: (tlvd.STATUS_RUNNING, "")
  runner._v_ego_kph = lambda: 100.0
  runner.pipeline = SimpleNamespace(preprocess=SimpleNamespace(model_input=PICTURE))
  for name, value in changes.items():
    setattr(runner, name, value)
  return runner, looks


def test_a_look_uses_the_picture_of_the_lights():
  runner, looks = _looking_runner()
  runner._look_for_cars(3.0, "detect")
  assert looks == [(3.0, PICTURE, GEOM, 42)]


@pytest.mark.parametrize("kind, changes", [
  ("classify", {}),                         # no full picture in the workspace
  (None, {}),
  ("detect", {"last_view": "near"}),
  ("detect", {"_geom": None}),              # the frame was dropped
  ("detect", {"_v_ego_kph": lambda: 50.0}),
  ("detect", {"_status": lambda: (tlvd.STATUS_SUSPENDED, "")}),
])
def test_no_look(kind, changes):
  runner, looks = _looking_runner(**changes)
  runner._look_for_cars(3.0, kind)
  assert not looks


def test_short_memory_ends_the_cars():
  runner, looks = _looking_runner(_mem=SimpleNamespace(suspend_reason="mem_low:590MB"))
  runner._look_for_cars(3.0, "detect")
  assert looks == [("mem_low:590MB", False)]
  # The cars go first, long before the lights have to pause.
  assert cars.KEEP_FREE_BYTES > resources.MemoryGuard().mem_rearm_bytes
  runner, looks = _looking_runner(_mem_available=cars.KEEP_FREE_BYTES - 1)
  runner._look_for_cars(3.0, "detect")
  assert looks == [("memory:699MB", False)]
  runner, looks = _looking_runner(_mem_available=cars.KEEP_FREE_BYTES)
  runner._look_for_cars(3.0, "detect")
  assert looks == [(3.0, PICTURE, GEOM, 42)]


def test_the_message_has_a_frame_id_only_with_a_new_look():
  runner = _make_publish_runner(-1, None)
  runner = runner[0] if isinstance(runner, tuple) else runner
  sent = []
  runner.pub = SimpleNamespace(send=lambda service, msg: sent.append(msg.carrotTlv.as_reader()))
  runner.cars._look = concurrent.futures.Future()
  runner.cars._look.set_result((42, [CAR], 21.0, 640.0, 432.0, 12.0))
  runner._publish("running", "")
  runner._publish("running", "")
  first, second = sent
  assert first.carFrameId == 42 and first.carsMs == 21.0 and (first.carsX0, first.carsY0, first.carsLight) == (640.0, 432.0, 12.0)
  assert [(c.x1, c.y1, c.x2, c.y2, round(c.score, 3)) for c in first.cars] == [CAR]
  assert second.carFrameId == 0 and len(second.cars) == 0
