import os
import threading
import time

import pytest

from openpilot.cereal import log
from openpilot.common.gpio import gpioevent_data
import openpilot.common.gpio as gpio
import openpilot.system.sensord.sensord as sd


class FakePM:
  sends: list[str] = []

  def __init__(self, services):
    self.services = services

  def send(self, service, msg):
    FakePM.sends.append(service)


class FakeSensor:
  def get_event(self, ts=None):
    e = log.SensorEventData.new_message()
    e.timestamp = int(ts)
    return e

  def is_data_valid(self):
    return True


class Rec:
  def __init__(self):
    self.exceptions, self.warnings, self.errors = [], [], []
    self.bound = {}

  def bind(self, **kw):
    self.bound.update(kw)

  def exception(self, m):
    self.exceptions.append(m)

  def warning(self, m):
    self.warnings.append(m)

  def error(self, m):
    self.errors.append(m)


def _event_bytes():
  return bytes(gpioevent_data(timestamp=time.time_ns(), id=1))


def _wait(cond, timeout=5.0):
  end = time.monotonic() + timeout
  while time.monotonic() < end:
    if cond():
      return True
    time.sleep(0.005)
  return False


@pytest.fixture
def env(monkeypatch):
  FakePM.sends = []
  rec = Rec()
  monkeypatch.setattr(sd.messaging, "PubMaster", FakePM)
  monkeypatch.setattr(sd, "cloudlog", rec)
  monkeypatch.setattr(sd, "sudo_write", lambda *a, **k: None)
  monkeypatch.setattr(sd, "IRQ_RETRY_S", 0.01)
  monkeypatch.setattr(sd, "IRQ_RETRY_MAX_S", 0.02)
  sensors = [(FakeSensor(), "accelerometer", True), (FakeSensor(), "gyroscope", True)]
  return rec, sensors


def _start(sensors):
  ev = threading.Event()
  t = threading.Thread(target=sd.interrupt_loop, args=(sensors, ev), daemon=True)
  t.start()
  return ev, t


def test_irq_setup_retries_until_ready(env, monkeypatch):
  rec, sensors = env
  r, w = os.pipe()
  calls = []

  def fake(label, chip, pin):
    calls.append((label, chip, pin))
    if len(calls) <= 2:
      raise PermissionError(13, "Permission denied")
    return r

  monkeypatch.setattr(sd, "gpiochip_get_ro_value_fd", fake)

  ev, t = _start(sensors)
  assert _wait(lambda: len(calls) == 3)

  os.write(w, _event_bytes())
  assert _wait(lambda: "accelerometer" in FakePM.sends and "gyroscope" in FakePM.sends)

  ev.set()
  t.join(3.0)
  assert not t.is_alive()

  assert calls == [("sensord", 0, 84)] * 3
  assert len(rec.exceptions) == 1
  assert "attempt 1" in rec.exceptions[0]
  assert rec.warnings == ["sensord: IMU interrupt ready after 2 failed attempts"]
  assert rec.bound == {"daemon": "sensord"}

  # the line request fd was closed when the loop ended
  try:
    with pytest.raises(BrokenPipeError):
      os.write(w, b"x")
  finally:
    try:
      os.close(w)
    except OSError:
      pass


def test_loop_error_closes_fd_and_reopens(env, monkeypatch):
  rec, sensors = env
  r1, w1 = os.pipe()
  r2, w2 = os.pipe()
  calls = []

  # a short read makes gpioevent_data.from_buffer_copy raise ValueError inside the loop
  os.write(w1, b"\0" * 8)

  def fake(label, chip, pin):
    calls.append((label, chip, pin))
    return r1 if len(calls) == 1 else r2

  monkeypatch.setattr(sd, "gpiochip_get_ro_value_fd", fake)

  ev, t = _start(sensors)
  assert _wait(lambda: len(calls) == 2)

  # the first fd was closed before the reopen
  with pytest.raises(BrokenPipeError):
    os.write(w1, b"x")

  os.write(w2, _event_bytes())
  assert _wait(lambda: "accelerometer" in FakePM.sends)

  ev.set()
  t.join(3.0)
  assert not t.is_alive()

  assert len(rec.exceptions) == 1 and "attempt 1" in rec.exceptions[0]
  assert rec.warnings == ["sensord: IMU interrupt ready after 1 failed attempts"]

  for fd in (w1, w2):
    try:
      os.close(fd)
    except OSError:
      pass


def test_exit_event_stops_retrying(env, monkeypatch):
  rec, sensors = env
  calls = []

  def fake(label, chip, pin):
    calls.append((label, chip, pin))
    raise OSError(16, "Device or resource busy")

  monkeypatch.setattr(sd, "gpiochip_get_ro_value_fd", fake)
  monkeypatch.setattr(sd, "IRQ_LOG_EVERY", 3)

  ev, t = _start(sensors)
  assert _wait(lambda: len(calls) >= 7)

  ev.set()
  t.join(1.0)
  assert not t.is_alive()

  n = len(calls)
  assert FakePM.sends == []
  assert len(rec.exceptions) == 1
  assert rec.errors == [f"sensord: IMU interrupt still failing (attempt {k}): OSError: [Errno 16] Device or resource busy"
                        for k in range(3, n + 1, 3)]
  assert rec.warnings == []


def test_changed_error_logs_again(env, monkeypatch):
  rec, sensors = env
  r, w = os.pipe()
  calls = []

  def fake(label, chip, pin):
    calls.append((label, chip, pin))
    if len(calls) <= 2:
      raise PermissionError(13, "Permission denied")
    if len(calls) == 3:
      raise OSError(16, "Device or resource busy")
    return r

  monkeypatch.setattr(sd, "gpiochip_get_ro_value_fd", fake)

  ev, t = _start(sensors)
  assert _wait(lambda: len(calls) == 4)

  os.write(w, _event_bytes())
  assert _wait(lambda: "accelerometer" in FakePM.sends)

  ev.set()
  t.join(3.0)
  assert not t.is_alive()

  assert len(rec.exceptions) == 2
  assert "attempt 1" in rec.exceptions[0]
  assert "attempt 3" in rec.exceptions[1]
  assert rec.warnings == ["sensord: IMU interrupt ready after 3 failed attempts"]

  try:
    os.close(w)
  except OSError:
    pass


def test_healthy_run_resets_backoff(env, monkeypatch):
  rec, sensors = env
  monkeypatch.setattr(sd, "IRQ_HEALTHY_S", 0.05)
  r1, w1 = os.pipe()
  r2, w2 = os.pipe()
  calls = []

  def fake(label, chip, pin):
    calls.append((label, chip, pin))
    if len(calls) == 1:
      raise PermissionError(13, "Permission denied")
    if len(calls) == 2:
      return r1
    return r2

  monkeypatch.setattr(sd, "gpiochip_get_ro_value_fd", fake)

  ev, t = _start(sensors)
  assert _wait(lambda: len(calls) == 2)

  # let the second event loop run past IRQ_HEALTHY_S, then break it with a short read
  time.sleep(0.3)
  os.write(w1, b"\0" * 8)
  assert _wait(lambda: len(calls) == 3)

  os.write(w2, _event_bytes())
  assert _wait(lambda: "accelerometer" in FakePM.sends)

  ev.set()
  t.join(3.0)
  assert not t.is_alive()

  assert len(rec.exceptions) == 2
  assert "attempt 1" in rec.exceptions[0]
  assert "attempt 1" in rec.exceptions[1]
  assert rec.warnings == ["sensord: IMU interrupt ready after 1 failed attempts"] * 2

  for fd in (w1, w2):
    try:
      os.close(fd)
    except OSError:
      pass


def test_gpiochip_fd_closed_on_ioctl_failure(monkeypatch):
  opened, closed = [], []

  class FakeOS:
    O_RDONLY = 0

    def open(self, path, flags):
      opened.append(path)
      return 123

    def close(self, fd):
      closed.append(fd)

  class FakeFcntl:
    def ioctl(self, fd, req, rq):
      raise OSError(16, "Device or resource busy")

  monkeypatch.setattr(gpio, "os", FakeOS())
  monkeypatch.setattr(gpio, "fcntl", FakeFcntl())

  with pytest.raises(OSError):
    gpio.gpiochip_get_ro_value_fd("sensord", 0, 84)
  assert opened == ["/dev/gpiochip0"]
  assert closed == [123]

  # a successful ioctl still closes the chip fd and returns the line-request fd
  opened.clear()
  closed.clear()

  class FakeFcntlOk:
    def ioctl(self, fd, req, rq):
      return None

  monkeypatch.setattr(gpio, "fcntl", FakeFcntlOk())
  assert gpio.gpiochip_get_ro_value_fd("sensord", 0, 84) == 0
  assert opened == ["/dev/gpiochip0"]
  assert closed == [123]
