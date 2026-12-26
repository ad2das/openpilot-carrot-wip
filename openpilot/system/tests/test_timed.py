from types import SimpleNamespace

import pytest

from openpilot.system import timed

NOW = 1_798_000_000  # 2026-12-23


class Stop(Exception):
  pass


@pytest.fixture
def clock(tmp_path, monkeypatch):
  """A device that booted `up` seconds ago; sudo date moves `wall`."""
  c = SimpleNamespace(wall=float(NOW - 50_000), up=9.0, chip=tmp_path / "chip", store=tmp_path / "carrot" / "store", ntp=tmp_path / "ntp", sets=[])
  c.chip.write_text("900000\n")

  def run(cmd, check):
    assert cmd[:3] == ["sudo", "date", "-s"]
    c.sets.append(int(cmd[3][1:]))
    c.wall = float(cmd[3][1:])

  monkeypatch.setattr(timed, "CLOCK_CHIP", c.chip)
  monkeypatch.setattr(timed, "CLOCK_CHIP_STORE", c.store)
  monkeypatch.setattr(timed, "NTP_SYNCED", c.ntp)
  monkeypatch.setattr(timed.time, "time", lambda: c.wall)
  monkeypatch.setattr(timed.time, "monotonic", lambda: c.up)
  monkeypatch.setattr(timed.subprocess, "run", run)
  return c


def run_main(clock, monkeypatch, steps):
  """One step per loop: (seconds to pass, the car's error against the real time or None, NTP synced)."""
  car = SimpleNamespace(datetime=0)
  real = {"t": float(NOW)}
  todo = iter(steps)

  class SM:
    logMonoTime = {"gpsLocation": 0}

    def __init__(self, services, poll):
      assert poll == "gpsLocation"  # carState must not wake the loop 100 times a second
      self.updated = dict.fromkeys(services, False)

    def __getitem__(self, s):
      return car if s == "carState" else SimpleNamespace(hasFix=False)

    def update(self, timeout):
      step = next(todo, None)
      if step is None:
        raise Stop
      dt, err, ntp = step
      clock.up += dt
      clock.wall += dt
      real["t"] += dt
      clock.chip.write_text(str(int(clock.chip.read_text()) + int(dt)))
      self.updated["carState"] = err is not None
      car.datetime = int((real["t"] + err) * 1000) if err is not None else 0
      if ntp and not clock.ntp.exists():
        clock.wall = real["t"]
        clock.ntp.touch()

  monkeypatch.setattr(timed, "Params", lambda: None)
  monkeypatch.setattr(timed, "migrate_zone_link", lambda: None)
  monkeypatch.setattr(timed, "get_gps_location_service", lambda params: "gpsLocation")
  monkeypatch.setattr(timed, "current_source", lambda params: "app")
  monkeypatch.setattr(timed.messaging, "SubMaster", SM)
  monkeypatch.setattr(timed.messaging, "PubMaster", lambda services: SimpleNamespace(send=lambda *a: None))
  with pytest.raises(Stop):
    timed.main()
  return real["t"]


def test_next_start_without_internet(clock, monkeypatch):
  run_main(clock, monkeypatch, [(1, None, False), (1, None, True), (1, None, True)])
  assert clock.sets == [] and clock.store.exists()

  # Off for eight hours: the device starts at the old time, the chip went on.
  chip = int(clock.chip.read_text())
  clock.ntp.unlink()
  clock.chip.write_text(str(chip + 8 * 3600))
  clock.up = 9.0
  clock.wall += 5
  run_main(clock, monkeypatch, [])
  assert clock.sets == [NOW + 3 + 8 * 3600]


@pytest.mark.parametrize("chip, up", [(20, 9.0), (950_000, 949_990.0), (899_000, 9.0)])
def test_chip_that_lost_power_is_not_used(clock, chip, up):
  timed.save_clock_chip()
  clock.chip.write_text(str(chip))
  clock.up = up
  assert timed.time_from_clock_chip() is None


@pytest.mark.parametrize("stored", [None, "", "12", "a b", "1 2 3"])
def test_no_usable_store(clock, stored):
  if stored is not None:
    clock.store.parent.mkdir()
    clock.store.write_text(stored)
  assert timed.time_from_clock_chip() is None


def test_no_chip(clock):
  clock.chip.unlink()
  timed.save_clock_chip()
  assert not clock.store.exists() and timed.time_from_clock_chip() is None


def test_chip_never_moves_the_clock_back(clock, monkeypatch):
  timed.save_clock_chip()
  clock.wall += 3600
  run_main(clock, monkeypatch, [])
  assert clock.sets == []


def test_chip_set_by_someone_else(clock, monkeypatch):
  timed.save_clock_chip()
  clock.chip.write_text(str(NOW))  # now the real time itself: the difference would count twice
  run_main(clock, monkeypatch, [])
  assert clock.sets == []


def test_car_clock(clock, monkeypatch):
  # The car is 19 s late at first, right afterwards; it is no source for the chip.
  real = run_main(clock, monkeypatch, [(1, None, False), (1, -19, False), (5, -19, False), (5, 0, False), (5, 0, False)])
  assert len(clock.sets) == 2 and abs(clock.wall - real) <= 1
  assert not clock.store.exists()


def test_car_clock_gives_way(clock, monkeypatch):
  real = run_main(clock, monkeypatch, [(1, None, True), (1, 600, True), (1, 600, True)])
  assert clock.sets == [] and clock.wall == real

  # Without anything better it only counts in its first seconds, so a phone can correct a wrong car clock for good.
  clock.ntp.unlink()
  clock.store.unlink()
  clock.wall -= 5000
  clock.sets.clear()
  run_main(clock, monkeypatch, [(1, 600, False), (40, None, False)] + [(1, 6000, False)] * 3)
  assert len(clock.sets) == 1
