#!/usr/bin/env python3
import os
import time
import ctypes
import select
import threading

import openpilot.cereal.messaging as messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.utils import sudo_write
from openpilot.common.realtime import config_realtime_process, Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.common.gpio import gpiochip_get_ro_value_fd, gpioevent_data

from openpilot.system.sensord.sensors.i2c_sensor import Sensor
from openpilot.system.sensord.sensors.lsm6ds3_accel import LSM6DS3_Accel
from openpilot.system.sensord.sensors.lsm6ds3_gyro import LSM6DS3_Gyro
from openpilot.system.sensord.sensors.lsm6ds3_temp import LSM6DS3_Temp

I2C_BUS_IMU = 1

# On a fast cold boot the IMU data-ready GPIO request can fail before the OS has finished setting it up
# (route 516, 11-30: the interrupt thread died at start and the IMU never published). Retry instead.
IRQ_RETRY_S = 0.5      # s, wait after a failed attempt grows by this per attempt
IRQ_RETRY_MAX_S = 2.0  # s, cap of the wait between attempts
IRQ_LOG_EVERY = 30     # attempts, a repeated identical failure is summarized once per this many (~60 s at the cap)
IRQ_HEALTHY_S = 10.0   # s, a loop that ran this long before failing restarts the backoff and the log dedupe

def _open_imu_irq() -> int:
  # Requesting both edges as the data ready pulse from the lsm6ds sensor is
  # very short (75us) and is mostly detected as falling edge instead of rising.
  # So if it is detected as rising the following falling edge is skipped.
  fd = gpiochip_get_ro_value_fd("sensord", 0, 84)
  try:
    # Configure IRQ affinity
    irq_path = "/proc/irq/336/smp_affinity_list"
    if not os.path.exists(irq_path):
      irq_path = "/proc/irq/335/smp_affinity_list"
    if os.path.exists(irq_path):
      sudo_write('1\n', irq_path)
  except Exception:
    os.close(fd)
    raise
  return fd


def _interrupt_events(fd: int, sensors: list[tuple[Sensor, str, bool]], pm, event) -> None:
  offset = time.time_ns() - time.monotonic_ns()

  poller = select.poll()
  poller.register(fd, select.POLLIN | select.POLLPRI)
  while not event.is_set():
    events = poller.poll(100)
    if not events:
      cloudlog.error("poll timed out")
      continue
    if not (events[0][1] & (select.POLLIN | select.POLLPRI)):
      cloudlog.error("no poll events set")
      continue

    dat = os.read(fd, ctypes.sizeof(gpioevent_data)*16)
    evd = gpioevent_data.from_buffer_copy(dat)

    cur_offset = time.time_ns() - time.monotonic_ns()
    if abs(cur_offset - offset) > 10 * 1e6:  # ms
      cloudlog.warning(f"time jumped: {cur_offset} {offset}")
      offset = cur_offset
      continue

    ts = evd.timestamp - cur_offset
    for sensor, service, interrupt in sensors:
      if interrupt:
        try:
          evt = sensor.get_event(ts)
          if not sensor.is_data_valid():
            continue
          msg = messaging.new_message(service, valid=True)
          setattr(msg, service, evt)
          pm.send(service, msg)
        except Sensor.DataNotReady:
          pass
        except Exception:
          cloudlog.exception(f"Error processing {service}")


def interrupt_loop(sensors: list[tuple[Sensor, str, bool]], event) -> None:
  cloudlog.bind(daemon="sensord")
  pm = messaging.PubMaster([service for sensor, service, interrupt in sensors if interrupt])

  # NOTE: the gyro and accelerometer share an IRQ due to the comma three
  # routing only one GPIO from the LSM to the SOC, but comma 3X and four
  # have two. if we want better timestamps in the future, we can use both.

  attempt = 0
  last_err = None
  while not event.is_set():
    fd = None
    t_open = None
    try:
      fd = _open_imu_irq()
      t_open = time.monotonic()
      if attempt:
        cloudlog.warning(f"sensord: IMU interrupt ready after {attempt} failed attempts")
      _interrupt_events(fd, sensors, pm, event)
      return
    except Exception as e:
      if t_open is not None and time.monotonic() - t_open >= IRQ_HEALTHY_S:
        attempt = 0
        last_err = None
      attempt += 1
      err = f"{type(e).__name__}: {e}"
      if err != last_err:
        cloudlog.exception(f"sensord: IMU interrupt setup/loop failed (attempt {attempt}), retrying")
        last_err = err
      elif attempt % IRQ_LOG_EVERY == 0:
        cloudlog.error(f"sensord: IMU interrupt still failing (attempt {attempt}): {err}")
    finally:
      if fd is not None:
        os.close(fd)
    event.wait(min(IRQ_RETRY_S * attempt, IRQ_RETRY_MAX_S))


def polling_loop(sensor: Sensor, service: str, event: threading.Event) -> None:
  pm = messaging.PubMaster([service])
  rk = Ratekeeper(SERVICE_LIST[service].frequency, print_delay_threshold=None)
  while not event.is_set():
    try:
      evt = sensor.get_event()
      if not sensor.is_data_valid():
        continue
      msg = messaging.new_message(service, valid=True)
      setattr(msg, service, evt)
      pm.send(service, msg)
    except Exception:
      cloudlog.exception(f"Error in {service} polling loop")
    rk.keep_time()

def main() -> None:
  config_realtime_process([1, ], 1)

  sensors_cfg = [
    (LSM6DS3_Accel(I2C_BUS_IMU), "accelerometer", True),
    (LSM6DS3_Gyro(I2C_BUS_IMU), "gyroscope", True),
    (LSM6DS3_Temp(I2C_BUS_IMU), "temperatureSensor", False),
  ]

  # Reset sensors
  for sensor, _, _ in sensors_cfg:
    try:
      sensor.reset()
    except Exception:
      cloudlog.exception(f"Error initializing {sensor} sensor")

  # Initialize sensors
  exit_event = threading.Event()
  threads = [
    threading.Thread(target=interrupt_loop, args=(sensors_cfg, exit_event), daemon=True)
  ]
  for sensor, service, interrupt in sensors_cfg:
    try:
      sensor.init()
      if not interrupt:
        # Start polling thread for sensors without interrupts
        threads.append(threading.Thread(
          target=polling_loop,
          args=(sensor, service, exit_event),
          daemon=True
        ))
    except Exception:
      cloudlog.exception(f"Error initializing {service} sensor")

  try:
    for t in threads:
      t.start()
    while any(t.is_alive() for t in threads):
      time.sleep(1)
  except KeyboardInterrupt:
    pass
  finally:
    exit_event.set()
    for t in threads:
      if t.is_alive():
        t.join()

    for sensor, _, _ in sensors_cfg:
      try:
        sensor.shutdown()
      except Exception:
        cloudlog.exception("Error shutting down sensor")

if __name__ == "__main__":
  main()
