#!/usr/bin/env python3
"""Stand-in for Qualcomm's cdsprpcd, which AGNOS 20.8 no longer ships.

While the compute DSP starts and runs a user process, its guest OS sends
requests to a process attached to it. On AGNOS 19.8 that was cdsprpcd, running
from boot. Without one the SNPE server slept for 20 s waiting for the DSP and
tlvd fell back to the CPU detector (1.5 Hz instead of 9).

cdsprpcd is a loop around one library call. This is the same loop around the
64-bit library of the 19.8 image. Like cdsprpcd, one instance serves the whole
boot: it holds LOCK_PATH, outlives tlvd, and a second instance exits at once.
The call runs in a child process, so a crash in the library is retried too.

Stdlib only: tlvd_launch starts it before the CPU policy, because cdsprpcd ran
at normal priority.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time

DRIVER = "/dev/adsprpc-smd"
OS_DAEMON = "/usr/bin/cdsprpcd"
LIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
  os.path.dirname(os.path.abspath(__file__)))))), "third_party", "snpe_tlv", "larch64")
LOCK_PATH = "/dev/shm/carrot_cdsp_listener.lock"
LOG_PATH = "/dev/shm/carrot_cdsp_listener.log"
LOG_MAX_BYTES = 1 << 20
RETRY_MIN_S = 0.2
RETRY_MAX_S = 30.0
HEALTHY_S = 10.0   # a call that lasted this long had attached: retry quickly again


def _lock() -> int | None:
  """The locked file descriptor, or None while another instance holds it."""
  import fcntl
  fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o600)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    os.close(fd)
    return None
  return fd


def start() -> bool:
  """Start the listener when the OS has the DSP driver but not cdsprpcd."""
  if not os.path.exists(DRIVER) or os.path.exists(OS_DAEMON):
    return False
  try:
    subprocess.Popen([sys.executable, "-I", "-S", os.path.abspath(__file__)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
  except OSError as exc:
    print(f"cdsp_listener: not started ({exc})", flush=True)
    return False
  return True


def waits(pid: int) -> str:
  """Where each thread of a process sleeps in the kernel, for the drive log."""
  names = []
  try:
    for tid in sorted(os.listdir(f"/proc/{pid}/task"), key=int):
      with open(f"/proc/{pid}/task/{tid}/wchan", encoding="utf-8", errors="replace") as f:
        names.append(f.read().strip() or "0")
  except (OSError, ValueError):
    pass   # the process, or one of its threads, is gone
  return ",".join(names) or "gone"


def status() -> str:
  """For the drive log: who serves the DSP, where it waits, and its last words."""
  if os.path.exists(OS_DAEMON):
    return "cdsprpcd:os"
  try:
    fd = _lock()
    if fd is not None:
      os.close(fd)
      state = "missing"
    else:
      with open(LOCK_PATH, encoding="utf-8") as f:
        state = waits(int(f.read() or 0))
  except (ImportError, OSError, ValueError) as exc:
    state = type(exc).__name__
  try:
    with open(LOG_PATH, encoding="utf-8", errors="replace") as f:
      log = short_log(f.read())[-200:]
  except OSError:
    log = ""
  return f"cdsprpcd:{state} {log}".strip()


def short_log(text: str) -> str:
  """One line, without the long source paths the Qualcomm libraries print."""
  return " ".join(re.sub(r"/local/mnt/\S*/", "", text).split())


def _use_default_oom_score() -> None:
  """The app runs at -500 on AGNOS 20.8, out of reach of the low memory killer.
  That protection is for the driving processes; cdsprpcd had the default 0."""
  try:
    with open("/proc/self/oom_score_adj", "w", encoding="utf-8") as f:
      f.write("0")
  except OSError:
    pass


def _capture_output() -> None:
  """stdout and stderr into a fresh log that cannot grow past LOG_MAX_BYTES
  (Python ignores SIGXFSZ, so a write beyond the limit fails with EFBIG)."""
  import resource
  resource.setrlimit(resource.RLIMIT_FSIZE, (LOG_MAX_BYTES, LOG_MAX_BYTES))
  fd = os.open(LOG_PATH, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_APPEND, 0o600)
  os.dup2(fd, 1)
  os.dup2(fd, 2)
  os.close(fd)


def _report(text: str) -> None:
  """One line into the log. A full log starts over, and never ends the loop."""
  try:
    if os.fstat(1).st_size > LOG_MAX_BYTES // 2:
      os.ftruncate(1, 0)
    os.write(1, f"cdsp_listener: {text}\n".encode())
  except OSError:
    pass


def _listen() -> int:
  """Blocks while the DSP is served; returns only on an error."""
  import ctypes
  ctypes.CDLL(os.path.join(LIB_DIR, "libcdsprpc.so"), mode=ctypes.RTLD_GLOBAL)
  listener = ctypes.CDLL(os.path.join(LIB_DIR, "libcdsp_default_listener.so"))
  return int(listener.adsp_default_listener_start(0, None))


def _serve_in_child(lock_fd: int) -> str:
  """One attempt in a new process, as the library keeps state from a failed one."""
  pid = os.fork()
  if pid == 0:
    code = 1
    try:
      _report(f"returned {_listen()}")
      code = 0
    except (OSError, AttributeError) as exc:
      _report(repr(exc))
    finally:
      os._exit(code)
  os.ftruncate(lock_fd, 0)
  os.pwrite(lock_fd, str(pid).encode(), 0)   # for status()
  return f"exit {os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])}"


def main() -> None:
  lock_fd = _lock()   # stays open, and locked, until this process and its child end
  if lock_fd is None:
    return
  _use_default_oom_score()
  _capture_output()
  delay = RETRY_MIN_S
  while True:
    started = time.monotonic()
    result = _serve_in_child(lock_fd)
    if time.monotonic() - started > HEALTHY_S:
      delay = RETRY_MIN_S
    _report(f"{result}, again in {delay:.1f} s")
    time.sleep(delay)
    delay = min(delay * 2, RETRY_MAX_S)


if __name__ == "__main__":
  main()
