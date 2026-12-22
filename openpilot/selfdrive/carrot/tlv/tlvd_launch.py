#!/usr/bin/env python3
"""Spawn-safe launcher for tlvd (manager process "tlvd").

Why this module exists: enabling tlvd mid-drive used to fork the running,
multi-threaded manager inside PythonProcess.start(). The forked child could
block while manager threads held locks (Python at-fork handlers), which froze
the manager itself - no managerState, every later process start skipped
(field: route 0000043e segment 8, reproduced twice). process_config starts
this launcher with spawn=True instead: a fresh interpreter (fork+exec inside
_posixsubprocess, no Python at-fork handlers, no inherited manager state).

Module level MUST stay stdlib-only: no numpy, no openpilot.selfdrive.carrot.tlv
imports, no os.environ writes. The manager preimports every process module
(process.py:181-187, manager.py:194-195) and anything imported here would leak
into the manager and every process it starts later.

main() order is load-bearing: env -> DSP listener -> CPU policy -> OOM score ->
import tlvd -> tlvd.main(). The listener must not inherit SCHED_IDLE or the OOM
score. tlvd pulls numpy (through backends) and must find both the thread
caps and DEV=CPU already in the environment.
"""
from __future__ import annotations

import os

# Thread caps + CPU device, before anything imports numpy/OpenBLAS/MKL or
# tinygrad (tlvd's import chain). Same values the old tlvd module-level block
# set (tlvd.py W99); DEV=CPU overrides any inherited QCOM/CUDA value so
# tinygrad's Device.DEFAULT probe (tinygrad_repo/tinygrad/device.py:14,45-51)
# cannot open the QCOM GPU next to modeld.
TLVD_ENV = {
  "OMP_NUM_THREADS": "1",
  "OPENBLAS_NUM_THREADS": "1",
  "MKL_NUM_THREADS": "1",
  "NUMEXPR_NUM_THREADS": "1",
  "VECLIB_MAXIMUM_THREADS": "1",
  "DEV": "CPU",
}

# launch_env.sh exports QCOM_PRIORITY=12 for modeld; tlvd inherits it and the
# backend GPU guard (backends.gpu_env_reason) then refuses to start (field:
# route 00000441, 5 crash-loop starts). tlvd never uses a GPU, so drop every
# inherited GPU-routing variable before tlvd imports anything.
SCRUB_ENV_PREFIXES = ("QCOM", "CUDA", "OPENCL", "ROCM", "VULKAN", "GPU_", "TINYGPU")
SCRUB_ENV_KEYS = ("GPU", "CL", "TINY_GPU")

# Persistent tinygrad kernel cache (field route 00000443: the first start
# compiled the detector for ~160 s of CPU; the cache under /data/media/0 lets
# later starts reuse the compiled kernels). Set conditionally in
# set_process_env: only on TICI, only when CACHEDB is not already set, only
# when the directory can be created.
TLVD_CACHE_DIR = "/data/media/0/carrot_tlv_cache"
TLVD_CACHE_DB = TLVD_CACHE_DIR + "/tinygrad_cache.db"


def scrub_gpu_env(environ=None) -> list[str]:
  """Delete inherited GPU-routing keys; returns the removed key names."""
  env = os.environ if environ is None else environ
  removed: list[str] = []
  for key in list(env.keys()):
    upper = str(key).upper()
    if upper in SCRUB_ENV_KEYS or any(upper.startswith(p) for p in SCRUB_ENV_PREFIXES):
      removed.append(key)
      del env[key]
  return sorted(removed)


def set_process_env() -> None:
  """Thread caps + DEV=CPU for the tlvd child, before numpy/tinygrad load."""
  scrubbed = scrub_gpu_env()
  if scrubbed:
    print(f"tlvd_launch: scrubbed env {scrubbed}", flush=True)
  for key, value in TLVD_ENV.items():
    os.environ[key] = value
  if "CACHEDB" not in os.environ and os.path.isdir("/data/media/0"):
    try:
      os.makedirs(TLVD_CACHE_DIR, exist_ok=True)
      os.environ["CACHEDB"] = TLVD_CACHE_DB
    except OSError:
      pass  # leave CACHEDB unset; tinygrad falls back to its default cache


def apply_cpu_policy() -> list[str]:
  """Cores 1-3 + SCHED_IDLE + nice19 on POSIX; silently skipped on Windows.

  Duplicated from tlvd.apply_cpu_policy: tlvd must not be imported before the
  policy is applied (its import chain is what the policy is meant to cover).
  tlvd.main() re-applies it idempotently for direct runs.
  """
  applied: list[str] = []
  try:
    os.sched_setaffinity(0, {1, 2, 3})
    applied.append("affinity=1,2,3")
  except (AttributeError, OSError, ValueError):
    pass
  try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    applied.append("sched=SCHED_IDLE")
  except (AttributeError, OSError, ValueError):
    pass
  try:
    os.nice(19)
    applied.append("nice=19")
  except (AttributeError, OSError, ValueError):
    pass
  return applied


def write_oom_score_adj(value: int = 1000, path: str = "/proc/self/oom_score_adj") -> bool:
  """Ask the kernel to OOM-kill tlvd before anything else. Best effort.

  Stdlib-only mirror of resources.write_oom_score_adj (resources.py:47-54,
  checked: resources.py:15-20 imports only os/time/collections/dataclasses, so
  it would be import-safe too - duplicated anyway to keep the launcher free of
  openpilot imports until step (d)).
  """
  try:
    with open(path, "w") as f:
      f.write(str(int(value)))
    return True
  except OSError:
    return False


def start_cdsp_listener() -> bool:
  """AGNOS 20.8 has no cdsprpcd; the DSP detector does not start without one."""
  from openpilot.selfdrive.carrot.tlv import cdsp_listener
  return cdsp_listener.start()


def _load_tlvd():
  """Import tlvd only AFTER the env/policy/OOM steps above (numpy, tinygrad)."""
  from openpilot.selfdrive.carrot.tlv import tlvd
  return tlvd


def main() -> None:
  set_process_env()
  start_cdsp_listener()
  print(f"tlvd_launch: cpu-policy={apply_cpu_policy()}", flush=True)
  if not write_oom_score_adj(1000):
    print("tlvd_launch: oom_score_adj not writable (non-Linux or missing /proc)", flush=True)
  _load_tlvd().main()


if __name__ == "__main__":
  main()
