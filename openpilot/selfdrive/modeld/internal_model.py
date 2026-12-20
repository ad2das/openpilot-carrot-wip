"""Prepare optional Scarab once at startup. CD210 stays available independently."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

from openpilot.selfdrive.modeld import cheddar_runtime as runtime

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / 'models/scarab_tinygrad.pkl'
STATE = Path(os.environ.get('CARROT_INTERNAL_MODEL_DIR', '/data/params/carrot_internal_model')) / 'boot-choice.json'


def boot_id():
  try:
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
  except OSError:
    return 'desktop'


def read_json(path):
  try:
    value = json.loads(path.read_text(encoding='utf-8'))
    return value if isinstance(value, dict) else {}
  except (OSError, ValueError):
    return {}


def atomic_json(path, value):
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, name = tempfile.mkstemp(prefix='.selection-', dir=path.parent)
  try:
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
      json.dump(value, f, indent=2)
      f.write('\n')
      f.flush()
      os.fsync(f.fileno())
    os.replace(name, path)
  finally:
    if os.path.exists(name):
      os.unlink(name)


def selected():
  try:
    from openpilot.common.params import Params
    value = Params().get("InternalDrivingModel")
  except Exception:
    traceback.print_exc()
    return 'cd210'
  if value is None or value in (b'', ''):
    return 'cd210'  # unset: launch runs before manager_init writes the "0" default
  try:
    return 'scarab' if int(value) == 1 else 'cd210'
  except (TypeError, ValueError):
    return 'cd210'


def freeze_boot():
  try:
    value = read_json(STATE)
    if value.get('boot') == boot_id() and value.get('model') in ('scarab', 'cd210'):
      return value['model']
    model = selected()
    previous = value.get('model', 'cd210')
    if previous != model:
      try:
        from openpilot.common.params import Params
        Params().remove("LaneCenterBlendMap")
      except Exception:
        traceback.print_exc()
    atomic_json(STATE, {'boot': boot_id(), 'model': model, 'failed': False})
    return model
  except Exception:
    traceback.print_exc()
    return 'cd210'  # per-boot choice cannot be stored: use the model that needs no state


def internal_id():
  return freeze_boot()


def internal_failed():
  try:
    value = read_json(STATE)
    if value.get('boot') == boot_id() and value.get('model') == 'scarab':
      atomic_json(STATE, {**value, 'model': 'cd210', 'failed': True})
  except Exception:
    traceback.print_exc()


def status():
  value = read_json(STATE)
  return {'selected': selected(), 'active': internal_id(),
          'failed': value.get('boot') == boot_id() and value.get('failed') is True}


def prepare():
  if internal_id() != 'scarab':
    return
  from openpilot.selfdrive.modeld.helpers import get_tg_input_devices
  device = get_tg_input_devices('openpilot.selfdrive.modeld.modeld', False)['WARP_DEV']
  if device == 'CPU' and sys.platform != 'darwin':
    device = 'CPU:LLVM'
  identity = hashlib.sha256(device.encode())
  for source in (Path(__file__), Path(runtime.__file__), ROOT / 'precompiled_artifact.py',
                 ROOT.parents[1] / 'system/camerad/cameras/nv12_info.py'):
    identity.update(source.read_bytes())
  runtime.ensure_runtime(ARTIFACT.parent / '.cheddar-runtime')
  marker = ARTIFACT.with_suffix('.stamp')
  if ARTIFACT.is_file() and marker.is_file() and marker.read_text() == identity.hexdigest():
    return
  env = os.environ | {'DEV': device, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
  if device == 'QCOM':
    env.update(IMAGE='1', FLOAT16='1', NOLOCALS='1', JIT_BATCH_SIZE='0', OPENPILOT_HACKS='1')
  spinner = None
  try:
    try:
      from openpilot.common.spinner import Spinner
      spinner = Spinner()
      spinner.update("Preparing Scarab driving model\nThis can take up to 10 minutes")
    except Exception:
      traceback.print_exc()
      if spinner is not None:
        try:
          spinner.close()
        except Exception:
          traceback.print_exc()
      spinner = None
    with tempfile.TemporaryDirectory(dir=ARTIFACT.parent, prefix='.scarab-') as directory:
      output = Path(directory) / ARTIFACT.name
      subprocess.run([sys.executable, runtime.__file__, '--onnx', str(ROOT / 'models/scarab.onnx'),
                      '--output', str(output), '--camera-resolutions', '1928x1208', '1344x760'],
                     env=env, check=True, timeout=600)
      output.replace(ARTIFACT)
      marker.write_text(identity.hexdigest())
  finally:
    if spinner is not None:
      try:
        spinner.close()
      except Exception:
        traceback.print_exc()


def load(width, height, default, *, enable_shadow):
  if internal_id() == 'scarab':
    try:
      from openpilot.selfdrive.modeld.cheddar_model import CheddarModelState
      return CheddarModelState(width, height, ARTIFACT)
    except Exception:
      traceback.print_exc()
      internal_failed()
      try:
        ARTIFACT.with_suffix('.stamp').unlink(missing_ok=True)
      except OSError:
        traceback.print_exc()
  return default(width, height, False, enable_shadow=enable_shadow)


if __name__ == '__main__':
  try:
    prepare()
  except Exception:
    traceback.print_exc()
    internal_failed()
