import ast
import hashlib
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from openpilot.selfdrive.modeld import internal_model, cheddar_runtime

PARAMS_KEYS = Path(__file__).resolve().parents[3] / 'common/params_keys.h'
MODELD = Path(__file__).resolve().parents[1]


def fake_params(value):
  return SimpleNamespace(get=lambda key: value)


def test_default_param_selects_cd210(monkeypatch, tmp_path):
  match = re.search(r'\{"InternalDrivingModel", \{PERSISTENT, INT, "(-?\d+)"\}\}', PARAMS_KEYS.read_text(encoding='utf-8'))
  assert match is not None and match.group(1) == '0'
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params(int(match.group(1))))
  monkeypatch.setattr(internal_model, 'STATE', tmp_path / 'boot-choice.json')
  assert internal_model.selected() == 'cd210'


def test_param_one_selects_scarab(monkeypatch):
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params(1))
  assert internal_model.selected() == 'scarab'


def test_param_zero_selects_cd210(monkeypatch):
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params(0))
  assert internal_model.selected() == 'cd210'


def test_removed_param_selects_cd210(monkeypatch, tmp_path):
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params(None))
  monkeypatch.setattr(internal_model, 'STATE', tmp_path / 'boot-choice.json')
  monkeypatch.setattr(internal_model, 'boot_id', lambda: 'first')
  assert internal_model.selected() == 'cd210'
  assert internal_model.internal_id() == 'cd210'


def test_unwritable_state_uses_cd210_without_raising(monkeypatch, tmp_path):
  blocker = tmp_path / 'blocker'
  blocker.write_text('not a directory')
  monkeypatch.setattr(internal_model, 'STATE', blocker / 'sub' / 'boot-choice.json')
  monkeypatch.setattr(internal_model, 'boot_id', lambda: 'first')
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params('1'))
  assert internal_model.internal_id() == 'cd210'
  internal_model.internal_failed()


def test_selection_is_frozen_until_boot_changes(monkeypatch, tmp_path):
  boot = ['first']
  value = [1]
  monkeypatch.setattr(internal_model, 'STATE', tmp_path / 'boot-choice.json')
  monkeypatch.setattr(internal_model, 'boot_id', lambda: boot[0])
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params(value[0]))
  assert internal_model.internal_id() == 'scarab'
  value[0] = 0
  assert internal_model.internal_id() == 'scarab'
  boot[0] = 'second'
  assert internal_model.internal_id() == 'cd210'


def test_failure_uses_cd210_for_rest_of_boot(monkeypatch, tmp_path):
  monkeypatch.setattr(internal_model, 'STATE', tmp_path / 'boot-choice.json')
  monkeypatch.setattr(internal_model, 'boot_id', lambda: 'first')
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params(1))
  assert internal_model.internal_id() == 'scarab'
  internal_model.internal_failed()
  assert internal_model.internal_id() == 'cd210'
  assert internal_model.status() == {'selected': 'scarab', 'active': 'cd210', 'failed': True}


def test_load_failure_falls_back_to_cd210_and_removes_stamp(monkeypatch, tmp_path):
  artifact = tmp_path / 'model.pkl'
  stamp = artifact.with_suffix('.stamp')
  stamp.touch()
  monkeypatch.setattr(internal_model, 'STATE', tmp_path / 'boot-choice.json')
  monkeypatch.setattr(internal_model, 'ARTIFACT', artifact)
  monkeypatch.setattr(internal_model, 'boot_id', lambda: 'first')
  monkeypatch.setattr('openpilot.common.params.Params', lambda: fake_params(1))
  assert internal_model.internal_id() == 'scarab'

  def broken(*args):
    raise ValueError('bad checkpoint')
  monkeypatch.setitem(sys.modules, 'openpilot.selfdrive.modeld.cheddar_model',
                      SimpleNamespace(CheddarModelState=broken))
  assert internal_model.load(1928, 1208, lambda *args, **kw: (args, kw), enable_shadow=False) == (
    (1928, 1208, False), {'enable_shadow': False})
  assert not stamp.exists()
  assert internal_model.internal_id() == 'cd210'
  assert internal_model.status()['failed'] is True


def test_is_isolated_internal_unwraps_jetlink_wrapper():
  tree = ast.parse((MODELD / 'modeld.py').read_text(encoding='utf-8'))
  node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'is_isolated_internal')
  namespace = {}
  exec(compile(ast.Module(body=[node], type_ignores=[]), str(MODELD / 'modeld.py'), 'exec'), namespace)
  is_isolated_internal = namespace['is_isolated_internal']
  assert is_isolated_internal(SimpleNamespace(small=SimpleNamespace(isolated_runtime=True))) is True
  assert is_isolated_internal(SimpleNamespace(isolated_runtime=True)) is True
  assert is_isolated_internal(SimpleNamespace(usbgpu=False)) is False


class RecordingParams:
  def __init__(self, internal):
    self.internal = internal
    self.removed = []

  def get(self, key):
    assert key == 'InternalDrivingModel'
    return self.internal

  def remove(self, key):
    self.removed.append(key)


def _freeze_with(monkeypatch, tmp_path, previous, internal):
  params = RecordingParams(internal)
  monkeypatch.setattr(internal_model, 'STATE', tmp_path / 'boot-choice.json')
  monkeypatch.setattr(internal_model, 'boot_id', lambda: 'new-boot')
  monkeypatch.setattr('openpilot.common.params.Params', lambda: params)
  if previous is not None:
    internal_model.atomic_json(internal_model.STATE, {'boot': 'old-boot', 'model': previous, 'failed': False})
  assert internal_model.freeze_boot() == ('scarab' if internal == 1 else 'cd210')
  return params.removed


def test_freeze_boot_model_change_removes_lane_center_blend_map(monkeypatch, tmp_path):
  assert _freeze_with(monkeypatch, tmp_path, 'cd210', 1) == ['LaneCenterBlendMap']


def test_freeze_boot_same_model_keeps_lane_center_blend_map(monkeypatch, tmp_path):
  assert _freeze_with(monkeypatch, tmp_path, 'cd210', 0) == []
  assert _freeze_with(monkeypatch, tmp_path, 'scarab', 1) == []


def test_freeze_boot_absent_state_with_cd210_keeps_lane_center_blend_map(monkeypatch, tmp_path):
  assert _freeze_with(monkeypatch, tmp_path, None, 0) == []


def test_model_bytes_match_pins():
  with (MODELD / 'models/scarab.onnx').open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == cheddar_runtime.MODEL_SHA256
  with (MODELD / 'models/driving_supercombo.onnx').open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
