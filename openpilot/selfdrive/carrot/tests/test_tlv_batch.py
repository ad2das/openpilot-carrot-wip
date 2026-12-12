"""R9 must classify only populated rows without changing any lamp votes."""
from pathlib import Path

import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import backends


def test_batch_graph_is_reproducible_from_fixed_r9():
  onnx = pytest.importorskip("onnx")
  model = onnx.load(backends.BUNDLED_LAMP)
  for value in (model.graph.input[0], model.graph.output[0]):
    dim = value.type.tensor_type.shape.dim[0]
    assert dim.dim_value == 4
    dim.dim_param = "batch"
  final = model.graph.node[-1]
  assert final.op_type == "Reshape"
  shape = next(v for v in model.graph.initializer if v.name == final.input[1])
  assert onnx.numpy_helper.to_array(shape).tolist() == [4, 8]
  shape.CopyFrom(onnx.numpy_helper.from_array(np.array([-1, 8], np.int64), name=shape.name))
  onnx.checker.check_model(model, full_check=True)
  assert model.SerializeToString(deterministic=True) == Path(backends.BUNDLED_LAMP_BATCH).read_bytes()


def test_native_provider_returns_fixed_logits_for_every_active_count():
  pytest.importorskip("onnxruntime")
  fixed = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  active = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  active.warmup()
  rng = np.random.default_rng(131)
  for n in (4, 1, 3, 2, 1):
    x = rng.integers(0, 256, backends.LAMP_INPUT_SHAPE, dtype=np.uint8)
    np.testing.assert_array_equal(active.classify_active(x, n)[:n], fixed.classify(x)[:n])


@pytest.fixture
def provider(monkeypatch):
  calls = []
  errors = {}

  class Session:
    def __init__(self, path):
      self.path = path

    def run(self, outputs, feeds):
      x = feeds["image"]
      n = len(x)
      calls.append((self.path, n))
      if self.path == backends.BUNDLED_LAMP_BATCH and n in errors:
        result = errors[n]
        if isinstance(result, Exception):
          raise result
        return [result]
      return [x[:, 0, 0, :8].astype(np.float32)]

  def init(self, model_path, **kwargs):
    self.model_path = model_path
    self._session = Session(model_path)
    self._input_name = "image"
    self.output_names = ("scores",)

  monkeypatch.setattr(backends.OnnxCpuBackend, "__init__", init)
  return calls, errors


def test_startup_checks_each_size_and_custom_models_stay_fixed(provider):
  calls, _ = provider
  m = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  m.warmup()
  assert calls == [(backends.BUNDLED_LAMP, 4)] + [(backends.BUNDLED_LAMP_BATCH, n) for n in range(1, 5)]
  assert m.variable_batch
  sample = np.zeros(backends.LAMP_INPUT_SHAPE, np.uint8)
  assert m.classify_active(sample, 2).shape == (2, 8)
  custom = backends.OnnxCpuClassifier("other")
  custom.warmup()
  assert not custom.variable_batch
  assert custom.classify_active(sample, 2).shape == (4, 8)
  assert calls[-2:] == [("other", 4)] * 2


@pytest.mark.parametrize("attr", ["BUNDLED_LAMP_SHA256", "BUNDLED_LAMP_BATCH_SHA256"])
def test_unexpected_graph_prevents_session_swap(provider, monkeypatch, attr):
  calls, _ = provider
  monkeypatch.setattr(backends, attr, "0" * 64)
  m = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  m.warmup()
  assert not m.variable_batch
  assert calls == [(backends.BUNDLED_LAMP, 4)]


@pytest.mark.parametrize("failure", [RuntimeError("unsupported"), np.full((3, 8), -1., np.float32), None])
def test_candidate_failure_keeps_original_session(provider, failure):
  calls, errors = provider
  errors[3] = failure
  m = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  session = m._session
  m.warmup()
  assert not m.variable_batch and m._session is session
  m.classify_active(np.zeros(backends.LAMP_INPUT_SHAPE, np.uint8), 1)
  assert calls[-1] == (backends.BUNDLED_LAMP, 4)


@pytest.mark.parametrize("failure", [RuntimeError("bad shape"), np.full((2, 8), np.nan), np.zeros((1, 8)), None])
def test_compact_failure_retries_same_frame_and_disables_future_short_batches(provider, failure):
  calls, errors = provider
  m = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  m.warmup()
  errors[2] = failure
  frame = np.full(backends.LAMP_INPUT_SHAPE, 37, np.uint8)
  assert np.all(m.classify_active(frame, 2) == 37)
  assert not m.variable_batch
  assert m.classify_active(frame, 1).shape == (4, 8)
  assert [n for _, n in calls[-3:]] == [2, 4, 4]
  assert calls[-2:] == [(backends.BUNDLED_LAMP, 4)] * 2


@pytest.mark.parametrize("failure", [RuntimeError("bad graph"), np.full((4, 8), np.inf), np.zeros((3, 8)), None])
def test_runtime_failure_at_four_also_restores_fixed_session(provider, failure):
  calls, errors = provider
  m = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  m.warmup()
  errors[4] = failure
  frame = np.full(backends.LAMP_INPUT_SHAPE, 83, np.uint8)
  assert np.all(m.classify_active(frame, 4) == 83)
  assert not m.variable_batch and m.model_path == backends.BUNDLED_LAMP
  assert calls[-2:] == [(backends.BUNDLED_LAMP_BATCH, 4), (backends.BUNDLED_LAMP, 4)]


def test_unavailable_fixed_file_uses_checked_four_row_retry(provider, monkeypatch):
  calls, errors = provider
  m = backends.OnnxCpuClassifier(backends.BUNDLED_LAMP)
  m.warmup()
  monkeypatch.setattr(backends, "BUNDLED_LAMP_SHA256", "changed")
  errors[2] = None
  frame = np.full(backends.LAMP_INPUT_SHAPE, 64, np.uint8)
  assert np.all(m.classify_active(frame, 2) == 64)
  assert not m.variable_batch
  assert calls[-1] == (backends.BUNDLED_LAMP_BATCH, 4)
  errors[4] = np.full((4, 8), np.nan)
  with pytest.raises(backends.BackendError, match="invalid bundled"):
    m.classify_active(frame, 2)
