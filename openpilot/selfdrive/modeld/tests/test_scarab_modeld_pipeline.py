import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld import cheddar_runtime, internal_model
from openpilot.selfdrive.modeld.cheddar_model import CheddarModelState
from openpilot.selfdrive.modeld.internal_model_warmup import warm_internal_model

MODELD = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not internal_model.ARTIFACT.is_file(), reason='scarab_tinygrad.pkl not compiled')
def test_scarab_outputs_feed_production_modeld_path():
  with (MODELD / 'models/scarab.onnx').open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == cheddar_runtime.MODEL_SHA256
  from openpilot.cereal import log, messaging
  from openpilot.selfdrive.modeld.fill_model_msg import PublishState, fill_model_msg
  from openpilot.selfdrive.modeld.modeld import LAT_SMOOTH_SECONDS, get_action_from_model, get_lat_smooth_seconds_dynamic

  width, height = 1928, 1208
  model = CheddarModelState(width, height, internal_model.ARTIFACT)
  try:
    frames = {name: SimpleNamespace(data=np.full(model.frame_size, 128, np.uint8)) for name in model.vision_input_names}
    transforms = {name: np.diag([width / 512, height / 256, 1]).astype(np.float32) for name in frames}
    inputs = {'desire_pulse': np.zeros(8, np.float32), 'traffic_convention': np.array([1, 0], np.float32),
              'action_t': np.array([.3, .3], np.float32)}
    warm_internal_model(model, frames)
    out = model.run(frames, transforms, inputs, False)
    assert 'action' in out and 'plan_stds' in out
    assert out['plan'].shape == (1, 33, 15)
    lat_smooth, _, _ = get_lat_smooth_seconds_dynamic(out, LAT_SMOOTH_SECONDS)
    for v_ego in (0.0, 1.0, 10.0, 30.0):
      action = get_action_from_model(out, log.ModelDataV2.Action(), .3, .3, v_ego, lat_smooth, .5)
      assert np.isfinite([action.desiredCurvature, action.desiredAcceleration, action.desiredVelocity]).all()
      assert abs(action.desiredCurvature) < 0.2
      msg = messaging.new_message('modelV2')
      fill_model_msg(msg, out, action, PublishState(), 0, 0, 0, 0.0, 0, 0.0, True)
      assert len(msg.modelV2.position.x) == 33
  finally:
    model.close()
