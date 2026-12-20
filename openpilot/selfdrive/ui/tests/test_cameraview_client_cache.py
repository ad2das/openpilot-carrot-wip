import enum
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


CAMERAVIEW_PATH = Path(__file__).parents[1] / "onroad" / "cameraview.py"


class FakeVisionStreamType(enum.Enum):
  VISION_STREAM_ROAD = 0
  VISION_STREAM_WIDE_ROAD = 1
  VISION_STREAM_DRIVER = 2


class FakeVisionIpcClient:
  instances = []

  def __init__(self, name, stream_type, conflate=False):
    self.name = name
    self.stream_type = stream_type
    self.conflate = conflate
    self.stride = 16
    self.height = 8
    self.num_buffers = 0
    self.recv_calls = []
    self.connect_calls = []
    FakeVisionIpcClient.instances.append(self)

  def recv(self, timeout_ms=0):
    self.recv_calls.append(timeout_ms)
    return None

  def connect(self, *args, **kwargs):
    self.connect_calls.append((args, kwargs))
    return False

  def is_connected(self):
    return False


@pytest.fixture
def cameraview_module(monkeypatch):
  class FakeTexture:
    id = 0

  class FakeImage:
    def __init__(self, *args, **kwargs):
      pass

  class FakeShader:
    id = 0

  raylib = types.ModuleType("pyray")
  raylib.Texture = FakeTexture
  raylib.Image = FakeImage
  raylib.Color = tuple
  raylib.Rectangle = tuple
  raylib.PixelFormat = SimpleNamespace(
    PIXELFORMAT_UNCOMPRESSED_GRAYSCALE=1,
    PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA=2,
  )
  raylib.load_shader_from_memory = lambda *args, **kwargs: FakeShader()
  raylib.get_shader_location = lambda *args, **kwargs: 0
  raylib.load_texture_from_image = lambda *args, **kwargs: FakeTexture()
  raylib.unload_texture = lambda *args, **kwargs: None
  raylib.unload_shader = lambda *args, **kwargs: None

  class Widget:
    def __init__(self):
      pass

  ui_state = SimpleNamespace(
    onroad=True,
    callbacks=[],
  )
  ui_state.is_onroad = lambda: ui_state.onroad
  ui_state.add_offroad_transition_callback = lambda cb: ui_state.callbacks.append(cb)

  visionipc = types.ModuleType("msgq.visionipc")
  visionipc.VisionIpcClient = FakeVisionIpcClient
  visionipc.VisionStreamType = FakeVisionStreamType
  visionipc.VisionBuf = object

  msgq = types.ModuleType("msgq")
  msgq.__path__ = []
  msgq.visionipc = visionipc

  stubs = {
    "msgq": msgq,
    "msgq.visionipc": visionipc,
    "pyray": raylib,
    "openpilot.common.swaglog": SimpleNamespace(
      cloudlog=SimpleNamespace(debug=lambda *args, **kwargs: None),
    ),
    "openpilot.system.hardware": SimpleNamespace(TICI=False),
    "openpilot.system.ui.lib.application": SimpleNamespace(
      gui_app=SimpleNamespace(width=100, height=100),
    ),
    "openpilot.system.ui.lib.egl": SimpleNamespace(
      init_egl=lambda: False,
      create_egl_image=lambda *args, **kwargs: None,
      destroy_egl_image=lambda *args, **kwargs: None,
      bind_egl_image_to_texture=lambda *args, **kwargs: None,
      EGLImage=object,
    ),
    "openpilot.system.ui.widgets": SimpleNamespace(Widget=Widget),
    "openpilot.selfdrive.ui.ui_state": SimpleNamespace(ui_state=ui_state),
  }
  for name, stub in stubs.items():
    monkeypatch.setitem(sys.modules, name, stub)

  FakeVisionIpcClient.instances = []
  module_name = f"_test_cameraview_client_cache_{id(ui_state)}"
  spec = importlib.util.spec_from_file_location(module_name, CAMERAVIEW_PATH)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, module_name, module)
  spec.loader.exec_module(module)
  return module, ui_state, FakeVisionIpcClient


def test_construction_creates_one_client_per_stream(cameraview_module):
  module, _ui_state, fake_client = cameraview_module
  stream = module.VisionStreamType.VISION_STREAM_ROAD

  view = module.CameraView("camerad", stream)
  streams = list(module.VisionStreamType)

  assert len(fake_client.instances) == len(streams)
  assert set(view._clients) == set(streams)
  assert view.client is view._clients[stream]
  for client in fake_client.instances:
    assert client.name == "camerad"
    assert client.conflate is True
    assert client.stream_type in streams
  view.close()


def test_switches_reuse_cached_clients(cameraview_module):
  module, _ui_state, fake_client = cameraview_module
  road = module.VisionStreamType.VISION_STREAM_ROAD
  wide = module.VisionStreamType.VISION_STREAM_WIDE_ROAD

  view = module.CameraView("camerad", module.VisionStreamType.VISION_STREAM_DRIVER)
  constructed = len(fake_client.instances)

  for i in range(50):
    stream = road if i % 2 == 0 else wide
    view.switch_stream(stream)
    view._complete_switch()
    assert view.client is view._clients[stream]

  assert len(fake_client.instances) == constructed
  view.close()


def test_offroad_transition_drains_without_new_clients(cameraview_module):
  module, ui_state, fake_client = cameraview_module
  road = module.VisionStreamType.VISION_STREAM_ROAD
  wide = module.VisionStreamType.VISION_STREAM_WIDE_ROAD

  view = module.CameraView("camerad", road)
  constructed = len(fake_client.instances)
  view.frame = object()
  view.switch_stream(wide)
  assert view._switching is True

  ui_state.onroad = True
  view._offroad_transition()

  assert len(fake_client.instances) == constructed
  assert view.frame is None
  assert view._switching is False
  assert view._target_client is None
  assert view._target_stream_type is None
  assert view.client is view._clients[road]
  for client in view._clients.values():
    assert client.recv_calls == [0]
  view.close()


def test_close_empties_clients(cameraview_module):
  module, _ui_state, _fake_client = cameraview_module
  view = module.CameraView("camerad", module.VisionStreamType.VISION_STREAM_ROAD)

  view.close()

  assert view._clients == {}
  assert view.client is None
  assert view._target_client is None
