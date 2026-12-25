import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, mock_open

import pytest

from openpilot.common.basedir import BASEDIR


TICI_DIR = Path(BASEDIR) / "openpilot/system/hardware/tici"


def _load_manifest(name: str) -> list[dict]:
  return json.loads((TICI_DIR / name).read_text(encoding="utf-8"))


def test_device_manifests_use_matching_carrot_bluetooth_images() -> None:
  c3 = {partition["name"]: partition for partition in _load_manifest("agnos-tici.json")}
  c4 = {partition["name"]: partition for partition in _load_manifest("agnos.json")}

  assert c3["boot"]["hash_raw"] == "9d1c81ef890edf349e0919260a850ab5d1f95162fbd4b262cfcd52d92c0ac0b8"
  assert c4["boot"]["hash_raw"] == "32a77ca06097efbec6f257c54be7bc3a3085de9e339571bec1eb561d57df66e4"
  assert c3["boot"] != c4["boot"]
  assert c3["system"] != c4["system"]
  assert c4["system"]["hash_raw"] == "39d2657fed4594647b1a13dfbb65af9f57cd7c6a77065e901211ea34144e334f"
  assert c3["system"]["hash_raw"] == "375c5d22335770ac08750660bb5b29a3331c550d6a9875b35f36b88af792ea44"
  assert "agnos-19.8-carrot-bt1" in c3["boot"]["url"]
  assert "agnos-20.8-carrot-bt1" in c4["boot"]["url"]
  assert "agnos-20.8-carrot-bt1" in c4["system"]["url"]
  assert "alt" not in c4["system"]
  assert "agnos-19.8-carrot-bt1" in c3["system"]["url"]
  assert "alt" not in c3["system"]


def test_c3_manifest_preserves_proven_legacy_firmware() -> None:
  c3 = {partition["name"]: partition for partition in _load_manifest("agnos-tici.json")}
  expected_hashes = {
    "xbl": "6710967ca9701f205d7ab19c3a9b0dd2f547e65b3d96048b7c2b03755aafa0f1",
    "xbl_config": "63922cfbfdf4ab87986c4ba8f3a4df5bf28414b3f71a29ec5947336722215535",
    "abl": "32a2174b5f764e95dfc54cf358ba01752943b1b3b90e626149c3da7d5f1830b6",
    "aop": "21370172e590bd4ea907a558bcd6df20dc7a6c7d38b8e62fdde18f4a512ba9e9",
    "devcfg": "d7d7e52963bbedbbf8a7e66847579ca106a0a729ce2cf60f4b8d8ea4b535d620",
  }

  assert {name: c3[name]["hash_raw"] for name in expected_hashes} == expected_hashes


def test_c3_and_clone_select_the_c3_manifest() -> None:
  launcher = (Path(BASEDIR) / "launch_chffrplus.sh").read_text(encoding="utf-8")
  updater = (Path(BASEDIR) / "openpilot/system/updated/updated.py").read_text(encoding="utf-8")

  assert 'if [ "$MODEL" = "c3" ] || [ "$MODEL" = "tici" ]; then' in launcher
  assert 'if model in ("c3", "tici"):' in updater
  assert "agnos-tici.json" in launcher
  assert "agnos-tici.json" in updater


def test_launch_declares_both_agnos_versions() -> None:
  launch_env = (Path(BASEDIR) / "launch_env.sh").read_text(encoding="utf-8")
  assert 'export AGNOS_VERSION="19.8-carrot-bt1"' in launch_env
  assert 'export AGNOS_VERSION="20.8-carrot-bt1"' in launch_env


def test_ci_builds_the_artifact_for_the_agnos_the_devices_run(tmp_path) -> None:
  # A device refuses an artifact of another AGNOS version and compiles everything itself, so the build must take the
  # image and the version from where the device takes them.
  yaml = pytest.importorskip("yaml")
  text = (Path(BASEDIR) / ".github/workflows/carrot-wip-build-artifacts.yaml").read_text(encoding="utf-8")
  assert "-carrot-bt" not in text
  steps = yaml.safe_load(text)["jobs"]["build-artifacts"]["steps"]
  bash = shutil.which("bash")
  if bash is None or os.name == "nt":
    pytest.skip("needs a POSIX shell")
  script = next(step["run"] for step in steps if step["name"] == "Read the device's AGNOS image and version")
  subprocess.run([bash, "-c", script], cwd=BASEDIR, env={**os.environ, "GITHUB_ENV": str(tmp_path / "env")}, check=True)
  values = dict(line.split("=", 1) for line in (tmp_path / "env").read_text(encoding="utf-8").splitlines())
  system = next(partition for partition in _load_manifest("agnos.json") if partition["name"] == "system")
  assert values["AGNOS_IMAGE_URL"] == system["url"]
  assert values["AGNOS_IMAGE_SHA256"] == system["compressed_hash"]
  assert f"agnos-{values['AGNOS_VERSION']}/" in system["url"]


@pytest.mark.parametrize(("model", "expected"), [
  ("comma tici", "19.8-carrot-bt1"), ("C3", "19.8-carrot-bt1"),
  ("comma tizi", "20.8-carrot-bt1"), ("C3X", "20.8-carrot-bt1"),
  ("comma mici", "20.8-carrot-bt1"), ("C4", "20.8-carrot-bt1"),
  ("other", "current"), ("", "current"), (None, "current"),
])
def test_agnos_version_per_device(tmp_path, model, expected):
  bash = shutil.which("bash")
  if bash is None:
    pytest.skip("bash is unavailable")
  if model is not None:
    (tmp_path / "model").write_bytes(model.encode() + b"\x00")
  (tmp_path / "AGNOS").touch()
  (tmp_path / "VERSION").write_bytes(b"current\n")
  source = (Path(BASEDIR) / "launch_env.sh").read_text(encoding="utf-8")
  source = source.replace("/sys/firmware/devicetree/base/model", "./model").replace("/VERSION", "./VERSION").replace("/AGNOS", "./AGNOS")
  result = subprocess.check_output([bash, "-c", "unset AGNOS_VERSION\n" + source + '\necho -n "$AGNOS_VERSION"'], cwd=tmp_path)
  assert result.decode() == expected


@pytest.mark.parametrize(("model", "expected"), [
  ("comma tici", "agnos-tici.json"), ("C3", "agnos-tici.json"), ("comma tizi", "agnos.json"), ("C3X", "agnos.json"),
  ("comma mici", "agnos.json"), ("C4", "agnos.json"), ("other", None), ("", None), (None, None),
])
def test_agnos_background_manifest(model, expected, monkeypatch):
  source = (Path(BASEDIR) / "openpilot/system/updated/updated.py").read_text(encoding="utf-8")
  method = next(f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == "handle_agnos_update")
  flash = Mock()
  get_slot = Mock(return_value=1)
  fake = SimpleNamespace(flash_agnos_update=flash, get_target_slot_number=get_slot)
  monkeypatch.setitem(sys.modules, "openpilot.system.hardware.tici.agnos", fake)
  namespace = {
    "HARDWARE": SimpleNamespace(get_os_version=lambda: "prior"), "run": Mock(return_value="target"), "OVERLAY_MERGED": BASEDIR,
    "cloudlog": Mock(), "os": os, "set_consistent_flag": Mock(), "set_offroad_alert": Mock(),
    "open": mock_open(read_data=model + "\x00") if model is not None else Mock(side_effect=OSError),
  }
  exec(compile(ast.Module(body=[method], type_ignores=[]), __file__, "exec"), namespace)
  if expected:
    namespace["handle_agnos_update"]()
    flash.assert_called_once_with(os.path.join(BASEDIR, "openpilot/system/hardware/tici/" + expected), 1, namespace["cloudlog"])
  else:
    with pytest.raises(RuntimeError):
      namespace["handle_agnos_update"]()
    get_slot.assert_not_called()
    flash.assert_not_called()


def test_offline_raylib_matches_lock():
  wheel = Path(BASEDIR) / "third_party/wheels/comma_deps_raylib-6.0.0.1.post103-py3-none-manylinux_2_28_aarch64.whl"
  digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
  assert "sha256:" + digest in (Path(BASEDIR) / "uv.lock").read_text(encoding="utf-8")
  assert "comma-deps-raylib==6.0.0.1.post103" in (Path(BASEDIR) / "launch_chffrplus.sh").read_text(encoding="utf-8")


@pytest.mark.parametrize(("os_version", "raylib_version", "installs"), [
  ("20.8-carrot-bt1", "6.0.0.1.post105", True),   # field 12-22: pydeps kept from 19.8, raylib from the new OS
  ("20.8-carrot-bt1", None, True),
  ("20.8-carrot-bt1", "6.0.0.1.post103", False),
  ("19.8-carrot-bt1", "6.0.0.1.post105", False),
])
def test_bundled_raylib_is_installed_when_every_other_dependency_is_present(tmp_path, os_version, raylib_version, installs):
  bash = shutil.which("bash")
  if bash is None:
    pytest.skip("bash is unavailable")
  pydeps = tmp_path / "pydeps"
  modules = ("serial msgpack aiohttp aiortc av pylibsrtp psutil crcmod jsonrpc qrcode brotli usb eigen libjpeg json11 catch2 shapely raylib").split()
  stubs = dict.fromkeys(modules, "")
  stubs |= {
    "cv2": "class dnn: readNetFromONNX = None\n__version__ = '4.13.0'\n", "onnxruntime": "__version__ = '1.31.0'\n",
    "acados": "", "acados/acados_template": "AcadosOcpSolver = None\n", "casadi": "SX = None\n",
  }
  for name, body in stubs.items():
    (pydeps / name).mkdir(parents=True, exist_ok=True)
    (pydeps / name / "__init__.py").write_text(body, encoding="utf-8")
  if raylib_version is not None:
    info = pydeps / f"comma_deps_raylib-{raylib_version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: comma-deps-raylib\nVersion: {raylib_version}\n", encoding="utf-8")
  (tmp_path / "AGNOS").touch()
  (tmp_path / "VERSION").write_bytes(os_version.encode() + b"\n")

  source = (Path(BASEDIR) / "launch_chffrplus.sh").read_text(encoding="utf-8")
  body = source[source.index("function bootstrap_runtime_dependencies {"):source.index("function show_agnos_update_failure {")]
  body = body.replace("/VERSION", "./VERSION").replace("/AGNOS", "./AGNOS")
  # -S keeps the raylib of the test environment out of sight, like a device without the wheel.
  script = f"""
DIR=.
python3() {{ PYTHONPATH={pydeps.as_posix()!r} {Path(sys.executable).as_posix()!r} -S "$@"; }}
ensure_python_package() {{ echo "ENSURE:$2"; }}
{body}
bootstrap_runtime_dependencies
"""
  out = subprocess.run([bash, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=True).stdout
  assert ("ENSURE:comma-deps-raylib==6.0.0.1.post103" in out) == installs
  assert ("already installed" in out) != installs


@pytest.mark.parametrize("shared", [True, False])
def test_logger_uses_selected_ffmpeg_libraries(shared):
  # AGNOS 20.8 ships shared FFmpeg without a standalone x264 development library.
  ffmpeg = ["avformat", "avcodec", "swresample", "avutil"]
  static_libs = ["x264", "va", "va-drm", "drm"]
  env = Mock()
  namespace = {
    "arch": "larch64", "env": env, "common": "common", "messaging": "messaging", "visionipc": "visionipc",
    "ffmpeg_libs": ffmpeg if shared else ffmpeg + static_libs, "Import": Mock(), "GetOption": Mock(return_value=False),
  }
  script = Path(BASEDIR) / "openpilot/system/loggerd/SConscript"
  exec(compile(script.read_bytes(), str(script), "exec"), namespace)
  assert {c.args[0] for c in env.Program.call_args_list} == {"loggerd", "encoderd", "bootlog.cc"}
  for call in env.Program.call_args_list:
    libs = call.kwargs["LIBS"]
    assert all(lib in libs for lib in ffmpeg)
    assert all(libs.count(lib) == (0 if shared else 1) for lib in static_libs)
