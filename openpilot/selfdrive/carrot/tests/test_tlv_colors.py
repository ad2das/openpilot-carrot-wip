"""Bit-for-bit validation of the optional compiled NV12 path."""
import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import crops


@pytest.fixture
def native():
  return pytest.importorskip("openpilot.selfdrive.carrot.tlv._colors_native").convert_rows


def test_full_byte_domain(native, monkeypatch):
  # 256x256 chroma pairs. Four different luma values per pair per pass.
  # Compare 16,777,216 distinct triples using the actual fallback.
  monkeypatch.setattr(crops, "_convert_rows", None)
  ref = crops.FramePreprocessor(512, 512)
  ref.uv_pairs[:, :, 0] = np.arange(256, dtype=np.uint8)[:, None]
  ref.uv_pairs[:, :, 1] = np.arange(256, dtype=np.uint8)[None, :]
  actual = np.empty_like(ref._rgb)
  for lo in range(0, 256, 4):
    ref.y_crop[::2, ::2] = lo
    ref.y_crop[::2, 1::2] = lo + 1
    ref.y_crop[1::2, ::2] = lo + 2
    ref.y_crop[1::2, 1::2] = lo + 3
    ref._nv12_to_nchw_into(0, 512)
    native(ref.y_crop, ref.uv_pairs, actual, 0, 512)
    assert np.array_equal(actual, ref._rgb), lo


def test_compiled_partial_view_and_fallback_match(native, monkeypatch):
  current = crops.FramePreprocessor()
  assert current._convert_rows is native
  assert not hasattr(current, "_yf")
  monkeypatch.setattr(crops, "_convert_rows", None)
  fallback = crops.FramePreprocessor()
  rng = np.random.default_rng(477)
  for field in ("y_crop", "uv_pairs"):
    a = getattr(current, field)
    a[:] = rng.integers(0, 256, a.shape, dtype=np.uint8)
    np.copyto(getattr(fallback, field), a)
  current._rgb.fill(137)
  assert np.array_equal(current.rgb_rows(111, 123), fallback.rgb_rows(111, 123))
  assert np.all(current._rgb[:, :, :110] == 137)
  assert np.all(current._rgb[:, :, 124:] == 137)
  assert np.array_equal(current.rgb_rows(37, 88), fallback.rgb_rows(37, 88))
  assert np.array_equal(current.model_input, fallback.model_input)


@pytest.mark.parametrize(("start", "stop"), [(-2, 2), (1, 4), (2, 5), (4, 2), (0, 8)])
def test_native_rejects_bad_rows_without_writing(native, start, stop):
  rgb = np.full((1, 3, 6, 8), 17, dtype=np.uint8)
  with pytest.raises(ValueError):
    native(np.zeros((6, 8), np.uint8), np.zeros((3, 4, 2), np.uint8), rgb, start, stop)
  assert np.all(rgb == 17)


@pytest.mark.parametrize(("h", "w", "uv_shape", "rgb_shape"), [
  (6, 8, (2, 4, 2), (1, 3, 6, 8)), (6, 8, (3, 3, 2), (1, 3, 6, 8)),
  (6, 8, (3, 4, 1), (1, 3, 6, 8)), (6, 8, (3, 4, 2), (1, 2, 6, 8)),
  (6, 8, (3, 4, 2), (1, 3, 6, 7)), (6, 8, (3, 4, 2), (1, 3, 5, 8)),
  (6, 7, (3, 3, 2), (1, 3, 6, 7)), (5, 8, (2, 4, 2), (1, 3, 5, 8)),
  (6, 6, (3, 3, 2), (1, 3, 6, 6)),
])
def test_native_rejects_wrong_shapes(native, h, w, uv_shape, rgb_shape):
  rgb = np.full(rgb_shape, 29, dtype=np.uint8)
  with pytest.raises(ValueError):
    native(np.zeros((h, w), np.uint8), np.zeros(uv_shape, np.uint8), rgb, 0, 4)
  assert np.all(rgb == 29)
