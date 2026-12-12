# cython: language_level=3
# distutils: language=c++
"""Convert paired rows of an owned NV12 ROI directly to the TLV model input."""
cimport cython
from libc.stdint cimport uint8_t


cdef extern from "colors.h" namespace "tlv":
  void convert_nv12(const uint8_t *y, const uint8_t *uv, uint8_t *rgb,
                    size_t w, size_t h, size_t start, size_t stop) noexcept nogil


@cython.boundscheck(False)
@cython.wraparound(False)
def convert_rows(const uint8_t[:, ::1] y not None, const uint8_t[:, :, ::1] uv not None,
                 uint8_t[:, :, :, ::1] rgb not None, Py_ssize_t start, Py_ssize_t stop):
  """Fill [start, stop) of [1, 3, H, W], preserving every other output row."""
  cdef Py_ssize_t h = y.shape[0], w = y.shape[1]
  if (h <= 0 or w <= 0 or h % 2 or w % 4 or start < 0 or stop < start or stop > h or start % 2 or stop % 2
      or uv.shape[0] != h // 2 or uv.shape[1] != w // 2 or uv.shape[2] != 2
      or rgb.shape[0] != 1 or rgb.shape[1] != 3 or rgb.shape[2] != h or rgb.shape[3] != w):
    raise ValueError("inconsistent TLV planes or unpaired NV12 rows")

  with nogil:
    convert_nv12(&y[0, 0], &uv[0, 0, 0], &rgb[0, 0, 0, 0], w, h, start, stop)
