#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

// Four lanes match native 128-bit vectors on both ARM64 and x86_64.
// memcpy handles unaligned rows without type punning or padding reads.
namespace tlv {
using Float4 = float __attribute__((vector_size(16)));
using Bytes4 = uint8_t __attribute__((vector_size(4)));

inline Float4 load4(const uint8_t *p) {
  Bytes4 bytes;
  std::memcpy(&bytes, p, sizeof(bytes));
  return __builtin_convertvector(bytes, Float4);
}

inline void store4(uint8_t *p, Float4 values) {
  const Float4 lo = values < 0.f ? 0.f : values;
  const Float4 hi = lo > 255.f ? 255.f : lo;
  const Bytes4 bytes = __builtin_convertvector(hi, Bytes4);
  std::memcpy(p, &bytes, sizeof(bytes));
}

// The Cython boundary checks plane lengths, 4-pixel column groups and
// paired rows. The converter only sees memory owned by FramePreprocessor.
inline void convert_nv12(const uint8_t *y, const uint8_t *uv, uint8_t *rgb, size_t w, size_t h,
                         size_t start, size_t stop) {
  const size_t plane = w * h;
  for (size_t j = start; j < stop; j += 2) {
    for (size_t i = 0; i < w; i += 4) {
      const Float4 chroma = load4(uv + j / 2 * w + i) - 128.f;
      const Float4 u = __builtin_shufflevector(chroma, chroma, 0, 0, 2, 2);
      const Float4 v = __builtin_shufflevector(chroma, chroma, 1, 1, 3, 3);
      // Preserve separate float32 operations from the NumPy path.
      const Float4 r = v * 1.596027f;
      const Float4 g = u * -0.391762f + v * -0.812968f;
      const Float4 b = u * 2.017232f;
      for (size_t row = j; row < j + 2; ++row) {
        const size_t k = row * w + i;
        const Float4 luma = load4(y + k) - 16.f;
        const Float4 c = (luma < 0.f ? 0.f : luma) * 1.164383f;
        store4(rgb + k, r + c);
        store4(rgb + plane + k, g + c);
        store4(rgb + 2 * plane + k, b + c);
      }
    }
  }
}

}  // namespace tlv
