# cython: language_level=3
# distutils: language=c++
"""Model-view pixel conversion and bounded recorder-only colour scans."""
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


def sign_possible(const uint8_t[:, :, :] rgb not None, Py_ssize_t x, Py_ssize_t y, int w, int h):
  """Cheap necessary conditions for the recorder's sign patterns.

  True always defers to the Python verifier. Accept both HWC JPEGs and
  strided HWC views of planes. Validate the entire support before any scan.
  """
  if (not 6 <= h <= 48 or not 1 <= w <= 240 or x < 0 or y < 0 or rgb.shape[2] != 3
      or x > rgb.shape[1] - w or y > rgb.shape[0] - h or rgb.shape[0] > 96 or rgb.shape[1] > 640):
    return True
  # Reacquiring the GIL for these microsecond scans can stall behind the
  # concurrent JSON writer. Keep the lock only for the bounded pixel pass.
  return _possible(rgb, x, y, w, h)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint _possible(const uint8_t[:, :, :] rgb, Py_ssize_t x, Py_ssize_t y, int w, int h) noexcept:
  cdef int r, g, b, red, red_cols = 0, n_red = 0, green = 0, pink = 0
  cdef int white = 0, yellow = 0, count, orange
  cdef int peak = 0, strong = 0, bright = 0, arrows = 0, light = 0
  cdef int core = 0, texture = 0, green_light = 0, max_white = 0, saturated = 0
  cdef long long pixels = 0, total = 0, sum_squares = 0
  cdef long long centre = 0, grey = 0, grey_sq = 0, row_sum = 0
  cdef long long sx = 0, sy = 0, sxx = 0, syy = 0, vx, vy
  cdef int dim_cols = 0, bright_cols = 0
  cdef Py_ssize_t i, j, end, dim_end
  cdef bint dim

  # Two separate yellow masks. Over-count dim columns on the left to
  # allow for rounding of the plaque search origin. An edge-touching
  # plaque cannot pass the corresponding Python test.
  if 10*w <= 28*h:
    end = min(rgb.shape[1], x + w + 4*h)
    dim_end = min(rgb.shape[1], x + w + 3*h)
    for j in range(x + (4*h)//5, end):
      count = orange = 0
      for i in range(rgb.shape[0]):
        g = rgb[i, j, 1]
        if g <= 37:
          continue
        r, b = rgb[i, j, 0], rgb[i, j, 2]
        if r > 55 and r > g + 6 and g > b + 25 and r > b + 42 and 5*r < 12*g:
          count += 1
        if r > 180 and g > 105 and r > g + 8 and g > b + 52 and r > b + 100:
          orange += 1
      if j < dim_end and 100*count >= 18*h:
        dim_cols = dim_cols + 1 if j < dim_end - 1 else 0
      if j >= x + w and 10*orange >= 3*h:
        bright_cols = bright_cols + 1 if j < end - 1 else 0
  dim = (9 <= h <= 38 and 100*dim_cols >= 108*h)
  if 10*w < 16*h and not dim:
    return False

  for j in range(x, x+w):
    red = 0
    for i in range(y, y+h):
      r, g, b = rgb[i, j, 0], rgb[i, j, 1], rgb[i, j, 2]
      if r > g + 25 and r > b + 12:
        red += 1
      if g > r + 20 and g > b + 8:
        green += 1
        if g > 110 and g > r + 55 and g > b + 20:
          strong += 1
      peak = max(peak, r)
      if g > r + 25 and g > 100:
        arrows += 1
      if r > g + 22 and b > g + 10 and r > 120 and b > 85:
        pink += 1
      if r >= 183 and g > 112 and b < 120 and r > b + 55 and g > b + 42:
        yellow += 1
      if g >= 100 and g < 235 and b >= 100 and abs(g-b) < 45 and abs(r-b) < 55:
        centre += 1
        grey += g
        grey_sq += g*g
        row_sum += i
      if r >= 240 and g >= 238 and b >= 232:
        white += 1
      if r > 210 and g > 160 and b > 112:
        bright += 1
    n_red += red
    if 5*red >= h:
      red_cols += 1
  if dim and 100*arrows <= 8*h*h:
    for i in range(y, y+h):
      for j in range(x, x+w):
        r, g, b = rgb[i, j, 0], rgb[i, j, 1], rgb[i, j, 2]
        if 100*r > 92*peak and 100*g > 91*peak and 100*b > 86*peak:
          light += 1
    if 100*light <= 5*h*h:
      return True
  if 10*w < 16*h or 100*red_cols < 45*w:
    return False
  if 10*w <= 26*h and 10*bright_cols >= 11*h and 100*bright >= 18*w*h:
    return True
  # The whole outer rim must fit above and below the centre. Allow half
  # a pixel of rounding for each of the radius and the centre. A flat
  # green channel also rules out this pattern (0.04 squared = 16/10000).
  if (h >= 9 and 10*w <= 28*h and 100*centre >= 12*h*h and 40*white <= h*h and 100*bright <= 35*h*h
      and (85*h-100)*centre <= 100*row_sum <= (100*rgb.shape[0]-85*h)*centre
      and 10000*(centre*grey_sq - grey*grey) >= 15*peak*peak*centre*centre):
    return True
  # A digit core covers >=9% of h*h. More than 40% of its pixels
  # must lie below the saturation cutoff. Count the wider neutral mask
  # here, without needing to locate the digits or compute their variance.
  if 9 <= h <= 38 and 10*w <= 28*h and peak >= 110:
    for i in range(y, y+h):
      for j in range(x, x+w):
        r, g, b = rgb[i, j, 0], rgb[i, j, 1], rgb[i, j, 2]
        if g > r + 35 and g > 100 and 2*g > peak:
          green_light += 1
        if 100*min(g, b) > 38*peak and 100*abs(g-b) < 26*peak and 100*abs(r-b) < 32*peak:
          core += 1
          max_white = max(max_white, min(g, b))
          if 100*r <= 98*peak:
            texture += 1
    if 1000*green_light <= 55*h*h and 100*core >= 11*h*h and 1000*texture >= 36*h*h:
      # Most apparent rings are the glow of a lamp with a flat centre.
      # Use integer moments and a slightly weaker variance bound than
      # Python (35/10000 vs 36/10000), to avoid rounding rejections.
      for i in range(y, y+h):
        for j in range(x, x+w):
          r, g, b = rgb[i, j, 0], rgb[i, j, 1], rgb[i, j, 2]
          if (100*min(g, b) > max(38*peak, 64*max_white)
              and 100*abs(g-b) < 26*peak and 100*abs(r-b) < 32*peak):
            pixels += 1
            saturated += 100*r > 98*peak
            total += r
            sum_squares += r*r
            sx += j-x
            sy += i-y
            sxx += (j-x)*(j-x)
            syy += (i-y)*(i-y)
      # The digit region is wider than tall but not a horizontal strip.
      # Widen the Python std ratio [1, 1.65] before comparing squared values.
      vx = pixels*sxx - sx*sx
      vy = pixels*syy - sy*sy
      if (100*pixels >= 9*h*h and 10*saturated <= 6*pixels
          and vy > 0 and 99*vy <= 100*vx <= 274*vy
          and 10000*(pixels*sum_squares - total*total) >= 35*peak*peak*pixels*pixels):
        return True
  if (w >= 3*h and peak < 220 and 100*green >= 15*h*h) or (20*strong >= w*h and 10*yellow >= w*h):
    return True
  if 4*red_cols >= 3*w:
    if 20*pink >= 3*w*h:
      return True
    # Solid red is common. The wide display also needs an equally wide
    # patch to the left with purple lettering.
    if x >= w and 4*n_red >= 3*w*h:
      count = 0
      for i in range(y, y+h):
        for j in range(x-w, x):
          r, g, b = rgb[i, j, 0], rgb[i, j, 1], rgb[i, j, 2]
          if r > g + 45 and b > g + 50 and b > 150:
            count += 1
      return 5*count >= w*h
  return False
