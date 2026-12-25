import numpy as np
import pytest

from openpilot.selfdrive.ui.onroad import lead_size
from openpilot.selfdrive.ui.onroad.lead_size import CELL, CELLS, DEFAULT_H, DEFAULT_W, LEFT, LOST, TOP, LeadSize, SizeNet, window

SURE, UNSURE = (0.05,) * 4, (1.5,) * 4
TRUCK = (-1.25, 1.25, 3.6, 0.0)  # left, right, roof, foot in metres


def follow(size, seconds, start=0.0, track=7, dist=30.0, edges=TRUCK, spread=SURE):
  """The renderer's calls at 20 Hz; returns the time after the last one."""
  now = start
  for _ in range(int(seconds * 20)):
    size.follow(track, dist, now)
    if edges is not None and size.due(now):
      size._read = now
      size.take(*edges, spread)
    size.glide(now)
    now += 0.05
  return now


def test_an_unread_lead_is_an_ordinary_car():
  size = LeadSize(net=None)
  follow(size, 2.0, edges=None)
  assert (size.width, size.height, size.side, size.foot) == (DEFAULT_W, DEFAULT_H, 0.0, 0.0)


def test_a_truck_grows_to_its_size_within_two_seconds_and_without_a_step():
  size, widths = LeadSize(net=None), []
  now = 0.0
  for _ in range(40):
    now = follow(size, 0.05, now)
    widths.append(size.width)
  assert size.width == pytest.approx(2.5, abs=0.12)
  assert size.height == pytest.approx(3.6, abs=0.35)
  assert max(np.diff(widths)) < 0.09  # m a frame


def test_an_unsure_reading_hardly_moves_the_size():
  size = LeadSize(net=None)
  follow(size, 3.0, spread=UNSURE)
  assert size.width == pytest.approx(DEFAULT_W, abs=0.08)
  assert size.height == pytest.approx(DEFAULT_H, abs=0.25)


def test_many_unsure_readings_are_worth_little_more_than_one():
  # A small car close ahead at night: every reading too wide by the same amount, and unsure.
  size, night = LeadSize(net=None), (0.3, 0.3, 0.15, 0.1)
  now = follow(size, 2.0, edges=(-1.1, 1.1, 1.5, 0.0), spread=night)
  early = size.width
  follow(size, 60.0, now, edges=(-1.1, 1.1, 1.5, 0.0), spread=night)
  assert size.width < DEFAULT_W + 0.12
  assert abs(size.width - early) < 0.05


@pytest.mark.parametrize("width, height", [(1.6, 1.45), (1.9, 1.75), (1.75, 1.95), (2.5, 3.6)])
def test_every_kind_of_vehicle_gets_its_own_size(width, height):
  size = LeadSize(net=None)
  follow(size, 4.0, edges=(-width / 2, width / 2, height, 0.0))
  assert size.width == pytest.approx(width, abs=0.1)
  assert size.height == pytest.approx(height, abs=0.1)


def test_the_picture_is_read_four_times_a_second():
  size = LeadSize(net=None)
  follow(size, 5.0)
  assert 18 <= size.readings <= 21


@pytest.mark.parametrize("track, dist, gap, kept", [
  (7, 31.0, 0.5, True),  # a short dropout
  (7, 31.0, LOST + 0.2, False),  # gone for long: another car may stand there
  (8, 30.2, 0.0, True),  # the radar renamed the same car
  (0, 30.5, 0.0, True),  # now the stock radar sees it
  (-1, 30.5, 0.0, True),  # now only the camera sees it
  (8, 26.0, 0.0, False),  # another car cut in
  (0, 18.0, 0.0, False),
  (7, 45.0, 0.0, False),
])
def test_the_size_belongs_to_one_car(track, dist, gap, kept):
  size = LeadSize(net=None)
  now = follow(size, 4.0)
  other = size.follow(track, dist, now + gap)
  assert other != kept
  assert (size.width > 2.3) == kept


def test_impossible_sizes_are_cut():
  size = LeadSize(net=None)
  follow(size, 6.0, edges=(-4.0, 4.0, 9.0, -1.0))
  assert size.width <= lead_size.W_RANGE[1] and size.height <= lead_size.H_RANGE[1]
  assert abs(size.foot) <= lead_size.FOOT_MAX


@pytest.mark.parametrize("scale", [20.0, 60.0, 240.0])
def test_the_window_lies_where_the_lead_stands(scale):
  # A white car 2 m wide and 1.5 m high on black, its middle on the lead's road point; rows carry padding.
  width, height, stride = 1928, 1208, 2048
  luma = np.zeros((height, stride), dtype=np.uint8)
  luma[:, width:] = 255  # padding must never be read
  cx, foot = 960.0, 800.0
  luma[int(foot - 1.5 * scale):int(foot), int(cx - scale):int(cx + scale)] = 200
  patch = window(memoryview(luma.reshape(-1)), width, height, stride, cx, foot, scale)  # what the camera hands out

  assert patch.shape == (CELLS, CELLS)
  rows, cols = np.nonzero(np.asarray(patch) > 100)
  cell = 1.5 * CELL
  assert LEFT + cols.min() * CELL == pytest.approx(-1.0, abs=cell)
  assert LEFT + (cols.max() + 1) * CELL == pytest.approx(1.0, abs=cell)
  assert TOP - rows.min() * CELL == pytest.approx(1.5, abs=cell)
  assert TOP - (rows.max() + 1) * CELL == pytest.approx(0.0, abs=cell)


def test_the_window_over_the_edge_of_the_picture():
  luma = np.full(1928 * 1208, 90, dtype=np.uint8)
  patch = np.asarray(window(luma, 1928, 1208, 1928, 1900.0, 700.0, 60.0))
  assert patch[:, 0].max() == 90 and patch[:, -1].max() == 0
  assert window(luma, 1928, 1208, 1928, 2400.0, 700.0, 60.0) is None


def test_a_missing_picture_is_not_asked_for_again_at_once():
  size = LeadSize(net=None)
  size.follow(7, 30.0, 10.0)
  assert size.due(10.0)
  size.read(None, 10.0)
  assert not size.due(10.05) and size.readings == 0
  assert size.due(10.3)


def drawn_car():
  """A dark car with a rear window, two lamps and a shadow, on a grey road under a bright sky."""
  rows, cols = np.mgrid[0:CELLS, 0:CELLS].astype(np.float32)
  patch = np.where(rows < 40, 190.0 - rows, 90.0 + 0.5 * rows)
  patch[36:57, 20:45] = 40.0
  patch[38:44, 23:42] = 110.0
  patch[46:49, 21:25] = patch[46:49, 40:44] = 150.0
  patch[56:59, 20:45] = 15.0
  return patch + 3.0 * np.sin(cols)


def test_the_shipped_weights_give_the_trained_network():
  # The numbers are what the network said in training; the weights are stored in half precision.
  edges, spread = SizeNet()(drawn_car())
  assert edges == pytest.approx([-1.156, 1.130, 1.949, -0.170], abs=0.01)
  assert spread == pytest.approx([0.063, 0.074, 0.134, 0.032], abs=0.005)


def test_a_picture_is_read_through_to_the_size():
  # The drawn car, 1.9 m by 1.7 m, laid into a camera picture 40 px to the metre. A drawing is read less closely than a photo.
  luma = np.full((1208, 1928), 120, dtype=np.uint8)
  car = np.clip(np.kron(drawn_car(), np.ones((3, 3))), 0, 255).astype(np.uint8)  # 0.075 m cells at 40 px/m are 3 px
  top, left = 700 - round(TOP * 40), 960 + round(LEFT * 40)
  luma[top:top + CELLS * 3, left:left + CELLS * 3] = car
  size = LeadSize()
  for k in range(16):
    now = k * lead_size.PERIOD
    size.follow(7, 60.0, now)
    size.read(window(luma.reshape(-1), 1928, 1208, 1928, 960.0, 700.0, 40.0), now)
    size.glide(now)
  assert size.readings == 16
  assert 1.9 < size.width < 2.25
  assert 1.5 < size.height < 2.2
