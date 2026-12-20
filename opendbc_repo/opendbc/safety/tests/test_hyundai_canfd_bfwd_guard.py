# Hyundai CAN-FD buffered-forward queue: a host frame rejected by the outer tx hook
# (DLC/relay/allowlist) must not enter the control FIFO and be forwarded later.
import pytest

from opendbc.safety.tests.test_hyundai_canfd_cluster import Hooks, native as native_fixture

native = native_fixture  # reuse the session fixture that compiles the production hooks

LFA = 0x12A
PARAM = 29  # camera SCC + HDA2, as test_hyundai_canfd_fwd_timer
T = 10000   # stock LFA period, us


def lfa(marker, torque=0, req=True):
  d = bytearray(16)
  raw = (torque + 1024) & 0x7FF
  d[5] = (raw & 0x7F) << 1
  d[6] = ((raw >> 7) & 0xF) | (0x10 if req else 0)
  d[10:14] = marker.to_bytes(4, "little")
  return bytes(d)


def marker(out):
  return int.from_bytes(out[1][10:14], "little")


@pytest.mark.parametrize("fault", ["length", "relay"])
def test_rejected_host_frame_cannot_enter_the_control_queue(native, fault):
  h = Hooks(native, PARAM)
  bad = lfa(1)[:12] if fault == "length" else lfa(1)
  assert h.tx(LFA, bad, 1000, bus=0, relay=fault == "relay") == 0
  assert h.tx(LFA, lfa(2), 2000, bus=0) == 3
  # Just one accepted packet: prefill is not met, so the stock frame survives.
  stock = lfa(999)
  assert h.rx(LFA, stock, 3000, bus=2) == (0, stock)


@pytest.mark.parametrize("address,bus,length", [(0x1A0, 0, 32), (0x0CB, 0, 24), (0x0EA, 2, 24),
                                              (0x1AA, 2, 16), (0x175, 2, 24)])
def test_other_control_fifos_keep_every_command(native, address, bus, length):
  h = Hooks(native, PARAM)
  def push(n):
    data = bytearray(length)
    # SCC raw/val acceleration = 0; request ON in byte 6 must not enable LFA trimming on another ID.
    if address == 0x1A0:
      data[16:19] = bytes((255, 0xF3, 63))
    data[6] = 0x10
    data[10:14] = n.to_bytes(4, 'little')
    assert h.tx(address, bytes(data), n * T, bus=bus) == 3
  for n in (1, 2, 3):
    push(n)
  for n in range(1, 401):
    out = h.rx(address, bytes(length), (n + 3) * T, bus=2 - bus)
    assert marker(out) == n
    push(n + 3)
