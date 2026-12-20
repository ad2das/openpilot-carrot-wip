import pytest

from opendbc.can import CANParser
from opendbc.can.tests import TEST_DBC

ADDR = 245
FRAME = bytes(32)


def _parser_learning():
  parser = CANParser(TEST_DBC, [("CAN_FD_MESSAGE", 0)], 0)
  state = parser.message_states[ADDR]
  state.ignore_checksum = True
  state.ignore_counter = True
  return parser


def _feed(parser, timestamps_ns):
  for t in timestamps_ns:
    parser.update([int(t), [(ADDR, FRAME, 0)]])


def test_learned_frequency_1hz():
  parser = _parser_learning()
  _feed(parser, [0, 1_000_000_000, 2_000_000_000])
  st = parser.message_states[ADDR]
  assert st.frequency == pytest.approx(1.0)
  assert st.timeout_threshold == pytest.approx(1e10)


def test_learned_frequency_10hz():
  parser = _parser_learning()
  _feed(parser, [k * 100_000_000 for k in range(12)])
  st = parser.message_states[ADDR]
  assert st.frequency == pytest.approx(10.0)
  assert st.timeout_threshold == pytest.approx(1e9)


def test_learned_frequency_clamp_100hz():
  parser = _parser_learning()
  # 200 Hz for 1.2 s
  _feed(parser, [k * 5_000_000 for k in range(241)])
  st = parser.message_states[ADDR]
  assert st.frequency == pytest.approx(100.0)
