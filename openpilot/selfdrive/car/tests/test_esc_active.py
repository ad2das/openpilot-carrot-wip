# owner 12-25: the ESC or ABS at work neither ends openpilot nor blocks engaging; only an ESC switched off does.
import re
from pathlib import Path

from openpilot.cereal import car, log
from openpilot.common.basedir import BASEDIR
from openpilot.selfdrive.car.car_specific import CarSpecificEvents
from openpilot.selfdrive.selfdrived.events import ET, EVENTS

EventName = log.OnroadEvent.EventName


def events_of(**fields):
  cs = car.CarState.new_message(gearShifter='drive', cruiseState={'available': True}, vEgo=20.0, **fields)
  return CarSpecificEvents(car.CarParams.new_message(brand='hyundai')).create_common_events(cs, cs)


def test_esc_at_work_raises_nothing():
  assert events_of(espActive=True).names == events_of().names
  assert EVENTS[EventName.espActive] == {}


def test_esc_switched_off_still_disengages():
  events = events_of(espDisabled=True)
  assert EventName.espDisabled in events.names
  assert events.contains(ET.SOFT_DISABLE) and events.contains(ET.NO_ENTRY)


def test_only_the_driver_switches_openpilot_off():
  # The cruise MAIN long press in card.py is the only code that writes the switch; the settings screens write it by its row.
  write = re.compile(rb'^ *self\.params\.put_bool(_nonblocking)?\("OpenpilotEnabledToggle"', re.MULTILINE)
  writers = [path.relative_to(BASEDIR).as_posix() for path in (Path(BASEDIR) / "openpilot").rglob("*.py")
             if "/test" not in path.as_posix() and write.search(path.read_bytes())]
  assert writers == ["openpilot/selfdrive/car/card.py"]
