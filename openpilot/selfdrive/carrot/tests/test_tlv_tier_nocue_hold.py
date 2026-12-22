"""Tier 1 brakes SOFT_NOCUE_H_S after the last red, then coasts to TIER_H_S. With the model's cue, a model stop or a stop commit it brakes throughout."""
import pytest

from openpilot.selfdrive.carrot.signal_stop_prepare import PrepareAccel
from openpilot.selfdrive.carrot.tests.test_tlv_tier_cue import DT, soft, tier_in
from openpilot.selfdrive.carrot.tlv_stop_tiers import SOFT_DECEL, SOFT_FAST_NOCUE_S, SOFT_NOCUE_H_S, TIER_H_S, TlvStopTiers

NO_RED = dict(raw_red=False, conf=False, gated_red=False)


def run(state, t0, dur, **kwargs):
  """Drive dur seconds; return (end time, [(time, cap), ...], [(time, action, reason), ...])."""
  caps, events = [], []
  n = round(dur / DT)
  for k in range(n):
    t = round(t0 + k * DT, 4)
    state.update(tier_in(t, **kwargs))
    caps.append((t, state.accel_cap()))
    events += [(t, e[1], e[2]) for e in soft(state)]
  return round(t0 + n * DT, 4), caps, events


def test_vanished_red_eases_to_a_coast_and_releases_as_before():
  state = TlvStopTiers()
  t, caps, _ = run(state, 0.0, 1.5, v=20.0)
  assert caps[-1][1] == -SOFT_DECEL
  _, caps, events = run(state, t, 3.0, v=20.0, **NO_RED)
  last_red = t - DT
  assert all(c == -SOFT_DECEL for q, c in caps if q - last_red <= SOFT_NOCUE_H_S - DT)
  assert all(c == 0.0 for q, c in caps if SOFT_NOCUE_H_S + DT <= q - last_red <= TIER_H_S - DT)
  assert [e[1:] for e in events] == [("release", "red_end")]
  assert events[0][0] == pytest.approx(last_red + TIER_H_S, abs=2 * DT)


def test_red_that_returns_brakes_again_on_the_same_tick():
  state = TlvStopTiers()
  t, _, _ = run(state, 0.0, 1.0, v=20.0)
  t, caps, events = run(state, t, 1.5, v=20.0, **NO_RED)
  assert caps[-1][1] == 0.0 and events == []
  state.update(tier_in(t, v=20.0))
  assert state.accel_cap() == -SOFT_DECEL and state.events == []


def test_cue_after_the_ease_brakes_firmly_without_a_new_red():
  """0000049c, a real red at 85 km/h: the cue came 1.2 s after the lamp was lost, the lamp came back 1.0 s later."""
  state = TlvStopTiers()
  t, _, _ = run(state, 0.0, 1.0, v=23.6)
  t, caps, _ = run(state, t, SOFT_NOCUE_H_S + 2 * DT, v=23.6, **NO_RED)
  assert caps[-1][1] == 0.0
  _, caps, events = run(state, t, 1.0, v=23.6, rx=0.7, **NO_RED)
  assert [e[1:] for e in events] == [("firm", "cue")]
  assert caps[-1][1] == -1.0


@pytest.mark.parametrize("agree", ["cue", "model_stop", "commit"])
def test_no_ease_once_the_model_agrees(agree):
  kw = {"cue": dict(rx=0.7, stop_x=0.0), "model_stop": dict(model_stop=True, stop_x=0.0), "commit": dict(v=9.0, stop_x=60.0)}[agree]
  state = TlvStopTiers()
  t, _, _ = run(state, 0.0, 1.0, **kw)
  assert state.committed is (agree == "commit")
  _, caps, _ = run(state, t, TIER_H_S - 2 * DT, **{**kw, **NO_RED})
  assert all(c <= -SOFT_DECEL for _, c in caps)


def test_flickering_red_times_out_as_early_as_before():
  state = TlvStopTiers()
  t, times = 0.0, []
  while t < 8.0:
    state.update(tier_in(round(t, 4), v=25.0, **({} if t % 1.8 < 0.5 else NO_RED)))
    times += [t for e in soft(state) if e[2] == "timeout"]
    t += DT
  assert times and times[0] == pytest.approx(SOFT_FAST_NOCUE_S, abs=2 * DT)


def test_final_acceleration_eases_without_a_step():
  state, accel, a, out = TlvStopTiers(), PrepareAccel(), 0.0, []
  for k in range(80):
    t = round(k * DT, 4)
    state.update(tier_in(t, v=20.0, **({} if t < 1.5 else NO_RED)))
    if not state.soft_active:
      break
    a = accel.apply(0.0, a, DT, True, follow_target=True, firm=state.soft_firm, floor_override=state.accel_cap())
    out.append(a)
  steps = [y - x for x, y in zip(out, out[1:], strict=False)]
  assert min(out) == pytest.approx(-SOFT_DECEL) and out[-1] == pytest.approx(0.0, abs=1e-6)
  assert max(steps) <= PrepareAccel.RAMP_UP * DT + 1e-9
