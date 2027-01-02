"""W-TLT1: the pure two-tier state machine (CarrotTlvStopGo = 1).

No cereal, no params, no clock: every case here drives `TlvStopTiers.update`
with an explicit time and asserts the same values the parent derived from the
module spec. dt is 0.05 s unless a case says otherwise.
"""
import pytest

from openpilot.selfdrive.carrot.tlv_stop_tiers import (
  CUE_BRAKE_HOLD_S,
  LEAD_CLEAR_S,
  LEAD_SOLID_S,
  SOFT_DECEL,
  SOFT_MAX_MOVING_S,
  STOP_MAX_MPS,
  TIER_H_S,
  TierIn,
  TlvStopTiers,
)

DT = 0.05


def tier_in(t=0.0, v=20.0, x_end=None, stop_x=150.0, **kwargs):
  """Base tick: enabled, raw/conf/gated red, no lead/gas/brake/blinker, y 0, v0 = v."""
  values = dict(
    t=t, v_ego=v, gas=False, brake=False, blinker=False, steer_ok=True, lead=False,
    raw_red=True, conf=True, go=False, gated_red=True, model_stop=False,
    x_end=10.0 * v if x_end is None else x_end, v0=v, y_end=0.0, stop_x=stop_x,
    comfort_brake=2.4, cooldown=False, starting=False, enabled=True,
  )
  values.update(kwargs)
  return TierIn(**values)


def walk(state, t0, t1, make):
  """Ticks from t0 to t1 inclusive, one row per tick."""
  rows = []
  t = t0
  while t <= t1 + 1e-9:
    state.update(make(t))
    rows.append((round(t, 2), state.soft_active, state.committed, tuple(state.events)))
    t = round(t + DT, 4)
  return rows


def test_soft_starts_on_the_first_tick_and_caps_accel_without_committing():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 3.0, lambda t: tier_in(t, v=20.0, x_end=200.0, stop_x=150.0))
  started = [r for r in rows if r[1]]
  assert started and started[0][0] == 0.0
  assert started[0][3] == (('soft', 'start', 'confirmed_red'),)
  assert state.accel_cap() == -SOFT_DECEL == -0.5
  assert not any(r[2] for r in rows)  # no cue: tier 2 never commits


def test_cue_commit_needs_the_half_second_and_reports_cue():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 1.2, lambda t: tier_in(t, x_end=150.0))
  assert not any(r[2] for r in rows if r[0] <= 0.45)
  commit = next(r for r in rows if r[2])
  assert commit[0] == 0.50
  assert commit[3] == (('soft', 'firm', 'cue'), ('stop', 'commit', 'cue'))


@pytest.mark.parametrize("v_ego,expected", [(8.3, False), (27.8, False), (8.34, True), (27.7, True)])
def test_soft_speed_band_is_thirty_to_one_hundred_kph(v_ego, expected):
  state = TlvStopTiers()
  state.update(tier_in(0.0, v=v_ego, stop_x=200.0))
  assert state.soft_active is expected


def test_graded_red_alone_starts_nothing():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 3.0, lambda t: tier_in(t, conf=False))
  assert not any(r[1] for r in rows)
  assert not any(r[2] for r in rows)


def test_soft_holds_through_the_red_gap_then_releases_and_can_restart():
  state = TlvStopTiers()
  state.update(tier_in(0.0))
  assert state.soft_active

  t = 0.0
  while True:
    t = round(t + DT, 4)
    state.update(tier_in(t, gated_red=False))
    assert state.soft_active or t > TIER_H_S  # the 2.45 s gap must hold
    if not state.soft_active:
      break
  assert t == pytest.approx(2.55)
  assert state.events == [('soft', 'release', 'red_end')]

  # The latch cleared on the tick with no gated red, so a red that returns
  # 0.1 s later starts a fresh episode.
  t = round(t + DT, 4)
  state.update(tier_in(t, gated_red=False))
  assert not state.soft_active
  state.update(tier_in(round(t + DT, 4), gated_red=True))
  assert state.soft_active
  assert state.events == [('soft', 'start', 'confirmed_red')]


def test_soft_times_out_on_the_moving_clock_and_does_not_restart_on_the_same_red():
  state = TlvStopTiers()
  t = 0.0
  state.update(tier_in(t))
  while state.soft_active:
    t = round(t + DT, 4)
    state.update(tier_in(t))
  assert t == pytest.approx(12.05)
  assert SOFT_MAX_MOVING_S == 12.0
  assert state.events == [('soft', 'release', 'timeout')]

  for _ in range(20):  # the same red continues: the latch holds
    t = round(t + DT, 4)
    state.update(tier_in(t))
    assert not state.soft_active

  for _ in range(52):  # 2.6 s without a gated red clears the latch
    t = round(t + DT, 4)
    state.update(tier_in(t, raw_red=False, conf=False, gated_red=False))
  state.update(tier_in(round(t + DT, 4)))
  assert state.soft_active


def test_one_model_stop_tick_resets_the_moving_clock():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 20.0, lambda t: tier_in(t, model_stop=(t == 1.0)))
  assert all(r[1] for r in rows)


def test_gas_lead_and_speed_each_release_soft_and_the_blinker_only_blocks_the_start():
  state = TlvStopTiers()
  state.update(tier_in(0.0))
  assert state.soft_active
  state.update(tier_in(DT, gas=True))
  assert not state.soft_active
  assert state.events == [('soft', 'release', 'gas')]

  # a lead releases soft only once it has been seen LEAD_SOLID_S
  state = TlvStopTiers()
  rows = walk(state, 0.0, 1.0, lambda t: tier_in(t, lead=(t >= DT)))
  releases = [(r[0], e) for r in rows for e in r[3] if e[0] == 'soft' and e[1] == 'release']
  assert releases == [(round(DT + LEAD_SOLID_S, 2), ('soft', 'release', 'lead'))]

  state = TlvStopTiers()
  state.update(tier_in(0.0))
  state.update(tier_in(DT, v=8.0))
  assert not state.soft_active
  assert state.events == [('soft', 'release', 'slow')]

  state = TlvStopTiers()
  state.update(tier_in(0.0, blinker=True))
  assert not state.soft_active
  state.update(tier_in(DT))
  state.update(tier_in(2 * DT, blinker=True))
  assert state.soft_active  # a blinker after the start is not a release edge


def test_below_the_veto_band_the_stop_commits_without_a_cue():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 0.2, lambda t: tier_in(t, v=10.0, stop_x=60.0))
  assert rows[0][2] is True
  assert rows[0][3] == (('soft', 'start', 'confirmed_red'), ('stop', 'commit', 'slow_no_veto'))


def test_episode_start_veto_blocks_a_late_commit():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 5.0,
              lambda t: tier_in(t, v=15.0 if t < 1.0 else 10.0, stop_x=60.0))
  assert not any(r[2] for r in rows)


def test_above_the_veto_band_the_commit_waits_a_second_and_the_cue():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 2.0, lambda t: tier_in(t, v=24.0, x_end=168.0, stop_x=200.0))
  assert not any(r[2] for r in rows if r[0] < 1.0)
  commit = next(r for r in rows if r[2])
  assert commit[0] == pytest.approx(1.0)
  assert commit[3] == (('stop', 'commit', 'cue'),)


@pytest.mark.parametrize("v_ego,expected", [(27.7, True), (27.8, False)])
def test_stop_band_ends_at_one_hundred_kph(v_ego, expected):
  state = TlvStopTiers()
  rows = walk(state, 0.0, 2.0, lambda t: tier_in(t, v=v_ego, x_end=v_ego * 7.0, stop_x=200.0))
  assert any(r[2] for r in rows) is expected
  assert STOP_MAX_MPS == pytest.approx(100.0 / 3.6)


def test_committed_stop_holds_through_the_red_gap_and_releases_after_it():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 2.0, lambda t: tier_in(t, x_end=140.0))
  commit = next(r for r in rows if r[2])
  assert commit[0] == pytest.approx(0.5)

  def make(t):
    red = t <= 2.0
    return tier_in(t, x_end=140.0, raw_red=red, conf=red, gated_red=red)

  rows = walk(state, 2.05, 4.20, make)
  assert all(r[2] for r in rows)  # a 2.249 s gap holds
  for t in (4.25, 4.30, 4.35, 4.40, 4.45, 4.50, 4.55):
    state.update(make(t))
  assert state.committed is False
  assert ('stop', 'release', 'red_end') in state.events


def test_a_go_releases_both_tiers_and_no_recommit_follows():
  state = TlvStopTiers()
  walk(state, 0.0, 2.0, lambda t: tier_in(t, x_end=140.0))
  assert state.committed and state.soft_active

  def make(t):
    red = t <= 2.0
    return tier_in(t, x_end=140.0, raw_red=red, conf=red, gated_red=red, go=(2.0 <= t <= 2.5))

  rows = walk(state, 2.05, 5.0, make)
  assert rows[0][3] == (('soft', 'release', 'go'), ('stop', 'release', 'go'))
  assert not any(r[2] for r in rows)
  assert not any(r[1] for r in rows)


def test_the_cue_waits_out_the_brake_hold():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 4.0, lambda t: tier_in(t, x_end=140.0, brake=(t <= 0.5)))
  assert CUE_BRAKE_HOLD_S == 2.0
  commit = next(r for r in rows if r[2])
  # brake ends at 0.5, the hold clears at 2.5, the first valid tick is 2.55 and
  # the 0.5 s cue clock then lands the commit at 3.05.
  assert commit[0] == pytest.approx(3.05)
  assert commit[3] == (('soft', 'firm', 'cue'), ('stop', 'commit', 'cue'))


def test_distance_window_tracks_speed_and_the_220_metre_floor():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 5.0, lambda t: tier_in(t, v=20.0, x_end=140.0, stop_x=230.0))
  assert not any(r[2] for r in rows)  # 230 m > hi 220 m at 20 m/s

  state = TlvStopTiers()
  rows = walk(state, 0.0, 5.0, lambda t: tier_in(t, v=24.0, x_end=168.0, stop_x=230.0))
  assert next(r for r in rows if r[2])[0] == pytest.approx(1.0)  # 230 m <= hi 252 m


def test_a_go_ends_the_red_so_no_commit_until_a_new_one():
  state = TlvStopTiers()

  def first(t):
    red = t < 1.0 - 1e-9
    return tier_in(t, x_end=200.0 if red else 140.0, raw_red=red, conf=red,
                   gated_red=red, go=not red)

  rows = walk(state, 0.0, 4.0, first)
  assert not any(r[2] for r in rows)  # red_newer is False after the go

  rows = walk(state, 4.05, 5.0, lambda t: tier_in(t, x_end=140.0))
  commit = next(r for r in rows if r[2])
  assert commit[0] == pytest.approx(4.05)  # first tick that meets age and cue
  assert ('stop', 'commit', 'cue') in commit[3]


def test_a_suspected_red_after_a_go_commits_nothing():
  state = TlvStopTiers()

  def make(t, conf_again=False):
    red, go = t < 0.5 - 1e-9, 0.5 - 1e-9 <= t < 1.2 - 1e-9
    return tier_in(t, v=10.0, x_end=50.0, stop_x=60.0, raw_red=not go, conf=red or conf_again, gated_red=not go, go=go)

  assert walk(state, 0.0, 0.45, make)[0][2]
  assert not any(r[2] for r in walk(state, 0.5, 2.9, make))  # 1.2 s: suspected again, 0.7 s after the last confirmed red
  assert walk(state, 2.95, 2.95, lambda t: make(t, True))[0][2]  # a confirmed one stops the car at once


def test_the_age_and_speed_of_a_red_count_from_the_confirmed_one():
  state = TlvStopTiers()
  make = lambda t: tier_in(t, v=25.0, x_end=150.0, stop_x=200.0, conf=t >= 2.0 - 1e-9)
  commit = next(r for r in walk(state, 0.0, 4.0, make) if r[2])
  assert commit[0] == pytest.approx(3.0)

  # route 58b 19:12:44: suspected at 38 km/h, confirmed at 41, later 40 and no slowdown planned by the model
  state = TlvStopTiers()
  make = lambda t: tier_in(t, v=10.6 if t < 0.4 - 1e-9 else 11.4 if t < 2.0 else 11.0, stop_x=60.0, conf=t >= 0.4 - 1e-9)
  assert not any(r[2] for r in walk(state, 0.0, 5.0, make))


def test_gas_through_a_held_red_blocks_both_tiers_until_that_red_ends():
  state = TlvStopTiers()

  def make(t):
    red = t < 5.0 or t >= 7.6
    return tier_in(t, v=10.0, x_end=100.0, stop_x=60.0, gas=(t <= 1.0),
                   raw_red=red, conf=red, gated_red=red)

  rows = walk(state, 0.0, 8.0, make)
  early = [r for r in rows if r[0] < 7.6]
  assert not any(r[1] for r in early)  # the gas holds tier 1 off
  assert not any(r[2] for r in early)  # and tier 2 commits nothing
  commits = [(r[0], e) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'commit']
  assert len(commits) == 1
  assert commits[0][0] == pytest.approx(7.6)  # the fresh red after the gap
  assert commits[0][1] == ('stop', 'commit', 'slow_no_veto')
  assert state.committed


def test_a_lead_release_holds_the_recommit_for_one_second():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 3.5, lambda t: tier_in(t, v=10.0, x_end=100.0, stop_x=60.0, lead=(1.0 <= t <= 1.6)))
  commits = [(r[0], e) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'commit']
  # released at 1.0 + LEAD_SOLID_S; re-commit once the lead is gone > LEAD_CLEAR_S and > LEAD_REARM_S after the release
  assert [c[0] for c in commits] == pytest.approx([0.0, 2.55])
  assert [c[1][2] for c in commits] == ['slow_no_veto', 'slow_no_veto']
  releases = [(r[0], e[2]) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'release']
  assert releases == [(1.5, 'lead')]
  assert state.committed


def test_one_or_two_tick_lead_blips_keep_both_tiers_and_a_solid_lead_releases_them():
  state = TlvStopTiers()

  def make(t):  # 000004ad 20:14:56-15:01 shape: blips at 1.0, 2.0-2.05, 3.0, then a solid lead from 4.0
    blip = t in (1.0, 2.0, 2.05, 3.0)
    return tier_in(t, v=18.0, x_end=100.0, stop_x=120.0, lead=blip or t >= 4.0)

  rows = walk(state, 0.0, 6.0, make)
  stop = [(r[0], e) for r in rows for e in r[3] if e[0] == 'stop']
  soft = [(r[0], e) for r in rows for e in r[3] if e[0] == 'soft']
  assert stop == [(0.5, ('stop', 'commit', 'cue')), (4.5, ('stop', 'release', 'lead'))]
  assert soft == [(0.0, ('soft', 'start', 'confirmed_red')), (0.5, ('soft', 'firm', 'cue')), (4.5, ('soft', 'release', 'lead'))]


def test_short_lead_gaps_are_bridged_and_a_long_gap_restarts_the_run():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 3.0, lambda t: tier_in(
    t, v=10.0, x_end=100.0, stop_x=60.0, lead=(t >= 1.0 and int(round(t / DT)) % 2 == 0)))
  releases = [(r[0], e[2]) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'release']
  assert releases == [(1.5, 'lead')]  # every other tick: 0.05 s gaps never break the run

  state = TlvStopTiers()
  rows = walk(state, 0.0, 3.0, lambda t: tier_in(
    t, v=10.0, x_end=100.0, stop_x=60.0, lead=(1.0 <= t <= 1.3 or 1.65 <= t <= 2.2)))
  releases = [(r[0], e[2]) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'release']
  assert releases == [(2.15, 'lead')]  # the 0.35 s gap (> LEAD_CLEAR_S) restarts the run at 1.65


def test_a_stray_lead_tick_only_delays_the_first_commit_by_the_clear_time():
  state = TlvStopTiers()
  rows = walk(state, 0.0, 3.0, lambda t: tier_in(t, v=10.0, x_end=100.0, stop_x=60.0, lead=(t <= 1.0)))
  commits = [(r[0], e) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'commit']
  assert len(commits) == 1
  assert commits[0][0] == pytest.approx(1.0 + LEAD_CLEAR_S, abs=0.06)  # 000006d5 09:46:05.818 shape
  assert commits[0][1] == ('stop', 'commit', 'slow_no_veto')


def test_single_tick_lead_dropouts_never_commit():
  state = TlvStopTiers()

  def make(t):
    lead = t < 2.0 and t != 1.0 and t != 1.5  # a lead with two one-tick dropouts, gone from 2.0
    return tier_in(t, v=10.0, x_end=100.0, stop_x=60.0, lead=lead)

  rows = walk(state, 0.0, 3.0, make)
  commits = [(r[0], e) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'commit']
  assert len(commits) == 1
  assert commits[0][0] == pytest.approx(1.95 + LEAD_CLEAR_S, abs=0.06)
  assert not any(e[0] == 'stop' and e[1] == 'release' for r in rows for e in r[3])


def test_gas_before_the_red_is_confirmed_does_not_block_the_commit():
  state = TlvStopTiers()

  def make(t):
    conf = t >= 1.0  # raw red from 0.0; the driver lifts the gas at 0.3, before the red is confirmed
    return tier_in(t, v=10.0, x_end=100.0, stop_x=60.0, gas=(t <= 0.3), conf=conf, gated_red=conf)

  rows = walk(state, 0.0, 2.0, make)
  commits = [(r[0], e) for r in rows for e in r[3] if e[0] == 'stop' and e[1] == 'commit']
  assert [c[0] for c in commits] == pytest.approx([1.0])  # 000006d5 09:46:03.6-04.7 shape
  assert commits[0][1] == ('stop', 'commit', 'slow_no_veto')
  assert state.gas_ep is False


def bend_in(t, **kwargs):
  """01-01 16:28: 74 km/h, the plan ends 145 m ahead and 14 m to the side, nearly standing."""
  return tier_in(t, **{'v': 20.6, 'x_end': 145.0, 'y_end': 14.0, 'v_end': 5.0, 'stop_x': 140.0, **kwargs})


@pytest.mark.parametrize("y_end", (14.0, -14.0, 28.9))
def test_a_stop_in_a_bend_commits_after_half_a_second(y_end):
  rows = walk(TlvStopTiers(), 0.0, 1.2, lambda t: bend_in(t, y_end=y_end))
  assert next(r for r in rows if r[2])[0] == 0.50


@pytest.mark.parametrize("change", ({'v_end': 7.3}, {'y_end': 29.1}, {'y_end': -29.1}, {'v_end': float('inf')}, {'x_end': 175.0},
                                    {'raw_red': False, 'conf': False}, {'blinker': True}, {'lead': True},
                                    {'v': 10.0, 'x_end': 85.0, 'v_end': 3.0, 'stop_x': 80.0}))
def test_a_bend_alone_or_a_turn_at_a_crossing_commits_nothing(change):
  rows = walk(TlvStopTiers(), 0.0, 4.0, lambda t: bend_in(t, **change))
  assert not any(r[2] for r in rows)


def test_one_look_without_the_stop_in_a_bend_starts_the_half_second_again():
  rows = walk(TlvStopTiers(), 0.0, 2.0, lambda t: bend_in(t, v_end=15.0 if abs(t - 0.4) < 1e-6 else 5.0))
  assert next(r for r in rows if r[2])[0] >= 0.95


@pytest.mark.parametrize(("change", "commit"), (({'lead': True}, 5.85), ({'blinker': True}, 3.5)))
def test_the_half_second_in_a_bend_starts_after_the_lead_and_the_blinker(change, commit):
  # 12-29 22:17: the lead dropped out for 0.6 s, and the car braked for a red at once
  rows = walk(TlvStopTiers(), 0.0, 7.0, lambda t: bend_in(t, **(change if t < 3.0 or 3.6 < t < 5.0 else {})))
  assert abs(next(r for r in rows if r[2])[0] - commit) < 0.06


def test_the_end_speed_does_not_matter_straight_ahead():
  rows = walk(TlvStopTiers(), 0.0, 1.2, lambda t: tier_in(t, x_end=150.0, y_end=4.9, v_end=19.0))
  assert next(r for r in rows if r[2])[0] == 0.50


def test_a_committed_stop_in_a_bend_goes_on_when_the_path_moves_farther_to_the_side():
  state = TlvStopTiers()
  walk(state, 0.0, 1.0, bend_in)
  assert state.committed
  rows = walk(state, 1.05, 4.0, lambda t: bend_in(t, y_end=40.0, v_end=9.0))
  assert all(r[2] for r in rows)


@pytest.mark.parametrize("lift,red", [(0.3, 1.4), (0.8, 1.4), (1.2, 1.3), (1.7, 1.8), (0.6, 2.8)])
def test_carry_over_gas_before_yellow_lifts_cleanly_without_cancelling_yellow_or_red(lift, red):
  state = TlvStopTiers()
  # Foot is already on the gas before yellow arrives (t < 0.0 -> prev_gas = True).
  state.update(tier_in(-0.1, v=15., raw_red=False, conf=False, gated_red=False, gas=True))
  state.update(tier_in(-0.05, v=15., raw_red=False, conf=False, gated_red=False, gas=True))
  for k in range(80):
    t = round(k * DT, 2)
    gas = t < lift
    state.update(tier_in(t, v=15., x_end=70., stop_x=50., yellow=t < red, gas=gas))
    assert not state.gas_ep
    if gas:
      assert state.yellow_carry_gas and not state.committed and not state.soft_active
    else:
      assert not state.yellow_carry_gas and state.soft_active
  assert state.committed


def test_carry_over_gas_held_past_limit_or_into_red_overrides_immediately():
  # Holding a carry-over foot past YELLOW_CARRY_MAX_S overrides during yellow.
  state = TlvStopTiers()
  state.update(tier_in(-0.05, v=15., raw_red=False, conf=False, gated_red=False, gas=True))
  for k in range(81):  # 0.00 .. 4.00 inclusive: carry-over active
    t = round(k * DT, 2)
    state.update(tier_in(t, v=15., x_end=70., stop_x=50., yellow=True, gas=True))
    assert state.yellow_carry_gas and not state.gas_ep
  state.update(tier_in(4.05, v=15., x_end=70., stop_x=50., yellow=True, gas=True))
  assert not state.yellow_carry_gas and state.gas_ep
  state.update(tier_in(4.10, v=15., x_end=70., stop_x=50., yellow=False, gas=False))
  assert state.gas_ep and not state.soft_active and not state.committed

  # Holding a carry-over foot into single-head yellow or confirmed red (yellow=False) overrides immediately.
  state2 = TlvStopTiers()
  state2.update(tier_in(-0.05, v=15., raw_red=False, conf=False, gated_red=False, gas=True))
  for k in range(36):  # 0.00 .. 1.75: early bar-shared yellow
    state2.update(tier_in(round(k * DT, 2), v=15., x_end=70., stop_x=50., yellow=True, gas=True))
    assert state2.yellow_carry_gas and not state2.gas_ep
  state2.update(tier_in(1.80, v=15., x_end=70., stop_x=50., yellow=False, gas=True))
  assert not state2.yellow_carry_gas and state2.gas_ep
  state2.update(tier_in(1.85, v=15., x_end=70., stop_x=50., yellow=False, gas=False))
  assert state2.gas_ep and not state2.soft_active and not state2.committed


def test_fresh_gas_pressed_after_yellow_arrives_overrides_both_yellow_and_following_red():
  # Pressing gas freshly AFTER yellow arrives is a deliberate driver override (B4/B5).
  state = TlvStopTiers()
  state.update(tier_in(0.0, v=10., stop_x=50., yellow=True, gas=False))
  assert state.soft_active and state.committed and not state.yellow_carry_gas
  state.update(tier_in(0.05, v=10., stop_x=50., yellow=True, gas=True))
  assert state.events == [("soft", "release", "gas"), ("stop", "release", "gas")]
  assert state.gas_ep and not state.yellow_carry_gas
  # Even if the driver was on gas on tick 0 with no prior gas (prev_gas=False), it overrides.
  state2 = TlvStopTiers()
  state2.update(tier_in(0.0, v=10., stop_x=50., yellow=True, gas=True))
  assert state2.gas_ep and not state2.yellow_carry_gas
  # Lifting before red does NOT rearm soft or commit on yellow or on the following red.
  for k in range(2, 40):
    t = round(k * DT, 2)
    state.update(tier_in(t, v=10., stop_x=50., yellow=t < 1.0, gas=False))
    assert state.gas_ep and not state.soft_active and not state.committed
  # After the 2.5 s red-end hold expires without red, gas_ep clears.
  for k in range(55):
    state.update(tier_in(round(2.0 + k * DT, 2), v=10., stop_x=50., raw_red=False, gated_red=False, conf=False))
  assert not state.gas_ep


def test_carry_over_gas_cannot_rearm_on_same_episode_or_across_go_or_when_disabled_or_slow():
  # Once a confirmed yellow episode is active (prev_ep_conf), pressing gas after a brief lift cannot re-enter carry.
  s = TlvStopTiers()
  s.update(tier_in(-0.05, v=15., raw_red=False, conf=False, gated_red=False, gas=True))
  s.update(tier_in(0.0, v=15., yellow=True, gas=True))
  assert s.yellow_carry_gas
  s.update(tier_in(0.05, v=15., yellow=True, gas=False))
  assert not s.yellow_carry_gas and not s.gas_ep
  # Even if yellow briefly drops out for 0.1 s while gas is pressed, prev_ep_conf blocks carry re-entry.
  s.update(tier_in(0.10, v=15., raw_red=False, conf=False, gated_red=False, gas=True))
  assert s.gas_ep and not s.yellow_carry_gas
  s.update(tier_in(0.15, v=15., yellow=True, gas=True))
  assert s.gas_ep and not s.yellow_carry_gas

  # After a green (go=True) ends a prior episode, a brand-new yellow with carry-over gas CAN enter carry.
  s2 = TlvStopTiers()
  s2.update(tier_in(0.0, v=15., yellow=False, gas=False))
  s2.update(tier_in(0.05, v=15., raw_red=False, conf=False, gated_red=False, go=True, gas=True))
  s2.update(tier_in(0.10, v=15., yellow=True, gas=True))
  assert s2.yellow_carry_gas
  # A go signal clears carry immediately.
  s2.update(tier_in(0.15, v=15., raw_red=False, conf=False, gated_red=False, go=True, gas=True))
  assert not s2.yellow_carry_gas and s2.yellow_carry_t0 is None

  # Disabled or stopped (<= STOP_MIN_MPS) never grants carry exemption.
  for enabled, v in ((False, 15.), (True, 0.), (True, 0.3)):
    s3 = TlvStopTiers()
    s3.update(tier_in(-0.05, v=v, enabled=enabled, raw_red=False, conf=False, gated_red=False, gas=True))
    s3.update(tier_in(0.0, v=v, enabled=enabled, yellow=True, gas=True))
    assert not s3.yellow_carry_gas and s3.gas_ep

  # Backward clock jump or expired episode clears carry; defaults are clean.
  s4 = TlvStopTiers()
  assert not s4.yellow_carry_gas and not s4.prev_gas and s4.yellow_carry_t0 is None and not tier_in().yellow
  s4.update(tier_in(1.0, v=15., raw_red=False, conf=False, gated_red=False, gas=True))
  s4.update(tier_in(1.05, v=15., yellow=True, gas=True))
  assert s4.yellow_carry_gas
  s4.update(tier_in(1.0, v=15., yellow=True, gas=True))  # backward dt < 0
  assert not s4.yellow_carry_gas and s4.gas_ep

  # Suspected red (conf=False) followed by confirmed yellow while gas stays pressed still enters carry cleanly.
  s5 = TlvStopTiers()
  s5.update(tier_in(0.0, v=15., conf=False, gas=True))
  assert not s5.yellow_carry_gas and not s5.gas_ep
  s5.update(tier_in(0.05, v=15., conf=True, yellow=True, gas=True))
  assert s5.yellow_carry_gas and not s5.gas_ep
  s5.update(tier_in(0.10, v=15., conf=True, yellow=True, gas=False))
  assert not s5.yellow_carry_gas and not s5.gas_ep and s5.soft_active
