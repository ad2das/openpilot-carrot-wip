"""LaneRecenterAssist: unit tests for the opt-in laneless return assist.

LRA only adds curvature when the model path already returns to the lane centre
monotonically over its 3 s horizon.  These are pure-function and single-frame
state tests, not closed-loop vehicle validation.
"""
import copy
import json
import math

import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib import lane_center_blend as lcb
from openpilot.selfdrive.controls.lib.lane_center_blend import (
  BOOST_S, ENTER_HOLD_S, EXIT_HOLD_S, GATE_OFF, GATE_STEER, JUMP_HOLD_S, LRA_ACC_MAX, LRA_JERK,
  LAT_ON, REC_FILT_TAU,
  R_MONO_TOL, R_OFF, R_ON, R_REENTER_S, RET_MIN, STEER_BLOCK_HOLD_S, WIDTH_DELTA_MAX,
  LaneCenterBlend, dump_table, load_table, recenter_profile, recenter_return_checks,
  recenter_width_delta,
)
from openpilot.selfdrive.modeld.constants import ModelConstants

T = np.array(ModelConstants.T_IDXS)
V = 25.0
WIDTH = 3.5
SETTLE = int(math.ceil(ENTER_HOLD_S / DT_MDL)) + 2


def _geometry(r0, r_horizon=None, v=V, kappa=0.0, width=WIDTH, widen=0.0, centre_shift=0.0):
  """Lane centre and a model path whose offset ramps from r0 to r_horizon.

  `widen` grows the right line over the first ~45 m (a taper/gore), and
  `centre_shift` moves the whole lane sideways (a lane-centre jump).
  """
  x = v * T
  centre = centre_shift + kappa * x ** 2 / 2.0
  r_end = r0 if r_horizon is None else r_horizon
  frac = np.clip(T / 3.0, 0.0, 1.0)
  r = r0 + (r_end - r0) * frac
  # Symmetric widening: the width changes without moving the lane centre, so
  # this test isolates the taper/gore guard from the sign/monotone releases.
  grow = widen * np.clip(x / 45.0, 0.0, 1.0)
  return x, centre - width / 2.0 - grow / 2.0, centre + width / 2.0 + grow / 2.0, x, centre + r, centre


def _update(blend, r0, r_horizon=None, *, recenter=True, v=V, kappa=0.0, lane_mode=False,
            lane_change=False, steering=False, l_prob=0.9, r_prob=0.9, width=WIDTH,
            widen=0.0, centre_shift=0.0, enabled=False):
  ll_x, lll, rll, path_x, path_y, centre = _geometry(r0, r_horizon, v, kappa, width, widen,
                                                     centre_shift)
  return blend.update(enabled, lane_mode, v, l_prob, r_prob, ll_x, lll, rll,
                      T, path_x, path_y, lane_change, steering, recenter_enabled=recenter)


def _settle(blend, r0, r_horizon=None, frames=SETTLE, **kwargs):
  out = 0.0
  for _ in range(frames):
    out = _update(blend, r0, r_horizon, **kwargs)
  return out


def test_trace_separates_request_latch_and_residual_without_accumulating_old_reasons():
  blend = LaneCenterBlend()
  assert blend.recenter_checks == lcb.REC_DISABLED
  _update(blend, .20, .02)
  assert blend.recenter_checks & lcb.REC_ENTER
  _settle(blend, .20, .02)
  assert blend.recenter_active and blend.recenter_latched and blend.recenter_checks == 0
  _update(blend, .14, .01)
  assert blend.recenter_checks & lcb.REC_BELOW_ON
  assert not (blend.recenter_checks & lcb.REC_BELOW_OFF)
  assert not blend.recenter_active and blend.recenter_latched and blend.recenter_curvature != 0.
  _update(blend, .20, -.20, steering=True)
  assert blend.recenter_checks & lcb.REC_DRIVER
  assert blend.recenter_checks & lcb.REC_SIGN
  assert not blend.recenter_latched
  _update(blend, .2, .02, recenter=False)
  assert blend.recenter_checks == lcb.REC_DISABLED
  blend.reset()
  assert blend.recenter_checks == lcb.REC_DISABLED


def test_trace_reports_simultaneous_steering_curve_and_geometry_blocks():
  blend = LaneCenterBlend()
  blend._update_recenter(True, V, GATE_STEER, None, True, curve_block=True)
  assert blend.recenter_checks == lcb.REC_GATE | lcb.REC_CURVE | lcb.REC_NO_PROFILE | lcb.REC_DRIVER
  _settle(blend, .2, .02)
  blend.r_rate = .1
  _update(blend, .2, .02)
  assert blend.recenter_checks & lcb.REC_RATE_AWAY
  assert not blend.recenter_active


def _update_path(blend, r_curve, *, v=V, enabled=False, lane_mode=False, lane_change=False,
                 steering=False, l_prob=0.9, r_prob=0.9, width=WIDTH):
  """Drive the blend with an explicit r(t) profile instead of a linear ramp."""
  x = v * T
  centre = np.zeros_like(x)
  r = np.array([r_curve(float(t)) for t in T])
  lll = centre - width / 2.0
  rll = centre + width / 2.0
  return blend.update(enabled, lane_mode, v, l_prob, r_prob, x, lll, rll,
                      T, x, centre + r, lane_change, steering, recenter_enabled=True)


def _noisy_update(blend, r_series, *, enabled=False, v=V, width=WIDTH):
  """Feed an explicit per-frame raw r(t) profile with no noise of its own."""
  x = v * T
  centre = np.zeros_like(x)
  r = np.asarray(r_series, dtype=float)
  lll = centre - width / 2.0
  rll = centre + width / 2.0
  return blend.update(enabled, False, v, 0.9, 0.9, x, lll, rll,
                      T, x, centre + r, False, False, recenter_enabled=True)


def _return_r(r0, frac, noise=0.0, phase=0):
  """Monotone return from r0 over the horizon, plus alternating noise."""
  base = r0 * (1.0 - frac * np.clip(T / 3.0, 0.0, 1.0))
  if noise:
    sign = np.where((np.arange(len(T)) + phase) % 2 == 0, 1.0, -1.0)
    return base + noise * sign
  return base


def _drive_until(blend, step, pred, max_frames=200):
  """Run `step` until `pred(blend)`; return (frames_used, curvature_before_last)."""
  for n in range(max_frames):
    prev_k = blend.recenter_curvature
    step()
    if pred(blend):
      return n + 1, prev_k
  raise AssertionError('condition not reached within the frame budget')


@pytest.mark.parametrize("enabled", [False, True])
def test_smoothed_soft_checks_latch_a_noisy_return(enabled):
  """R4-1: alternating +/-0.04 m noise on a real return must not block entry.

  The raw mono/retract checks fail on the noise; the filtered plan still shows
  a monotone, sufficient retraction.
  """
  r0 = 0.4
  frac = 1.0
  # Confirm the premise: the raw checks fail on at least one frame.
  raw_failed = 0
  for phase in range(2):
    r_raw = _return_r(r0, frac, noise=0.04, phase=phase)
    _, mono_raw, retract_raw = recenter_return_checks(T, r_raw, float(r_raw[0]))
    if not mono_raw or not retract_raw:
      raw_failed += 1
  assert raw_failed, 'the test premise needs the raw checks to fail'

  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  frames = int(round(ENTER_HOLD_S / DT_MDL)) + 3
  for k in range(frames * 3):
    _noisy_update(blend, _return_r(r0, frac, noise=0.04, phase=k % 2), enabled=enabled)
  assert blend.recenter_latched, 'the smoothed plan is a real return; it must latch'
  assert blend.recenter_r_filt is not None


@pytest.mark.parametrize("enabled", [False, True])
def test_filter_step_matches_the_ema_constant(enabled):
  """R4-1: one frame moves the smoothed plan by DT/(tau+DT) of the gap."""
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  _noisy_update(blend, _return_r(0.4, 1.0), enabled=enabled)
  before = blend.recenter_r_filt.copy()
  r_next = _return_r(0.4, 0.0)
  _noisy_update(blend, r_next, enabled=enabled)
  alpha = DT_MDL / (REC_FILT_TAU + DT_MDL)
  expect = before + alpha * (r_next[T <= 3.0] - before)
  assert np.allclose(blend.recenter_r_filt, expect, atol=1e-12)


def test_smoothed_soft_checks_reject_a_holding_offset_with_noise():
  """A path that holds its offset (plus noise) is not a return, filtered or not."""
  for enabled in (False, True):
    blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
    for k in range(120):
      _noisy_update(blend, _return_r(0.4, 0.0, noise=0.04, phase=k % 2), enabled=enabled)
    assert not blend.recenter_latched
    assert blend.recenter_curvature == 0.0


@pytest.mark.parametrize("enabled", [False, True])
def test_sign_flip_still_releases_on_the_same_frame_with_the_filter(enabled):
  """The sign guard is raw: the filter must not delay a flip release."""
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  for k in range(20):
    _noisy_update(blend, _return_r(0.4, 1.0, noise=0.04, phase=k % 2), enabled=enabled)
  assert blend.recenter_latched

  # Flip the far end of the horizon's sign on this single frame.
  r = _return_r(0.4, 1.0, noise=0.0)
  r[T > 1.5] = -0.3
  _noisy_update(blend, r, enabled=enabled)
  assert not blend.recenter_latched, 'a raw sign flip must release immediately'
  assert blend.recenter_releases.get('sign', 0) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_filter_resets_after_a_hard_release(enabled):
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  for k in range(20):
    _noisy_update(blend, _return_r(0.4, 1.0, noise=0.04, phase=k % 2), enabled=enabled)
  assert blend.recenter_latched
  assert blend.recenter_r_filt is not None

  # Hard release by width: widen the lane beyond WIDTH_DELTA_MAX.
  x = V * T
  centre = np.zeros_like(x)
  r = _return_r(0.4, 1.0)
  grow = (WIDTH_DELTA_MAX + 0.3) * np.clip(x / 45.0, 0.0, 1.0)
  blend.update(enabled, False, V, 0.9, 0.9, x, centre - WIDTH / 2.0 - grow / 2.0,
               centre + WIDTH / 2.0 + grow / 2.0, T, x, centre + r, False, False,
               recenter_enabled=True)
  assert not blend.recenter_latched
  assert blend.recenter_releases.get('width', 0) == 1
  assert blend.recenter_r_filt is None, 'a hard release must drop the filter state'

  # And the next valid frame seeds it from the raw profile again.
  r_seed = _return_r(0.4, 1.0, noise=0.0)
  _noisy_update(blend, r_seed, enabled=enabled)
  assert blend.recenter_r_filt is not None
  # The profile only spans the 3 s horizon, so compare on that sub-grid.
  assert np.allclose(blend.recenter_r_filt, r_seed[T <= 3.0])


def test_profile_and_checks_match_sign_convention():
  ll_x, lll, rll, path_x, path_y, centre = _geometry(0.4, 0.1)
  t, r = recenter_profile(ll_x, (lll + rll) / 2.0, T, path_x, path_y)
  assert t is not None
  assert r[0] == pytest.approx(0.4)
  sign_ok, mono_ok, retract_ok = recenter_return_checks(t, r, float(r[0]))
  assert sign_ok and mono_ok and retract_ok

  # A positive r0 is a path right of centre; the correction must steer left.
  blend = LaneCenterBlend()
  _settle(blend, 0.4, 0.1)
  assert blend.recenter_active
  assert blend.recenter_curvature < 0.0

  blend = LaneCenterBlend()
  _settle(blend, -0.4, -0.1)
  assert blend.recenter_active
  assert blend.recenter_curvature > 0.0


def test_off_is_identical_and_exact_zero():
  for r0 in (0.0, 0.2, 0.5):
    blend = LaneCenterBlend(table=np.full(7, 0.1))
    before = blend.table.copy()
    out = _update(blend, r0, 0.0, recenter=False)
    assert out == 0.0
    assert blend.recenter_curvature == 0.0
    assert blend.recenter_active is False
    assert np.array_equal(blend.table, before)
    assert blend.gates == GATE_OFF

  # Turning the assist off after it was active steps it to exactly zero.
  blend = LaneCenterBlend()
  _settle(blend, 0.4, 0.1)
  assert blend.recenter_curvature != 0.0
  _update(blend, 0.4, 0.1, recenter=False)
  assert blend.recenter_curvature == 0.0
  assert blend.recenter_k == 0.0


def test_enter_debounce_requires_the_full_hold():
  blend = LaneCenterBlend()
  hold_frames = int(round(ENTER_HOLD_S / DT_MDL))
  _update(blend, 0.4, 0.1)
  assert not blend.recenter_latched
  for _ in range(hold_frames - 2):
    _update(blend, 0.4, 0.1)
    assert not blend.recenter_latched
  _update(blend, 0.4, 0.1)
  assert blend.recenter_latched
  assert blend.recenter_curvature != 0.0

  # One failing frame restarts the count.
  blend = LaneCenterBlend()
  for _ in range(hold_frames - 1):
    _update(blend, 0.4, 0.1)
  _update(blend, 0.05, 0.0)  # resets the streak
  for _ in range(hold_frames - 1):
    _update(blend, 0.4, 0.1)
  assert not blend.recenter_latched
  _update(blend, 0.4, 0.1)
  assert blend.recenter_latched


def test_hold_offset_does_not_activate():
  blend = LaneCenterBlend()
  for _ in range(60):
    _update(blend, 0.4, 0.4)
    assert blend.recenter_curvature == 0.0
    assert not blend.recenter_latched


def test_swinging_further_out_does_not_activate():
  blend = LaneCenterBlend()
  for _ in range(60):
    _update(blend, 0.4, 0.7)
    assert blend.recenter_curvature == 0.0


def test_sign_flip_inside_horizon_does_not_activate():
  x = V * T
  centre = np.zeros_like(x)
  path_y = np.where(T <= 1.5, 0.4, -0.3)
  blend = LaneCenterBlend()
  for _ in range(SETTLE):
    blend.update(False, False, V, 0.9, 0.9, x, centre - WIDTH / 2, centre + WIDTH / 2,
                 T, x, path_y, False, False, recenter_enabled=True)
    assert blend.recenter_curvature == 0.0


@pytest.mark.parametrize("r0", [0.10, 0.149])
def test_below_r_on_does_not_activate(r0):
  assert r0 < R_ON
  blend = LaneCenterBlend()
  _settle(blend, r0, 0.0, frames=60)
  assert blend.recenter_curvature == 0.0


@pytest.mark.parametrize("r0", [0.81, 1.0])
def test_above_r_max_does_not_activate(r0):
  blend = LaneCenterBlend()
  _settle(blend, r0, 0.2, frames=60)
  assert blend.recenter_curvature == 0.0


def test_gates_block_activation():
  cases = (
    {"lane_change": True},
    {"steering": True},
    {"v": 8.0},
    # 0.0026 * 25^2 = 1.63 m/s^2, above the widened LAT_ON = 1.5
    {"kappa": 0.0026},
    {"l_prob": 0.5},
    {"r_prob": 0.5},
    {"width": 2.0},
    {"lane_mode": True},
  )
  for kwargs in cases:
    blend = LaneCenterBlend()
    for _ in range(30):
      _update(blend, 0.4, 0.1, **kwargs)
      assert blend.recenter_curvature == 0.0, kwargs
    assert not blend.recenter_latched, kwargs


def test_width_delta_helper():
  ll_x, lll, rll, path_x, path_y, centre = _geometry(0.0, 0.0)
  assert recenter_width_delta(ll_x, lll, rll, V) == pytest.approx(0.0)
  ll_x, lll, rll, path_x, path_y, centre = _geometry(0.0, 0.0, widen=0.8)
  x_l = float(np.clip(V * 1.5, 15.0, 45.0))
  expected = 0.8 * np.clip(x_l / 45.0, 0.0, 1.0)
  assert recenter_width_delta(ll_x, lll, rll, V) == pytest.approx(expected)
  assert abs(recenter_width_delta(ll_x, lll, rll, V)) > WIDTH_DELTA_MAX


def test_widening_lane_blocks_entry():
  blend = LaneCenterBlend()
  _settle(blend, 0.4, 0.0, frames=60, widen=0.8)
  assert blend.recenter_curvature == 0.0
  assert not blend.recenter_latched
  assert blend.recenter_width_delta > WIDTH_DELTA_MAX


@pytest.mark.parametrize("enabled", [False, True])
def test_widening_lane_releases_a_latched_assist(enabled):
  blend = LaneCenterBlend(table=np.full(7, 0.1))
  _settle(blend, 0.4, 0.0, enabled=enabled)
  assert blend.recenter_latched
  before = blend.recenter_releases.get('width', 0)
  _settle(blend, 0.4, 0.0, frames=2, enabled=enabled, widen=0.8)
  assert not blend.recenter_latched
  assert blend.recenter_releases.get('width', 0) == before + 1
  assert blend.recenter_hold_s > 0.0


def test_monotone_tolerance_boundary():
  t = np.array([0.0, 1.0, 2.0, 3.0])
  r0 = 0.4
  r = np.array([r0, r0 - 0.10, r0 - 0.10 + R_MONO_TOL, r0 - 0.25])
  sign_ok, mono_ok, retract_ok = recenter_return_checks(t, r, r0)
  assert sign_ok and mono_ok and retract_ok

  r_bad = np.array([r0, r0 - 0.10, r0 - 0.10 + R_MONO_TOL + 0.002, r0 - 0.25])
  _, mono_ok_bad, _ = recenter_return_checks(t, r_bad, r0)
  assert not mono_ok_bad


def test_insufficient_retraction_does_not_activate():
  blend = LaneCenterBlend()
  _settle(blend, 0.20, 0.20 - RET_MIN + 0.01, frames=60)
  assert blend.recenter_curvature == 0.0


def test_caps_hold():
  for v in (11.2, 20.0, 33.3):
    blend = LaneCenterBlend()
    prev = 0.0
    for _ in range(200):
      _update(blend, 0.8, 0.0, v=v)
      k = blend.recenter_curvature
      assert abs(k) * v ** 2 <= LRA_ACC_MAX + 1e-9
      assert abs(k - prev) * v ** 2 <= LRA_JERK * DT_MDL + 1e-9
      prev = k
    assert abs(blend.recenter_curvature) > 0.0


def test_boost_is_stronger_than_the_model_alone():
  blend = LaneCenterBlend()
  _settle(blend, 0.4, 0.1, frames=200)
  assert blend.recenter_active
  y_m = 0.4 + (0.1 - 0.4) * 1.5 / 3.0
  length = float(np.clip(V * 1.5, 15.0, 45.0))
  expected = 2.0 * ((BOOST_S - 1.0) * y_m) / length ** 2
  assert blend.recenter_curvature == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("enabled", [False, True])
def test_inside_the_hysteresis_band_the_intent_drops_but_the_latch_holds(enabled):
  """R_ON..R_OFF is a dead band: no ACTIVE (that would leak) but no release."""
  blend = LaneCenterBlend(table=np.full(7, 0.1))
  _settle(blend, 0.4, 0.0, enabled=enabled)
  assert blend.recenter_latched
  assert blend.recenter_active
  k_prev = blend.recenter_curvature

  r_in_band = (R_ON + R_OFF) / 2.0
  _settle(blend, r_in_band, 0.0, frames=1, enabled=enabled)
  assert blend.recenter_latched, 'the latch must survive between R_OFF and R_ON'
  assert blend.recenter_active is False
  assert abs(blend.recenter_curvature) <= abs(k_prev) + 1e-12
  assert 'r_off' not in blend.recenter_releases

  # Still latched a second later: this is hysteresis, not a release.
  _settle(blend, r_in_band, 0.0, frames=1, enabled=enabled)
  assert blend.recenter_latched
  assert abs(r_in_band) < R_ON and abs(r_in_band) > R_OFF


def test_turn_off_is_slewed_not_stepped():
  blend = LaneCenterBlend()
  _settle(blend, 0.4, 0.0, frames=200)
  active_k = blend.recenter_curvature
  assert abs(active_k) > 0.0

  slew = LRA_JERK / V ** 2 * DT_MDL
  prev = active_k
  steps = 0
  for _ in range(400):
    _update(blend, R_OFF * 0.5, 0.0)  # below R_OFF: latch releases
    k = blend.recenter_curvature
    assert abs(k - prev) <= slew + 1e-12
    assert abs(k) <= abs(prev) + 1e-12
    prev = k
    steps += 1
    if k == 0.0:
      break
  assert steps > 1
  assert blend.recenter_curvature == 0.0


@pytest.mark.parametrize("enabled", [False, True])
def test_steer_hold_then_early_release_gives_zero(enabled):
  blend = LaneCenterBlend(table=np.full(7, 0.1))
  _settle(blend, 0.4, 0.0, enabled=enabled)
  assert blend.recenter_latched

  _settle(blend, 0.4, 0.0, frames=12, enabled=enabled, steering=True)  # 0.6 s hold
  assert blend.steer_block
  assert not blend.recenter_latched
  assert blend.recenter_active is False
  _settle(blend, 0.4, 0.0, frames=2, enabled=enabled, steering=True)
  assert blend.recenter_curvature == 0.0
  assert (blend.recenter_releases.get('steer', 0) +
          blend.recenter_releases.get('gate_steer', 0)) >= 1

  _settle(blend, 0.4, 0.0, frames=15, enabled=enabled)  # 0.75 s after release
  assert blend.steer_block
  assert not blend.recenter_latched
  assert blend.recenter_curvature == 0.0

  _settle(blend, 0.4, 0.0, frames=int(math.ceil(STEER_BLOCK_HOLD_S / DT_MDL)) + 25,
          enabled=enabled)
  assert not blend.steer_block
  assert blend.recenter_latched


@pytest.mark.parametrize("enabled", [False, True])
def test_centre_jump_gives_zero_for_its_hold(enabled):
  blend = LaneCenterBlend(table=np.full(7, 0.1))
  _settle(blend, 0.4, 0.0, enabled=enabled)
  assert blend.recenter_latched

  _settle(blend, 0.4, 0.0, frames=2, enabled=enabled, centre_shift=0.4)  # centre jumps 0.4 m
  assert blend.jump_t > 0.0
  assert not blend.recenter_latched
  assert blend.recenter_active is False
  # The intent is already 0; the previous curvature only slews down.
  for _ in range(2):
    _settle(blend, 0.4, 0.0, frames=1, enabled=enabled, centre_shift=0.4)
    assert blend.recenter_active is False
    assert blend.recenter_curvature == 0.0

  frames = int(round(JUMP_HOLD_S / DT_MDL)) - 5
  _settle(blend, 0.4, 0.0, frames=frames, enabled=enabled)
  assert not blend.recenter_latched
  assert blend.recenter_curvature == 0.0

  _settle(blend, 0.4, 0.0, frames=SETTLE + 5, enabled=enabled)
  assert blend.recenter_latched
  assert blend.recenter_curvature != 0.0


@pytest.mark.parametrize("reason", ['mono', 'sign', 'retract'])
def test_every_release_starts_the_hold_off(reason):
  blend = LaneCenterBlend()
  _settle(blend, 0.4, 0.0)
  assert blend.recenter_latched

  # Soft reasons (mono/retract) only release after EXIT_HOLD_S of failure.
  soft_frames = int(round(EXIT_HOLD_S / DT_MDL)) + 1
  if reason == 'mono':
    # A swing-out that still retracts overall: retract_ok passes, mono fails.
    for _ in range(soft_frames):
      r = np.where(T <= 1.0, 0.4 + 0.12 * np.clip(T / 1.0, 0.0, 1.0),
                   0.52 - 0.42 * np.clip((T - 1.0) / 2.0, 0.0, 1.0))
      _noisy_update(blend, r)
  elif reason == 'sign':
    x = V * T
    centre = np.zeros_like(x)
    path_y = np.where(T <= 1.5, 0.4, -0.3)
    blend.update(False, False, V, 0.9, 0.9, x, centre - WIDTH / 2, centre + WIDTH / 2,
                 T, x, path_y, False, False, recenter_enabled=True)
  else:
    # A profile that stops retracting. The smoothed check needs time to see the
    # missing retraction, so drive until the release instead of counting frames.
    _drive_until(blend, lambda: _noisy_update(blend, np.full(len(T), 0.2)),
                 lambda b: not b.recenter_latched)

  assert not blend.recenter_latched
  if reason == 'mono':
    # The swing-out also trips the rate check, so the label is whichever soft
    # condition happened to be checked first; this test is about the hold-off.
    soft = {'mono', 'retract', 'rate'}
    assert sum(blend.recenter_releases.get(k, 0) for k in soft) == 1
    assert sum(blend.recenter_releases.values()) == 1
  else:
    assert blend.recenter_releases.get(reason, 0) == 1
  assert 0.0 < blend.recenter_hold_s <= R_REENTER_S

  # The hold-off blocks re-entry even though the entry condition holds again.
  _settle(blend, 0.4, 0.0, frames=max(1, int(round(R_REENTER_S / DT_MDL)) - 1))
  assert not blend.recenter_latched
  _settle(blend, 0.4, 0.0, frames=SETTLE)
  assert blend.recenter_latched


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("soft", ['retract', 'rate'])
def test_a_soft_frame_stops_output_but_keeps_the_latch(soft, enabled):
  """R3-1/R4-1: a failing soft frame zeroes the target at once, latch survives."""
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  _settle(blend, 0.4, 0.0, enabled=enabled)
  assert blend.recenter_latched
  assert blend.recenter_curvature != 0.0
  k_before = blend.recenter_curvature
  releases_before = dict(blend.recenter_releases)

  if soft == 'retract':
    # A profile that stops returning. The smoothed check needs a few frames to
    # show the missing retraction, so wait for the first filtered failure and
    # compare the output with the frame just before it.
    def step():
      _noisy_update(blend, np.full(len(T), 0.4), enabled=enabled)

    _, k_before = _drive_until(blend, step, lambda b: b.recenter_soft_s > 0.0)
  else:
    # Rate away: r at 1.5 s grows 0.02 m per frame (0.4 m/s after the filter)
    # while |r(3 s)| keeps shrinking, so every *other* check still passes and
    # rate_away is the only failing condition.
    r0 = [0.4]

    def r_curve(t):
      rise = 0.02 * np.clip(t / 1.5, 0.0, 1.0)
      fall = 0.1 * np.clip((t - 1.5) / 1.5, 0.0, 1.0)
      return r0[0] + rise - fall

    # EXIT_HOLD_S is 0.2 s (4 frames); stay strictly under it.
    for _ in range(int(round(EXIT_HOLD_S / DT_MDL)) - 1):
      r0[0] += 0.02
      _update_path(blend, r_curve, enabled=enabled)

  assert blend.recenter_latched, f'{soft}: a single soft frame must not release'
  assert blend.recenter_active is False, f'{soft}: intent must be False when target_k is 0'
  assert abs(blend.recenter_curvature) < abs(k_before), f'{soft}: output must slew down at once'
  assert blend.recenter_releases == releases_before


@pytest.mark.parametrize("enabled", [False, True])
def test_soft_failure_shorter_than_exit_hold_resumes_without_a_new_wait(enabled):
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  _settle(blend, 0.4, 0.0, enabled=enabled)
  assert blend.recenter_latched

  # Fail the soft check for one frame less than EXIT_HOLD_S from its first
  # filtered failure, then return to a good return.
  def fail_step():
    _settle(blend, 0.4, 0.9, frames=1, enabled=enabled)

  used, _ = _drive_until(blend, fail_step, lambda b: b.recenter_soft_s > 0.0)
  assert blend.recenter_latched
  fail_frames = max(1, int(round(EXIT_HOLD_S / DT_MDL)) - 1)
  _settle(blend, 0.4, 0.9, frames=max(0, fail_frames - used), enabled=enabled)
  assert blend.recenter_latched

  _settle(blend, 0.4, 0.0, frames=1, enabled=enabled)
  # No new 0.2 s entry wait: the latch never dropped.
  assert blend.recenter_latched
  assert blend.recenter_active is True
  assert abs(blend.recenter_curvature) > 0.0


@pytest.mark.parametrize("enabled", [False, True])
def test_soft_failure_for_exit_hold_releases_with_the_hold_off(enabled):
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  _settle(blend, 0.4, 0.0, enabled=enabled)
  assert blend.recenter_latched

  # Reach the first filtered failure, then one frame less than the deadline.
  def fail_step():
    _settle(blend, 0.4, 0.9, frames=1, enabled=enabled)

  used, _ = _drive_until(blend, fail_step, lambda b: b.recenter_soft_s > 0.0)
  deadline = int(round(EXIT_HOLD_S / DT_MDL))
  assert deadline > used
  _settle(blend, 0.4, 0.9, frames=deadline - 1 - used, enabled=enabled)
  assert blend.recenter_latched
  _settle(blend, 0.4, 0.9, frames=1, enabled=enabled)
  assert not blend.recenter_latched
  soft = {'mono', 'retract', 'rate'}
  assert sum(blend.recenter_releases.get(k, 0) for k in soft) == 1
  assert 0.0 < blend.recenter_hold_s <= R_REENTER_S


def test_above_r_max_release_starts_the_hold_off():
  blend = LaneCenterBlend()
  _settle(blend, 0.4, 0.0)
  assert blend.recenter_latched
  # Prime r_rate with the new geometry first, so the release is r_max and not
  # the rate criterion.
  _settle(blend, 0.85, 0.3, frames=3, recenter=False)
  blend.recenter_latched = True
  blend.recenter_hold_s = 0.0
  _settle(blend, 0.85, 0.3, frames=2)
  assert not blend.recenter_latched
  assert blend.recenter_releases.get('r_max', 0) == 1
  assert 0.0 < blend.recenter_hold_s <= R_REENTER_S


def test_assist_runs_with_blend_disabled_and_leaves_blend_outputs_off():
  blend = LaneCenterBlend(table=np.full(7, 0.1))
  _settle(blend, 0.4, 0.1)
  assert blend.recenter_curvature != 0.0
  assert blend.curvature == 0.0
  assert blend.offset == 0.0
  assert blend.w == 0.0

  ref = LaneCenterBlend(table=np.full(7, 0.1))
  _settle(ref, 0.4, 0.1, recenter=False)
  assert ref.curvature == blend.curvature == 0.0
  assert np.array_equal(ref.table, blend.table)


def test_blend_enabled_output_unchanged_by_assist_off():
  on = LaneCenterBlend()
  off = copy.deepcopy(on)
  x, lll, rll, path_x, path_y, centre = _geometry(0.4, 0.1)
  for _ in range(100):
    a = on.update(True, False, V, 0.9, 0.9, x, lll, rll, T, path_x, path_y, False, False,
                  recenter_enabled=False)
    b = off.update(True, False, V, 0.9, 0.9, x, lll, rll, T, path_x, path_y, False, False)
    assert a == b
  assert on.recenter_curvature == 0.0


BLEND_FIELDS = ('w', 'offset', 'curvature', 'gates', 'e', 'kappa_road', 'e_prev', 'r_prev',
                'r_rate', 'r_far', 'r_dev', 'lane_change_t', 'jump_t', 'avoid_clear_t',
                'steer_held_s', 'steer_block', 'steer_release_s', 'table', 'r_base')


def test_random_two_thousand_frames_match_the_base_blend_path():
  """LRA off matches default update across random enabled toggles; LRA on leaves enabled blend fields identical."""
  rng = np.random.default_rng(146)
  cur = LaneCenterBlend(table=np.full(7, 0.05))
  ref = LaneCenterBlend(table=np.full(7, 0.05))
  on_no_lra = LaneCenterBlend(table=np.full(7, 0.05))
  on_with_lra = LaneCenterBlend(table=np.full(7, 0.05))

  r0 = 0.0
  r_h = 0.0
  kappa = 0.0
  width = WIDTH
  for frame in range(2000):
    if frame % 20 == 0:
      r0 = float(rng.uniform(-0.6, 0.6))
      r_h = float(r0 + rng.uniform(-0.25, 0.05))
      kappa = float(rng.choice([0.0, 0.0, 0.0005, -0.0005, 0.003, -0.003, 0.025]))
      width = float(rng.uniform(2.2, 4.6))
    v = float(rng.uniform(4.0, 34.0))
    l_prob = float(rng.uniform(0.3, 1.0))
    r_prob = float(rng.uniform(0.3, 1.0))
    lane_mode = bool(rng.random() < 0.15)
    lane_change = bool(rng.random() < 0.10)
    steering = bool(rng.random() < 0.10)
    enabled = bool(rng.random() < 0.80)
    x = v * T
    centre = kappa * x ** 2 / 2.0
    frac = np.clip(T / 3.0, 0.0, 1.0)
    path_y = centre + r0 + (r_h - r0) * frac
    lll = centre - width / 2.0
    rll = centre + width / 2.0

    a = cur.update(enabled, lane_mode, v, l_prob, r_prob, x, lll, rll, T, x, path_y,
                   lane_change, steering, recenter_enabled=False)
    b = ref.update(enabled, lane_mode, v, l_prob, r_prob, x, lll, rll, T, x, path_y,
                   lane_change, steering)
    assert a == b, frame
    c0 = on_no_lra.update(True, lane_mode, v, l_prob, r_prob, x, lll, rll, T, x, path_y,
                          lane_change, steering, recenter_enabled=False)
    c1 = on_with_lra.update(True, lane_mode, v, l_prob, r_prob, x, lll, rll, T, x, path_y,
                            lane_change, steering, recenter_enabled=True)
    assert c0 == c1, frame
    for name in BLEND_FIELDS:
      av, bv = getattr(cur, name), getattr(ref, name)
      ov0, ov1 = getattr(on_no_lra, name), getattr(on_with_lra, name)
      if isinstance(av, np.ndarray):
        assert np.array_equal(av, bv), (frame, name)
        assert np.array_equal(ov0, ov1), (frame, name)
      else:
        assert av == bv, (frame, name)
        assert ov0 == ov1, (frame, name)

  assert cur.recenter_curvature == 0.0


def test_table_roundtrip_unchanged():
  table = np.array([0.1, -0.2, 0.3, 0.0, -0.1, 0.25, -0.05])
  assert np.allclose(load_table(dump_table(table)), table)
  assert np.array_equal(load_table(''), np.zeros(7))
  assert np.array_equal(load_table('[0.9,0.9,0.9,0.9,0.9,0.9,0.9]'), np.zeros(7))
  assert np.allclose(load_table(json.dumps({"v": lcb.MAP_VERSION, "t": [0.9] * 7})), np.full(7, 0.30))


def test_steer_gate_bit_is_used_in_both_branches():
  """The blend gate field stays GATE_OFF when the blend is off; the assist must
  still see the steer bit.  Latching then holding the wheel releases it."""
  assert GATE_STEER == 256
  for enabled in (False, True):
    blend = LaneCenterBlend(table=np.full(7, 0.1))
    _settle(blend, 0.4, 0.0, enabled=enabled)
    assert blend.recenter_latched
    _settle(blend, 0.4, 0.0, frames=12, enabled=enabled, steering=True)
    assert blend.steer_block
    assert not blend.recenter_latched
    assert blend.recenter_active is False
    if enabled:
      assert blend.gates & GATE_STEER
    else:
      assert blend.gates == GATE_OFF

  # And the steer bit alone blocks entry from a fresh state.
  for enabled in (False, True):
    blend = LaneCenterBlend()
    _settle(blend, 0.4, 0.0, frames=60, enabled=enabled, steering=True)
    assert not blend.recenter_latched
    assert blend.recenter_curvature == 0.0


def _curved_update(blend, r0, *, lat_on, v=V, enabled=False, frames=1, side=1.0):
  """Feed a straight road whose |kappa_road| * v^2 equals `lat_on` and return the last out."""
  # centre = kappa * x^2 / 2, so the model needs the matching path-y curve.
  kappa = side * lat_on / v ** 2
  x = v * T
  centre = kappa * x ** 2 / 2.0
  frac = np.clip(T / 3.0, 0.0, 1.0)
  r = r0 * (1.0 - frac)
  lll = centre - WIDTH / 2.0
  rll = centre + WIDTH / 2.0
  out = 0.0
  for _ in range(frames):
    out = blend.update(enabled, False, v, 0.9, 0.9, x, lll, rll, T, x, path_y_from(r, centre),
                       False, False, recenter_enabled=True)
  return out


def path_y_from(r, centre):
  return centre + r


@pytest.mark.parametrize("enabled", [False, True])
def test_medium_curve_allows_the_assist(enabled):
  """R5-1: a medium curve (1.2 m/s^2 with LAT_ON = 1.5) is inside the LRA limit."""
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  _curved_update(blend, 0.4, lat_on=LAT_ON - 0.3, enabled=enabled, frames=SETTLE + 2)
  assert blend.recenter_latched
  assert blend.recenter_curvature != 0.0


@pytest.mark.parametrize("enabled", [False, True])
def test_sharp_curve_blocks_entry(enabled):
  """R5-1: 1.6 m/s^2 (above LAT_ON = 1.5) is still a hold."""
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  _curved_update(blend, 0.4, lat_on=LAT_ON + 0.1, enabled=enabled, frames=SETTLE + 2)
  assert not blend.recenter_latched
  assert blend.recenter_curvature == 0.0
  assert blend.recenter_curve_block is True


@pytest.mark.parametrize("enabled", [False, True])
def test_sharp_curve_releases_with_the_curve_reason(enabled):
  """R5-2: a latched assist entering a sharp curve releases as 'curve' and slews out."""
  blend = LaneCenterBlend(table=np.full(7, 0.1)) if enabled else LaneCenterBlend()
  _curved_update(blend, 0.4, lat_on=LAT_ON - 0.3, enabled=enabled, frames=SETTLE + 2)
  assert blend.recenter_latched
  k_before = blend.recenter_curvature
  assert k_before != 0.0
  _curved_update(blend, 0.4, lat_on=LAT_ON + 0.1, enabled=enabled, frames=1)
  assert not blend.recenter_latched
  assert blend.recenter_releases.get('curve', 0) == 1
  assert blend.recenter_active is False
  # The output slews down at the jerk cap rather than stepping to zero.
  assert abs(blend.recenter_curvature) < abs(k_before)
  _curved_update(blend, 0.4, lat_on=LAT_ON + 0.1, enabled=enabled, frames=3)
  assert blend.recenter_curvature == 0.0


def test_curve_limit_is_lra_only():
  """KAPPA_MAX/GATE_CURVE belong to the blend and must not move with LAT_ON."""
  from openpilot.selfdrive.controls.lib import lane_center_blend as lcb
  assert lcb.LAT_ON == 1.5
  assert lcb.KAPPA_MAX == 0.02
  assert lcb.GATE_CURVE == 64


def test_lane_recenter_assist_is_on_by_default():
  """L1: the shipped default must read as enabled in the runtime and the UI."""
  import json
  from pathlib import Path

  # parents: tests -> controls -> selfdrive -> openpilot
  root = Path(__file__).resolve().parents[3]
  keys = (root / 'common' / 'params_keys.h').read_text(encoding='utf-8')
  assert '{"LaneRecenterAssist", {PERSISTENT, INT, "1"}}' in keys

  catalog = json.loads((root / 'selfdrive' / 'carrot_settings.json').read_text(encoding='utf-8'))
  entry = next(p for p in catalog['params'] if p['name'] == 'LaneRecenterAssist')
  assert entry['default'] == 1
  # The title carries the default in parentheses, as the settings UI shows it.
  assert entry['title'].endswith('(1)') and entry['etitle'].endswith('(1)')
  # The planner reads > 0, so the shipped default enables the assist.
  assert int(entry['default']) > 0
