import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.selfdrive.carrot.route_speed import (
  NaviBends, RouteBendLimit, RouteGeometry, backward_route_speed, route_bend_speed, route_curvatures, route_horizon, route_turn_speed_preview,
)


def lonlat(points):
  scale = 40008000 / 360
  return [(127. + x / (scale * math.cos(math.radians(37.))), 37. + y / scale) for x, y in points]


def resample(points):
  xy = np.asarray(points, dtype=float)
  s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
  at = np.arange(0., s[-1] + 1e-6, 10.)
  return np.column_stack([np.interp(at, s, xy[:, i]) for i in (0, 1)])


@pytest.mark.parametrize('angle', [0., .5, 1., 2.])
def test_straight_heading_and_point_spacing_do_not_create_curve(angle):
  p = [(d * math.cos(angle), d * math.sin(angle)) for d in (0, 10, 21, 100, 500, 900)]
  g = RouteGeometry(lonlat(p))
  for at in (0, 100, 420, 700):
    _, _, speeds = g.speeds(at, 300, 0)
    assert np.min(speeds) > 299.9


@pytest.mark.parametrize('radius', [30., 60., 200., 400., 800.])
def test_sustained_circle_keeps_actual_curvature(radius):
  theta = np.arange(0., min(math.pi, 600 / radius), 1 / radius)
  p = resample(np.column_stack((radius * np.sin(theta), radius * (1 - np.cos(theta)))))
  k = route_curvatures(p)
  # Independent analytic radius, not another copy of the estimator.
  assert len(k)
  assert np.allclose(k, 1 / radius, rtol=.035, atol=1e-5)


def test_only_isolated_gentle_kink_is_relaxed():
  p = resample([(0, 0), (240, 0), (500, 260 * math.tan(math.radians(6)))])
  k = route_curvatures(p)
  # A six-degree angular vertex yields about 0.0026/m in the 80 m estimator.
  assert max(k) < .0015
  assert max(k) > .001  # Bounded relaxation, never declare it a straight.


def test_trimmed_route_keeps_supported_future_curve_and_conservative_boundary():
  tail = [(240, 0), (500, 260 * math.tan(math.radians(6)))]
  full = RouteGeometry(lonlat([(0, 0), *tail]))
  trimmed = RouteGeometry(lonlat([(200, 0), *tail]))
  _, _, expected = full.speeds(200., 300., 0.)
  _, _, actual = trimmed.speeds(0., 300., 0.)
  # The first 40 m lack past support: one-sided estimation is conservative.
  # Where the centred support is available, the same physical curve is kept.
  assert actual[4:] == pytest.approx(expected[4:], abs=.01)
  assert route_turn_speed_preview(actual, 10., 30.) <= route_turn_speed_preview(expected, 10., 30.)


@pytest.mark.parametrize('amplitude', [10., 20., 40.])
def test_s_bend_does_not_cancel_opposite_turns(amplitude):
  p = resample([(0, 0), (150, 0), (190, amplitude), (230, 0), (380, 0)])
  k = route_curvatures(p)
  assert max(k) > .006


@pytest.mark.parametrize('radius', [10., 20., 40.])
def test_hairpin_and_short_destination_still_limit_speed(radius):
  theta = np.linspace(0, math.pi, 100)
  p = [(0, d) for d in range(0, 101, 5)]
  p += [(radius * (1 - math.cos(t)), 100 + radius * math.sin(t)) for t in theta[1:]]
  g = RouteGeometry(lonlat(p))
  _, _, speeds = g.speeds(90., 300., 0.)
  assert min(speeds) < 45.
  assert g.speeds(g.distance[-1], 300., 0.)[2].size == 0


def test_collinear_reversal_is_not_straight():
  points = resample([(0, 0), (100, 0), (0, 0)])
  assert max(route_curvatures(points)) >= math.pi / 80.


def test_distance_braking_obeys_deceleration_and_releases_past_curve():
  speeds = [130.] * 30 + [40.] * 20 + [130.] * 30
  out = backward_route_speed(speeds, 10., 1.5)
  assert out[0] == pytest.approx(min(130., math.sqrt((40 / 3.6) ** 2 + 2 * 1.5 * 300) * 3.6))
  assert max(out[30:50]) == 40.
  assert min(out[50:]) == 130.
  assert route_turn_speed_preview(speeds[49:], 10., 30.) == pytest.approx(40.)
  assert route_turn_speed_preview(speeds[50:], 10., 30.) == pytest.approx(130.)


def test_geometric_curve_exit_does_not_keep_past_speed_limit():
  r = 40.
  theta = np.linspace(0, math.pi / 2, 100)
  path = [(r * math.sin(t), r * (1 - math.cos(t))) for t in theta]
  path += [(r, r + d) for d in range(10, 401, 10)]
  g = RouteGeometry(lonlat(path))
  end = float(g.distance[99])
  _, _, inside = g.speeds(max(0, end - 40), 300, 0)
  _, _, outside = g.speeds(end + .01, 300, 0)
  assert min(inside) < 60.
  assert route_turn_speed_preview(outside, 10., 20.) > 299.9


def test_right_angle_low_target_is_at_corner_not_start_of_support_window():
  g = RouteGeometry(lonlat([(0, 0), (300, 0), (300, 300)]))
  _, offsets, speeds = g.speeds(100., 400., 0.)
  low = offsets[:len(speeds)][speeds < 22.]
  assert len(low) and min(low) >= 190.
  assert min(low) <= 200.
  assert g.speeds(311., 200., 0.)[2].min() > 299.


@pytest.mark.parametrize('radius', [30., 60., 200., 400.])
def test_centered_speed_table_preserves_sustained_arc(radius):
  theta = np.arange(0., min(math.pi, 1000 / radius), 1 / radius)
  g = RouteGeometry(lonlat(np.column_stack((radius * np.sin(theta), radius * (1 - np.cos(theta))))))
  _, _, speeds = g.speeds(50., 100., 0.)
  expected = np.interp(1 / radius, [0., 1/800, 1/670, 1/560, 1/440, 1/360, 1/265, 1/190, 1/135, 1/85, 1/55, 1/30, 1/25],
                       [300, 150, 120, 110, 100, 90, 80, 70, 60, 50, 40, 15, 5])
  assert np.allclose(speeds, expected, rtol=.06)


@pytest.mark.parametrize('points', [[(0, 0), (0, 0), (500, 0)], [(0, 0), (0, 0)], [(0, 0), (5, 0)]])
def test_duplicate_points_and_short_routes(points):
  g = RouteGeometry(lonlat(points))
  xy, distances, speeds = g.speeds(0., 300., 50.)
  assert np.isfinite(xy).all() and np.isfinite(speeds).all()
  assert distances[-1] <= 300.


def test_horizon_covers_braking_and_lead_but_bounds_work():
  assert route_horizon(0., 1.5) == 300.
  assert route_horizon(100 / 3.6, 1.5) > 470.
  assert route_horizon(100., .1) == 800.


@pytest.mark.parametrize('length', [300., 377., 438., 700.])
def test_first_long_segment_clips_without_false_return(length):
  from openpilot.selfdrive.carrot.carrot_man import get_path_after_distance, haversine
  p = lonlat([(0, 0), (length, 0), (length + 50, 10)])
  path, index, closest = get_path_after_distance(0, p, p[0], 300.)
  assert index == 0 and closest == p[0]
  distance = sum(haversine(*a, *b) for a, b in zip(path, path[1:], strict=False))
  assert distance == pytest.approx(300., abs=.02)
  assert all(b[0] >= a[0] for a, b in zip(path, path[1:], strict=False))
  assert all(q[1] == p[0][1] for q in path)


def test_destination_and_uturn_matching_keep_route_order():
  from openpilot.selfdrive.carrot.carrot_man import get_path_after_distance
  p = lonlat([(0, 0), (100, 0), (100, 6), (0, 6)])
  path, index, _ = get_path_after_distance(0, p, lonlat([(50, 2)])[0], 300.)
  assert index == 0 and path[-1] == p[-1]
  assert p[1] in path and p[2] in path  # Do not jump to the nearby returning leg.
  short, _, _ = get_path_after_distance(0, lonlat([(0, 0), (25, 0)]), p[0], 300.)
  assert len(short) == 2


@pytest.mark.parametrize('phase', [0., 2.5, 5., 7.5])
@pytest.mark.parametrize('side', [-1., 1.])
def test_compact_multi_vertex_turn_is_not_smoothed_into_fast_curve(phase, side):
  # Anonymous shape: most of a city turn is concentrated into 25 m, with
  # another bend at the exit. An 80 m chord hides its tight inner radius.
  points = [(0., 0.), (300., 0.)]
  heading = 0.
  for turn, length in [(-38.6, 8.5), (-11.1, 6.), (-10.2, 26.), (-24.7, 200.)]:
    heading += side * math.radians(turn)
    x, y = points[-1]
    points.append((x + length * math.cos(heading), y + length * math.sin(heading)))
  g = RouteGeometry(lonlat(points))
  _, offsets, speeds = g.speeds(200. + phase, 300., 70.)
  targets = np.maximum(18., speeds * 1.17)
  assert min(targets) <= 25.
  assert offsets[np.argmin(targets)] <= 120.
  assert g.speeds(342., 100., 70.)[2].min() > 299.


@pytest.mark.parametrize('angle', [6., 12., 20., 29.])
def test_short_window_does_not_amplify_small_map_kinks(angle):
  g = RouteGeometry(lonlat([(0, 0), (300, 0), (600, 300 * math.tan(math.radians(angle)))]))
  # A short-window fit would greatly increase curvature even for map noise.
  # These cases must retain the same broad-window result.
  _, _, speeds = g.speeds(200., 300., 0.)
  context = resample([(0, 0), (300, 0), (600, 300 * math.tan(math.radians(angle)))])
  from openpilot.selfdrive.carrot.route_speed import V_CURVE_LOOKUP_BP, V_CRUVE_LOOKUP_VALS
  expected = np.interp(max(route_curvatures(context)), V_CURVE_LOOKUP_BP, V_CRUVE_LOOKUP_VALS)
  assert min(speeds) == pytest.approx(expected, abs=.01)


TURN = math.radians(60)


def bend_route(radius, straight=1500., spacing=50., noise=0.):
  """Straight, one bend, straight; vertices as sparse as in the app's route."""
  length = 2 * straight + radius * TURN
  s = np.arange(0., length + spacing, spacing)
  arc = np.clip(s - straight, 0., radius * TURN) / radius
  x = np.minimum(s, straight) + radius * np.sin(arc) + np.maximum(s - straight - radius * TURN, 0.) * np.cos(TURN)
  y = radius * (1 - np.cos(arc)) + np.maximum(s - straight - radius * TURN, 0.) * np.sin(TURN)
  y = y + noise * np.where(np.arange(len(s)) % 2, 1., -1.)
  return RouteGeometry(lonlat(np.column_stack((x, y))))


@pytest.mark.parametrize('radius', [200., 300., 500.])
def test_bend_radius_from_sparse_vertices(radius):
  k = bend_route(radius).bends(1500., radius * TURN)
  assert np.max(k) == pytest.approx(1 / radius, rel=.12)


def test_vertex_noise_on_a_straight_is_not_a_bend():
  # 1 m sideways error on vertices 50 m apart.
  k = bend_route(1e9, noise=1.).bends(100., 800.)
  assert np.max(k) < 1 / 1500


@pytest.mark.parametrize('kph', [80., 100., 125.])
def test_bend_speed_slows_gently_before_the_bend(kph):
  v, budget, geometry = kph / 3.6, 2.0, bend_route(250.)
  target = math.sqrt(budget * 250.) * 3.6

  def limit(at, **kw):
    return route_bend_speed(geometry, at, v, 1.0, budget, **kw)

  assert limit(100.) > kph  # far away: no limit
  if kph > target + 5.:
    assert limit(1550.) == pytest.approx(target, rel=.06)
    onset = next(at for at in np.arange(300., 1500., 10.) if limit(at) < kph)
    needed = (v ** 2 - (target / 3.6) ** 2) / 2.0
    assert needed < 1500. - onset < needed + 4 * v + 80.  # 1 m/s2 plus response time, not earlier
  # Bends behind the next turn instruction belong to the route-turn speed.
  assert limit(1100., next_turn_m=200.) > kph
  # Once the bend is behind, the limit is gone.
  assert limit(1500. + 250. * TURN + 90.) > kph


def test_bend_speed_uses_floor_and_displayed_speed():
  wide = bend_route(250.)
  assert route_bend_speed(wide, 1600., 20., 1.0, 2.0, lower_limit_kph=90.) == pytest.approx(90.)
  assert route_bend_speed(wide, 1600., 20., 1.0, 2.0, lower_limit_kph=90., speed_ratio=.95) == pytest.approx(90.)
  base = route_bend_speed(wide, 1600., 20., 1.0, 2.0)
  assert route_bend_speed(wide, 1600., 20., 1.0, 2.0, speed_ratio=.95) == pytest.approx(base / .95)


@pytest.mark.parametrize('to_turn', [-20., 0., 30., 100., 300., 550.])
def test_exit_behind_the_next_turn_instruction_does_not_slow_the_car(to_turn):
  # The exit turns off by 90 degrees; the driver may stay on the straight road.
  exit_road = RouteGeometry(lonlat([(x, 0.) for x in np.arange(0., 1001., 50.)] + [(1000., y) for y in np.arange(50., 501., 50.)]))
  assert route_bend_speed(exit_road, 1000. - to_turn, 33., 1.0, 2.0, next_turn_m=to_turn) >= 300.
  assert route_bend_speed(exit_road, 1000. - to_turn, 33., 1.0, 2.0) < 119.


def test_lifting_off_the_gas_starts_a_new_ramp():
  smooth, out = RouteBendLimit(), []
  for i in range(400):  # the driver goes from 80 to 115 km/h in the bend, then lifts off
    out.append(smooth.update(80., 100. + i * .05, min(80. + i * .2, 115.), 1., gas=i < 300))
  assert 114.5 < out[299] <= 115. and 114.5 < out[300] <= 115.
  assert np.min(np.diff(out[299:])) >= -3.6 * .05 - 1e-9
  assert out[-1] < 100.
  # Also when the app refreshes its route at that moment.
  smooth = RouteBendLimit()
  smooth.update(80., 100., 80., 1.)
  assert smooth.update(None, 100.05, 115., 1., gas=True) == 115.


def drive_bend_limit(limits, kph=120., deceleration=1., dt=.05):
  """The limit for one raw value per frame; None = the app has no route in that frame."""
  smooth = RouteBendLimit()
  return [smooth.update(limit, 100. + i * dt, kph, deceleration) for i, limit in enumerate(limits)]


def test_bend_that_appears_at_once_starts_from_the_own_speed():
  out = drive_bend_limit([300.] * 20 + [80.] * 400)
  assert out[19] == 300.
  assert 119. < out[20] <= 120.
  assert np.min(np.diff(out[20:])) >= -3.6 * .05 - 1e-9  # 1 m/s2, not a step
  assert out[-1] == 80.
  # A limit above the own speed needs no ramp, and the end of a limit no delay.
  assert drive_bend_limit([80.] * 5 + [300.])[-1] == 300.
  assert drive_bend_limit([300.] * 5 + [130.])[-1] == 130.


def test_route_refresh_does_not_release_the_limit():
  # 1.2 s without a route, then the same bend again.
  out = drive_bend_limit([100.] * 200 + [None] * 24 + [99.] * 5)
  assert max(out[150:]) == 100.
  # The route is gone for good: free after 1.5 s.
  gone = drive_bend_limit([100.] * 200 + [None] * 40)
  assert gone[200 + 28] == 100. and gone[-1] == 300.
  assert drive_bend_limit([None] * 3) == [300.] * 3


def test_ramp_does_not_delay_an_ordinary_approach():
  geometry, v, at, smooth, now = bend_route(250.), 110. / 3.6, 700., RouteBendLimit(), 100.
  while at < 1500.:
    raw = route_bend_speed(geometry, at, v, 1.0, 2.0)
    speed = smooth.update(raw, now, v * 3.6, 1.0)
    assert speed < max(raw, v * 3.6 - 3.) + 3.
    v = max(v - 1.2 * .05, speed / 3.6) if speed < v * 3.6 else v
    at += v * .05
    now += .05
  assert v * 3.6 == pytest.approx(math.sqrt(500.) * 3.6, rel=.06)


def navi_bend(count, distance=0., start=0., length=0., radius=0.):
  return NS(naviBendCount=count, naviDistance=distance, naviBendStart=start, naviBendLength=length, naviBendRadius=radius)


def test_navigation_bend_slows_in_time_holds_through_the_bend_and_releases():
  bends, v = NaviBends(), 110. / 3.6
  bends.update(navi_bend(0))
  assert bends.speed(v, 1.0, 2.0) == 300.
  bend = {'start': 1000., 'length': 200., 'radius': 250.}
  curve = math.sqrt(2.0 * 250. * .87) * 3.6
  ceiling = []
  for distance in range(0, 1400, 10):
    bends.update(navi_bend(1, float(distance), **bend))
    ceiling.append(bends.speed(v, 1.0, 2.0))
  assert ceiling[20] > 130.    # 800 m before it
  assert np.all(np.diff(ceiling[:100]) <= 1e-9)
  assert ceiling[99:120] == pytest.approx([curve] * 21)
  assert ceiling[121:] == [300.] * 19
  assert bends.bends == [(1000., 1200., 250.)]


def test_navigation_bend_uses_the_same_settings_as_the_camera_limit():
  bends = NaviBends()
  bends.update(navi_bend(1, 1000., 990., 100., 250.))
  assert bends.speed(20., 1.0, 1.0) == pytest.approx(math.sqrt(250. * .87) * 3.6)
  assert bends.speed(20., 1.0, 1.0, lower_limit_kph=60.) == pytest.approx(60.)
  assert bends.speed(20., 1.0, 1.0, lower_limit_kph=60., speed_ratio=.95) == pytest.approx(60.)
  assert bends.speed(20., 1.0, 1.0, speed_ratio=.95) == pytest.approx(math.sqrt(250. * .87) * 3.6 / .95)


def test_navigation_messages_start_again_near_the_car():
  bends = NaviBends()
  for count, start in enumerate((300., 600., 900.), 1):
    bends.update(navi_bend(count, 0., start, 50., 200.))
    bends.update(navi_bend(count, 0., start, 50., 200.))    # published at 100 Hz until the next one
  assert [bend[0] for bend in bends.bends] == [300., 600., 900.]
  bends.update(navi_bend(4, 0., 500., 50., 900.))    # another road from 500 m on
  assert [bend[0] for bend in bends.bends] == [300., 500.]
  bends.update(navi_bend(5, 400., 700., 50., 900.))    # the first one is passed
  assert [bend[0] for bend in bends.bends] == [500., 700.]
  # Off the detailed map everything is forgotten, and the count may start again.
  bends.update(navi_bend(0, 410.))
  assert bends.bends == [] and bends.speed(30., 1.0, 2.0) == 300.
  bends.update(navi_bend(5, 20., 800., 50., 900.))
  assert [bend[0] for bend in bends.bends] == [800.]
