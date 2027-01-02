"""Accelerate only the followed through light after a shared green-to-yellow change."""
import math

import pytest

from openpilot.selfdrive.carrot.tlv import decode, pipeline, tracker

L, S = tracker.LampClass, tracker.SignalState


def head(i, green=L.GREEN, count=3, h=10., x=960., y=400.):
  track = tracker.Track(i, 0, 0, green, .9, (x - 10, y, x + 10, y + h), "far", 2648.)
  track.votes.extend((t, green, .6) for t in (7.81, 9.4, 9.6))
  track.votes.extend((10. - k * .1, L.YELLOW, .9) for k in reversed(range(count)))
  return track


def follow(*tracks):
  p = pipeline.FramePipeline(None, decode.PlaceholderDecoder(), classifier=object())
  p.last_track_id = tracks[0].track_id
  p.tracker.tracks = list(tracks)
  p.machine.state = S.green
  return p


@pytest.mark.parametrize("state,green", [(S.green, L.GREEN), (S.greenLeft, L.GREEN_LEFT)])
def test_followed_head_shares_three_looks_each(state, green):
  # PAL 01-01 16:29. The third, never-green head is not needed.
  a = head(58, green, h=9., x=844., y=362.)
  b = head(54, green, h=9.8, x=760., y=359.)
  other = head(61, L.OFF, 2)
  p = follow(a, b, other)
  p.machine.state = state
  confirmed = [(a, green, .8), (b, green, .7)]
  assert p._turned_yellow(confirmed, [a, b, other], 10.) == [confirmed[1], (a, L.YELLOW, 1.)]
  assert p._turned_yellow(confirmed, [a, other], 10.) is confirmed
  assert confirmed[0] == (a, green, .8)


@pytest.mark.parametrize("guard", [
  "held", "twin", "board", "sign", "empty", "height", "nan_height", "dx", "dy", "size",
  "wrong_id", "left", "none", "red", "red_left", "red_yellow", "duplicate", "already",
  "never_green", "few_target", "five", "peak", "behind", "stale", "returned_green",
])
def test_no_acceleration(guard):
  a, b = head(1), head(2)
  p = follow(a, b)
  confirmed = [(a, L.GREEN, .8)]
  if guard == "held":
    b.held = True
  elif guard in ("twin", "board", "sign"):
    getattr(b, guard + "_times").extend([10.] * 8)
  elif guard == "empty":
    b.votes.clear()
  elif guard in ("height", "nan_height", "dx", "dy", "size"):
    b = head(2, h={"height": 0., "nan_height": math.nan, "size": 15.}.get(guard, 10.),
             x=1061. if guard == "dx" else 960., y=416. if guard == "dy" else 400.)
  elif guard == "wrong_id":
    p.last_track_id = 3
  elif guard in ("left", "none"):
    p.machine.state = getattr(S, guard)
  elif guard.startswith("red"):
    confirmed.append((b, getattr(L, guard.upper()), .9))
  elif guard == "duplicate":
    confirmed.append((head(1), L.GREEN, .7))
  elif guard == "already":
    confirmed[0] = (a, L.YELLOW, .7)
  elif guard == "never_green":
    a.votes.clear()
    a.votes.extend((t, L.YELLOW, .9) for t in (9.8, 9.9, 10.))
  elif guard == "few_target":
    a, b = head(1, count=2), head(2, count=4)
  elif guard == "five":
    b = head(2, count=2)
  elif guard == "peak":
    p._green_scale = [(9., 14.01)]
  elif guard == "behind":
    p._behind_green[b.track_id] = 8.
  elif guard == "stale":
    b.votes[-1] = (9.59, L.YELLOW, .9)
  elif guard == "returned_green":
    b.votes.append((10., L.GREEN, .9))
  assert p._turned_yellow(confirmed, [a, b], 10.) is confirmed
  assert not a.was_yellow and not b.was_yellow


@pytest.mark.parametrize("c", [L.LEFT, L.RED, L.RED_LEFT, L.RED_YELLOW])
def test_interrupted_green_requires_three_new_looks(c):
  a = head(1)
  a.votes.insert(3, (9.61, c, 1.))
  assert not pipeline.FramePipeline._own_transition(a, 10.)
  for k in range(3):
    a.votes.insert(4 + k, (9.65 + k * .05, L.GREEN, 1.))
  assert pipeline.FramePipeline._own_transition(a, 10.) == 3


@pytest.mark.parametrize("age", [20., 2.001, math.nan, math.inf])
def test_stale_or_invalid_green(age):
  a = head(1)
  a.votes[0] = (9.8 - age, L.GREEN, .9)
  assert not pipeline.FramePipeline._own_transition(a, 10.)


@pytest.mark.parametrize("prob", [.599, 1.01, math.inf, math.nan])
def test_invalid_green_probability(prob):
  a = head(1)
  a.votes[0] = (7.81, L.GREEN, prob)
  assert not pipeline.FramePipeline._own_transition(a, 10.)


@pytest.mark.parametrize("last", [9.599, 10.001, math.nan, math.inf])
def test_last_yellow_must_be_fresh(last):
  a = head(1)
  a.votes[-1] = (last, L.YELLOW, .9)
  assert not pipeline.FramePipeline._own_transition(a, 10.)


def test_yellow_window_and_intervening_votes():
  a = head(1)
  a.votes.insert(1, (10. - tracker.CLASSIFIER_SLOW_WINDOW_S, L.YELLOW, .9))
  a.votes.insert(5, (9.85, L.OFF, .9))
  a.votes.insert(6, (10.1, L.YELLOW, .9))
  assert pipeline.FramePipeline._own_transition(a, 10.) == 3
  for c in (L.GREEN, L.LEFT, L.RED):
    a.votes[5] = (9.85, c, 1.)
    assert not pipeline.FramePipeline._own_transition(a, 10.)


@pytest.mark.parametrize("h,age,veto", [(8., .3, True), (7.99, .3, False), (10., .41, False), (10., -.01, False)])
def test_peer_green(h, age, veto):
  a, b = head(1, count=6), head(2, h=h)
  # All three greens precede even the first of six yellow looks.
  a.votes[2] = (9.45, L.GREEN, .9)
  b.votes.append((10. - age, L.GREEN_LEFT, .5))
  p = follow(a, b)
  assert bool(p._turned_yellow([], [a, b], 10.)) is not veto
  assert p._turned_yellow([], [a], 10.) == [(a, L.YELLOW, 1.)]


def test_next_crossing_memory_expires_and_resets():
  a, b = head(1, h=21.), head(2)
  p = follow(a, b)
  a.votes.append((10., L.GREEN, .6))
  p._remember_green_scale([a, b], 10.)
  assert p._green_scale == [(10., 21.)] and p._behind_green == {2: 10.}
  p._remember_green_scale([b], 13.)
  assert p._behind_green == {2: 13.}
  p._remember_green_scale([b], 13.01)
  assert not p._green_scale and p._behind_green == {2: 13.}
  p._remember_green_scale([b], 15.01)
  assert not p._behind_green
  a.votes.append((16., L.GREEN_LEFT, .9))
  p._remember_green_scale([a, b], 16.)
  p.tracker.tracks.remove(b)
  p._remember_green_scale([a], 16.1)
  assert not p._behind_green
  p._remember_green_scale([a, b], 16.2)
  assert p._green_scale and p._behind_green
  p.reset()
  assert not p._green_scale and not p._behind_green


def test_pre_filter_red_veto(monkeypatch):
  a, b, red = head(1), head(2), head(3)
  p = follow(a, b, red)
  monkeypatch.setattr(p, "_classify_tracks", lambda *args: False)
  monkeypatch.setattr(p, "_confirmed", lambda *args: [(a, L.GREEN, .9), (red, L.RED, .9)])
  monkeypatch.setattr(p, "_without_next_crossing", lambda confirmed, near, live, *args: (confirmed[:1], near[:2], live[:2]))
  geom = p.geometry("far", 600., 1928, 1208, 2648.)
  out = p.infer("far", geom, image_width=1928, now=10., detect=False, v_ego_kph=50.)
  assert out.state == S.green and not a.was_yellow


def test_empty_window_even_if_last_yellow_is_fresh(monkeypatch):
  # Keep the bounds independent if the slow classifier window is shortened.
  monkeypatch.setattr(tracker, "CLASSIFIER_SLOW_WINDOW_S", .2)
  assert pipeline.FramePipeline._own_transition(head(1), 10.25) == 0


def test_recent_nearer_green_blocks_both_heads_without_a_live_peer():
  near, a, b = head(3, h=15.), head(1), head(2)
  p = follow(a, b, near)
  near.votes.append((9., L.GREEN, .9))
  p._remember_green_scale([near], 9.)
  p._remember_green_scale([a, b], 10.)
  assert not p._turned_yellow([], [a, b], 10.)
  p._green_scale = [(9., 14.)]
  assert p._turned_yellow([], [a, b], 10.) == [(a, L.YELLOW, 1.)]


def test_early_yellow_lifecycle_and_bounds(monkeypatch):
  a, b = head(1), head(2)
  p = follow(a, b)
  monkeypatch.setattr(p, "_classify_tracks", lambda *args: False)
  geom = p.geometry("far", 600., 1928, 1208, 2648.)

  # Bar-shared promotion sets early_yellow True; subsequent held yellow frames (None, green, RED_YELLOW veto) keep it True.
  confirmed_box = [[(a, L.GREEN, .9)]]
  monkeypatch.setattr(p, "_confirmed", lambda *args: list(confirmed_box[0]))
  out = p.infer("far", geom, image_width=1928, now=10., detect=False, v_ego_kph=50.)
  assert out.state == S.yellow and out.early_yellow and p.last_early_yellow

  # Held yellow with no confirmed class stays early_yellow.
  confirmed_box[0] = []
  out = p.infer("far", geom, image_width=1928, now=11.0, detect=False, v_ego_kph=50.)
  assert out.state == S.yellow and out.early_yellow

  # Held yellow via RED_YELLOW veto on green stays early_yellow without resetting _early_yellow_since.
  a.votes.append((11.1, L.RED_YELLOW, .9))
  confirmed_box[0] = [(a, L.GREEN, .9)]
  out = p.infer("far", geom, image_width=1928, now=11.2, detect=False, v_ego_kph=50.)
  assert out.state == S.yellow and out.early_yellow and p._early_yellow_since == 10.

  # Single-head yellow confirmation clears early_yellow immediately.
  confirmed_box[0] = [(a, L.YELLOW, .9)]
  out = p.infer("far", geom, image_width=1928, now=11.5, detect=False, v_ego_kph=50.)
  assert out.state == S.yellow and not out.early_yellow and p._early_yellow_since is None

  # Normal single-head yellow never sets early_yellow, even if RED_YELLOW veto later holds yellow.
  p.reset()
  assert not p.last_early_yellow and p._early_yellow_since is None
  a2 = head(10)
  p.tracker.tracks = [a2]
  p.last_track_id = 10
  p.machine.state = S.green
  confirmed_box[0] = [(a2, L.YELLOW, .9)]
  out = p.infer("far", geom, image_width=1928, now=20., detect=False, v_ego_kph=50.)
  assert out.state == S.yellow and not out.early_yellow
  a2.votes.append((20.2, L.RED_YELLOW, .9))
  confirmed_box[0] = [(a2, L.GREEN, .9)]
  out = p.infer("far", geom, image_width=1928, now=20.3, detect=False, v_ego_kph=50.)
  assert out.state == S.yellow and not out.early_yellow

  # Transition to red clears early_yellow; YELLOW_EARLY_MAX_S bounds prolonged synthetic holds.
  a3, b3 = head(20), head(21)
  p = follow(a3, b3)
  monkeypatch.setattr(p, "_classify_tracks", lambda *args: False)
  confirmed_box[0] = [(a3, L.GREEN, .9)]
  monkeypatch.setattr(p, "_confirmed", lambda *args: list(confirmed_box[0]))
  assert p.infer("far", geom, image_width=1928, now=10., detect=False, v_ego_kph=50.).early_yellow
  for t in (11.5, 13.0, 14.0):
    a3.votes.append((t, L.RED_YELLOW, .9))
    out = p.infer("far", geom, image_width=1928, now=t, detect=False, v_ego_kph=50.)
    assert out.state == S.yellow and out.early_yellow
  a3.votes.append((14.05, L.RED_YELLOW, .9))
  out = p.infer("far", geom, image_width=1928, now=14.05, detect=False, v_ego_kph=50.)
  assert out.state == S.yellow and not out.early_yellow

  # Red confirmation and reset() both clear _early_yellow_since and last_early_yellow immediately.
  a4, b4 = head(30), head(31)
  p = follow(a4, b4)
  monkeypatch.setattr(p, "_classify_tracks", lambda *args: False)
  confirmed_box[0] = [(a4, L.GREEN, .9)]
  monkeypatch.setattr(p, "_confirmed", lambda *args: list(confirmed_box[0]))
  assert p.infer("far", geom, image_width=1928, now=10., detect=False, v_ego_kph=50.).early_yellow
  p.reset()
  assert not p.last_early_yellow and p._early_yellow_since is None
  a5, b5 = head(32), head(33)
  p = follow(a5, b5)
  monkeypatch.setattr(p, "_classify_tracks", lambda *args: False)
  confirmed_box[0] = [(a5, L.GREEN, .9)]
  monkeypatch.setattr(p, "_confirmed", lambda *args: list(confirmed_box[0]))
  assert p.infer("far", geom, image_width=1928, now=10., detect=False, v_ego_kph=50.).early_yellow
  confirmed_box[0] = [(a5, L.RED, .9)]
  out = p.infer("far", geom, image_width=1928, now=10.5, detect=False, v_ego_kph=50.)
  assert out.state == S.red and not out.early_yellow and p._early_yellow_since is None
