"""A bright spot can move within one stationary housing when the lamps change."""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.carrot.tlv import pipeline, tracker
from openpilot.selfdrive.carrot.tlv.backends import StubClassifier

L = tracker.LampClass
BOX = (990., 166., 1074., 195.)
JUMP = (1055., 162., 1139., 191.)
GEO = pipeline.FramePipeline.geometry("near", 430., 1928, 1208, 2648., raised=True)


class _Batch:
  def __init__(self, main=L.OFF, other=L.GREEN_LEFT, prob=0.99):
    self.main = main
    self.other = other
    self.prob = prob
    self.calls = 0

  def classify(self, batch):
    self.calls += 1
    rows = StubClassifier(self.main, 0.66).classify(batch)
    rows[1] = StubClassifier(self.other, self.prob).classify(batch)[0]
    return rows


def _ready(**kwargs):
  decoder = SimpleNamespace(num_classes=1, decode=lambda *_: [])
  p = pipeline.FramePipeline(SimpleNamespace(infer=lambda *_: []), decoder, classifier=_Batch(**kwargs))
  p.frame_idx = 4
  t = tracker.Track(1, 0, 3, L.RED, 0.9, BOX, "near", 2648., anchor_box=BOX)
  for now in (0.2, 0.4, 0.6, 0.8):
    t.det_times.append(now)
    t.votes.append((now, L.RED, 0.9))
  t.last_verified_s = t.red_confirmed_s = 0.8
  p.tracker.tracks = [t]
  p.last_track_id = 1
  p.machine.update(0.8, tracker.SignalState.red, 1.)
  p._stopped_since = 0.0
  p.luma = np.zeros((1, 1), np.uint8)
  p.relocalizer.enabled = True
  p.relocalizer.refine = lambda *_: JUMP
  return p, t


def _run(p, *, now=1.0, speed=0.06, left=False, detect=False, stopped=True):
  return p.infer("near", GEO, image_width=1928, now=now, detect=detect, v_ego_kph=speed, left_intent=left, stopped=stopped)


def test_compact_batch_keeps_the_alternate_crop_in_its_own_slot():
  p, t = _ready()
  p.classifier.classify_active = lambda batch, count: p.classifier.classify(batch)[:count]
  p._classifier_probs.fill(np.nan)
  assert not _run(p).released
  assert p.stopped_match_votes == 1
  assert t.votes[-1] == (1.0, L.GREEN_LEFT, pytest.approx(.99))
  assert np.isnan(p._classifier_probs[2:]).all()


def test_one_new_green_preserves_detector_anchor_and_still_needs_three_more():
  p, t = _ready()
  result = _run(p)
  assert not result.released and result.state == tracker.SignalState.red
  assert p.classifier.calls == 1 and p.lamp_crops.filled_indices == [0, 1]
  assert len(t.votes) == 5 and t.votes[-1] == (1.0, L.GREEN_LEFT, pytest.approx(.99))
  assert t.box == t.anchor_box == BOX and t.last_verified_s == 0.8
  assert t.last_frame == 3 and t.det_support(1.0) == 4
  assert p.stopped_match_votes == 1 and p.refine_locks == 0
  assert p.stopped_match["box"] == BOX and p.stopped_match["match_box"] == JUMP
  p.classifier = StubClassifier(L.GREEN, .99)
  p.relocalizer.refine = lambda *_: BOX
  assert not _run(p, now=1.2).released
  assert p.stopped_match is None
  assert not _run(p, now=1.4).released
  assert _run(p, now=1.6).released


@pytest.mark.parametrize("main", [L.RED, L.RED_LEFT, L.RED_YELLOW, L.YELLOW, L.LEFT, L.GREEN, L.GREEN_LEFT])
def test_never_overwrite_a_colour(main):
  p, t = _ready(main=main)
  assert not _run(p).released
  assert t.votes[-1][1] == main and t.box == JUMP
  if main in tracker.RED_FAMILY:
    assert p.red_vote_boxes == {1: JUMP}


@pytest.mark.parametrize("other,prob", [(L.GREEN, .94), (L.RED, .99), (L.LEFT, .99), (L.OFF, .99)])
def test_no_unqualified_fallback(other, prob):
  p, t = _ready(other=other, prob=prob)
  _run(p)
  assert t.votes[-1][1] == L.OFF and t.box == JUMP and p.refine_locks == 1


@pytest.mark.parametrize("call", [{"speed": None}, {"speed": .31}, {"speed": -1.}, {"speed": float("nan")},
                                   {"left": True}, {"now": 1.2}, {"detect": True}, {"stopped": False}])
def test_only_stopped_straight_classifier_frames(call):
  p, t = _ready()
  _run(p, **call)
  assert t.votes[-1][1] == L.OFF and p.lamp_crops.filled_indices == [0]


@pytest.mark.parametrize("case", ["not_red", "new_stop", "inherited", "pending", "other", "old", "little_support",
                                  "vertical", "small", "left", "expired", "no_logits", "another_frame"])
def test_no_retry_on_unrelated_or_unsupported_match(case):
  p, t = _ready()
  if case == "not_red":
    p.machine.state = tracker.SignalState.none
  elif case == "new_stop":
    p._stopped_since = .6
  elif case == "inherited":
    t.red_hops = 1
  elif case == "pending":
    t.inherit_pending_since = .7
  elif case == "other":
    p.last_track_id = 2
  elif case == "old":
    t.red_confirmed_s = .6
  elif case == "little_support":
    t.det_times.clear()
    t.det_times.append(.8)
  elif case == "expired":
    t.votes.pop()
  elif case == "no_logits":
    p.classifier.classify = lambda _: None
  elif case == "another_frame":
    p.frame_idx += 1
  else:
    dx, dy = {"vertical": (65., 18.), "small": (10., 0.), "left": (-65., 0.)}[case]
    p.relocalizer.refine = lambda *_: (990. + dx, 166. + dy, 1074. + dx, 195. + dy)
  _run(p)
  assert p.stopped_match_votes == 0 and p.refine_locks == 1
  assert t.box != BOX and t.last_verified_s == 1.
  assert t.votes[-1][1] == (L.RED if case == "no_logits" else L.OFF)


def test_neighbour_keeps_its_slot_and_its_red():
  p, t = _ready(other=L.RED)
  other = tracker.Track(2, 0, 3, L.RED, .95, (780., 166., 864., 195.), "near", 2648.)
  p.tracker.tracks.insert(0, other)
  p.relocalizer.refine = lambda _, tr, pred: JUMP if tr is t else pred
  _run(p)
  assert p.lamp_crops.filled_indices == [0, 1, 2] and len(other.votes) == 1
  assert other.votes[-1][1] == L.RED and p.red_vote_boxes == {2: other.box}
  assert t.votes[-1][1] == L.OFF and p.stopped_match_votes == 0


def test_reset_clears_stop_and_a_second_refine_cannot_reuse_the_detector():
  p, t = _ready()
  _run(p)
  _run(p, now=1.07)
  assert p.stopped_match_votes == 1 and t.votes[-1][1] == L.OFF
  assert t.box == JUMP and p.lamp_crops.filled_indices == [0]
  p.reset()
  assert p._stopped_since is None


def test_neighbour_inside_padding_prevents_comparison_even_if_not_classified():
  p, t = _ready()
  p.tracker.tracks.append(tracker.Track(2, 0, 3, L.RED, .9, (935., 165., 980., 195.), "near", 2648.))
  p.relocalizer.refine = lambda _, tr, pred: JUMP if tr is t else None
  _run(p)
  assert p.lamp_crops.filled_indices == [0]
  assert t.votes[-1][1] == L.OFF and t.box == JUMP


@pytest.mark.parametrize("interrupted", [False, True])
def test_live_detector_history_and_continuous_standstill(interrupted):
  p, _ = _ready()
  p.reset()
  coords = [(v - off) / GEO.scale for v, off in zip(BOX, (GEO.x0, GEO.y0) * 2, strict=True)]
  p.decoder.decode = lambda *_: [tracker.Detection(0, .9, *coords)]
  p.classifier = StubClassifier(L.RED, .95)
  p.relocalizer.enabled = True
  p.relocalizer.refresh = lambda *_: True
  p.relocalizer.refine = lambda *_: JUMP
  for now in (.2, .4, .6, .8):
    out = _run(p, detect=True, now=now, stopped=not (interrupted and now == .6))
  assert out.state == tracker.SignalState.red
  p.classifier = _Batch()
  out = _run(p)
  assert not out.released and len(p.tracker.tracks) == 1
  assert p.tracker.tracks[0].votes[-1][1] == (L.OFF if interrupted else L.GREEN_LEFT)
