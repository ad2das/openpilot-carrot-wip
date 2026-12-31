"""Observer tests use the real pipeline and recorder. Synthetic distances are not range measurements."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from openpilot.selfdrive.carrot.tests import test_tlv_recorder as rec
from openpilot.selfdrive.carrot.tests import test_tlv_stopped_match as stopped
from openpilot.selfdrive.carrot.tlv import observations, tracker

L = tracker.LampClass


def _probe(t, i, track, h=8, *, cls=L.RED):
  q = observations.Probe(t, i, True, False, False, track.track_id)
  q.votes.append((track, (700., 440., 730., 440. + h), cls, .99, "detect", True))
  return q


def _observe(history, probe, tracks):
  return history.observe(probe, frame_id=probe.index * 2, tracks=tracks, geom=rec.GEOM,
                         selected=tracks[0].track_id, state=1, strict=False, exposure=probe.now - .02,
                         skipped=12, dropped=3)


def test_no_stale_ids_or_results_in_sampling():
  h = observations.History()
  t = rec.make_track()
  v = []
  for i, height in enumerate([8, 9, 10, 12, 16, 8, 13]):
    row = _observe(h, _probe(10. + i * .1, i, t, height), [t])
    v.append(row["votes"][0].get("request"))
    assert row["capture"] == pytest.approx(row["t"] - .02)
    assert row["frame"] == 2 * i
  assert v == ["first", "second", None, "larger", None, None, None]
  assert not t.votes
  t2 = rec.make_track()
  t2.track_id = 2
  _observe(h, _probe(11., 7, t2), [t2])
  assert _observe(h, _probe(11.2, 8, t), [t])["votes"][0]["request"] == "first"
  reset = _observe(h, _probe(11.3, 0, t), [t])
  assert reset["reset"] and reset["votes"][0]["request"] == "first"


def test_classify_only_frames_and_throttled_origins_survive(tmp_path):
  r = rec.make_recorder(tmp_path)
  t = rec.make_track()
  try:
    for i in range(4):
      now = 2. + i * .18
      q = _probe(now, i, t)
      q.detect = i != 1
      assert rec.offer(r, now, tracks=[t], probe=q) == (i in (0, 3))
      assert r.wait_idle()
    first, last = rec.read_index(str(tmp_path))
    assert first["observations"]["frames"][0]["jpeg"]
    rows = last["observations"]["frames"]
    assert [row["detect"] for row in rows] == [False, True, True]
    assert [row["jpeg"] for row in rows] == [False, False, True]
    assert rows[0]["votes"][0]["request"] == "second"
    assert rows[0]["t"] != last["t_mono"]
  finally:
    r.close()


def test_spare_photos_have_independent_limits_and_do_not_delay_normal_saves(tmp_path):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  try:
    assert rec.offer(r, 3., tracks=[tr])
    assert r.wait_idle()
    for i in range(1, 5):
      now = 3. + i / 10
      ok = rec.offer(r, now, tracks=[tr], probe=_probe(now, i, tr, 13 if i > 2 else 8), spare=True)
      assert ok == (i < 3)
      assert r.wait_idle()
    assert rec.offer(r, 3.5, tracks=[tr])
    assert r.wait_idle()
    for i, state in enumerate([1, 2, 1, 2]):
      assert rec.offer(r, 3.6 + .1 * i, tracks=[tr], state=state)
      assert r.wait_idle()
    assert [z["reason"] for z in rec.read_index(str(tmp_path))] == ["light", "evidence", "evidence", "light"] + ["transition"] * 4
  finally:
    r.close()


def test_full_queue_cannot_consume_a_request_or_backdate_a_photo(tmp_path):
  r = rec.make_recorder(tmp_path)
  t = rec.make_track()
  try:
    r._busy[:] = [True] * len(r._busy)
    assert not rec.offer(r, 10., tracks=[t], probe=_probe(10., 1, t), spare=True)
    assert not r._history.extra
    r._busy[:] = [False] * len(r._busy)
    assert rec.offer(r, 10.1, tracks=[t], probe=_probe(10.1, 2, t), spare=True)
    assert r.wait_idle()
    rows = rec.read_index(str(tmp_path))[0]["observations"]["frames"]
    assert [(z["t"], z["jpeg"]) for z in rows] == [(10., False), (10.1, True)]
  finally:
    r._busy[:] = [False] * len(r._busy)
    r.close()


def test_observer_exceptions_and_storage_pause_are_isolated(tmp_path, monkeypatch):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  try:
    def fail(*args, **kwargs):
      raise ValueError("broken observation")
    monkeypatch.setattr(r._history, "observe", fail)
    r.active = False
    assert not r.observing
    assert not rec.offer(r, 1., tracks=[tr], probe=_probe(1., 0, tr))
    r.active = True
    r._paused = "disk_low"
    assert not r.observing
    assert not rec.offer(r, 1.1, tracks=[tr], probe=_probe(1.1, 1, tr))
    r._paused = None
    assert rec.offer(r, 1.3, tracks=[tr], probe=_probe(1.3, 2, tr))
    assert r.wait_idle()
    assert rec.read_index(str(tmp_path))[0]["observations"]["errors"] == 1
  finally:
    r.close()


def test_overflow_and_writer_snapshot_are_bounded():
  hist = observations.History()
  tr = rec.make_track()
  for i in range(observations.MAX_FRAMES + 7):
    row = _observe(hist, _probe(5. + .1 * i, i, tr), [tr])
  snap = hist.snapshot(row)
  hist.committed(9., False)
  assert snap["lost"] == 7
  assert len(snap["frames"]) == observations.MAX_FRAMES
  assert snap["frames"][-1]["jpeg"] and not row["jpeg"]
  assert not hist.frames and not hist.lost


@pytest.mark.parametrize("left, detect, prob", [(False, False, .99), (False, False, .9), (True, False, .99), (False, True, .99)])
def test_observing_cannot_change_first_green_or_near_miss(left, detect, prob):
  outputs = []
  for observe in [False, True]:
    p, t = stopped._ready(prob=prob)
    out = p.infer("near", stopped.GEO, image_width=1928, now=1., detect=detect, v_ego_kph=.06,
                  left_intent=left, stopped=True, observe=observe)
    d = asdict(out)
    for name in ("proc_ms", "infer_ms"):
      d.pop(name)
    outputs.append((d, list(t.votes), p.stopped_match, p.last_track_id, p.last_released, t.box))
    if not observe:
      assert p.probe is None
    elif not left and not detect:
      row = _observe(observations.History(), p.probe, [t])
      assert row["comparison"]["alt_p"] == pytest.approx(prob)
      assert row["comparison"]["cls"] == L.OFF
      assert row["votes"][0]["box"] == list(stopped.BOX if prob > .95 else stopped.JUMP)
      assert row["votes"][0]["source"] == ("original" if prob > .95 else "refine")
  assert outputs[0] == outputs[1]


def _target(id_, d, x=0.):
  h = 2648 * tracker.HOUSING_HEIGHT_M / d
  cx = 964. + x * 2648 / d
  t = tracker.Track(id_, 0, 1, 0, .99, (cx - h, 300., cx + h, 300. + h), "far", 2648.)
  for s in [.2, .4, .6, .8]:
    t.votes.append((s, L.OFF if id_ == 1 else L.RED, .99))
  return t


@pytest.mark.parametrize("near_d, offset, far_d, expect", [(70, 0., 160, True), (70, 4.5, 160, False),
                                                        (70, 0., 119, False), (121, 0., 160, False), (70, 0., 201, False)])
def test_report_far_alternative_only_on_actual_selection_conflict(near_d, offset, far_d, expect):
  p, _ = stopped._ready()
  p.relocalizer.enabled = False
  p.luma = None
  p.tracker.tracks = [_target(1, near_d, offset), _target(2, far_d)]
  p._standstill_since = None
  p.last_track_id = -1
  old = [list(t.votes) for t in p.tracker.tracks]
  out = p.infer("far", rec.GEOM, image_width=1928, now=.9, detect=False, observe=True)
  row = _observe(observations.History(), p.probe, p.tracker.tracks)
  assert ("blocked" in row) == expect
  if expect:
    assert row["blocked"]["near"]["cls"] == L.OFF
    assert row["blocked"]["far"]["distance_m"] == 160
    assert row["confirmed"] == -1 and out.track_id == 1
  assert [list(t.votes) for t in p.tracker.tracks] == old


def test_real_reset_keeps_frame_counter_but_restarts_identity():
  h = observations.History()
  p, t = stopped._ready()
  start = _probe(2., p.frame_idx, t, 20)
  start.epoch = p.observation_epoch
  _observe(h, start, [t])
  p.frame_idx += 1
  p.reset()
  assert p.frame_idx > start.index
  nxt = rec.make_track()
  assert t.track_id == nxt.track_id
  q = _probe(3., p.frame_idx, nxt, 20)
  q.epoch = p.observation_epoch
  row = _observe(h, q, [nxt])
  assert row["reset"] and row["votes"][0]["request"] == "first"


def test_pause_drops_pre_pause_metadata_but_keeps_the_image_limit(tmp_path):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  try:
    assert rec.offer(r, 1., tracks=[tr])
    assert r.wait_idle()
    assert not rec.offer(r, 1.1, tracks=[tr], probe=_probe(1.1, 1, tr))
    r._history.extra.append(1.1)
    r._paused = "disk_low"
    assert not r.begin_frame()
    r._paused = None
    assert r.begin_frame()
    assert rec.offer(r, 4., tracks=[tr], probe=_probe(4., 7, tr))
    assert r.wait_idle()
    snap = rec.read_index(str(tmp_path))[-1]["observations"]
    assert snap["lost"] == 1
    assert [row["step"] for row in snap["frames"]] == [7]
    assert snap["frames"][0]["votes"][0]["request"] == "first"
    assert list(r._history.extra) == [1.1]
  finally:
    r.close()


def test_growth_measured_in_model_pixels_and_no_classify_promotions():
  hist = observations.History()
  t = rec.make_track()
  for i, h in enumerate([12, 14, 18, 24, 25]):
    probe = _probe(1. + .2 * i, i, t, h)
    probe.detect = i != 0
    row = hist.observe(probe, frame_id=i, tracks=[t], geom=stopped.GEO, selected=1, state=1,
                       strict=False, exposure=None, skipped=0, dropped=0)
    assert row["votes"][0].get("request") == ["first", "second", None, "larger", None][i]
    assert hist.wants_image(row, probe.now) == (i in (1, 3))
    if i in (1, 3):
      hist.committed(probe.now, False)


def test_persistent_blocker_does_not_spend_both_slots():
  hist = observations.History()
  near, far = _target(1, 70), _target(2, 160)
  for i in range(10):
    probe = observations.Probe(.9 + i / 10., i, True, False, False, 1)
    probe.selection = (near, [(far, L.RED, .95)], 1928, (), (), None, None)
    row = _observe(hist, probe, [near, far])
    assert "blocked" in row
    assert hist.wants_image(row, probe.now) == (i == 0)
    hist.committed(probe.now, i == 0)
  assert hist.wants_image(_observe(hist, _probe(2., 11, far), [near, far]), 2.)


def test_resume_veto_is_not_confirmed_green():
  from openpilot.selfdrive.carrot.tests import test_tlv_release_history as history
  p, _ = history._release_pipe(100., history.green_run(100.), red_time=99.)
  t = p.tracker.tracks[0]
  p.interrupt_release(100.01)
  t.votes.append((100.23, history.GREEN, .9))
  out = p.infer("far", history.GEOM, image_width=1928, now=100.23, detect=False, observe=True)
  row = _observe(observations.History(), p.probe, [t])
  assert out.state == tracker.SignalState.red
  assert row["confirmed"] == -1 and row["resume_veto"] == t.track_id


def test_repeat_only_a_fresh_same_track_red_and_keep_image_origin(tmp_path):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  try:
    assert rec.offer(r, 1., tracks=[tr])
    assert r.wait_idle()
    for i in (1, 2, 3):
      now = 1. + .1 * i
      q = _probe(now - .011, i, tr)
      q.detect = i > 1
      assert rec.offer(r, now, tracks=[tr], probe=q, spare=i != 2) == (i == 3)
    assert r.wait_idle()
    snap = rec.read_index(str(tmp_path))[-1]["observations"]
    assert [f.get("deferred") for f in snap["frames"]] == ["partial", "budget", None]
    assert [f["jpeg"] for f in snap["frames"]] == [False, False, True]
    vote = snap["frames"][-1]["votes"][0]
    assert vote["retry"] == "second" and vote["since"] == pytest.approx(1.189)
    assert snap["image"] == {"epoch": 0, "step": 3, "frame": 1, "t": pytest.approx(1.289)}
    assert not rec.offer(r, 1.4, tracks=[tr], probe=_probe(1.39, 4, tr), spare=True)
  finally:
    r.close()


def test_larger_retry_cannot_use_a_smaller_or_expired_box():
  t = rec.make_track()
  hist = observations.History()
  for i, h in enumerate([8, 8, 13, 9, 12]):
    q = _probe(5. + .1 * i, i, t, h)
    item = _observe(hist, q, [t])
    if i < 2:
      hist.committed(q.now, False)
    if i == 2:
      assert not hist.wants_image(item, q.now, busy=True)
      assert item["deferred"] == "writer"
    if i > 2:
      assert hist.wants_image(item, q.now) == (i == 4)
  row = _observe(hist, _probe(9., 8, t, 19), [t])
  assert not hist.wants_image(row, 9.)


def test_block_deferred_until_an_observed_pair_repeats():
  hist = observations.History()
  near, far = _target(1, 70), _target(2, 160)
  for i in range(3):
    probe = observations.Probe(.9 + i / 10., i, i > 0, False, False, 1)
    probe.selection = (near, [(far, L.RED, .95)], 1928, (), (), None, None)
    row = _observe(hist, probe, [near, far])
    assert hist.wants_image(row, probe.now) == (i == 1)
    if i == 1:
      assert row["retry_block"] and "new_block" not in row
      hist.committed(probe.now, True)


def test_two_disjoint_outages_survive_a_full_ring_and_enforced_limit(tmp_path):
  gaps = observations.Interruptions()
  tag = ("suspended", "thermal")
  for t in [10., 12., 12.5, 25., 26.]:
    gaps.tick(t, None if t in (12.5, 26.) else tag)
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  try:
    assert rec.offer(r, 26., tracks=[tr])
    assert r.wait_idle()
    for i in range(1, 40):
      now = 26. + .01 * i
      assert not rec.offer(r, now, tracks=[tr], probe=_probe(now, i, tr), interruptions=gaps)
    assert rec.offer(r, 27., tracks=[tr], probe=_probe(27., 40, tr), interruptions=gaps)
    assert r.wait_idle()
    line = rec.read_index(str(tmp_path))[-1]
    assert line["observations"]["lost"] == 40 - observations.MAX_FRAMES
    assert line["interruptions"]["spans"] == [[10., 12., *tag], [25., 25., *tag]]
    assert not gaps.finished
    for i in range(observations.MAX_GAPS + 3):
      gaps.tick(30. + i, tag)
      gaps.tick(30.5 + i, None)
    assert gaps.lost == 3 and len(gaps.finished) == observations.MAX_GAPS
  finally:
    r.close()


def test_reset_and_pause_drop_sign_markers(tmp_path):
  r = rec.make_recorder(tmp_path)
  t = rec.make_track()
  try:
    for i in (1, 2):
      r._sign_audit.pending.append({"id": 1})
      r._sign_audit.hits.append((1, .9))
      q = _probe(float(i), i, t)
      q.epoch = i
      assert rec.offer(r, float(i), tracks=[t], probe=q)
      assert r.wait_idle()
      assert not r._sign_audit.hits and "sign_audit" not in rec.read_index(str(tmp_path))[-1]
    r._sign_audit.pending.append({"id": 1})
    r._sign_audit.hits.append((1, .9))
    r._pause_count += 1
    assert r.begin_frame() and not r._sign_audit.hits and not r._sign_audit.pending
  finally:
    r.close()


@pytest.mark.parametrize("failure", ["encode", "index"])
def test_writer_reports_lost_evidence_without_orphan_jpegs(tmp_path, monkeypatch, failure):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  gaps = observations.Interruptions()
  gaps.tick(1., ("suspended", "thermal"))
  gaps.tick(2., None)

  def refuse_index(file, *args, **kwargs):
    if str(file).endswith("index.jsonl"):
      raise OSError("full")
    return real_open(file, *args, **kwargs)

  real_open = open
  try:
    with monkeypatch.context() as transient:
      if failure == "encode":
        transient.setattr(r, "_encode", lambda _image: None)
      else:
        transient.setattr(rec.recorder, "open", refuse_index, raising=False)
      assert rec.offer(r, 3., tracks=[tr], probe=_probe(3., 1, tr), interruptions=gaps)
      assert r.wait_idle()
    assert r.stats()["dropped_write"] == 1 and not list(tmp_path.rglob("*.jpg"))
    assert rec.offer(r, 5., tracks=[tr], probe=_probe(5., 2, tr))
    assert r.wait_idle()
    line, = rec.read_index(str(tmp_path))
    assert line["write_loss"] == {"images": 1, "frames": 1, "gaps": 1}
    assert line["observations"]["image"]["step"] == 2
    assert len(list(tmp_path.rglob("*.jpg"))) == 1
  finally:
    r.close()


def test_bad_telemetry_does_not_drop_a_transition(tmp_path, monkeypatch):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  try:
    def bad(*a, **kw):
      raise ValueError("optional evidence unavailable")
    monkeypatch.setattr(r._sign_audit, "observe", bad)
    probe = _probe(1., 1, tr, float("nan"))
    assert rec.offer(r, 1., state=1, tracks=[tr], red_vote_boxes={1: tr.box}, probe=probe)
    assert r.wait_idle()
    one, = rec.read_index(str(tmp_path))
    assert one["reason"] == "transition" and one["observations"]["errors"] == 2
    assert one["observations"]["lost"] == 1 and not one["observations"]["frames"]
    monkeypatch.setattr(r._history, "snapshot", bad)
    assert rec.offer(r, 1.1, state=2, tracks=[tr], probe=_probe(1.1, 2, tr))
    assert r.wait_idle()
    assert len(rec.read_index(str(tmp_path))) == 2
  finally:
    r.close()


def test_diagnostics_constructor_failure_does_not_block_green(monkeypatch):
  def fail(*args, **kwargs):
    raise ValueError("observer failed")
  from openpilot.selfdrive.carrot.tests import test_tlv_release_history as history
  monkeypatch.setattr(observations, "Probe", fail)
  results = []
  for on in [False, True]:
    pipe, _ = history._release_pipe(100., history.green_run(100.), red_time=99.)
    out = pipe.infer("far", history.GEOM, image_width=1928, now=100., detect=False, observe=on)
    assert pipe.probe is None
    results.append((out.state, out.released, out.track_id, pipe.confirmed_go_track_id))
  assert results[0] == results[1]
  assert results[0][1] or results[0][3] >= 0


def test_headroom_accounts_for_elapsed_wall_and_new_cpu_without_moving_the_budget():
  from openpilot.selfdrive.carrot.tlv.resources import CpuCreditBudget
  wall, cpu = [10.], [0.]
  b = CpuCreditBudget(budget=.4, cap_s=1., clock=lambda: wall[0], cpu_clock=lambda: cpu[0])
  b.begin("detect", wall[0])
  cpu[0] = .2
  b.tick(wall[0])
  charged = b.credit
  wall[0] += .3
  cpu[0] += .03
  assert b.credit_now() == pytest.approx(charged + .3 * .4 - .03)
  assert b.credit == charged
  b.end(10.)
  b.tick(wall[0])
  assert b.credit == pytest.approx(charged + .3 * .4 - .03)


def test_failed_image_retries_on_a_new_exposure_without_refunding_attempts(tmp_path, monkeypatch):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  try:
    assert rec.offer(r, 2., tracks=[tr], probe=_probe(2., 0, tr))
    assert r.wait_idle()
    with monkeypatch.context() as transient:
      transient.setattr(r, "_encode", lambda _image: None)
      assert rec.offer(r, 2.1, tracks=[tr], probe=_probe(2.1, 1, tr), spare=True)
      assert r.wait_idle()
    assert rec.offer(r, 2.2, tracks=[tr], probe=_probe(2.2, 2, tr), spare=True)
    assert r.wait_idle()
    last = rec.read_index(str(tmp_path))[-1]
    snap = last["observations"]
    assert snap["image"]["t"] == 2.2 and last["reason"] == "evidence"
    assert snap["frames"][0]["votes"][0]["retry"] == "second"
    assert last["write_loss"]["images"] == 1
    assert list(r._history.extra) == [2.1, 2.2]
    assert not rec.offer(r, 2.3, tracks=[tr], probe=_probe(2.3, 3, tr, 14), spare=True)
  finally:
    r.close()


def test_nonfinite_metadata_keeps_the_jpeg_and_is_explicit(tmp_path):
  r = rec.make_recorder(tmp_path)
  tr = rec.make_track()
  gaps = observations.Interruptions()
  gaps.tick(float("nan"), ("suspended", "thermal"))
  gaps.tick(1., None)
  try:
    assert rec.offer(r, 1., state=1, state_conf=float("inf"), interruptions=gaps, tracks=[tr],
                     probe=_probe(1., 1, tr), stopped_match={"x": np.float32(.25), "id": np.int32(4), "ok": np.bool_(True)})
    assert r.wait_idle()
    line, = rec.read_index(str(tmp_path))
    assert line["invalid_metadata"] and line["state_conf"] is None
    assert line["interruptions"] == {"spans": [], "lost": 1}
    assert line["observations"]["frames"][-1]["votes"][0]["p"] == .99
    assert line["observations"]["image"]["step"] == 1
    assert line["stopped_match"] == {"x": .25, "id": 4, "ok": True}
    assert r.stats()["dropped_write"] == 0 and len(list(tmp_path.rglob("*.jpg"))) == 1
  finally:
    r.close()


@pytest.mark.parametrize("replacement", ["same", "both_failed", "other", "nonred", "paused"])
def test_failure_after_a_second_admission_only_retries_uncovered_targets(replacement):
  hist = observations.History()
  t, other = rec.make_track(), rec.make_track()
  other.track_id = 8
  for i in range(2):
    failed = _observe(hist, _probe(1. + i / 10., i, t), [t, other])
    hist.committed(1. + i / 10., False)
  new = _observe(hist, _probe(1.2, 2, t if replacement in ("same", "nonred", "both_failed") else other,
                              cls=L.OFF if replacement == "nonred" else L.RED), [t, other])
  hist.committed(1.2, False)
  if replacement == "paused":
    hist.interrupt()
  hist.failed(failed)
  if replacement == "both_failed":
    assert "request" not in new["votes"][0]
    hist.failed(new)
  else:
    hist.saved(new)
  fresh = _observe(hist, _probe(1.3, 3, t), [t, other])
  actual = fresh["votes"][0]
  assert actual.get("retry") == ("second" if replacement in ("other", "both_failed") else None)
  assert actual.get("request") == ("first" if replacement == "paused" else None)


def test_bad_middle_frame_retains_both_neighbours_and_real_image_identity(tmp_path):
  r = rec.make_recorder(tmp_path)
  t = rec.make_track()
  try:
    assert rec.offer(r, 1., tracks=[t], probe=_probe(1., 0, t))
    assert r.wait_idle()
    for i, height in ((1, 8), (2, float("inf")), (3, 8)):
      stamp = 1. + i * .1
      assert rec.offer(r, stamp, tracks=[t], probe=_probe(stamp, i, t, height), state=int(i == 3)) == (i == 3)
    assert r.wait_idle()
    snap = rec.read_index(str(tmp_path))[-1]["observations"]
    assert [row["step"] for row in snap["frames"]] == [1, 3]
    assert snap["image"]["step"] == 3 and snap["lost"] == snap["errors"] == 1
  finally:
    r.close()
