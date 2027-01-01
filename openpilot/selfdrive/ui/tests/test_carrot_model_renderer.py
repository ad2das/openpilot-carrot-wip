import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.ui.onroad import model_renderer

SOURCE_NOW = 10_000_000_000


@pytest.fixture(autouse=True)
def shades(monkeypatch):
  """The soft shades are a baked texture, which needs a window: record where they would go instead."""
  drawn = []
  monkeypatch.setattr(model_renderer.hs, "scrim", lambda *args: drawn.append(args))
  return drawn


class FakeSubMaster(dict):
  def __init__(self, **messages):
    super().__init__(messages)
    self.valid = dict.fromkeys(messages, True)


def source_payload(*, left_oem=False, left_vision=False, right_oem=False, right_vision=False):
  return json.dumps({
    "type": "xiaogeBlindspotSources",
    "version": 1,
    "receivedMonoTimeNanos": SOURCE_NOW,
    "left": {"oem": left_oem, "vision": left_vision},
    "right": {"oem": right_oem, "vision": right_vision},
  }).encode()


def blind_spot_messages(
  *,
  left_blindspot: bool = False,
  right_blindspot: bool = False,
  left_status: bool = False,
  right_status: bool = False,
  left_d_rel: float = 100.0,
  right_d_rel: float = 100.0,
  v_ego: float = 10.0,
  lane_change_state=None,
  lane_change_direction: str = "none",
):
  if lane_change_state is None:
    lane_change_state = model_renderer.LaneChangeState.off
  car_state = SimpleNamespace(
    leftBlindspot=left_blindspot,
    rightBlindspot=right_blindspot,
    vEgo=v_ego,
  )
  radar_state = SimpleNamespace(
    leadLeft=SimpleNamespace(status=left_status, dRel=left_d_rel),
    leadRight=SimpleNamespace(status=right_status, dRel=right_d_rel),
  )
  meta = SimpleNamespace(
    laneChangeState=lane_change_state,
    laneChangeDirection=lane_change_direction,
  )
  return car_state, radar_state, meta


@pytest.mark.parametrize(
  "messages, expected",
  [
    (blind_spot_messages(), (False, False, False, False)),
    (blind_spot_messages(left_blindspot=True), (True, False, False, False)),
    (blind_spot_messages(right_blindspot=True), (False, True, False, False)),
    (
      blind_spot_messages(
        left_status=True,
        left_d_rel=29.9,
        lane_change_state=model_renderer.LaneChangeState.preLaneChange,
        lane_change_direction="left",
      ),
      (False, False, True, False),
    ),
    (
      blind_spot_messages(
        right_status=True,
        right_d_rel=30.0,
        lane_change_state=model_renderer.LaneChangeState.preLaneChange,
        lane_change_direction="right",
      ),
      (False, False, False, False),
    ),
    (
      blind_spot_messages(
        left_blindspot=True,
        left_status=True,
        left_d_rel=5.0,
        lane_change_state=model_renderer.LaneChangeState.preLaneChange,
        lane_change_direction="left",
      ),
      (True, False, False, False),
    ),
  ],
)
def test_blind_spot_draw_state(messages, expected):
  assert model_renderer.ModelRenderer._blind_spot_draw_state_carrot(*messages) == expected


def test_blind_spot_inactive_skips_barrier_update():
  renderer = object.__new__(model_renderer.ModelRenderer)
  car_state, radar_state, meta = blind_spot_messages()
  sm = FakeSubMaster(modelV2=SimpleNamespace(meta=meta), carState=car_state, radarState=radar_state)
  updates = []
  renderer._update_blind_spot_barriers_carrot = lambda *args, **kwargs: updates.append((args, kwargs))

  renderer._draw_blind_spot_carrot(sm)

  assert updates == []


def test_blind_spot_does_not_require_radar_for_confirmed_warning():
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_lane_barrier_vertices = [np.ones((4, 2), dtype=np.float32), np.ones((4, 2), dtype=np.float32)]
  car_state, radar_state, meta = blind_spot_messages(left_blindspot=True)
  sm = FakeSubMaster(modelV2=SimpleNamespace(meta=meta), carState=car_state, radarState=radar_state)
  sm.valid["radarState"] = False
  updates = []
  renderer._update_blind_spot_barriers_carrot = lambda *args, **kwargs: updates.append((args, kwargs))
  renderer._draw_blind_spot_segments_carrot = lambda *_args: None

  renderer._draw_blind_spot_carrot(sm)

  assert len(updates) == 1
  assert updates[0][1] == {"update_left": True, "update_right": False}


def test_blind_spot_updates_only_active_side():
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_lane_barrier_vertices = [np.ones((4, 2), dtype=np.float32), np.ones((4, 2), dtype=np.float32)]
  car_state, radar_state, meta = blind_spot_messages(left_blindspot=True)
  sm = FakeSubMaster(modelV2=SimpleNamespace(meta=meta), carState=car_state, radarState=radar_state)
  updates = []
  draws = []
  renderer._update_blind_spot_barriers_carrot = lambda _, **kwargs: updates.append(kwargs)
  renderer._draw_blind_spot_segments_carrot = lambda points, color: draws.append((points, color))

  renderer._draw_blind_spot_carrot(sm)

  assert updates == [{"update_left": True, "update_right": False}]
  assert len(draws) == 1
  assert draws[0][0] is renderer._carrot_lane_barrier_vertices[0]


@pytest.mark.parametrize(
  "messages,sources,expected_rgb",
  [
    (blind_spot_messages(left_blindspot=True), source_payload(left_oem=True), (255, 179, 36)),
    (blind_spot_messages(left_blindspot=True), source_payload(left_vision=True), (26, 136, 255)),
    (blind_spot_messages(left_blindspot=True), source_payload(left_oem=True, left_vision=True), (255, 72, 64)),
  ],
)
def test_blind_spot_wall_color_reflects_detection_source(monkeypatch, messages, sources, expected_rgb):
  monkeypatch.setattr(model_renderer.time, "monotonic_ns", lambda: SOURCE_NOW)
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_lane_barrier_vertices = [np.ones((4, 2), dtype=np.float32), np.ones((4, 2), dtype=np.float32)]
  car_state, radar_state, meta = messages
  sm = FakeSubMaster(modelV2=SimpleNamespace(meta=meta), carState=car_state, radarState=radar_state,
                     customReservedRawData1=sources)
  draws = []
  renderer._update_blind_spot_barriers_carrot = lambda *_args, **_kwargs: None
  renderer._draw_blind_spot_segments_carrot = lambda _points, color: draws.append((color.r, color.g, color.b))

  renderer._draw_blind_spot_carrot(sm)

  assert draws == [expected_rgb]


def test_blind_spot_wall_colors_are_independent_by_side(monkeypatch):
  monkeypatch.setattr(model_renderer.time, "monotonic_ns", lambda: SOURCE_NOW)
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_lane_barrier_vertices = [np.zeros((4, 2), dtype=np.float32), np.ones((4, 2), dtype=np.float32)]
  car_state, radar_state, meta = blind_spot_messages(
    left_blindspot=True, right_blindspot=True,
  )
  sm = FakeSubMaster(
    modelV2=SimpleNamespace(meta=meta), carState=car_state, radarState=radar_state,
    customReservedRawData1=source_payload(left_vision=True, right_oem=True, right_vision=True),
  )
  draws = []
  renderer._update_blind_spot_barriers_carrot = lambda *_args, **_kwargs: None
  renderer._draw_blind_spot_segments_carrot = lambda points, color: draws.append(
    (points, (color.r, color.g, color.b))
  )

  renderer._draw_blind_spot_carrot(sm)

  assert draws == [
    (renderer._carrot_lane_barrier_vertices[0], (26, 136, 255)),
    (renderer._carrot_lane_barrier_vertices[1], (255, 72, 64)),
  ]


def test_blind_spot_wall_color_prefers_carstate_source_fields_over_stale_packet(monkeypatch):
  monkeypatch.setattr(model_renderer.time, "monotonic_ns", lambda: SOURCE_NOW)
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_lane_barrier_vertices = [np.ones((4, 2), dtype=np.float32), np.ones((4, 2), dtype=np.float32)]
  car_state, radar_state, meta = blind_spot_messages(left_blindspot=True)
  car_state.leftBlindspotOem = True
  car_state.leftBlindspotOnnx = True
  car_state.blindspotSplitSourcesValid = True
  stale_sources = source_payload(left_oem=False, left_vision=False)
  sm = FakeSubMaster(modelV2=SimpleNamespace(meta=meta), carState=car_state, radarState=radar_state,
                     customReservedRawData1=stale_sources)
  sm.valid["customReservedRawData1"] = False
  draws = []
  renderer._update_blind_spot_barriers_carrot = lambda *_args, **_kwargs: None
  renderer._draw_blind_spot_segments_carrot = lambda _points, color: draws.append((color.r, color.g, color.b))

  renderer._draw_blind_spot_carrot(sm)

  assert draws == [(255, 72, 64)]


class FakeParams:
  def __init__(self):
    self.values = {
      "ShowLaneInfo": 1,
      "ShowRadarInfo": 0,
      "ShowPathMode": 9,
      "ShowPathColor": 20,
      "ShowPathModeLane": 14,
      "ShowPathColorLane": 20,
      "ShowPathColorCruiseOff": 19,
      "CarrotTireTrajectory": 1,
      "CarrotTlvShowBox": 1,
    }
    self.calls = []

  def get_int(self, key):
    self.calls.append(key)
    return int(self.values[key])


def test_carrot_params_refresh_is_throttled(monkeypatch):
  params = FakeParams()
  monkeypatch.setattr(model_renderer.ui_state, "params", params)
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_params_next_refresh_time = 0.0

  renderer._refresh_carrot_params(0.0)
  assert len(params.calls) == len(params.values)
  assert renderer._carrot_show_path_mode_normal == 9

  params.values["ShowPathMode"] = 13
  renderer._refresh_carrot_params(0.999)
  assert len(params.calls) == len(params.values)
  assert renderer._carrot_show_path_mode_normal == 9

  renderer._refresh_carrot_params(1.0)
  assert len(params.calls) == 2 * len(params.values)
  assert renderer._carrot_show_path_mode_normal == 13


def test_carrot_params_failed_refresh_retries(monkeypatch):
  params = FakeParams()
  original_get_int = params.get_int
  failed = False

  def fail_once(key):
    nonlocal failed
    if key == "ShowPathColor" and not failed:
      failed = True
      raise OSError("temporary params read failure")
    return original_get_int(key)

  params.get_int = fail_once
  monkeypatch.setattr(model_renderer.ui_state, "params", params)
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_params_next_refresh_time = 0.0

  with pytest.raises(OSError):
    renderer._refresh_carrot_params(0.0)
  assert renderer._carrot_params_next_refresh_time == 0.0

  renderer._refresh_carrot_params(0.1)
  assert renderer._carrot_params_next_refresh_time == pytest.approx(1.1)


def test_lane_draw_reuses_cached_raw_points():
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_show_lane_info = 1
  renderer._lane_line_probs = np.ones(4, dtype=np.float32)
  renderer._road_edge_stds = np.zeros(2, dtype=np.float32)
  renderer._lane_lines = [
    model_renderer.ModelPoints(raw_points=np.array([[0.0, i, 0.0], [20.0, i, 0.0]], dtype=np.float32))
    for i in range(4)
  ]
  renderer._road_edges = [
    model_renderer.ModelPoints(raw_points=np.array([[0.0, i, 0.0], [20.0, i, 0.0]], dtype=np.float32))
    for i in range(2)
  ]
  renderer._get_path_length_idx = lambda *_: 1
  renderer._rect = model_renderer.rl.Rectangle(0.0, 0.0, 2160.0, 1080.0)
  projected_inputs = []

  def project(line, *_args, **_kwargs):
    projected_inputs.append(line)
    return np.empty((0, 2), dtype=np.float32)

  renderer._map_line_to_polygon = project
  car_state = SimpleNamespace(leftLaneLine=1, rightLaneLine=1)

  class LaneSubMaster(FakeSubMaster):
    def __getitem__(self, key):
      if key == "modelV2":
        raise AssertionError("lane draw must reuse cached model arrays")
      return super().__getitem__(key)

  sm = LaneSubMaster(modelV2=object(), carState=car_state)
  renderer._draw_lane_lines_carrot(sm)

  expected = [
    renderer._lane_lines[0].raw_points,
    renderer._lane_lines[1].raw_points,
    renderer._lane_lines[2].raw_points,
    renderer._lane_lines[3].raw_points,
  ]
  assert len(projected_inputs) == len(expected)
  assert all(actual is cached for actual, cached in zip(projected_inputs, expected, strict=True))


def test_lane_draw_builds_cached_optional_geometry():
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._carrot_show_lane_info = 2
  renderer._lane_line_probs = np.ones(4, dtype=np.float32)
  renderer._road_edge_stds = np.zeros(2, dtype=np.float32)
  renderer._lane_lines = [
    model_renderer.ModelPoints(raw_points=np.array([[0.0, i, 0.0], [20.0, i, 0.0]], dtype=np.float32))
    for i in range(4)
  ]
  renderer._road_edges = [
    model_renderer.ModelPoints(raw_points=np.array([[0.0, i, 0.0], [20.0, i, 0.0]], dtype=np.float32))
    for i in range(2)
  ]
  renderer._get_path_length_idx = lambda *_: 1
  renderer._rect = model_renderer.rl.Rectangle(0.0, 0.0, 2160.0, 1080.0)
  projected_inputs = []

  def project(line, *_args, **_kwargs):
    projected_inputs.append(line)
    return np.empty((0, 2), dtype=np.float32)

  renderer._map_line_to_polygon = project
  car_state = SimpleNamespace(leftLaneLine=24, rightLaneLine=1)

  class LaneSubMaster(FakeSubMaster):
    def __getitem__(self, key):
      if key == "modelV2":
        raise AssertionError("lane draw must reuse cached model arrays")
      return super().__getitem__(key)

  sm = LaneSubMaster(modelV2=object(), carState=car_state)
  renderer._draw_lane_lines_carrot(sm)

  expected = [
    renderer._lane_lines[0].raw_points,
    renderer._lane_lines[1].raw_points,
    renderer._lane_lines[1].raw_points,
    renderer._lane_lines[2].raw_points,
    renderer._lane_lines[3].raw_points,
    renderer._road_edges[0].raw_points,
    renderer._road_edges[1].raw_points,
  ]
  assert len(projected_inputs) == len(expected)
  assert all(actual is cached for actual, cached in zip(projected_inputs, expected, strict=True))


def test_model_overlay_draw_order():
  renderer = object.__new__(model_renderer.ModelRenderer)
  calls = []
  renderer._draw_path_carrot = lambda _: calls.append("path")
  renderer._draw_lane_lines_carrot = lambda _: calls.append("laneLines")
  renderer._draw_ar_turn_carrot = lambda _: calls.append("arTurn")
  renderer._draw_blind_spot_carrot = lambda _: calls.append("blindSpot")
  renderer._draw_radar_info_carrot = lambda _: calls.append("radar")
  renderer._carrot_tlv_show_box = 0
  renderer._tlv_overlay = SimpleNamespace(render=lambda *_a, **_k: None)

  renderer._draw_carrot_overlays(object())

  assert calls == ["path", "laneLines", "arTurn", "blindSpot", "radar"]


def test_tlv_overlay_called_only_when_show_box_truthy():
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._draw_path_carrot = lambda _: None
  renderer._draw_lane_lines_carrot = lambda _: None
  renderer._draw_ar_turn_carrot = lambda _: None
  renderer._draw_blind_spot_carrot = lambda _: None
  renderer._draw_radar_info_carrot = lambda _: None
  calls = []
  renderer._tlv_overlay = SimpleNamespace(render=lambda *a, **k: calls.append((a, k)))
  sm = object()
  renderer._rect = model_renderer.rl.Rectangle(0.0, 0.0, 2160.0, 1080.0)
  renderer._float_boxes = []

  renderer._carrot_tlv_show_box = 0
  renderer._draw_carrot_overlays(sm)
  assert calls == []

  renderer._carrot_tlv_show_box = 1
  renderer._draw_carrot_overlays(sm)
  assert len(calls) == 1
  assert calls[0][0][0] is sm
  assert calls[0][0][1] is renderer._rect
  assert calls[0][0][2] is renderer._float_boxes


def test_render_stale_data_skips_overlays(monkeypatch):
  renderer = object.__new__(model_renderer.ModelRenderer)
  calls = []
  renderer._draw_carrot_overlays = lambda _: calls.append("overlays")
  sm = SimpleNamespace(recv_frame={"liveCalibration": 0, "modelV2": 0})
  monkeypatch.setattr(model_renderer.ui_state, "sm", sm, raising=False)
  monkeypatch.setattr(model_renderer.ui_state, "started_frame", 1, raising=False)

  renderer._render(object())

  assert calls == []


AR_ASSETS = Path(__file__).parents[2] / "assets" / "images" / "nav"


def png_size(name: str) -> tuple[int, int]:
  with open(AR_ASSETS / f"{name}.png", "rb") as f:
    header = f.read(24)
  assert header[:8] == b"\x89PNG\r\n\x1a\n"
  return struct.unpack(">II", header[16:24])


def ar_submaster(*, turn=2, dist=15.0, lead=True, d_rel=12.0, y_rel=-0.6, route=True):
  carrot_man = SimpleNamespace(
    xTurnInfo=turn,
    xDistToTurn=dist,
    nGoPosDist=100 if route else 0,
    nGoPosTime=10,
    atcType="",
  )
  lead_one = SimpleNamespace(status=lead, dRel=d_rel, yRel=y_rel)
  return FakeSubMaster(carrotMan=carrot_man, radarState=SimpleNamespace(leadOne=lead_one))


def ar_renderer(monkeypatch):
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._path = SimpleNamespace(raw_points=np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float32))
  renderer._path_offset_z = 0.0
  renderer._float_boxes = []

  def project(pts):
    pts = np.asarray(pts, dtype=np.float64)
    return np.column_stack((960.0 + 1000.0 * pts[:, 1] / pts[:, 0], 540.0 + 1000.0 * pts[:, 2] / pts[:, 0]))

  def texture(name):
    width, height = png_size(name)
    return SimpleNamespace(width=width, height=height, id=0)

  monkeypatch.setattr(renderer, "_project", project)
  monkeypatch.setattr(model_renderer.hs, "_texture", texture)
  monkeypatch.setattr(model_renderer.hs, "_blit", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.hs, "scrim", lambda *args, **kwargs: None)
  return renderer


def ar_sign_box_for(renderer, turn, dist, lateral):
  pts = renderer._project(np.array([[dist, lateral, 0.0], [dist, lateral, -renderer.AR_HEIGHT_M],
                                    [dist, lateral - 1.1, 0.0], [dist, lateral + 1.1, 0.0]]))
  foot_x, foot_y = (float(v) for v in pts[0])
  height = min(renderer.AR_MAX_PX, max(renderer.AR_MIN_PX, foot_y - float(pts[1, 1])))
  return model_renderer.hs.ar_sign_box(turn, foot_x, foot_y, height)


def test_boxes_overlap_true_false_and_edge_gap():
  overlap = model_renderer.ModelRenderer._boxes_overlap
  a = (0.0, 0.0, 100.0, 50.0)

  assert overlap(a, (60.0, 20.0, 100.0, 50.0), 0.0)
  assert overlap((60.0, 20.0, 100.0, 50.0), a, 0.0)

  right = (120.0, 20.0, 100.0, 50.0)
  assert not overlap(a, right, 0.0)
  assert not overlap(a, right, 20.0)
  assert overlap(a, right, 21.0)

  below = (0.0, 60.0, 100.0, 50.0)
  assert not overlap(a, below, 0.0)
  assert not overlap(a, below, 10.0)
  assert overlap(a, below, 11.0)


def test_ar_turn_sign_pushes_toward_turn_side_until_lead_clears(monkeypatch):
  renderer = ar_renderer(monkeypatch)
  sm = ar_submaster()

  lead = renderer._ar_lead_box(sm, renderer._path.raw_points)
  assert lead is not None
  unpushed = ar_sign_box_for(renderer, turn=2, dist=15.0, lateral=renderer.AR_LATERAL)
  assert renderer._boxes_overlap(unpushed, lead, renderer.AR_LEAD_GAP)

  for _ in range(10):
    renderer._draw_ar_turn_carrot(sm)

  assert renderer._ar_push == pytest.approx(0.75)
  assert renderer._ar_box is not None
  assert not renderer._boxes_overlap(renderer._ar_box, lead, 0.0)
  # The right-turn sign (side +1) ends clear of the lead's right edge.
  assert renderer._ar_box[0] > lead[0] + lead[2]


def test_ar_turn_sign_without_lead_keeps_the_old_placement(monkeypatch):
  renderer = ar_renderer(monkeypatch)
  sm = ar_submaster(lead=False)
  expected = ar_sign_box_for(renderer, turn=2, dist=15.0, lateral=renderer.AR_LATERAL)

  renderer._draw_ar_turn_carrot(sm)

  assert renderer._ar_push == 0.0
  assert renderer._ar_box == pytest.approx(expected)
  assert len(renderer._float_boxes) == 1
  assert renderer._float_boxes[0] == pytest.approx(expected)


def test_ar_push_is_cleared_when_the_turn_state_disappears(monkeypatch):
  renderer = ar_renderer(monkeypatch)
  renderer._draw_ar_turn_carrot(ar_submaster())
  assert renderer._ar_push > 0.0
  assert "_ar_push" in renderer.__dict__

  renderer._draw_ar_turn_carrot(ar_submaster(route=False))

  assert "_ar_push" not in renderer.__dict__


def lead_renderer(**overrides):
  renderer = object.__new__(model_renderer.ModelRenderer)
  defaults = {
    "_carrot_soft_hold_active": False,
    "_carrot_brake_hold_active": False,
    "_carrot_carrot_cruise": False,
    "_carrot_long_active": False,
    "_carrot_x_state": 0,
    "_carrot_lead_dist": 0.0,
    "_carrot_vision_dist": 0.0,
    "_carrot_radar_track_id": -1,
    "_carrot_lead_status": False,
    "_carrot_lead_speed": 0.0,
    "_carrot_lead_closing": False,
    "_carrot_lead_vrel": 0.0,
    "_carrot_lead_trend": 0,
    "_carrot_path_alpha": 0.85,
    "_carrot_end_fx": 960.0,
    "_carrot_end_fy": 600.0,
    "_carrot_end_fwidth": 200.0,
    "_carrot_lead_seen_since": None,
    "_carrot_lead_gone_since": None,
    "_carrot_card_on_lead": False,
    "_carrot_last_lead_roof": None,
    "_carrot_card_pos": None,
    "_carrot_state_figures": ([], (0.0, 0.0)),
    "_path_offset_z": 1.22,
    "_car_space_transform": np.array([[960.0, 2648.0, 0.0], [604.0, 0.0, 2648.0], [1.0, 0.0, 0.0]]),
    "_picture": None,
    "_picture_place": (1.0, 0.0, 0.0),
    "_lead_size": model_renderer.LeadSize(),
    "_lead_size_ok": True,
    "_lead_place": None,
    "_lead_pace": np.zeros(3),
    "_lead_figures_inside": False,
    "_lead_figures_drop": model_renderer.LEAD_LIFT + model_renderer.LEAD_CARD_H / 2,
  }
  for key, value in {**defaults, **overrides}.items():
    setattr(renderer, key, value)
  return renderer


def test_lead_runs_are_speed_then_gap_without_trend(monkeypatch):
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  renderer = lead_renderer(
    _carrot_lead_dist=12.5,
    _carrot_vision_dist=14.3,
    _carrot_radar_track_id=0,
    _carrot_lead_status=True,
    _carrot_lead_speed=30.0,
    _carrot_lead_closing=False,
  )

  # No source dots, no vision cross-check and no relative-speed arrow: the lead speed leads, then the radar gap.
  assert renderer._lead_runs_carrot() == [
    ("num", "30", model_renderer.LEAD_SIZE, model_renderer.hs.TEXT),
    ("unit", "", model_renderer.LEAD_UNIT_SIZE, model_renderer.hs.TEXT),
    ("bar",),
    ("num", "12", model_renderer.LEAD_SIZE, model_renderer.hs.TEXT),
    ("unit", "m", model_renderer.LEAD_UNIT_SIZE, model_renderer.hs.TEXT),
  ]


def test_lead_runs_keep_speed_and_gap_during_soft_hold(monkeypatch):
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  renderer = lead_renderer(
    _carrot_soft_hold_active=True,
    _carrot_lead_dist=12.5,
    _carrot_vision_dist=14.3,
    _carrot_radar_track_id=0,
    _carrot_lead_status=True,
    _carrot_lead_speed=30.0,
    _carrot_lead_closing=False,
  )

  # SoftHold has its own centre pill now, so an active hold leaves the readout untouched.
  assert renderer._lead_runs_carrot() == [
    ("num", "30", model_renderer.LEAD_SIZE, model_renderer.hs.TEXT),
    ("unit", "", model_renderer.LEAD_UNIT_SIZE, model_renderer.hs.TEXT),
    ("bar",),
    ("num", "12", model_renderer.LEAD_SIZE, model_renderer.hs.TEXT),
    ("unit", "m", model_renderer.LEAD_UNIT_SIZE, model_renderer.hs.TEXT),
  ]


def test_lead_runs_read_zero_for_a_stopped_lead(monkeypatch):
  # The speed column stays when the lead stops, so the row keeps its shape when the lead stops and pulls away.
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  for speed, text in ((0.0, "0"), (-0.4, "0"), (0.3, "0"), (6.0, "6")):
    renderer = lead_renderer(_carrot_lead_dist=4.2, _carrot_radar_track_id=0, _carrot_lead_status=True,
                             _carrot_lead_speed=speed)
    assert [run[1] for run in renderer._lead_runs_carrot() if run[0] == "num"] == [text, "4.2"]


@pytest.mark.parametrize("radar", [True, False])
@pytest.mark.parametrize("prob", [0.9, 0.4])
def test_gap_of_a_followed_lead_never_depends_on_the_raw_model_confidence(monkeypatch, radar, prob):
  # On real drives a camera-only lead's confidence dipped below 0.5 about five times a minute.
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  renderer = lead_renderer(_path=SimpleNamespace(raw_points=np.array([[float(x), 0.0, 0.0] for x in range(0, 101, 10)])),
                           _map_to_screen=lambda x, y, z: None)
  lead = SimpleNamespace(status=True, dRel=42.0, yRel=0.0, radar=radar, radarTrackId=5 if radar else -1, vLead=20.0, vRel=0.0)
  sm = FakeSubMaster(
    modelV2=SimpleNamespace(leadsV3=[SimpleNamespace(prob=prob, x=[43.52])]),
    radarState=SimpleNamespace(leadOne=lead, leadTwo=SimpleNamespace(radar=False, dRel=0.0)),
    longitudinalPlan=SimpleNamespace(xState=0, trafficState=0, tFollow=1.2, desiredDistance=30.0),
    selfdriveState=SimpleNamespace(enabled=True),
    carState=SimpleNamespace(vEgo=20.0, brakeHoldActive=False, softHoldActive=0, carrotCruise=0),
  )

  renderer._update_path_end_carrot(sm)

  assert [run[1] for run in renderer._lead_runs_carrot() if run[0] == "num"] == ["72", "42"]


def test_lead_state_words_each_have_their_own_colour():
  hs = model_renderer.hs
  cases = [
    (dict(_carrot_brake_hold_active=True, _carrot_carrot_cruise=True), "오토홀드", hs.GREEN),
    (dict(_carrot_carrot_cruise=True), "당근 크루즈", hs.CARROT),
    (dict(_carrot_long_active=True, _carrot_x_state=3, _carrot_v_ego=5.0, _carrot_traffic_state=1), "신호 감속", hs.YELLOW),
    (dict(_carrot_long_active=True, _carrot_x_state=5, _carrot_v_ego=0.0, _carrot_traffic_state=1), "신호 대기", hs.SOFT_RED),
    (dict(_carrot_long_active=True, _carrot_x_state=3, _carrot_v_ego=0.0, _carrot_traffic_state=1000), "신호 오류", hs.LAVENDER),
    (dict(_carrot_long_active=True, _carrot_x_state=4), "E2E주행중", hs.SKY),
  ]
  colours = []
  for overrides, word, colour in cases:
    assert lead_renderer(**overrides)._state_word_carrot() == (word, colour)
    colours.append(colour)
  assert len({(c.r, c.g, c.b) for c in colours}) == len(cases)
  assert lead_renderer(_carrot_long_active=True)._state_word_carrot() is None
  assert lead_renderer(_carrot_soft_hold_active=True)._state_word_carrot() is None  # the HUD has a chip for it


class CardType:
  """Fixed-advance type: every glyph is half its size wide, tracking adds per character; draws are recorded."""
  def __init__(self):
    self.drawn = []

  def width(self, text, size, weight=None, spacing=0.0):
    return len(text) * size * 0.5 + spacing * len(text)

  def draw(self, text, x, baseline, size, color, weight=None, align=0.0, shadow=False, spacing=0.0):
    self.drawn.append((text, x, baseline, size, color, weight))
    return self.width(text, size, weight, spacing)

  def draw_mid(self, text, x, middle, size, color, weight=None, align=0.0, shadow=False, spacing=0.0):
    return self.draw(text, x, middle, size, color, weight, align, shadow, spacing)


def card_renderer(monkeypatch, **state):
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  monkeypatch.setattr(model_renderer.hs, "clear_of_panels", lambda x, y, w, h: y)
  renderer = lead_renderer(**state)
  renderer._rect = model_renderer.rl.Rectangle(30, 30, 2100, 1020)
  renderer._type = CardType()
  renderer._float_boxes = []
  renderer._lead_w = 0.0
  return renderer


def record_draws(monkeypatch):
  """Plates drawn, with everything else the readout draws silenced."""
  plates = []
  monkeypatch.setattr(model_renderer.hs, "glass_card", lambda *args, **kwargs: plates.append(args))
  monkeypatch.setattr(model_renderer.rl, "draw_rectangle_rec", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.rl, "draw_rectangle_gradient_v", lambda *args, **kwargs: None)
  return plates


def test_lead_figures_stand_under_the_box_without_a_plate(monkeypatch, shades):
  renderer = card_renderer(monkeypatch, _carrot_lead_dist=49.0, _carrot_radar_track_id=0, _carrot_lead_status=True,
                           _carrot_lead_speed=80.0)
  plates = record_draws(monkeypatch)

  renderer._layout_lead_capsule_carrot(960.0, 500.0, 640.0)
  plate, (cols, cx, mid, w) = renderer._lead_capsule
  renderer._draw_lead_capsule_carrot(*renderer._lead_capsule)

  assert plate is None and plates == []
  assert [col[0][1] for col in cols] == ["80", "49"]
  h = model_renderer.LEAD_CARD_H
  # The figures hang under the box and are claimed against the other floating labels.
  assert mid - h / 2 == pytest.approx(640.0 + model_renderer.LEAD_LIFT)
  assert renderer._float_boxes == [(cx - w / 2, mid - h / 2, w, h)]
  assert [shade[:2] for shade in shades] == [(cx, mid)]
  assert [d[0] for d in renderer._type.drawn] == ["80", "49", "m"]  # no km/h anywhere on this screen
  figures = [d for d in renderer._type.drawn if d[0] in ("80", "49")]
  # Both figures share one size, weight and baseline, and the metre stands on it too.
  assert {(d[2], d[3], d[5]) for d in figures} == {(figures[0][2], model_renderer.LEAD_SIZE, model_renderer.hs.BOLD)}
  assert renderer._type.drawn[-1][2] == figures[0][2]
  # The row stays inside its slot, speed left of gap.
  assert cx - w / 2 < figures[0][1] < cx < figures[1][1] < cx + w / 2


def test_lead_figures_width_holds_while_a_digit_changes(monkeypatch):
  renderer = card_renderer(monkeypatch, _carrot_lead_dist=49.0, _carrot_radar_track_id=0, _carrot_lead_status=True,
                           _carrot_lead_speed=80.0)
  renderer._layout_lead_capsule_carrot(960.0, 500.0, 640.0)
  w80 = renderer._lead_capsule[1][3]
  renderer._carrot_lead_speed = 81.0
  renderer._layout_lead_capsule_carrot(960.0, 500.0, 640.0)

  assert renderer._lead_capsule[1][3] == w80


def test_lead_figures_get_a_red_plate_and_turn_white_when_closing(monkeypatch, shades):
  renderer = card_renderer(monkeypatch, _carrot_lead_dist=20.0, _carrot_radar_track_id=0, _carrot_lead_status=True,
                           _carrot_lead_speed=40.0, _carrot_lead_closing=True)
  plates = record_draws(monkeypatch)

  renderer._layout_lead_capsule_carrot(960.0, 500.0, 640.0)
  renderer._draw_lead_capsule_carrot(*renderer._lead_capsule)

  assert [plate[5] for plate in plates] == [model_renderer.hs.CARD_WARN]
  assert shades == []
  assert all(d[4] is model_renderer.hs.TEXT for d in renderer._type.drawn if d[0] in ("40", "20"))


def test_a_state_word_shows_alone_without_a_lead(monkeypatch):
  renderer = card_renderer(monkeypatch, _carrot_brake_hold_active=True)
  record_draws(monkeypatch)

  renderer._layout_lead_capsule_carrot(960.0, 500.0, 640.0)
  renderer._draw_lead_capsule_carrot(*renderer._lead_capsule)

  assert renderer._lead_capsule[1] is None
  assert [d[0] for d in renderer._type.drawn] == ["오토홀드"]


def test_nothing_is_drawn_without_a_lead_or_a_state(monkeypatch):
  renderer = card_renderer(monkeypatch)
  renderer._layout_lead_capsule_carrot(960.0, 500.0, 640.0)

  assert renderer._lead_capsule is None
  assert renderer._float_boxes == []


def _drawn_readout(monkeypatch, cx=900.0, box_top=500.0, box_foot=640.0, **state):
  renderer = card_renderer(monkeypatch, _carrot_lead_dist=49.0, _carrot_radar_track_id=0, _carrot_lead_status=True,
                           _carrot_lead_speed=45.0, _carrot_card_on_lead=True, **state)
  plates = record_draws(monkeypatch)
  renderer._layout_lead_capsule_carrot(cx, box_top, box_foot)
  renderer._draw_lead_capsule_carrot(*renderer._lead_capsule)
  return renderer, {d[0]: d[1:] for d in renderer._type.drawn}, plates


SLOWING = dict(_carrot_long_active=True, _carrot_x_state=3, _carrot_v_ego=12.0, _carrot_traffic_state=1)


def test_state_word_sits_over_the_box_and_never_moves_the_figures(monkeypatch):
  hs = model_renderer.hs
  _, plain, _ = _drawn_readout(monkeypatch, _carrot_lead_trend=-1)
  _, worded, plates = _drawn_readout(monkeypatch, _carrot_lead_trend=-1, **SLOWING)

  assert list(worded) == ["신호 감속", "45", "49", "m"]
  # Same place, size and weight for every figure with and without the word.
  for text in plain:
    assert worded[text][:3] == pytest.approx(plain[text][:3])
    assert worded[text][4] == plain[text][4]
  # The word is the readout's one colour: the trend tint gives way to white.
  assert plain["45"][3] is hs.AMBER
  assert worded["신호 감속"][2:4] == (model_renderer.LEAD_STATE_SIZE, hs.YELLOW)
  assert worded["45"][3] is hs.TEXT and worded["49"][3] is hs.TEXT
  # Its plate stands clear above the box, wide enough for the word.
  (x, y, w, h, *_), = plates
  assert y + h == pytest.approx(500.0 - model_renderer.LEAD_LIFT)
  assert w >= CardType().width("신호 감속", model_renderer.LEAD_STATE_SIZE) + 2 * model_renderer.LEAD_PAD


def test_closing_in_reddens_the_figures_and_leaves_the_word_its_colour(monkeypatch):
  hs = model_renderer.hs
  _, drawn, plates = _drawn_readout(monkeypatch, _carrot_lead_closing=True, **SLOWING)

  assert [plate[5] for plate in plates] == [hs.CARD_BODY, hs.CARD_WARN]
  assert drawn["신호 감속"][3] is hs.YELLOW
  assert all(drawn[text][3] is hs.TEXT for text in ("45", "49"))


def test_state_word_keeps_the_last_figures_only_through_a_short_dropout(monkeypatch):
  renderer, _, _ = _drawn_readout(monkeypatch, **SLOWING)
  held = renderer._lead_capsule
  renderer._carrot_lead_status = False
  renderer._carrot_lead_dist = 0.0
  renderer._layout_lead_capsule_carrot(960.0, 460.0, 560.0)  # the caller now passes the path end
  assert renderer._lead_capsule == held  # word and figures alike stay where they were

  renderer._carrot_card_on_lead = False  # gone past the pin time
  renderer._layout_lead_capsule_carrot(960.0, 460.0, 560.0)
  assert renderer._lead_capsule[0] is not None and renderer._lead_capsule[1] is None
  # Back in the slot but not settled yet: still the word alone, never the old figures.
  renderer._carrot_lead_status = True
  renderer._layout_lead_capsule_carrot(960.0, 460.0, 560.0)
  assert renderer._lead_capsule[1] is None


def box_renderer(monkeypatch, *, scale=58.0, base=600.0, size=None, **state):
  renderer = card_renderer(monkeypatch, _carrot_lead_dist=49.0, _carrot_lead_status=True, _carrot_lead_speed=45.0,
                           _carrot_path_x=1080, _carrot_path_y=base, _carrot_path_width_px=140,
                           _lead_place=np.array([1080.0, base, scale]), _carrot_tf_distance=0.0, **state)
  renderer._lead_size.width, renderer._lead_size.height, renderer._lead_size.side, renderer._lead_size.foot = size or (1.85, 1.5, 0.0, 0.0)
  frames = []
  monkeypatch.setattr(model_renderer.hs, "frame", lambda x, y, w, h, width, color, shade=None: frames.append((x, y, w, h, width, color)))
  renderer._draw_path_end_overlay_carrot()
  return renderer, frames


@pytest.mark.parametrize("track_id, closing, colour", [
  (0, False, model_renderer.LEAD_RADAR),
  (7, False, model_renderer.LEAD_TRACK),
  (-1, False, model_renderer.LEAD_BLUE),
  (7, True, model_renderer.LEAD_RED),
])
def test_the_lead_stands_in_one_box_coloured_by_what_sees_it(monkeypatch, track_id, closing, colour):
  renderer, frames = box_renderer(monkeypatch, _carrot_radar_track_id=track_id, _carrot_lead_closing=closing)

  (x, y, w, h, width, drawn), = frames
  assert drawn is colour
  assert width == (model_renderer.LEAD_BOX_STROKE_CLOSING if closing else model_renderer.LEAD_BOX_STROKE)
  assert x + w / 2 == pytest.approx(1080.0)
  assert y < 600.0 < y + h  # around the car: from over its roof to just under its bumper
  assert renderer._float_boxes[0] == (x, y, w, h)  # other cars' tags keep off it


def test_no_box_without_a_lead(monkeypatch):
  renderer = card_renderer(monkeypatch, _carrot_path_x=1080, _carrot_path_y=600, _carrot_path_width_px=127,
                           _carrot_tf_distance=0.0)
  monkeypatch.setattr(model_renderer.hs, "frame", lambda *args: pytest.fail("a box without a lead"))
  renderer._draw_path_end_overlay_carrot()

  assert renderer._lead_capsule is None


@pytest.mark.parametrize("scale", [40.0, 58.0, 140.0])
@pytest.mark.parametrize("size", [(1.7, 1.45, 0.0, 0.0), (1.9, 1.85, 0.3, 0.05), (2.5, 3.6, -0.4, -0.1)])
def test_the_box_is_as_large_as_the_car(monkeypatch, scale, size):
  _, frames = box_renderer(monkeypatch, scale=scale, base=600.0, size=size, _carrot_radar_track_id=7)

  x, y, w, h, *_ = frames[0]
  pad = model_renderer.LEAD_BOX_PAD
  assert w - 2 * pad == pytest.approx(size[0] * scale)
  assert h - 2 * pad == pytest.approx(size[1] * scale)
  assert x + w / 2 == pytest.approx(1080.0 + size[2] * scale)
  assert y + h - pad == pytest.approx(600.0 - size[3] * scale)


def test_a_very_far_lead_keeps_a_box_that_can_be_seen(monkeypatch):
  _, frames = box_renderer(monkeypatch, scale=20.0, base=560.0, _carrot_radar_track_id=7)

  _, _, w, h, *_ = frames[0]
  assert w == pytest.approx(model_renderer.LEAD_BOX_MIN + 2 * model_renderer.LEAD_BOX_PAD)
  assert w > h > 0.7 * w


@pytest.mark.parametrize("scale, base, inside", [(40.0, 580.0, False), (145.0, 720.0, False), (290.0, 880.0, True), (450.0, 1040.0, True)])
def test_the_figures_keep_off_the_bottom_row_and_go_inside_a_near_box(monkeypatch, scale, base, inside):
  renderer, frames = box_renderer(monkeypatch, scale=scale, base=base, _carrot_radar_track_id=7)
  for _ in range(20):  # they glide there
    renderer._draw_path_end_overlay_carrot()

  _, y, _, h, *_ = frames[-1]
  mid = renderer._lead_capsule[1][2]
  half = model_renderer.LEAD_CARD_H / 2
  assert y + h <= 1050 - model_renderer.LEAD_FLOOR + 0.01
  assert (mid + half <= y + h) if inside else (mid - half >= y + h)
  assert mid + half <= 1050 - 110


def test_a_near_box_does_not_flip_its_figures_in_and_out(monkeypatch):
  renderer, _ = box_renderer(monkeypatch, scale=200.0, base=800.0, _carrot_radar_track_id=7)
  sides = []
  for foot in (811.0, 813.0) * 10:
    renderer._lead_figures_mid_carrot(foot)
    sides.append(renderer._lead_figures_inside)
  assert sum(a != b for a, b in zip(sides, sides[1:], strict=False)) <= 1


def _place_renderer(**state):
  renderer = lead_renderer(_carrot_radar_track_id=7, **state)
  read = []
  renderer._lead_size = SimpleNamespace(follow=lambda track, dist, now: False, due=lambda now: True, glide=lambda now: None,
                                        read=lambda patch, now: read.append(patch))
  return renderer, read


def test_the_lead_is_placed_from_the_camera_not_from_the_radar():
  # The radar measures from the front bumper, 1.52 m ahead of the camera; near cars were drawn too large without it.
  renderer, _ = _place_renderer()
  renderer._update_lead_place_carrot(8.48, 0.5, 0.0, 1.0)

  x, foot, scale = renderer._lead_place
  assert scale == pytest.approx(2648.0 / 10.0)
  assert x == pytest.approx(960.0 + 0.5 * scale)
  assert foot == pytest.approx(604.0 + 1.22 * scale)


def test_the_size_is_read_where_the_picture_shows_the_lead(monkeypatch):
  asked = []
  monkeypatch.setattr(model_renderer, "window", lambda *args: asked.append(args) or "patch")
  frame = SimpleNamespace(data=b"", width=1928, height=1208, stride=2048)
  renderer, read = _place_renderer(_picture=frame, _picture_place=(1.1, 20.0, -70.0))
  renderer._update_lead_place_carrot(24.96, 0.0, 0.0, 1.0)

  x, foot, scale = renderer._lead_place
  assert read == ["patch"]
  assert asked[0][1:4] == (1928, 1208, 2048)
  assert asked[0][4:] == pytest.approx(((x - 20.0) / 1.1, (foot + 70.0) / 1.1, scale / 1.1))


def test_a_picture_that_cannot_be_read_costs_the_size_not_the_screen(monkeypatch):
  tries = []
  def broken(*args):
    tries.append(args)
    raise ValueError("no picture")
  monkeypatch.setattr(model_renderer, "window", broken)
  monkeypatch.setattr(model_renderer.cloudlog, "exception", lambda *args: None)
  renderer, _ = _place_renderer(_picture=SimpleNamespace(data=b"", width=1928, height=1208, stride=2048))
  for now in (1.0, 2.0, 3.0):
    renderer._update_lead_place_carrot(25.0, 0.0, 0.0, now)

  assert len(tries) == 1 and renderer._lead_place is not None


def test_the_box_keeps_up_with_a_lead_moving_across_the_screen():
  renderer, _ = _place_renderer()
  for i in range(60):  # 1.5 m/s sideways at 20 m
    renderer._update_lead_place_carrot(20.0, 0.075 * i, 0.0, 1.0 + 0.05 * i)
  behind = 960.0 + 0.075 * 59 * 2648.0 / 21.52 - renderer._lead_place[0]
  assert abs(behind) < 6.0  # px


def test_a_lead_beside_or_behind_the_camera_has_no_place():
  renderer, _ = _place_renderer()
  renderer._update_lead_place_carrot(-3.0, 0.0, 0.0, 1.0)
  assert renderer._lead_place is None


def _signal_wait_renderer(monkeypatch):
  return card_renderer(monkeypatch, _carrot_long_active=True, _carrot_x_state=5, _carrot_v_ego=0.0,
                       _carrot_traffic_state=1)


def _end_roof(renderer):
  return renderer._carrot_end_fx, renderer._carrot_end_fy - renderer._carrot_end_fwidth * model_renderer.LEAD_ROOF


def test_signal_wait_stays_put_while_a_far_car_blinks_in_and_out_of_the_lead_slot(monkeypatch):
  # 12-19 red light (route 576 seg 67-68): the lead blinked on 105 times in 100 s, the longest for 0.95 s.
  renderer = _signal_wait_renderer(monkeypatch)
  end_x, end_top = _end_roof(renderer)
  lead_x, lead_top = 900.0, 380.0  # the far car's roof, well away from the path end
  now, positions = 0.0, []
  for on_s, off_s in [(0.05, 0.15), (0.95, 0.05), (0.3, 0.1), (0.75, 0.15), (0.05, 0.05)] * 6:
    for lead, span in ((True, on_s), (False, off_s)):
      for _ in range(max(1, round(span / 0.05))):
        renderer._update_card_on_lead_carrot(lead, now)
        renderer._carrot_lead_status = lead
        renderer._carrot_lead_dist = 60.0 if lead else 0.0
        renderer._layout_lead_capsule_carrot(lead_x if lead else end_x, lead_top if lead else end_top, 520.0)
        plate, figures = renderer._lead_capsule
        assert figures is None  # the blinking car never flashes its figures
        positions.append(plate[1:3])
        now += 0.05

  assert not renderer._carrot_card_on_lead
  xs = [p[0] for p in positions]
  mids = [p[1] for p in positions]
  # Never pulled towards the blinking car: the word holds its place over the path end.
  assert max(xs) - min(xs) < 1e-6
  assert max(mids) - min(mids) < 1e-6
  assert mids[0] == pytest.approx(end_top - model_renderer.LEAD_LIFT - model_renderer.LEAD_STATE_H / 2)


def test_signal_wait_moves_onto_a_settled_lead_and_ignores_short_dropouts(monkeypatch):
  renderer = _signal_wait_renderer(monkeypatch)
  n = round(model_renderer.LEAD_PIN_S * 20)  # frames at 20 Hz in one pin time
  for i in range(n):  # seen for one frame less than the pin time: not yet
    renderer._update_card_on_lead_carrot(True, i / 20)
  assert not renderer._carrot_card_on_lead
  t = n / 20
  renderer._update_card_on_lead_carrot(True, t)  # the full pin time without a break
  assert renderer._carrot_card_on_lead
  for i in range(1, 11):  # a 0.5 s dropout keeps it on the lead
    renderer._update_card_on_lead_carrot(False, t + i / 20)
  assert renderer._carrot_card_on_lead
  t += 11 / 20
  renderer._update_card_on_lead_carrot(True, t)
  for i in range(1, n):  # gone for one frame less than the pin time: still on
    renderer._update_card_on_lead_carrot(False, t + i / 20)
  assert renderer._carrot_card_on_lead
  renderer._update_card_on_lead_carrot(False, t + (n + 2) / 20)  # gone past the pin time: back to the path end
  assert not renderer._carrot_card_on_lead


def test_signal_wait_eases_onto_the_lead_box_once_settled(monkeypatch):
  renderer = _signal_wait_renderer(monkeypatch)
  renderer._layout_lead_capsule_carrot(*_end_roof(renderer), 600.0)  # over the path end first
  start = renderer._lead_capsule[0][1:3]
  renderer._carrot_card_on_lead = True
  renderer._carrot_lead_status = True
  lead_x, box_top = 900.0, 380.0
  renderer._layout_lead_capsule_carrot(lead_x, box_top, 520.0)
  first = renderer._lead_capsule[0][1:3]
  assert lead_x < first[0] < start[0]  # eased, not jumped
  for _ in range(60):
    renderer._layout_lead_capsule_carrot(lead_x, box_top, 520.0)

  cx, mid = renderer._lead_capsule[0][1:3]
  assert cx == pytest.approx(lead_x, abs=0.1)
  assert mid + model_renderer.LEAD_STATE_H / 2 == pytest.approx(box_top - model_renderer.LEAD_LIFT, abs=0.1)


def test_signal_wait_keeps_its_place_through_a_dropout(monkeypatch):
  renderer = _signal_wait_renderer(monkeypatch)
  renderer._carrot_card_on_lead = True
  renderer._carrot_lead_status = True
  for _ in range(5):
    renderer._layout_lead_capsule_carrot(900.0, 380.0, 520.0)
  held = renderer._lead_capsule[0][1:3]
  # The lead drops out for a few frames; the caller then passes the path-end point.
  renderer._carrot_lead_status = False
  for _ in range(5):
    renderer._layout_lead_capsule_carrot(*_end_roof(renderer), 600.0)

  assert renderer._lead_capsule[0][1:3] == pytest.approx(held)


def test_figures_follow_the_lead_directly(monkeypatch):
  renderer = card_renderer(monkeypatch, _carrot_lead_dist=30.0, _carrot_radar_track_id=0, _carrot_lead_status=True,
                           _carrot_lead_speed=0.0, _carrot_card_pos=(1.0, 2.0))
  renderer._layout_lead_capsule_carrot(900.0, 380.0, 520.0)

  assert renderer._lead_capsule[1][1] == 900.0
  assert renderer._carrot_card_pos is None


def test_lead_runs_vision_only_shows_vision_distance_with_tenths_up_close(monkeypatch):
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  renderer = lead_renderer(_carrot_vision_dist=8.7)

  assert renderer._lead_runs_carrot() == [
    ("num", "8.7", model_renderer.LEAD_SIZE, model_renderer.hs.TEXT),
    ("unit", "m", model_renderer.LEAD_UNIT_SIZE, model_renderer.hs.TEXT),
  ]


@pytest.mark.parametrize("dist, text", [(9.94, "9.9"), (9.96, "10"), (10.0, "10"), (49.6, "50")])
def test_lead_distance_uses_tenths_only_below_ten_metres(monkeypatch, dist, text):
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  renderer = lead_renderer(_carrot_lead_dist=dist, _carrot_radar_track_id=7)

  runs = renderer._lead_runs_carrot()

  assert runs[0] == ("num", text, model_renderer.LEAD_SIZE, model_renderer.hs.TEXT)
  assert not any(run[0] == "dot" for run in runs)


@pytest.mark.parametrize("track_id, closing, colour", [
  (0, False, model_renderer.LEAD_RADAR),
  (7, False, model_renderer.LEAD_TRACK),
  (-1, False, model_renderer.LEAD_BLUE),
  (0, True, model_renderer.LEAD_RED),
  (-1, True, model_renderer.LEAD_RED),
])
def test_lead_colour_neutral_radar_amber_track_blue_camera_red_only_when_closing(track_id, closing, colour):
  renderer = lead_renderer(_carrot_radar_track_id=track_id, _carrot_lead_closing=closing)

  assert renderer._lead_stroke_carrot() is colour


def test_lead_closing_needs_short_time_to_contact_and_holds_with_hysteresis():
  closing_next = model_renderer.ModelRenderer._lead_closing_next

  # Standing or pulling away never reads as closing, nor does a crawl below the minimum closing speed.
  assert not closing_next(False, 5.0, 0.0)
  assert not closing_next(False, 5.0, 2.0)
  assert not closing_next(True, 2.0, -0.9)
  # 20 m at 8 m/s is 2.5 s to contact: on. 30 m at 8 m/s is 3.75 s: off when idle, held once on.
  assert closing_next(False, 20.0, -8.0)
  assert not closing_next(False, 30.0, -8.0)
  assert closing_next(True, 30.0, -8.0)
  # Beyond the release threshold it clears.
  assert not closing_next(True, 40.0, -8.0)


@pytest.mark.parametrize("trend, v_rel, expected", [
  (0, 0.84, 1),
  (0, 0.80, 0),
  (1, 0.50, 1),
  (1, 0.40, 0),
  (0, -0.84, -1),
  (-1, -0.50, -1),
  (-1, -0.40, 0),
  (1, -0.84, -1),
])
def test_lead_trend_next_hysteresis_table(trend, v_rel, expected):
  # Thresholds: ON 3/3.6 m/s, OFF 1.5/3.6 m/s (lead_tint design).
  assert model_renderer.LEAD_TREND_ON == pytest.approx(3.0 / 3.6)
  assert model_renderer.LEAD_TREND_OFF == pytest.approx(1.5 / 3.6)
  assert model_renderer.ModelRenderer._lead_trend_next(trend, v_rel) == expected


@pytest.mark.parametrize("trend, closing, colour", [
  (0, True, model_renderer.LEAD_RED),
  (1, True, model_renderer.LEAD_RED),
  (-1, True, model_renderer.LEAD_RED),
  (1, False, model_renderer.hs.GREEN),
  (-1, False, model_renderer.hs.AMBER),
  (0, False, model_renderer.hs.TEXT),
])
def test_lead_speed_color_closing_wins_then_trend(trend, closing, colour):
  renderer = lead_renderer(_carrot_lead_closing=closing, _carrot_lead_trend=trend)

  assert renderer._lead_speed_color_carrot() is colour


def test_lead_runs_carrot_tints_speed_amber_when_slower(monkeypatch):
  monkeypatch.setattr(model_renderer.ui_state, "is_metric", True)
  renderer = lead_renderer(
    _carrot_lead_dist=12.5,
    _carrot_radar_track_id=0,
    _carrot_lead_status=True,
    _carrot_lead_speed=30.0,
    _carrot_lead_trend=-1,
  )

  runs = renderer._lead_runs_carrot()

  # The lead speed run carries the amber tint; the gap run is unchanged.
  assert runs[0] == ("num", "30", model_renderer.LEAD_SIZE, model_renderer.hs.AMBER)
  assert ("num", "12", model_renderer.LEAD_SIZE, model_renderer.hs.TEXT) in runs


def speed_tag_renderer():
  renderer = object.__new__(model_renderer.ModelRenderer)
  renderer._float_boxes = []
  renderer._type = SimpleNamespace(
    width=lambda text, size, weight: 10.0,
    draw_mid=lambda *args, **kwargs: None,
  )
  return renderer


def test_speed_tag_drops_when_label_lands_beyond_reach(monkeypatch):
  renderer = speed_tag_renderer()
  placed = []
  monkeypatch.setattr(
    model_renderer.hs,
    "place_label",
    lambda x, y, w, h, claimed, gap=0.0: placed.append((x, y, w, h)) or (x + 300.0, y),
  )
  monkeypatch.setattr(model_renderer.hs, "glass_card", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.hs, "triangle", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.hs, "dot", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.rl, "draw_line_ex", lambda *args, **kwargs: None)

  result = renderer._draw_speed_tag_carrot(960.0, 540.0, "80", None, 60.0)

  assert result is None
  assert renderer._float_boxes == []
  assert len(placed) == 1


def test_speed_tag_keeps_label_within_reach(monkeypatch):
  renderer = speed_tag_renderer()
  spot = (960.0 + 120.0, 501.0)
  monkeypatch.setattr(model_renderer.hs, "place_label", lambda *args, **kwargs: spot)
  monkeypatch.setattr(model_renderer.hs, "glass_card", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.hs, "triangle", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.hs, "dot", lambda *args, **kwargs: None)
  monkeypatch.setattr(model_renderer.rl, "draw_line_ex", lambda *args, **kwargs: None)

  result = renderer._draw_speed_tag_carrot(960.0, 540.0, "80", None, 60.0)

  assert result is not None
  assert result[:2] == spot
  assert len(renderer._float_boxes) == 1


@pytest.mark.parametrize("lead_box, x, y, hidden", [
  ((900.0, 400.0, 200.0, 180.0), 1000.0, 450.0, True),  # a second echo of the lead, or the car it hides
  ((900.0, 400.0, 200.0, 180.0), 1130.0, 450.0, False),  # beside the lead
  ((900.0, 400.0, 200.0, 180.0), 1000.0, 380.0, False),  # looks over its roof
  (None, 1000.0, 450.0, False),
])
def test_no_speed_tag_points_into_the_lead(lead_box, x, y, hidden):
  renderer = speed_tag_renderer()
  renderer._lead_box = lead_box
  assert renderer._behind_lead_carrot(x, y) == hidden


@pytest.mark.parametrize("track, expected", [
  (SimpleNamespace(radarTrackId=7, dRel=80.0, yRel=3.5), True),   # the lead's own radar track, wherever it is
  (SimpleNamespace(radarTrackId=3, dRel=49.6, yRel=0.4), True),   # sits where the lead is
  (SimpleNamespace(radarTrackId=3, dRel=49.6, yRel=3.4), False),  # next lane at the same distance
  (SimpleNamespace(radarTrackId=3, dRel=70.0, yRel=0.0), False),  # further up the same lane
])
def test_the_lead_track_gets_no_second_speed_tag(track, expected):
  lead_one = SimpleNamespace(radarTrackId=7, dRel=49.0, yRel=0.0, status=True)

  assert model_renderer.ModelRenderer._is_lead_one_track(track, lead_one) is expected


def test_a_stock_radar_lead_matches_its_track_by_position():
  lead_one = SimpleNamespace(radarTrackId=0, dRel=49.0, yRel=0.0, status=True)

  assert model_renderer.ModelRenderer._is_lead_one_track(SimpleNamespace(radarTrackId=12, dRel=50.5, yRel=-0.6), lead_one)
  assert not model_renderer.ModelRenderer._is_lead_one_track(SimpleNamespace(radarTrackId=0, dRel=20.0, yRel=0.0), lead_one)


def rgba(color):
  return color.r, color.g, color.b, color.a


def test_ar_turn_sign_is_green_only_while_atc_steers():
  """atcType is always set ("straight" through a toll plaza), so only a steering ATC turns the sign green."""
  renderer = object.__new__(model_renderer.ModelRenderer)
  sm = ar_submaster(turn=2, dist=15.0)

  sm["carrotMan"].atcType = "straight"
  assert rgba(renderer._ar_turn_state(sm)[3]) == rgba(model_renderer.hs.TEXT)

  sm["carrotMan"].atcType = "turn right prepare"
  assert rgba(renderer._ar_turn_state(sm)[3]) == rgba(model_renderer.hs.TEXT)

  sm["carrotMan"].atcType = "atc right"
  assert rgba(renderer._ar_turn_state(sm)[3]) == rgba(model_renderer.hs.LIVE_GREEN)


@pytest.mark.parametrize("atc, turn, face", [("none", 2, "TEXT"), ("atc right", 2, "LIVE_GREEN"), ("atc right", 8, "TEXT")])
def test_ar_sign_face_is_white_or_green_and_the_pin_keeps_its_red(monkeypatch, atc, turn, face):
  renderer, blits = ar_renderer(monkeypatch), []
  monkeypatch.setattr(model_renderer.hs, "_blit", lambda tex, x, y, w, h, color: blits.append(rgba(color)))
  sm = ar_submaster(turn=turn, lead=False)
  sm["carrotMan"].atcType = atc

  renderer._draw_ar_turn_carrot(sm)

  assert blits[1][:3] == rgba(getattr(model_renderer.hs, face))[:3] and blits[0][:3] == (255, 255, 255)


@pytest.mark.parametrize("name", sorted(model_renderer.hs.AR_FEET))
def test_ar_sign_is_the_guidance_icon_with_its_foot_on_the_shaft_end(name):
  """The sign on the road and the icon in the corner are one shape; the foot is where the shaft ends."""
  from PIL import Image

  def alpha(asset):
    with Image.open(AR_ASSETS / f"{asset}.png") as image:
      return np.asarray(image.convert("RGBA"))[..., 3] > 127

  def crop(mask):
    ys, xs = np.nonzero(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

  sign = alpha(f"ar_{name}_fill")
  face, icon = crop(sign), crop(alpha(f"nav_{name}"))
  rows, cols = (np.linspace(0, n - 1, 40).round().astype(int) for n in face.shape)
  rows2, cols2 = (np.linspace(0, n - 1, 40).round().astype(int) for n in icon.shape)
  assert np.mean(face[np.ix_(rows, cols)] != icon[np.ix_(rows2, cols2)]) < 0.03

  foot_x, foot_y = model_renderer.hs.AR_FEET[name]
  ys, _ = np.nonzero(sign)
  end = np.nonzero(sign[ys.max() - 4])[0]
  assert foot_y == pytest.approx((ys.max() + 1) / sign.shape[0], abs=0.01)
  assert foot_x == pytest.approx((end.mean() + 0.5) / sign.shape[1], abs=0.02)
