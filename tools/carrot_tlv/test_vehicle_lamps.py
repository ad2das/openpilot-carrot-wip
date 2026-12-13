"""Do not confuse a high-mounted brake light with a signal in the same frame."""
import json

import numpy as np
import pytest

from . import audit as audit_module
from .audit import Audit
from .vehicle_lamps import vehicle_lamps

BAR = [95, 69, 123, 80]
SIGNAL = [127, 39, 150, 49]


def example():
  image = np.full((320, 640, 3), 55, np.uint8)
  image[72:76, 96:108] = (219, 31, 44)
  image[93:99, 67:73] = (161, 60, 62)
  image[93:99, 131:137] = (182, 76, 81)
  image[96:105, 91:113] = 113
  image[41:46, 129:135] = (216, 31, 40)
  return image


def test_only_the_top_bar_gets_supporting_boxes():
  image = example()
  before = image.copy()
  match = vehicle_lamps(image, BAR)
  assert match["layout"] == "compact"
  assert match["upper"] == [96, 72, 108, 76]
  assert match["left"] == [67, 93, 73, 99]
  assert match["right"] == [131, 93, 137, 99]
  assert not match["pair_error"] and match["contrast"] > 20
  assert vehicle_lamps(image, SIGNAL) is None
  assert vehicle_lamps(image, [67, 93, 80, 101]) is None
  np.testing.assert_array_equal(before, image)


def test_broad_retry_uses_the_distance_between_side_lights():
  image = np.full((320, 640, 3), 90, np.uint8)
  image[97:103, 90:110] = (227, 30, 42)
  image[120:130, 56:76] = (175, 29, 41)
  image[120:130, 124:144] = (169, 30, 37)
  # Both layouts fit. Only the smaller, side-scaled body is uniform.
  image[120:140, 116:119] = 2
  match = vehicle_lamps(image, [86, 89, 114, 109])
  assert match["layout"] == "broad"
  assert match["contrast"] == 0


def test_broad_pair_requires_a_flat_bar_and_large_symmetric_side_lamps():
  image = np.full((320, 640, 3), 90, np.uint8)
  image[97:103, 90:110] = (227, 30, 42)
  image[114:124, 66:86] = (175, 29, 41)
  image[114:124, 114:134] = (169, 30, 37)
  candidate = [86, 89, 114, 109]
  result = vehicle_lamps(image, candidate)
  assert result["layout"] == "broad"
  assert result["left"] == [66, 114, 86, 124]
  # The upper lamp looks like a distant signal over another junction.
  image[94:106, 90:110] = (227, 30, 42)
  assert vehicle_lamps(image, candidate) is None
  image[94:106, 90:110] = 90
  image[97:103, 90:110] = (227, 30, 42)
  image[114:124, 66:79] = 90
  assert vehicle_lamps(image, candidate) is None


@pytest.mark.parametrize("problem", ["single", "amber", "offset", "solid", "arrow", "clip", "flat", "narrow", "display"])
def test_ambiguous_geometry_abstains(problem):
  image = example()
  if problem == "single":
    image[93:99, 67:73] = 0
  elif problem == "amber":
    image[93:99, 67:73] = (210, 166, 51)
  elif problem == "offset":
    image[93:99, 131:137] = 0
    image[104:110, 131:137] = (183, 33, 45)
  elif problem == "solid":
    image[78:92, 90:114] = 150
  elif problem == "arrow":
    image[71:77, 114:120] = (10, 212, 46)
  elif problem == "clip":
    image = image[:101, :]
  elif problem == "flat":
    image[96:105, 91:113] = 55
  elif problem == "narrow":
    image[72:76, 102:108] = 55
  elif problem == "display":
    image[68:71, 92:112] = (241, 195, 56)
  assert vehicle_lamps(image, BAR) is None


@pytest.mark.parametrize("bad", [[], [95, 69, 123, np.nan], [95, 69, np.inf, 80], [-1, 69, 123, 80],
                                 [95, 69, 675, 80], [0, 0, 640, 320], [95, 69, 123, 140]])
def test_invalid_box_cannot_borrow_pixels(bad):
  assert vehicle_lamps(example(), bad) is None


@pytest.mark.parametrize(("scale", "selected"), [(1, 2), (2, 1)])
def test_only_the_linked_accepted_vote_is_marked(tmp_path, monkeypatch, scale, selected):
  monkeypatch.setattr(audit_module, "load_rgb", lambda *_: example())
  stamp = {"frame": 10, "epoch": 1, "step": 2, "t": 1.1}

  def vote(tid, box):
    full = [p*scale+d for p, d in zip(box, (30, 20, 30, 20), strict=True)]
    return {"id": tid, "accepted": True, "source": "detect", "cls": 0, "pattern": None, "box": full}

  row = dict(stamp, jpeg=True, state=1, selected=selected, confirmed=selected, view=[30, 20, scale], detect=True, stopped=False, left=False, strict=True,
             votes=[vote(1, BAR), vote(2, SIGNAL), dict(vote(3, BAR), accepted=False), dict(vote(4, BAR), cls=2)])
  meta = {"file": "010.jpg", "geom": {"x0": 30, "y0": 20, "scale": scale, "model_w": 640, "model_h": 320}, "relevant_track_id": selected,
          "observations": {"version": 1, "image": stamp, "frames": [row], "lost": 0, "errors": 0}, "t_mono": 1.15, "frame_id": 10, "state": 1}
  audit = Audit()
  before = json.dumps(meta)
  result, = audit.process(tmp_path, meta)
  assert json.dumps(meta) == before
  assert ["vehicle_lamps" in v for v in result["votes"]] == [True, False, False, False]
  assert all(v.get("pattern") is None and v.get("jpeg_pattern") is None for v in result["votes"])
  assert audit.counts["vehicle_lamp_candidates"] == 1
  assert audit.counts["selected_vehicle_lamp_candidates"] == int(selected == 1)
  assert result["confirmed"] == result["selected"] == selected
  assert not audit.counts["changed_confirmation_votes"]
  assert not audit.counts["compression_disagreements"]
  unlinked, = Audit().process(tmp_path, dict(meta, frame_id=12))
  assert not any("vehicle_lamps" in v for v in unlinked["votes"])
