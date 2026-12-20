from pathlib import Path

import pytest

from openpilot.common.utils import atomic_write


def test_failed_atomic_write_leaves_target_unchanged_and_cleans_up(tmp_path: Path):
  target = tmp_path / "file.txt"
  target.write_text("original")

  with pytest.raises(RuntimeError, match="simulated failure"):
    with atomic_write(str(target), overwrite=True) as f:
      f.write("partial")
      raise RuntimeError("simulated failure")

  assert target.read_text() == "original"
  assert [p.name for p in tmp_path.iterdir()] == ["file.txt"]


def test_atomic_write_replaces_target(tmp_path: Path):
  target = tmp_path / "file.txt"
  target.write_text("original")

  with atomic_write(str(target), overwrite=True) as f:
    f.write("replacement")

  assert target.read_text() == "replacement"
  assert [p.name for p in tmp_path.iterdir()] == ["file.txt"]
