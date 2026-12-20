from pathlib import Path

from openpilot.common.swaglog import SwaglogRotatingFileHandler


def test_rollover_deletes_oldest_logs(tmp_path: Path):
  base = tmp_path / "swaglog"
  for i in range(5):
    Path(f"{base}.{i:010d}").write_text(f"log {i}")

  handler = SwaglogRotatingFileHandler(str(base), backup_count=3)
  try:
    handler.doRollover()
  finally:
    if handler.stream:
      handler.stream.close()

  remaining = sorted(p.name for p in tmp_path.iterdir())
  assert remaining == [f"swaglog.{i:010d}" for i in (4, 5, 6)]
  for i in range(4):
    assert not Path(f"{base}.{i:010d}").exists()
