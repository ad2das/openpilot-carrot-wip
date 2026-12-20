import io
from pathlib import Path

from openpilot.common.file_chunker import ChunkStream


def _write_chunks(tmp_path: Path):
  contents = [b"abcde", b"f", b"ghijklm"]
  paths = []
  for i, data in enumerate(contents):
    p = tmp_path / f"chunk{i}"
    p.write_bytes(data)
    paths.append(p)
  return paths, b"".join(contents)


def test_chunk_stream_read_matches_concatenation(tmp_path: Path):
  paths, expected = _write_chunks(tmp_path)

  with io.BufferedReader(ChunkStream([str(p) for p in paths])) as f:
    assert f.read() == expected

  with io.BufferedReader(ChunkStream([str(p) for p in paths])) as f:
    parts = []
    while (piece := f.read(3)):
      parts.append(piece)
    assert b"".join(parts) == expected


def test_chunk_stream_close_releases_open_chunk_file(tmp_path: Path):
  paths, _ = _write_chunks(tmp_path)
  stream = ChunkStream([str(p) for p in paths])
  assert stream.read(2) == b"ab"
  assert stream._f is not None
  stream.close()
  assert stream._f is None
