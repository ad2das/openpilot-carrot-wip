"""Map published camera observations to the pose that could have affected the image.

Eligibility, event membership and the order of observations stay on the
publication clock. The image timestamp is only used to sample a pose.
"""

import numpy as np

from openpilot.tools.lane_center.experiment.dynamics import njit
from openpilot.tools.lane_center.records import MS


def poses(frames):
  """Accept an entire legacy recording without timestamps, never a mixed clock."""
  if not len(frames) or np.any(np.diff(frames.ns) <= 0):
    raise ValueError('Expected ordered model publications')
  eof = frames.eof
  if not np.any(eof):
    return frames.ns
  if np.any(eof <= 0) or np.any(eof > frames.ns) or np.any(np.diff(eof) <= 0):
    raise ValueError('Missing, late or unordered camera timestamps')
  return eof


def audit(frames):
  lag = frames.ns - poses(frames)
  return {
    'pose_source': 'modelV2.timestampEof' if np.any(frames.eof) else 'modelV2.logMonoTime (no EOF timestamps)',
    'availability': 'publication',
    'frames': len(lag),
    'median_ms': float(np.median(lag) / MS),
    'p95_ms': float(np.percentile(lag, 95) / MS),
    'max_ms': float(lag.max() / MS),
  }


@njit
def stamp(frame):
  """Scalar form for inner loops. The complete stream is checked by poses."""
  if frame.eof < 0 or frame.eof > frame.ns:
    raise ValueError('Invalid camera timestamp')
  return frame.eof if frame.eof else frame.ns
