"""Local rlog input. Keep all join keys as integer monotonic nanoseconds."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import zstandard

from openpilot.cereal import log

NS = 1_000_000_000
MS = NS // 1000
POINTS = 33

# Convert each segment to compact, typed columns before reading the next. Do not
# keep pycapnp readers alive or persist the rest of initData (including secrets).
FIELDS = {
  'modelV2': [('frame', 'u4'), ('eof', 'i8'), ('dc', 'f8'), ('turn', '?'), ('prob', 'f8', 2), ('std', 'f8', 2), ('geom', 'f4', (6, POINTS))],
  'carState': [('v', 'f8'), ('pressed', '?'), ('torque', 'f8'), ('blink', '?'), ('blind', '?'), ('fault', '?')],
  'carControl': [('active', '?'), ('torque', 'f8'), ('yaw', 'f8'), ('control', 'i8')],
  'carOutput': [('torque', 'f8'), ('command', 'i8'), ('applied', 'i8')],
  'lateralPlan': [
    ('model', 'i8'),
    ('total', 'f8'),
    ('extra', 'f8'),
    ('hybrid', 'f8'),
    ('active', '?'),
    ('hybrid_on', '?'),
    ('weight', 'f8'),
    ('offset', 'f8'),
    ('gates', 'u2'),
    ('lanes', '?'),
    ('change', '?'),
    ('frame', 'u4'),
    ('state', 'i8'),
    ('command', 'i8'),
    ('received', 'i8'),
    ('blend_on', '?'),
    ('assist_on', '?'),
    ('turn', '?'),
    ('latched', '?'),
    ('checks', 'u2'),
  ],
  'controlsState': [
    ('model', 'i8'),
    ('desired', 'f8'),
    ('wheel', 'f8'),
    ('lanes', '?'),
    ('saturated', '?'),
    ('traced', '?'),
    ('plan', 'i8'),
    ('state', 'i8'),
    ('output', 'i8'),
    ('params', 'i8'),
    ('model_recv', 'i8'),
    ('plan_recv', 'i8'),
    ('frame', 'u4'),
    ('used', '?'),
    ('limited', '?'),
    ('limited_next', '?'),
    ('before', 'f8'),
    ('roll', 'f8'),
    ('pose', 'i8'),
    ('integral', 'f8'),
    ('limit_known', '?'),
  ],
  'livePose': [('ok', '?')],
  'liveParameters': [('roll', 'f8')],
  'selfdriveState': [],
  'carrotMan': [('turn', '?')],
  'radarState': [('near', '?')],
  'clocks': [('wall', 'i8')],
}
DTYPES = {k: np.dtype([('ns', 'i8'), ('valid', '?'), ('segment', 'i4'), *fields]) for k, fields in FIELDS.items()}


@dataclass
class Recording:
  streams: dict[str, np.recarray]
  segments: list[int] = field(default_factory=list)
  revisions: set[str] = field(default_factory=set)
  settings: dict[str, str] = field(default_factory=dict)
  start_tables: dict[int, list[float]] = field(default_factory=dict)
  reversed_count: dict[str, int] = field(default_factory=dict)
  ended: bool = False

  def __getitem__(self, service):
    return self.streams[service]


def _model(m):
  turn = m.meta.desire.raw != 0 or m.meta.laneChangeState.raw != 0
  if len(m.laneLines) >= 3 and len(m.laneLineProbs) >= 3 and len(m.laneLineStds) >= 3:
    left, right = m.laneLines[1], m.laneLines[2]
    geom = (left.x, left.y, right.y, m.position.t, m.position.x, m.position.y)
    if all(len(x) == POINTS for x in (*geom, left.t, right.t)):
      return (
        m.frameId,
        m.timestampEof,
        m.action.desiredCurvature,
        turn,
        (m.laneLineProbs[1], m.laneLineProbs[2]),
        (m.laneLineStds[1], m.laneLineStds[2]),
        tuple(list(x) for x in geom),
      )
  # Retain the frame as a discontinuity. Never reuse old geometry across a missing model.
  return m.frameId, m.timestampEof, m.action.desiredCurvature, turn, np.nan, np.nan, np.nan


def _values(service, x):
  if service == 'modelV2':
    return _model(x)
  if service == 'carState':
    return (
      x.vEgo,
      x.steeringPressed,
      x.steeringTorque,
      x.leftBlinker or x.rightBlinker,
      x.leftBlindspot or x.rightBlindspot,
      x.steerFaultTemporary or x.steerFaultPermanent,
    )
  if service == 'carControl':
    yaw = x.angularVelocity[2] if len(x.angularVelocity) == 3 else np.nan
    return x.latActive, x.actuators.torque, yaw, x.controlsStateMonoTime
  if service == 'carOutput':
    return x.actuatorsOutput.torque, x.carControlMonoTime, x.applyMonoTime
  if service == 'lateralPlan':
    return (
      x.modelMonoTime,
      x.laneCenterBlendCurvature,
      x.laneRecenterCurvature,
      x.curveHybridCurvature,
      x.laneRecenterActive,
      x.curveHybridActive,
      x.laneCenterBlendWeight,
      x.laneCenterBlendOffset,
      x.laneCenterBlendGates,
      x.useLaneLines,
      x.laneChangeState.raw != 0,
      x.laneCenterFrame,
      x.carStateMonoTime,
      x.carControlMonoTime,
      x.modelReceivedMonoTime,
      x.laneCenterBlendEnabled,
      x.laneRecenterEnabled,
      x.laneCenterChangeActive,
      x.laneRecenterLatched,
      x.laneRecenterChecks,
    )
  if service == 'controlsState':
    b = x.lateralControlState
    kind = b.which()
    lateral = getattr(b, kind) if kind in ('torqueState', 'pidState', 'angleState') and b._has(kind) else None
    present = x._has('lateralInputs')
    a = x.lateralInputs
    return (
      x.lateralPlanMonoTime,
      x.desiredCurvature,
      x.curvature,
      x.activeLaneLine,
      lateral is not None and lateral.saturated,
      present,
      a.planMonoTime,
      a.carStateMonoTime,
      a.carOutputMonoTime,
      a.liveParametersMonoTime,
      a.modelReceivedMonoTime,
      a.planReceivedMonoTime,
      a.frame,
      a.blendUsed,
      a.steerLimited,
      a.steerLimitedNext,
      a.curvatureBeforeLimits,
      a.rollUsed,
      a.livePoseMonoTime,
      lateral.i if lateral is not None and kind != 'angleState' else np.nan,
      lateral is not None,
    )
  if service == 'livePose':
    return (x.inputsOK and x.posenetOK,)
  if service == 'liveParameters':
    return (x.roll,)
  if service == 'radarState':
    return (x.leadOne.status and 0 < x.leadOne.dRel < 40,)
  if service == 'carrotMan':
    return (x.activeCarrot > 1 and 0 < x.xDistToTurn < 100,)
  if service == 'clocks':
    return (x.wallTimeNanos,)
  return ()


def _decode(events, segment, rec):
  rows = defaultdict(list)
  for e in events:
    service = e.which()
    if service == 'initData':
      if e.initData.gitCommit:
        rec.revisions.add(str(e.initData.gitCommit))
      if segment == 0:
        for item in e.initData.params.entries:
          if item.key in ('LaneCenterBlend', 'LaneRecenterAssist', 'LaneCenterBlendMap', 'UseLaneLineSpeed'):
            rec.settings[item.key] = bytes(item.value).decode('utf-8', errors='replace')
    elif service == 'sentinel' and str(e.sentinel.type) == 'endOfRoute':
      rec.ended = True
    elif service in FIELDS:
      x = getattr(e, service)
      if service == 'lateralPlan' and x.laneCenterFrame == 1:
        rec.start_tables[e.logMonoTime] = list(x.laneCenterStartTable)
      rows[service].append((e.logMonoTime, e.valid, segment, *_values(service, x)))
  return {key: np.asarray(data, dtype=DTYPES[key]) for key, data in rows.items()}


def read_segments(parts) -> Recording:
  """Decode segments in numeric order. Ambiguous event IDs cannot be used for pairing."""
  rec = Recording({})
  groups = defaultdict(list)
  for number, events in parts:
    if number < 0 or rec.segments and (number != rec.segments[-1] + 1 or rec.ended):
      raise ValueError('Expected a single contiguous route in increasing segment order')
    rec.segments.append(number)
    for name, a in _decode(events, number, rec).items():
      groups[name].append(a)
  if len(rec.revisions) > 1:
    raise ValueError('Mixed software revisions in one recording')
  for name, dtype in DTYPES.items():
    a = np.concatenate(groups.pop(name)).view(np.recarray) if name in groups else np.empty(0, dtype=dtype).view(np.recarray)
    if len(a):
      rec.reversed_count[name] = int(np.count_nonzero(np.diff(a.ns) < 0))
      if rec.reversed_count[name]:
        a = a[np.argsort(a.ns, kind='stable')]
      if np.any(np.diff(a.ns) == 0) or a.ns[0] <= 0:
        raise ValueError(f'{name} has duplicate or invalid publication IDs')
    rec.streams[name] = a
  return rec


def events_from_file(path: Path):
  with path.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
    data = stream.read()
  yield from log.Event.read_multiple_bytes(data)


def route_files(root: Path, route: str, last: int | None = None) -> list[tuple[int, Path]]:
  """Select one route, accepting the short route number or its full directory prefix."""
  by_route = defaultdict(list)
  # "0557" and "00000557" are the same route number. Require a unique
  # complete prefix if several recordings share that number.
  number = route.lower().zfill(8) if route and set(route.lower()) <= set('0123456789abcdef') else route
  for folder in root.iterdir():
    prefix, sep, suffix = folder.name.rpartition('--')
    matches = route in (prefix, prefix.split('--')[0]) or number == prefix.split('--')[0]
    if sep and suffix.isdecimal() and matches and (folder / 'rlog.zst').is_file():
      by_route[prefix].append((int(suffix), folder / 'rlog.zst'))
  if len(by_route) != 1:
    raise ValueError(f'Expected one local route with rlog.zst, matched {len(by_route)}')
  files = sorted(next(iter(by_route.values())))
  if last is not None:
    files = [(n, p) for n, p in files if n <= last]
  if not files or [i for i, _ in files] != list(range(files[0][0], files[-1][0] + 1)):
    raise ValueError('Missing or duplicate segments. Supply a contiguous route prefix.')
  if last is not None and files[-1][0] != last:
    raise ValueError('Requested final segment is unavailable')
  return files
