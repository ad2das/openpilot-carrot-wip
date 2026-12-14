"""Standalone local report. Only numeric observations and fixed labels reach HTML."""

from datetime import datetime, timedelta, timezone

import numpy as np

from openpilot.tools.lane_center.records import NS

ZONE = {'straight': '직선', 'curve': '커브', 'mild': '완만한 커브', 'sharp': '급커브', 'transition': '전환부'}
PROFILE = {
  'unknown': '판단 유보',
  'center': '중앙 부근',
  'crossing': '반대쪽으로 넘어갈 전망',
  'recovering': '이미 돌아오는 중',
  'returning': '복귀 경로',
  'holding': '한쪽 유지 또는 확대',
}
STYLE = """
*{box-sizing:border-box;scroll-margin-top:15px}body{margin:auto;max-width:980px;padding:24px;color:#152a3a;background:#f4f7f8;
font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums;word-break:keep-all}
h1{font-size:clamp(25px,5vw,36px);letter-spacing:-.06em;margin:4px 0}h2{font-size:21px;margin:30px 0 8px}
p{margin:6px 0 14px}small,p{color:#4a6274}small{font-size:13px}section,details{background:white;border:1px solid #dbe4ea;
border-radius:12px;padding:16px;margin:8px 0}section{overflow:auto}b{color:#006862}summary{cursor:pointer}
summary::marker{color:#00746d}summary span{margin-left:14px;white-space:nowrap}table{width:100%;white-space:nowrap;
border-collapse:collapse;text-align:right}th,td{padding:8px 12px;border-bottom:1px solid #e3eaed}th{color:#4a6274;
font-size:13px}td:first-child,th:first-child{text-align:left}tr:last-child td{border:none}
svg{display:block;max-height:220px;width:100%;margin:14px 0 6px}a{color:#006862;text-underline-offset:4px}
nav{display:flex;flex-wrap:wrap;gap:8px 16px;margin-top:16px}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}dt{font-size:13px;color:#4a6274}
dd{margin:0;font-size:18px;font-weight:600}.hint{color:#78461a;background:#fff4df;border-radius:8px;padding:12px}
.split{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:12px;margin:18px 0}
.card{border-top:4px solid #007972;margin:0}.card:nth-child(2){border-color:#355b96}
.card strong{font-size:29px;line-height:1.2;letter-spacing:-.04em;display:block;margin:5px 0}
.bar{display:flex;height:9px;background:#d4e0e6;border-radius:4px;overflow:hidden;margin:14px 0 8px}
.bar i{background:#007972}.bar i:last-child{margin-left:auto;background:#bc5625}
.ink{color:#006862}.rust{color:#a64619}details[open]{border-color:#649691}summary:hover{color:#006862}
details>div:target{scroll-margin-top:86px}
summary:focus-visible,a:focus-visible{outline:3px solid #026b72;outline-offset:4px}small{display:block}
h3{margin:8px 0;font-size:16px}section p:last-child{margin-bottom:0}.stamp{font-weight:600}
@media(max-width:620px){body{padding:12px;font-size:14px}section,details{padding:10px}th,td{padding:6px}
summary span{margin-left:7px}nav{font-size:13px}.split{gap:8px}.card strong{font-size:24px}td,th{font-size:12px}
.compact :is(td,th):nth-child(3),.compact :is(td,th):nth-child(5){display:none}dd{font-size:16px}}
"""


def fmt(value, digits=2):
  return f'{value:,.{digits}f}' if value is not None and np.isfinite(value) else '—'


def _plot(obs, center, event):
  start, end = event['start_ns'], event['end_ns']
  lo, hi = obs.ns.searchsorted([start - NS, end + NS])
  t, y = obs.ns[lo:hi], np.where(obs.eligible[lo:hi], center[lo:hi], np.nan)
  x = 36 + (t - start + NS) / (end - start + 2 * NS) * 552
  scale = max(0.3, np.nanmax(abs(y), initial=0.0) * 1.1)
  points = []
  pen = 'M'
  for i, v in enumerate(y):
    if not np.isfinite(v):
      pen = 'M'
      continue
    if i and t[i] - t[i - 1] > 150_000_000:
      pen = 'M'
    points.append(f'{pen}{x[i]:.1f},{79 - v / scale * 64:.1f}')
    pen = 'L'
  left, right = 36 + 552 * NS / (end - start + 2 * NS), 588 - 552 * NS / (end - start + 2 * NS)
  plot = [f'<rect x="{left}" width="{right - left}" height="158" fill="#edf4fa"/>']
  for v in (-0.15, 0.0, 0.15):
    h = 79 - v / scale * 64
    plot.append(f'<path d="M36 {h}H588" stroke="#96acbc"/><text x="0" y="{h + 4}" font-size="13" fill="#43596a">{v * 100:.0f}</text>')
  plot.append(f'<path d="{" ".join(points)}" fill="none" stroke="#00746d" stroke-width="2.5" vector-effect="non-scaling-stroke"/>')
  return '<svg viewBox="0 0 600 158" role="img" aria-label="시간에 따른 차선 중앙 편차, 센티미터">' + ''.join(plot) + '</svg>'


def _when(rec):
  clocks = rec['clocks']
  usable = clocks.valid & (clocks.wall > 0)
  stamps = clocks.wall[usable] - clocks.ns[usable]
  if not len(stamps):
    start = rec['modelV2'].ns[0]
    return '첫 모델 이후', lambda ns: f'+{(ns - start) / NS:.2f}초'
  shift = int(np.median(stamps[-18:]))
  tz = timezone(timedelta(hours=9))
  return '한국 시각 추정', lambda ns: datetime.fromtimestamp((ns + shift) / NS, tz).strftime('%H:%M:%S.%f')[:-4]


def _card(row):
  near, long = row['within10_pct'], row['long_pct']
  return f"""<section class="card"><b>{ZONE[row['zone']]} · {row['band']} km/h</b>
<strong>{near:.1f}% <small>중앙에서 10cm 이내</small></strong>
<div class="bar" aria-hidden="true"><i style="width:{near:.4f}%"></i><i style="width:{long:.4f}%"></i></div>
<span class="rust">지속 쏠림 {long:.2f}%</span> · 왼쪽 {row['left']}회 / 오른쪽 {row['right']}회
<small>분석 {row['seconds']:,.1f}초 중 {row['long_s']:.1f}초 · 평균 편차 {row['mean_cm']:+.1f}cm</small></section>"""


def _turn(obs, result, row, when):
  side = '우커브' if row['side'] == 'R' else '좌커브'
  order = {'in_out': '안쪽 → 바깥쪽', 'out_in': '바깥쪽 → 안쪽', '': '중간 기록 부족'}[row['reversal']]
  tail = {'observed': '3초 이상 확인', 'unknown': '연결 불확실', 'next_turn': '다음 커브 시작', 'end': '기록 종료'}[row['tail_status']]
  return f"""<details><summary><span class="stamp">{when(row['start_ns'])}</span>
<span>{side} · {order}</span><span>{row['seconds']:.1f}초</span></summary>
<div id="turn-{row['start_ns']}">
{_plot(obs, result.center, row)}
<p>안쪽 최대 <b>{row['peak_inside_cm']:.1f}cm</b> · 바깥쪽 최대 <b>{row['peak_outside_cm']:.1f}cm</b>.
20cm를 넘은 시간은 안쪽 {row['inside20_s']:.2f}초, 바깥쪽 {row['outside20_s']:.2f}초입니다.</p>
<small>추정 거리 {row['distance_m']:.0f}m · 유효 {row['valid_s']:.1f}초 · 이탈 후 {row['tail_s']:.2f}초 관찰
({tail}) · 잔여 복귀 {row['tail_residual_s']:.2f}초</small></div></details>"""


def _event(obs, result, row, when):
  side = '우' if row['side'] == 'R' else '좌'
  fields = [
    ('도로 추정', 'road'),
    ('기본 목표', 'model'),
    ('학습 보정', 'learned'),
    ('추가 복귀', 'assist'),
    ('최종 목표', 'final'),
    ('조향각 추정', 'wheel'),
    ('회전율 추정', 'imu'),
  ]
  values = ''.join(f'<div><dt>{label}</dt><dd>{fmt(row[key], 3)}</dd></div>' for label, key in fields)
  maps = [('기록대로', 'logged'), ('시작값 고정', 'frozen'), ('0에서 재학습', 'cold'), ('학습분 제외', 'omit')]
  projections = ''.join(f'<div><dt>{label}</dt><dd>{fmt(row["map_" + key], 3)}</dd></div>' for label, key in maps)
  return f"""<details><summary><span class="stamp">{when(row['start_ns'])}</span>
<span>{ZONE[row['zone']]} · {side} {abs(row['peak_cm']):.1f}cm</span>
<span>{row['seconds']:.2f}초</span><span>{row['mean_kph']:.0f}km/h</span></summary>
<div id="episode-{row['start_ns']}">
{_plot(obs, result.center, row)}
<small>위쪽은 오른쪽, 아래쪽은 왼쪽입니다. 색칠한 구간 앞뒤로 최대 1초씩 표시했습니다.</small>
<p>최대 편차 시점의 경로 분류는 <b>{PROFILE[row['peak_profile']]}</b>입니다.
그때 모델이 본 시작 위치는 {row['raw_cm']:+.1f}cm였고, 1.5초 뒤와 3초 뒤의 전망은 각각
{row['forecast_15_cm']:+.1f}cm, {row['forecast_30_cm']:+.1f}cm였습니다.</p>
<p>복귀 표시가 {row['drops']}회 꺼졌고, 표시가 꺼져도 보정이 남은 시간은 {row['residual_s']:.2f}초였습니다.</p>
<small>전망이 멀어짐 {row['drop_rate_away']}회 · 반대쪽 전망 {row['drop_sign']}회 · 15cm 미만 {row['drop_below_on']}회
· 사유 미확인 {row['unknown_drops']}회. 여러 조건이 겹치거나 더 있을 수 있습니다.</small>
<h3>목표와 차량 반응</h3><dl>{values}</dl>
<p>기본 목표와 두 보정 합의 방향이 서로 달랐던 시간은 {fmt(row['opposed_s'])}초입니다.</p>
<small>기본 목표 − 도로 {fmt(row['model_minus_road'], 3)} · 조향각 − 최종 목표 {fmt(row['wheel_minus_final'], 3)} ·
회전율 − 조향각 {fmt(row['imu_minus_wheel'], 3)} · 정차 영점 반영 후 {fmt(row['imu_minus_wheel_zero_adjusted'], 3)}</small>
<h3>같은 입력으로 계산한 보정 합</h3><dl>{projections}</dl>
<small>공통 {row['map_s']:.2f}초 · 추가 복귀량은 동일하게 유지했습니다. 차량 위치가 얼마나 바뀔지는 알 수 없습니다.</small>
<small>시간 가중 평균 · m/s² 환산 · {row['ticks']}개 제어 시점 중 수신 기록 {row['recorded_ticks']}개
· 파일 {row['segment']} · 카메라 프레임 {row['frame']}</small></div></details>"""


def render(rec, obs, result, audit):
  timing, when = _when(rec)
  control, planner = audit['control'], audit['planner']
  end = '주행 종료 표시 있음' if rec.ended else '주행 종료 미확인'
  parts = [
    f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>차선 중앙 유지 분석</title><link rel="icon" href="data:,"><style>{STYLE}</style>
<small>로컬 주행 기록 · {when(obs.ns[0])} – {when(obs.ns[-1])} ({timing}) · {len(rec.segments)}개 구간 · {end}</small>
<h1>차선 중앙 유지 분석</h1>
<p>카메라가 본 차선 중앙과 모델 경로 시작점의 차이를 측정했습니다. 타이어 여유와 운전자 의도는 알 수 없습니다.</p>
<nav><a href="#fast-straight">고속 직선</a><a href="#fast-curve">고속 커브</a><a href="#turns">양쪽 쏠림</a>
<a href="#other">다른 속도</a><a href="#checks">재현 확인</a></nav>"""
  ]
  for band in ('100+', '60+', '20-60', '0-20'):
    cards = [_card(r) for r in result.summary if r['band'] == band and r['zone'] in ('straight', 'curve') and r['seconds']]
    if cards:
      parts.append('<div class="split">' + ''.join(cards) + '</div>')
      break
  parts.append("""<p>같은 쪽으로 15cm를 넘어 2초 이상 이어지면 지속 쏠림으로 셉니다. 그래프에서 회색은 나머지 시간입니다.</p>
<h2>속도별 비교</h2><section><table class="compact"><thead><tr><th>km/h</th><th>도로</th><th>유효 시간</th><th>±10cm 이내</th>
<th>30cm 초과</th><th>지속 좌 / 우</th><th>지속 비율</th></tr></thead><tbody>""")
  for band in ('100+', '60+', '60-100', '20-60', '0-20'):
    for row in result.summary:
      if row['band'] != band or row['zone'] not in ('straight', 'curve') or row['seconds'] == 0:
        continue
      parts.append(f"""<tr><td>{band}</td><td>{ZONE[row['zone']]}</td><td>{row['seconds']:,.1f}초</td>
<td>{row['within10_pct']:.1f}%</td><td>{row['over30_pct']:.2f}%</td><td>{row['left']} / {row['right']}</td>
<td><b>{row['long_pct']:.2f}%</b></td></tr>""")
  parts.append("""</tbody></table></section><p>60+에 100+가 포함됩니다. 속도별로 구간을 다시 나누므로 횟수를 합산하지 마세요.</p>""")
  if control['inferred']:
    parts.append(f"""<p class="hint">제어 시점 {control['inferred']:,}개는 계획 수신 시각을 추정했습니다.
다른 시각을 가정하면 {control['alternate_plan']:,}개에서 선택한 계획이 달라집니다.</p>""")
  parts.append('<p>시각을 누르면 해당 장면이 펼쳐집니다. +는 오른쪽, −는 왼쪽입니다. 자료가 부족한 값은 —로 표시합니다.</p>')
  for anchor, label, bands, zones in [
    ('fast-straight', '고속 직선', ('100+',), ('straight',)),
    ('fast-curve', '고속 커브', ('100+',), ('curve',)),
    ('other', '시속 100km 미만', ('60-100', '20-60', '0-20'), ('straight', 'curve')),
  ]:
    events = sorted((d for d in result.episodes if d['band'] in bands and d['zone'] in zones), key=lambda d: d['start_ns'])
    parts.append(f'<h2 id="{anchor}">{label} · {len(events)}건</h2>')
    parts.extend(_event(obs, result, e, when) for e in events)
  turns = [row for row in result.turns if row['both_sides']]
  parts.append(f"""<h2 id="turns">한 커브 안에서 양쪽으로 쏠린 경우 · {len(turns)}건</h2>
<p>시속 60km 이상으로 1초 이상 이어진 커브에서 안쪽과 바깥쪽 모두 15cm를 넘은 경우입니다.
위쪽은 오른쪽입니다. 유효하지 않은 부분은 선을 끊었습니다. 커브 뒤의 관찰 시간은 차량 상태의 수렴을 보장하지 않습니다.</p>""")
  parts.extend(_turn(obs, result, e, when) for e in turns)
  parts.append(f"""<h2 id="checks">재현 확인</h2><section>
모델 {len(obs.ns):,}개 중 계획과 연결된 기록 {planner['paired']:,}개 · 현재 코드 재생 {planner['replayed']:,}개
<p>보정 곡률 차이가 10⁻⁶/m를 초과한 시점 {planner['mismatches']['correction']:,}개 · 복귀 표시 불일치 {planner['mismatches']['active']:,}개</p>
제어 {control['ticks']:,}개 중 분석에 사용한 시점 {control['usable']:,}개 · 그중 계획 수신을 추정한 시점 {control['inferred']:,}개
<p>평활과 제한을 포함한 목표 곡률을 재생했습니다. 오차가 10⁻⁶/m를 넘은 시점은 기본 시각에서
{control['replay_mismatch']:,}/{control['replayed']:,}개, 발행 시각에서 {control['replay_mismatch_late']:,}/{control['replayed_late']:,}개입니다.</p>
<small>출력과 이전 요청을 연결한 시점 {control['previous_application_linked']:,}개 ·
운전자 신호 직전 2초 관찰 창 {len(result.driver_windows):,}개</small>
<p class="hint">기록에 실제 수신 식별자가 없는 경우에는 시각으로 추정합니다. 신호 간 차이만으로 원인이나 조향 변경의 효과를 판단할 수 없습니다.</p>
</section></html>""")
  return ''.join(parts)
