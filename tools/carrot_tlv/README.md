# 신호등 인식 기록 확인

한 녹화 폴더에서 신호등 선택, 색 판정, 발행 결과를 시간순으로 확인한다. 실행 환경은 저장소 루트에서 파이썬으로 `openpilot`, NumPy, OpenCV를 가져올 수 있는 PC다. 입력 사진이나 주행 파일은 변경하지 않는다.

```sh
python -m tools.carrot_tlv.audit path/to/session/index.jsonl
python -m tools.carrot_tlv.audit path/to/session/index.jsonl --events review.jsonl
python tools/carrot_tlv/audit.py path/to/session/index.jsonl
python -m pytest -q tools/carrot_tlv
```

두 번째 명령은 원본 사진을 복사하지 않고 새 파일에 사건별 기록을 쓴다. 같은 이름의 파일이 이미 있으면 중단한다. 한 폴더씩 분석하며, 다른 녹화 폴더 사이의 신호등 번호를 이어 붙이지 않는다.

앞차 제동등 후보의 `layout`은 두 가지다. `compact`는 위쪽 불빛의 폭을 기준으로, `broad`는 양쪽 등의 간격을 기준으로 차체가 보이는지 살핀다. 다른 차량의 등이 겹치거나 신호등이 차량 바로 위에 보이면 세 불빛이 한 차량에 속하는지 사진에서 확인한다.

## 기록을 읽는 방법

- `observations.version = 1`인 자료를 사용한다. 이전 버전에서 세부 기록이 없던 사진은 `unobserved_records`로 센다. 사진이 없거나 손상됐을 때도 유효한 색 판정은 남긴다.
- `t`는 인식 시작 시각이고 `published.t`는 첫 발행을 준비할 때 읽은 단조 시계다. `capture`는 얻을 수 있을 때만 포함한다. 바깥쪽 `t_mono`는 발행 뒤 녹화 요청 시각이다. 차량 재시작 전후에는 시계를 연결하지 않는다.
- `epoch`, `step`, `frame`, 시각, 후보, 상태와 화면 좌표가 모두 맞는 현재 행에만 JPEG를 연결한다. `frame_source`가 `packet`일 때 카메라 패킷 번호를 쓴다. `camera`와 `step`은 대체값이다. `model_box`는 이미 640×320 화면의 좌표다.
- 한 번에 최근 인식 32개와 중단 구간 16개까지 보관한다. `overflow_frames`, `gaps_lost`, `write_lost_*`, `malformed_records`, `observation_errors`를 먼저 확인한다. 앞선 쓰기 실패는 다음 저장 성공 시 기록한다. 마지막 사진 이후의 미저장 자료나 끝나지 않은 중단 구간은 이 파일에서 확인할 수 없다.
- 첫 적색, 두 번째 적색, 높이 12픽셀 도달, 가까운 대상과 먼 대상의 선택 충돌은 추가 촬영의 후보다. 원래의 촬영 간격은 유지한다. 전체 탐지를 수행하고 처리 여유가 있으며 저장 작업이 비어 있을 때만 10초에 최대 두 번 추가 요청한다. `deferred_*`와 `retries`를 같이 본다. 재시도는 같은 대상의 새 증거가 있어야 한다.

## 구분해서 볼 지표

| 항목 | 해석 |
|---|---|
| `checked_on_device` | 원본 RGB에서 해당 표를 직접 검사했다. `pattern`이 null이면 검사했지만 패턴이 없었다. 키가 없으면 검사 여부를 알 수 없다. |
| `paired_checks`, `compression_disagreements` | 정확히 연결된 저장 JPEG에서 재검사한 수와 원본 검사와 결과가 다른 수다. 버전이나 압축 방식이 다른지 함께 확인한다. |
| `vehicle_lamp_candidates`, `selected_vehicle_lamp_candidates` | PC에서 앞차 보조 제동등과 비슷한 배치를 찾은 적색 표 수와 그중 선택된 표 수다. `vehicle_lamps`의 `upper`, `left`, `right`에 같은 사진 속 세 불빛의 640×320 좌표를 남긴다. 세 불빛과 뒷유리처럼 보이는 영역을 함께 확인한다. 가림, 화질, 다른 차량과의 겹침 때문에 판독이 틀릴 수 있다. 이 결과는 기기의 의심 표시와 적색 확정 비교에서 제외한다. |
| `changed_confirmation_votes` | 의심 표시가 붙은 표를 별도 사본에서 가렸을 때 적색 확정 결과가 달라진 판정 수다. 한 물체가 반복해서 포함될 수 있다. 실제 정지와 오제동은 주행 기록과 별도로 대조한다. |
| `conflict_runs`, `near_off_far_red_frames` | 근거리 후보가 선택된 동안 원거리 확정 후보가 있었던 연속 구간 수와, 근거리 최신 표가 꺼짐이고 원거리 확정이 적색인 인식 횟수다. 먼 신호가 다음 교차로일 수도 있다. |
| `stopped_returns`, `shift`, `comparison` | 직진 정차 중 선택 번호가 다른 번호를 거쳐 돌아온 경우, 예측 위치 대비 이동량, 원래 영역과 이동 영역의 색 비교다. |
| `green_to_publish_s` | 직진 정차 중 같은 후보의 적색 표가 수락되고 적색 유지가 확인된 경우에 측정한다. 이어지는 첫 녹색 표부터 처음 직진 해제 방향 또는 적색 이후 출발 신호가 발행되기까지의 시간이다. 정차 시작이나 기록 공백 직후 이미 녹색인 구간은 제외한다. 실제 영상의 전환 시점, 주행 모델의 출발 동의, 바퀴가 움직인 시점은 따로 확인한다. |

기록용 표지판·전광판 의심 표시는 원본 판정과 나란히 저장된다. 실제 신호 색, 출발 허용, 감속 판단에는 반영하지 않는다. 기동 로그의 `sign_native=1`은 빠른 사전 검사를 불러왔다는 뜻이다. 구형 빌드나 순수 파이썬 환경에서는 같은 기준을 파이썬으로 계산한다. 장치별 처리 시간과 중단 여부는 실기에서 별도로 확인한다.
