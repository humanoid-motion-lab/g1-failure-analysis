# 공통 데이터 계약 v0.1.0 후보

[스키마 파일](../src/g1_failure/contracts/)을 팀원 4에서 로컬 검증한다. `motion-contracts`의 팀 승인 전 초안이다. 이 계약을 도입할 때 버전과 마이그레이션 예제를 PR로 검토한다. 원본 TEAM_GUIDE v0.1의 필드와 provenance를 이어받고 범주·접근 상태·대응 근거를 추가했다. 원본의 소문자 outcome은 이 경계에서 `SUCCESS`, `FAILURE`, `UNKNOWN`으로 매핑한다. 미확인 일반 필드는 JSON `null`, 미확인 결과 분류는 `UNKNOWN`을 사용한다.

| 데이터 범주 | 필수 의미 |
|---|---|
| `REAL_G1_SUCCESS` / `REAL_G1_FAILURE` | Unitree G1 실측 `robot_measured` 및 결과 판정 근거 |
| `SIM_SUCCESS` / `SIM_FAILURE` | `simulated` 및 시뮬레이션 내 판정 근거 |
| `SIM_SUCCESS_REAL_FAILURE_PAIR` | 검증된 시뮬레이션 성공 로그와 실제 G1 실패 로그를 잇는 별도 대응 레코드 |
| `HUMAN_MOTION_RETARGETED` | `retargeted` 및 인간 원본·변환 이력 연결 |
| `SYNTHETIC_FIXTURE` | `synthetic` 검증 입력 |
| `UNKNOWN` | 성공·실패 분류가 불확실한 입력. 원천 종류가 알려진 경우 provenance는 기록 |

`manifest` 스키마는 구간 한 건을 정의한다. 키는 (dataset_id, episode_id, segment_id)이고, action_id와 원본 구간의 start_s/end_s, fps, joint_schema_id, units, frame_id, quaternion_order를 기록한다. 결과 근거에 작업 기준·실패 시점·확인 채널을 남긴다. `EVIDENCE_ONLY`에는 논문·영상 등 근거를 연결한다. `VERIFIED_LOG`에는 허가된 원본 위치, 버전, 라이선스, SHA-256을 요구한다. 경로의 개인정보와 서명된 접근 토큰은 승인된 내부 매핑에 보관한다.

CSV 제공 시 manifest 필드 순서를 유지하고, 빈 칸을 null로 읽고, 객체·배열은 JSON 문자열로 직렬화한다. 원본 보존 위치와 변환 로그를 연결하고, hash는 실제 바이트에서 계산한 소문자 64자리 SHA-256으로 기록한다. 원본 및 파생 데이터의 재배포 범위를 각각 확인한다.

`sim-to-real-pair`의 두 멤버는 각자의 출처와 결과를 유지한다. 대응 실행 근거와 동일 정책·명령/목표·행동·초기 조건·로봇 구성의 식별자를 모두 확인한다. `validate_pair`는 두 원본 매니페스트까지 함께 검사한다. 증거의 진위와 대응성은 담당자가 확인하고 근거가 빠지면 보류한다. CLI의 단일 pair 스키마 검사는 레코드 구조만 확인한다.

표준 시계열은 `joint-sample` 열을 Parquet로 저장한다. (dataset_id/segment_id는 파일 명세 또는 파티션에 연결하고) episode_id·timestamp_s·joint_id를 기준으로 중복을 검사한다. 위치·속도·목표·토크는 rad, rad/s, rad, N·m이다. 결측 채널은 null이고 validity는 `VALID`, `INVALID`, `MISSING` 중 하나다. 원래 주기와 타임스탬프는 별도 보존하고 변환 규칙과 관절 순서, URDF/로봇 구성, 좌표계, quaternion 순서를 기록한다.

그래프와 설정은 [공통 그래프 계약](JOINT_GRAPH_CONTRACT.md), 실행 메타데이터는 [분석 실행 절차](ANALYSIS_WORKFLOW.md)를 적용한다.

```bash
uv run --locked python -m g1_failure validate manifest tests/fixtures/synthetic_manifest.json
uv run --locked python -m g1_failure validate joint-graph-config configs/joint_graph.draft.json
```
