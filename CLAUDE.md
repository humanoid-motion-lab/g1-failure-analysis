# G1 실패·복구 분석 (팀원 4: 실패 그래프 및 Sim-to-Real)

@AGENTS.md

## 우선순위
1. 계약의 기준은 `src/g1_failure/contracts/*.schema.json`과 `docs/DATA_CONTRACT.md`다. 이 파일과 문서가 다르면 스키마를 따르고, 차이를 보고한다.
2. 운영 지침은 `docs/revisions/` 개정본을 따른다. 루트의 TEAM_GUIDE.md, FAILURE_ROADMAP.md, CODEX_PROMPTS.md는 원본 보존용이므로 수정하지 않는다.
3. 단계 상태는 `analyses/registry.toml`이 기준이다. 실제 파일과 실행 기록 없이 상태를 올리지 않는다.

## 연구 맥락
- 대상: Unitree G1(Dex3 손)의 쓰레기 봉투 파지·들기·운반. 정상 파지, 실패, 재파지 구간 비교.
- 데이터: `mncai/G1_Dex3_Trash_LocoManipulation` rev `353a0bfd9c375685de3076f60012db5425779005` (Apache-2.0, 118 에피소드, 50 Hz).
  PICO VR 원격조종 + GEAR-SONIC v1.1 전신 제어기. 실측 토크·접촉력 없음, 속도는 위치 미분값, 관절 각도 rad는 URDF 범위 대조로 지지되나 공개자 확인 전.
- 제어 모드(T1-0, run 20261218T043558Z-t1-0-frame-channels-8c832c42): 집기·돌기 단계와 수동 판정 파지 창은 모두 stream_mode 1(POSE)이며,
  조작자 SMPL 전신 자세가 제어기 입력으로 보인다(다리 목표와 SMPL 하체 활동의 시점 공변 ρ 중앙값 0.67,
  시간 이동 대조 ρ 중앙값 0.13·최대 0.62. 관절별 대응은 미확인). 모드 2(PLANNER)는 걷기·투입, 모드 3(상체 고정 + 플래너 하체)은 운반 구간이다.
  데이터 카드의 "조작자는 상체, 균형·보행은 제어기" 설명은 파지 구간에 그대로 적용하지 않는다.
- `action.wbc`는 URDF 범위로 자르지 않은 PD 목표다. |wbc − state| > 0.10 rad는 평상시 상태이므로 추종 이상으로 해석하지 않는다.
  추종 오차는 절대 임계값이 아니라 정상 참조(같은 관절·단계·stream_mode) 대비 차이로 정의한다.
- SONIC `motor_gain_scaling`(발목 게인 1.5배)은 데이터 업로드 이후 코드이므로 수집 시점 근거로 쓰지 않는다.
- 이전 분석: 형제 저장소 `~/humanoid-motion-lab/g1-failure-analysis`(읽기 전용)의 `outputs/A01`–`A04`, `SIM2REAL`.
  주 비교는 유도 실패·복구 8개(82, 94, 95, 101, 106, 108, 115, 116)와 정상 8개(0, 10, 20, 40, 50, 60, 70, 80).
  Episode 30은 첫 파지 접점이 화면 밖이라 파지 비교에서 제외. 이 저장소에는 아직 manifest가 없고, 이전 수치는 재현 전까지 "미재현"이다.
- 실패와 재파지는 같은 에피소드에서 나온 구간이다. 분석 단위는 에피소드이며 독립 표본 16개로 다루지 않는다.

## 실패 데이터 분류

| 기획 분류 | 계약 표현 |
|---|---|
| A. Sim 성공 → Real 실패 대응쌍 | `sim-to-real-pair` 레코드 (두 멤버 manifest 모두 검증). 현재 검증된 쌍 0건 |
| B. 실제 G1 실패 단독 | `data_category = REAL_G1_FAILURE`, `provenance = robot_measured` |
| C. 시뮬 합성 실패 | `data_category = SIM_FAILURE`, `provenance = simulated` |

- C를 실제 실패로 표기하지 않는다. 근거가 없으면 `outcome = UNKNOWN`, 일반 필드는 null.
- Trash 유도 실패 8건은 조작자가 의도적으로 낸 실제 실패로 B에 속한다. 이전 산출물의 "Track C"는 이 유도 실패를 뜻하며 위 C와 다르다.
  새 산출물에서는 `INDUCED_REAL_FAILURE`로 부른다. 유도 여부 필드(`failure_origin`)는 계약 변경 제안 단계다.
- 정상 에피소드 결과는 구간 단위(파지 SUCCESS, 영상 판정 근거)와 에피소드 단위(근거 없으면 UNKNOWN)를 구분한다.

## 분석 원칙
- 관측 사실과 추정 원인을 분리한다. 토크·접촉력·무게중심 근거가 없으면 원인은 "미확정"이다. 지표는 관측 특징으로만 표현한다.
- 상관·관계망 특징을 보고할 때는 다음 민감도 결과를 함께 낸다:
  1. 구간 길이 통제
  2. 시간 추세 제거 전후
  3. 분석 창 위치 변경
  4. 정상 참조 변경
  5. 에피소드 하나씩 제외
- 비교한 관절 쌍·지표의 총수를 함께 적는다 (다중 비교).
- 여러 후보 중 골라낸 결과는 "post-hoc 선택, 탐색적 결과"로 표기한다.
  예: 어깨 pitch–팔꿈치 Pearson −0.935는 903쌍 중 8위로 선택된 값이다.
- 확인용 분석은 대상, 창, 추세 차수, 판정 기준을 실행 전에 config로 고정하고 그 SHA-256을 run.json에 남긴다.
- 중단된 검증은 중단으로 기록한다. "완료"는 run.json과 산출물이 있을 때만 쓴다.
  이전 A04 검증의 정상 참조 변경·에피소드 제외 결과는 run.json이 없으므로 미기록으로 취급한다.

## 데이터 취급
- 원본은 저장소 밖에 두고 경로와 SHA-256으로 참조한다. `/tmp`는 휘발성이므로 지속 보관 위치로 쓰지 않는다.
- 형제 저장소와 외부 경로는 읽기 전용이다. 파일을 가져올 때는 원 경로와 SHA-256을 기록한다.
- 원본 다운로드와 외부 데이터 요청 발송은 사용자 승인 후에만 한다.

## 코드 규칙
- Python 3.12, uv 잠금 환경. 의존성 추가는 사용자 승인 후 `pyproject.toml`과 `uv.lock`을 함께 바꾼다.
- 설정은 `configs/*.json`, 스키마로 검증한다. 공통 그래프 프로필의 DRAFT 값은 팀 합의 전에 임의로 채우지 않는다.
- 산출물은 `outputs/<analysis_id>/<run_id>/`에 저장하고 `run.json`(run 스키마)을 남긴다. 기존 run 폴더는 덮어쓰지 않는다.
- 새 분석 코드는 `src/g1_failure/` 하위 모듈에 두고, `tests/`에 테스트를 추가한다. 테스트 입력은 SYNTHETIC_FIXTURE만 사용한다.
- 원본·개인정보·재배포 제한 데이터는 저장소에 커밋하지 않는다 (`.gitignore` 유지).

## 명령
- 전체 검증: `bash scripts/verify_phase0.sh`
- 린트: `uv run --locked ruff check .`
- 테스트: `uv run --locked pytest`
- 계약 검사: `uv run --locked python -m g1_failure validate <contract> <path>`
- 합성 smoke: `uv run --locked python -m g1_failure smoke`
