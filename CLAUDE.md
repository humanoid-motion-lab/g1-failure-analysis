# G1 실패·복구 분석 (팀원 4: 실패 그래프 및 Sim-to-Real)

@AGENTS.md

## 우선순위
1. 계약의 기준은 `src/g1_failure/contracts/*.schema.json`과 `docs/DATA_CONTRACT.md`다. 이 파일과 문서가 다르면 스키마를 따르고, 차이를 보고한다.
2. 운영 지침은 `docs/revisions/` 개정본을 따른다. 루트의 TEAM_GUIDE.md, FAILURE_ROADMAP.md, CODEX_PROMPTS.md는 원본 보존용이므로 수정하지 않는다.
3. 단계 상태는 `analyses/registry.toml`이 기준이다. 실제 파일과 실행 기록 없이 상태를 올리지 않는다.

## 연구 맥락
- 대상: Unitree G1의 가방 파지·들기·운반. 정상 파지, 실패, 재파지 구간 비교.
- 이전 분석(저장소 밖): 유도 실패·복구 에피소드 8개, 주 비교 정상 8개 (Episode 30은 파지 가림으로 제외).
  이 데이터의 manifest는 아직 저장소에 없다. 이전 수치는 재현 전까지 "미재현"으로 취급한다.
- 실패와 재파지는 같은 에피소드에서 나온 구간이다. 독립 표본 16개로 다루지 않는다.

## 실패 데이터 분류
| 기획 분류 | 계약 표현 |
|---|---|
| A. Sim 성공 → Real 실패 대응쌍 | `sim-to-real-pair` 레코드 (두 멤버 manifest 모두 검증) |
| B. 실제 G1 실패 단독 | `data_category = REAL_G1_FAILURE`, `provenance = robot_measured` |
| C. 시뮬 합성 실패 | `data_category = SIM_FAILURE`, `provenance = simulated` |
- C를 실제 실패로 표기하지 않는다. 근거가 없으면 `outcome = UNKNOWN`, 일반 필드는 null.

## 분석 원칙
- 관측 사실과 추정 원인을 분리한다. 토크·접촉력·무게중심 근거가 없으면 원인은 "미확정".
- 상관·관계망 특징을 보고할 때는 다음 민감도 결과를 함께 낸다:
  1. 구간 길이 통제 2. 시간 추세 제거 전후 3. 분석 창 위치 변경 4. 정상 참조 변경 5. 에피소드 하나씩 제외
- 비교한 관절 쌍의 총수를 함께 적는다 (다중 비교).
- 중단된 검증은 중단으로 기록한다. "완료"는 run.json과 산출물이 있을 때만 쓴다.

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