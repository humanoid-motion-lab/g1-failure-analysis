# PR 초안: A07 관절 협응 1–2단계와 결과 요약 생성 코드 (analysis/a07-motion-coordination → main)

상태: 초안. PR은 아직 만들지 않았다. 아래 커밋·충돌·테스트 정보는 2026-12-30, origin/main d91d7f0(#19–#21 머지 뒤) 기준이다.

**#19(plan/sim-generation-v2) 머지 뒤에 머지해 주세요.** #19는 이미 main에 머지되었다(8837ad6). 결과 요약의 실측 재생 1단계 절이 #19의 run을 인용한다.

## 요약

- **A07 1단계:** 정상 64개 창에서 관절 속도 협응 그래프와 부호 삼각형을 만든다.
- **A07 1b단계:** G1 URDF 구조(같은 사슬, 좌우 대응 등)를 1단계 그래프에 겹쳐 본다.
- **A07 2단계:** 유도 실패·재파지·정상 창의 협응 점수 D를 계산한다. config와 코드는 실행 전에 커밋했다(8fe3714). 결과는 고정 규칙에 따라 기록했고, 팀원 2가 교차 확인했다.
- **결과 요약 HTML(ba7c0bd8)의 생성 코드:** `results_summary.py`, `stage1_replay_summary.py`.
  - A07 절과 시뮬 섭동 계열 표가 들어 있다.
  - 실측 재생 1단계 절(시뮬)에는 E1의 S1–S4, Holm 감도, F2 한계, 손잡이 트랙 보류(탐색 세 번, 멈춤 규칙 8f4885b)가 들어 있다.
  - 출력은 커밋하지 않는다. 최신 폴더는 `outputs/A04/20261230T085923Z-a04-a07-results-summary-ba7c0bd8`이다.
    - HTML SHA-256 f76f8c6c86e607c0901addddf5a6671ec902136cae9db4e6109665a2343b437d
    - 검사 46개, 모두 PASS

## run ID와 SHA-256 (run.json, 앞 16자)

| run | run.json | 비고 |
|---|---|---|
| 20261230T013036Z-a07-motion-coordination-stage1-a0ce796a | 51d76e1070bdf68b | 1단계 |
| 20261230T014614Z-a07-urdf-coordination-stage1b-4a31f2bc | ed27138ab09e0674 | 1b단계 |
| 20261230T023107Z-a07-motion-coordination-stage2-aabb72d2 | 98fb01b29b5755fc | 2단계 |

- 1b 첫 실행 3dfb0791은 run.json 검증에서 멈춘 중단 run이다. 쓰지 않는다(계획 문서에 기록).

## run 스키마 변경과 하위 호환

- **변경 내용:** `run.schema.json`의 `analysis_id` enum에 `"A07"`을 추가했다. 이것 하나뿐이다.
  - 새 필드 없음, required 변경 없음, 타입 변경 없음.
- **하위 호환 검사:** 로컬의 모든 run.json 220개(main 저장소와 worktree들의 `outputs/`)를 이전 스키마(bfc14d5)와 새 스키마로 검증했다. 파일은 읽기만 했다.
  - 새 스키마: 220/220 PASS.
    - 실측 재생 1단계 다섯 run(e8d7cb9f, 6f7e3e8b, 380f6927, 2bb94036, 77280e6d)도 PASS다.
  - 이전 스키마: 217/220 PASS. 실패 3개는 위 A07 run 셋이고, 이유는 `analysis_id = "A07"`이 enum에 없어서다.
  - 새 스키마에서 떨어지는 기존 파일은 없다.

## 합친 상태 테스트 (로컬, push 안 함)

- **방법:** origin/main(d91d7f0)에서 임시 로컬 브랜치를 만들고 `--no-ff`로 합쳤다.
  - plan/sim-generation-v2: 이미 main에 들어 있어 변경 없음.
  - analysis/a07-motion-coordination: `src/g1_failure/__main__.py`를 자동으로 합쳤고 충돌은 없었다.
- **결과:**
  - 전체 검증(`scripts/verify_phase0.sh`): 린트 통과, pytest 446 passed, 3 skipped.
  - CLI 하위 명령: A07 명령 `motion-coordination`, `urdf-coordination`, `motion-coordination-stage2`가 등록된다.
  - 계약 등록: 두 브랜치의 계약 7개가 모두 등록된다. 각 config가 `validate`로 PASS다.
    - #19 계약 4개: `sim-v2-stage1-config`, `real-action-replay-stage0-config`, `real-action-replay-stage0b-config`, `real-action-replay-stage1-config`
    - 이 브랜치 계약 3개: `motion-coordination-config`, `urdf-coordination-config`, `motion-coordination-stage2-config`
    - #19의 실행 코드는 CLI 하위 명령이 아니라 `python -m g1_failure.simfail.replay_stage*` 모듈로 실행한다.

## 바뀐 파일 (23개)

- **config 3:** A07 1단계, 1b단계, 2단계.
- **스키마 4:** 새 스키마 3개, run 스키마 수정 1개.
- **코드 10:** `__main__.py`, `results_summary.py`, `stage1_replay_summary.py`, motion·urdf coordination 모듈 7개.
- **테스트 6:** 새 테스트 5개, `test_cli_registration.py` 수정 1개.
- **문서 1:** `docs/analysis/A07_MOTION_COORDINATION_PLAN.md`.
- 이 초안 파일.

## 한계

- A07은 실측 관절 속도의 관측 특징이다. 토크·접촉력이 없으므로 원인은 미확정이다.
- 2단계 D의 결과는 같은 에피소드의 실패·재파지 창을 포함한다. 분석 단위는 에피소드다.
- 결과 요약의 실측 재생 절은 시뮬 결과다(SIM_FAILURE). 손잡이 트랙은 보류해서 R4·R7 시뮬 검증이 없다.

## 리뷰어에게 확인을 부탁할 점

1. **run 스키마 `analysis_id`에 A07 추가:** `analyses/registry.toml`(main과 이 브랜치 모두)에는 A07 항목이 아직 없다. 등록을 이 PR에 넣을지, 따로 할지 정해 주세요.
2. **2단계 판정 규칙(8fe3714)과 결과 문장:** 결과 문장이 run 파일 숫자와 같은지.
3. **결과 요약 검사 46개의 범위:** 입력 run.json SHA 확인을 포함한다.
4. **`__main__.py` 자동 병합 결과:** 계약 목록 순서와 명령 등록.

## 병합 정보

- main 대비 10커밋 앞서 있다(이 초안 커밋 제외). 이 브랜치가 갈라진 뒤 main에 #19–#21이 머지되었다. `git merge-tree --write-tree origin/main origin/analysis/a07-motion-coordination` 결과 충돌이 없다.
- 머지 방식: "Create a merge commit"으로 머지해 주세요. 웹에서 충돌을 해결하지 말아 주세요.
