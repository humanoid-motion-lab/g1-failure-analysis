# PR 초안: 실측 동작 수정·재생 0–1단계 (plan/sim-generation-v2 → main)

상태: 초안. PR은 아직 만들지 않았다. 아래 커밋·충돌 정보는 2026-12-30, origin/main bfc14d5 기준이다.

## 요약

- 실측 정상 동작(Trash 집기 단계)을 MuJoCo G1에서 재생하고, 한 가지씩 일부러 어긋나게 만들어 실패 전 신호를 보는 실험의 0단계·1단계 코드, config, 결과 기록이다.
- 결과는 모두 시뮬(SIM_FAILURE)이다. 실로봇 근거가 아니며 원인·인과를 말하지 않는다.
- **0단계(재생 충실도):** 골반 고정 상태 재생으로 손바닥 오차 중앙값 0.9 cm(기준 3 cm, 통과).
- **0b단계(서 있기):** 다리·허리를 GR00T 균형 정책에 맡기면 10/10이 서 있었다. 제어기 설정은 배포용 `deploy` 프로필이다.
- **1단계 넘어짐 트랙:** config v2(FROZEN, e337e264…)로 예비 → 본 단계를 돌렸다.
  - 밀기(E1)에서 S1–S4 네 신호 모두 config 판정 "signal warns before the fall"이었다. Holm 보정 p는 0.0004이고, 비교 18개 기준으로 보정해도 0.0018–0.0030으로 판정이 같다.
  - 조작자 실수형 수정(F1·F2)은 넘어지지 않았고, F3는 경계 밖이라 기술 통계만 냈다.
- **1단계 손잡이 트랙(R4·R7):** 예비에서 GRASPED 0/40으로 멈췄다. config v3 초안(DRAFT)으로 탐색을 세 번 했지만 모두 GRASPED 0/3이었다. 실행 전에 커밋한 멈춤 규칙(8f4885b)에 따라 보류했다.

## run ID와 SHA-256 (run.json, 앞 16자)

출력 폴더는 커밋하지 않았다(`outputs/`는 .gitignore).

| run | run.json | 상태 | 코드 | config |
|---|---|---|---|---|
| 20261230T053545Z-real-action-replay-stage0-c5a7bc80 | a0a969ee1e861fe7 | PASS | 03d25ac | 0e0077e2 |
| 20261230T055752Z-real-action-replay-stage0b-834944f7 | 8505a352da7742c2 | PASS | ad81a0f | 62532ea7 |
| 20261230T063705Z-real-action-replay-stage0b-deploy-632f14ee | 91f87f5c2bf0b89c | PASS | 28d3418 | 67dd82b3 |
| 20261230T064517Z-real-action-replay-stage0-deploy-check-b4fcfe4d | a6dce0aafe7f0b4a | PASS | 63cabc3 | c742e61d |
| 20261230T072747Z-real-action-replay-stage1-pilot-e8d7cb9f | a11a0c830047f7cc | PASS | 39b9c0c | e337e264 |
| 20261230T073425Z-real-action-replay-stage1-main-6f7e3e8b | b0008f62e2917616 | PASS | c4caed2 | e337e264 |
| 20261230T081535Z-real-action-replay-stage1-v3-probe-380f6927 | 937e1c5509d5f9a9 | PASS (탐색) | 391ded3 | 5d1b1baf |
| 20261230T083616Z-real-action-replay-stage1-v3-probe-2bb94036 | c34653ab3e986005 | FAIL (통과 기준 미달) | 7e63e2c | bf17854e |
| 20261230T084958Z-real-action-replay-stage1-v3-probe-77280e6d | 44bf5598fe4be4d8 | FAIL (통과 기준 미달) | 76962bb | e787a365 |

- 본 단계 규칙과 코드는 본 run 전에 커밋했다(c4caed2). 본 단계 코드는 예비 run.json SHA를 입력으로 고정한다.
- v3 탐색의 FAIL은 실행 전에 고정한 통과 기준 검사 결과다. 나머지 실행 검사는 PASS다.

## 바뀐 파일 (32개)

- **config 7개:** 0단계, 0단계 deploy 점검, 0b, 0b deploy, 1단계 v2(FROZEN), 1단계 v3 초안(DRAFT), sim v2 1단계 사전 등록.
- **스키마 4개:** `src/g1_failure/contracts/` 아래.
- **코드:** `replay_stage0/0b/1/1_main/1_v3probe.py`, `policy_injection_probe.py`, `stage1_prereg.py`, `controller.py`(프로필 추가), `__main__.py`(계약 등록).
- **테스트 8개.** 테스트 입력은 합성 fixture만 쓴다.
- **문서:**
  - `docs/analysis/REAL_ACTION_REPLAY_PLAN_DRAFT.md`(1–21절)
  - `docs/analysis/SIM_GENERATION_V2_PLAN_DRAFT.md`
  - `docs/STATUS.md`
  - `docs/analysis/SIM_PENALTY_20261228.md`(v1 제어기 한계 한 줄)

## 한계

- 시뮬 결과이며 MuJoCo 모델, GR00T 균형 정책, deploy 설정에 따라 달라질 수 있다.
- S1·S2는 넘어짐 정의와 같은 사건의 앞부분을 본다. 검출률 1.00보다 선행 시간이 정보다.
- 본 결과는 E1(환경 대조)뿐이다. 조작자 실수형 수정에 대한 검정 결과는 없다.
- F2는 상한 1.2 rad(대체값)로 묶여 있어 "넘어지지 않음"을 해석할 수 없다. F1·F2·E2는 "이 범위에서 넘어짐 없음"으로만 쓴다.
- 손잡이 트랙은 보류했다. 원인 후보(추정)는 바닥 높이를 "받침대 바로 아래"로 정한 규칙이다(계획 문서 21-5절).
- 1단계 v3 config는 DRAFT로 남겨 두었다. 실행 대상이 아니다.

## 리뷰어에게 확인을 부탁할 점

1. **config v2의 판정 문장과 Holm 가족 정의(비교 18개):** 실제로 돈 것은 8개다. 감도 표(비교 18개, 나머지 p = 1)를 함께 적은 방식이 괜찮은지.
2. **deploy 프로필 선택(28d3418):** 근거 파일과 제어기 값(각속도 배율 0.5, 무릎 kp 200).
3. **S3 신호 정의:** 정책 자신의 하체 목표 − 측정을 감지기·조기 종료 후보로 올려도 되는지. 리워드 쪽 안건과 연결된다.
4. **손잡이 트랙 보류 결정과 다음 시도 조건:** 바닥 높이를 실측 발 위치·손 최저점에서 정하는 조건.
5. **v3 초안 config를 저장소에 남길지:** DRAFT 상태로 두거나 빼는 것 중 어느 쪽이 나은지.

## 병합 정보

- main 대비 27커밋 앞서 있다(이 초안 커밋 제외). 그중 하나는 이전에 main을 받아 온 merge 커밋(60ef6f0)이다. main은 이 브랜치보다 앞선 커밋이 없다.
- `git merge-tree --write-tree origin/main origin/plan/sim-generation-v2`: 충돌 없음.
- 다른 두 브랜치(docs/reward-penalty-alignment, docs/a04-limitations)와 같은 파일을 바꾸지 않고, merge-tree로도 충돌이 없다.
