# 진행 상황 (팀원 4: 실패 분석)

기준 시점: 2026-12-18. 경로의 `~`는 각자의 홈 디렉터리이며, `outputs/`는 git 무시 대상(로컬 run)이다.

## 완료한 단계
| 단계 | 내용 | 근거 |
|---|---|---|
| Phase 0 | 환경·공통 계약·합성 smoke | `reports/PHASE0_VALIDATION.md` |
| T1-0 | 원본에서 비관절 채널 추출, 데이터 사실 a–e | run `20261218T043558Z-t1-0-frame-channels-8c832c42` |
| 실패 유형 체계 v1 | 4축 유형 체계, 판정 시트 검증, 블라인드 클립 37개 | taxonomy SHA `52dcf7fc…`, 판정자 폴더 run `…-446e80db` → 재생 포함 `…-702c2aa6` |
| 문헌 근거 | literature-evidence 계약, 근거 19건(SUMMARY_CHECKED), 이전 산출물 정정 C01–C09 | `docs/literature/`, `docs/corrections/` |
| T1-1/T1-2 | 정상 envelope 보정 v1(FAIL)→v2→v3→v4, 고정, 확인 run 통과 | 아래 run ID |
| 실패 적용 코드 | 판정 결과를 입력으로 한 시도·에피소드·유형 표 계산(이 브랜치, 합성 테스트만) | `src/g1_failure/application/` |

## 고정된 config와 run
| 대상 | 값 |
|---|---|
| 원본 보관본 | `~/.local/share/humanoid-motion-lab/raw/353a0bf/` (SHA256SUMS, PROVENANCE.json) |
| frame_channels | `~/.local/share/humanoid-motion-lab/derived/A02/20261218T043558Z-t1-0-frame-channels-8c832c42/` |
| taxonomy v1 | `configs/taxonomy/failure_mode.json` SHA-256 `52dcf7fc7e3350e0922f198aaaf8831979e8be888b12d1ac7933f343fe347e48` |
| 클립 원본 폴더(수정 금지) | `~/.local/share/humanoid-motion-lab/review/taxonomy-v1/20261218T053415Z-taxonomy-v1-clips-446e80db/` (37 클립, 611.3 s) |
| **판정자 폴더(사용)** | `~/.local/share/humanoid-motion-lab/review/taxonomy-v1/20261218T105556Z-taxonomy-v1-replay-judge-702c2aa6/` — 446e80db 클립 37개 하드 링크, 빈 시트 바이트 복사(SHA-256 `104d4a0c…`, 판정 0행), 재생 37개 + 배치 파일, `reference_examples/`(정상 예시 1번) |
| 재생 렌더 run | `outputs/A01/20261218T105556Z-taxonomy-v1-replay-judge-702c2aa6` PASS 14/14, 커밋 `07bbf74`(재생 도구 `40d4ff9`), run.json SHA-256 `34358b7b8d40a65b69336ccecf5381de50714a2bef6a8c3630439b2bf048f606` |
| 재생 config | `configs/taxonomy/replay.json` `5dad3fab…`, `configs/taxonomy/replay_judge.json` SHA-256 `f3188903da653baa0e8f0d1361f3f8b181935e5b5fbd63c1f8e9ac052e5159ff` |
| 정상 참조 분할 | `configs/reference_split.json` (확인 9 / 참조 72) |
| 보정 v3 / 고정 | run `20261218T072532Z-…-v3-06312a6e`, config `e2349b1c…`, v3-frozen `0cd66535…` |
| 보정 v4 / 고정 | run `20261218T073936Z-…-v4-b50632df`, config `34249a28…`, **v4-frozen `de920f6c8775ce1e99b7f6c066a9259208def3bb4b1c078c384889e7836f0eb5`** (A-nobase + B-nobase, B 판정 불가 0.3 s) |
| 확인 run | `20261218T074103Z-t1-1-envelope-confirmation-v4-e98b20ef` → PASS (부위별 중단 규칙 미발동) |
| L1 정상 기준 | run `20261218T093744Z-l1-normal-reference-b31a752d` (PASS, 커밋 `33f833d`, 정상 0–80만 읽음, 정상 채널 점검 포함) → `configs/l1_normal_reference.json` SHA-256 `4de9749b5ae39cf06ea6f665eef4b83f27d31b1df2fcac327c2a00d285ecb048`. 이전 run `…-e6acfce2`(FAIL), `…-f482a9b7`(PASS, VR 지표 포함 정의)은 대체됨 |
| 실패 적용 config | `configs/failure_application.json` SHA-256 `7f4f8500a8333a248096c65f5795adaa4cf68b84d91c33727e519a99f1ba08db` (Holm·L1·채널 제외·세션 혼재 사전 등록) |
| 신호 일치도 config | `configs/taxonomy/signal_consistency.json` `ca51f97c…` — 브랜치 `docs/judging-reliability`(PR 미생성, main 미병합) |

## 병합된 PR
- main 대상: #1(온보딩), #2(CLAUDE.md 규칙), #6(T1-1 v1–v3, 리뷰 없이 병합 → #7에서 사후 검토 요청), #7(T1-1 v4), #8(taxonomy v1), #9(문헌 근거·PR 규칙), #10(병합 후 전체 검증 규칙), #11·#12(판정 신뢰도 점검·실패 적용 코드), #13(CLI 수정), #14(Holm·L1·채널 제외·세션 혼재 사전 등록, 병합 커밋 `15599de`)
- 기능 브랜치 대상(내용은 이후 main 대상 PR로 다시 들어감): #3, #4, #5

## 판정 진행 상태
- (2026-12-18 시점 기록. 이후 완료, 아래 2026-12-22 블록 참고) 37건 영상 판정: **아직 시작하지 않았다**(팀원 4 확인, 2026-12-18). 판정 보조용 운동학 재생이 준비된 뒤 시작한다. 판정 시트는 이 작업에서 열지 않았다.
- 판정 보조 단계(브랜치 `feat/judging-replay`): MuJoCo 운동학 재생. 규칙은 `docs/taxonomy/BLINDING_NOTES.md` "판정 보조 자료" 절, 설정은 `configs/taxonomy/replay.json`. 모델(xr_teleoperate `f7bdf9c`의 `assets/g1` URDF·메시 64개, Apache-2.0)은 저장소 밖 `~/.local/share/humanoid-motion-lab/models/xr_teleoperate-f7bdf9c/g1/`에 두고 `SHA256SUMS`(SHA-256 `fee1c6aa…`)만 고정한다. 정상 참조 1번 시험 재생 → 팀원 4 확인 → 37건 렌더링·새 판정자 폴더 → 단계 PR 하나.
  - 시험 재생 기록: `outputs/A01/20261218T100122Z-taxonomy-v1-replay-trial-9fa967db`(골반 높이 고정 0.793 m, 공중부양 문제로 교체), `outputs/A01/20261218T102948Z-taxonomy-v1-replay-trial-f0cf90e7`와 `…-9cbc3427`(커밋 40d4ff9, 골반 높이 발·무릎 접지 추정·5프레임 이동 중앙값, 재생 영상 SHA-256 두 번 일치 `3f8d706c…`). 골반 높이는 화면 표시용이며 분석 지표로 쓰지 않는다.
  - 판정 GUI(`review-gui`): 클립 목록·다음 미판정 클립·재생 시점 자르기(1–5)·정상 예시 화면.
  - 37건 렌더(run `…-702c2aa6`): 2×2 배치(정면·측면·위·머리), 시험과 같은 설정. 첫 4개 클립을 4병렬로 777 s(속도 향상 1.83 < 2.0) → 2병렬로 전환, 전체 5830 s. 무작위 3개 재렌더 SHA 일치(seed 20261219), 재생 프레임 수 = 클립 프레임 수, 파일명·메타데이터·바이트·배치 파일·README·화면 문구에 에피소드 번호 없음.
  - 이전 판정 폴더(446e80db 포함)의 README는 SHA가 run.json에 기록돼 있어 고치지 않고, 같은 위치에 별도 안내 파일 `00_새_판정_폴더_안내.md`("새 판정 폴더 사용: <경로>")를 두었다.
- **판정 완료(2026-12-22):** 판정은 재생 판정 폴더 702c2aa6에서 진행했다(시트 SHA `dde22732…`). 유도 실패 37개 중 25개를 판정했고, 12개는 성공으로 빠졌다(모두 walk 세션). 추가 클립(팀원 2 Trash 6, WBT 5, 비인간 샘플 2)도 판정했다.
- 판정 후 run(`docs/causes/RESULTS_20261222.md`):
  - `failure-apply` v2: config `bf3dec97…`, run `20261222T051624Z-failure-application-v2-c047c3dc`, PASS
  - `cause-features` v1: config `6a7491e5…`, run `20261222T051935Z-cause-features-v1-b89f6884`, 주 검정 FAIL
- 두 번째 판정자 재판정은 하지 않는다. 대신 신호 일치도 점검과, 판정 완료 3일 이상 뒤 같은 8건 자기 재판정(`docs/taxonomy/BLINDING_NOTES.md`).

## 다음 할 일 (순서)
1. 37건 판정 완료(새 판정자 폴더의 `judge_sheet.csv`) → `review-validate --require-complete --clip-map … --merged-out outputs/A01/20261218T105556Z-taxonomy-v1-replay-judge-702c2aa6/merged_judgements.csv`
2. 신호 일치도 점검 실행(`review-consistency`) → 불일치 목록 보고만. `teleop.left_hand_joints[0]` 진단(0이 아닌 프레임 경고, 6/7요소 닫힘 검출 차이 목록)을 함께 낸다
3. `python -m g1_failure failure-apply` (configs/failure_application.json, v4-frozen·taxonomy SHA 고정)
4. 판정 완료 3일 이상 뒤 자기 재판정 8건 → 축별 일치율·κ
5. 결과 보고서 작성, A05 비교(팀원 2 정상 그래프)와 연결

## 아직 정하지 않은 결정
- ~~80% 규칙 해석~~ → **결정됨(2026-12-18):** 두 해석(한 세션 에피소드의 80% 이상 차지 / 유형 에피소드의 80% 이상이 한 세션) 모두 유지.
- ~~신호 일치도의 손 명령 요소 0~~ → **결정됨(2026-12-18):** config(`ca51f97c…`)는 바꾸지 않고, 점검 코드에 진단만 추가.
- `docs/judging-reliability` PR 생성 여부와 신호 일치도 점검 코드의 구현 시점
- ~~기준 B 판정 불가 구간~~ → **결정됨(2026-12-18):** 실패 적용에서 판정 불가 0.3 s는 실제 평가 시작 기준(주 결과)으로 하고, 명목 시작(−1.0 s) 기준을 민감도로 함께 계산한다(`configs/failure_application.json` `unjudgeable_window`, SHA `5abb300b…`). v4 보정·확인 run의 코드는 명목 기준이었지만, 정상 참조 72건과 확인 9건 모두 평가가 늦게 시작된 경우가 0건이라 두 기준이 같았다. v4-frozen의 c는 바꾸지 않는다. 적용 결과 보고에는 late_eval_start 시도 수를 항상 넣는다.
- ~~Holm 보정의 검정 묶음~~ → **결정됨(2026-12-18, 실패 데이터 열람 전 사전 등록):** 표 하나(기준 A/B × 병합 단계 L0–L3 × 주 결과/민감도의 조합 하나)를 한 묶음으로 한다. 회복 표는 판정 불가 기준별로 한 묶음. 주 결과와 민감도 표는 따로 보정하고, 모든 행에 `table`(주 결과/민감도), `holm_family`, `holm_family_tests`(묶음 안 검정 수)를 남긴다(`failure_application.json` `holm`).
- ~~L1 정상 기준~~ → **결정됨(2026-12-18, 실패 데이터 열람 전 사전 등록):** 관절 기준과 같은 참조 분할(72 / 확인 9)과 같은 정렬 시점(기준 A·B). 정상값은 참조 중앙값, 정상 범위는 참조 LOO |log(값 / 나머지 중앙값)|의 95퍼센타일. 임계값(c) 보정 없이 기술 통계로만 보고하고 표기는 "조작자 행동 차이". 지표는 SMPL 하체·상체 활동량 2개. 확인 9건에서 범위 밖 0건(기술 점검만).
- **VR 왼손목 지표 제외(2026-12-18, 사전 등록):** 정상 81건 전 프레임에서 `teleop.vr_3pt_position`이 0이다. 기록 누락으로 보이며, 실패 세션에 값이 있으면 그 차이는 조작자 행동이 아니라 녹화 설정 차이다. L1 정의에서 빼고 실패 적용에서 값도 내지 않는다(`failure_application.json` `l1.excluded_metrics`).
- **신호 없는 채널 제외(2026-12-18, 사전 등록):** 정상 81건 원본에서 전부 상수(0 포함)이거나 전부 결측인 요소는 분석 지표에 쓰지 않는다. 점검은 L1 run에 포함(`normal_channel_audit.csv`). 목록: `action.wbc`[26, 40](양손 thumb_0 목표, 손 관절은 이미 관절 기준·L3에서 제외), `observation.cpp_rotation_offset` 4개, `teleop.left_hand_joints`[0], `teleop.right_hand_joints`[0], `teleop.planner_mode`, `planner_movement` 3개, `planner_facing` 3개, `planner_speed`, `planner_height`, `teleop.vr_3pt_position` 9개, `teleop.vr_3pt_orientation` 18개. 분석에 쓰이던 것은 `left_hand_joints`[0](손 닫힘 신호, 정상에선 항상 0이라 정렬 결과 동일)과 VR 위치뿐이다. 신호 일치도 점검(고정 config, 목록 보고 전용)은 바꾸지 않았다.
- **세션 혼재 처리(2026-12-18, 사전 등록):** 정상 0–80은 `trash_5phase`, 실패 81–93 `recover_trash_walk_5p`, 94–107 `recover_trash_1_5p`, 108–117 `recover_trash_2_5p`(info.json `merged_from`, 실행 시 대조). 주 결과는 실패 세션 안의 비교(유형 간 비교, 같은 에피소드 첫 시도 대 첫 재파지)이고, 정상 기준(envelope·L3·L1)은 공통 자로만 쓴다. 유형 대 정상 비교는 보조 결과이며 모든 행에 "세션 차이 혼재 가능"을 붙인다. 모든 출력 행에 `source_dataset`. 판정 병합 직후 유형 × source_dataset 교차표(`type_by_source_dataset.csv`)를 먼저 보고하고, 한 세션에만 있거나 한 세션 에피소드의 80% 이상을 차지하거나 에피소드의 80% 이상이 한 세션에서 온 유형에 "세션과 구분 불가"를 붙인다. 유형 간 검정은 에피소드 단위 라벨 순열(통계량 Σ n_g(p_g − p)², 10000회, seed 20261218), 세션 층화 순열을 민감도로. 첫 시도 대 재파지는 쌍 부호 뒤집기 순열(양측). 각 표가 Holm 한 묶음.
- `analyses/registry.toml` 상태 갱신(현재 A01 READY, 나머지 NOT_STARTED) 시점과 근거
- 병합이 끝난 원격 브랜치 삭제(승인 대기)
- CI에 ffmpeg가 없어 클립 추출 테스트는 CI에서 건너뜀
- `validate literature-evidence`, `validate signal-consistency` CLI 등록

## 삭제한 브랜치 (2026-12-18, 사용자 승인)
내용은 모두 main에 들어 있다(main에 없는 커밋은 기능 브랜치로의 병합 커밋뿐이며, 가상 병합 결과 main에 더해지는 내용 없음).

| 브랜치 | 원격 마지막 SHA | 로컬 마지막 SHA |
|---|---|---|
| chore/claude-rules | 71ab494 (#3·#5 병합 커밋 포함) | 7e5bae6 |
| feat/t1-0-frame-channels | f4fbb8b (#4 병합 커밋) | 7e568bf |
| feat/failure-taxonomy-v1 | 8c0e28a | 8c0e28a |
| docs/literature-evidence | 689577c | 689577c (worktree `~/humanoid-worktrees/docs-literature-evidence` 함께 정리) |
| feat/t1-1-reference-envelope | ccf35c0 | ccf35c0 |
| docs/verify-before-push | 0d800c4 | 0d800c4 |

## 파지 실패 penalty 기준점 (2026-12-28, 탐색적, 브랜치 feat/sim-penalty)
- 결과: `docs/analysis/SIM_PENALTY_20261228.md`, 후보표 `docs/analysis/sim_penalty_reward_candidates_20261228.csv`(A06 형식).
- 합성 생성 run `outputs/A06/20261228T031401Z-sim-box-squeeze-e7ed1520`(360회, 오류 0), 보정 run `outputs/A06/20261228T034405Z-sim-penalty-calibration-9f7e6e10`(PASS). 두 run 모두 커밋된 깨끗한 작업 트리에서 실행.
- A03·A05 승인 전이므로 registry의 A06 상태는 NOT_STARTED 유지. 시뮬 결과는 SIM_FAILURE/simulated이며 실제 실패로 쓰지 않는다.
- 남은 일: R3·R4·R5 기준점을 Trash Dex3 정상 데이터로 재보정, SONIC 제어기·변형체 물체로 재확인, PR #15와 uv.lock 충돌 로컬 정리.
- 추가(같은 날): Trash Dex3 정상 재보정 run `outputs/A06/20261228T034958Z-penalty-trash-normal-78727c3e`(PASS, commit 4562db1). 실패 검출률은 유도 실패 판정 잠금 해제 후 확인.
- 추가(같은 날, 브랜치 feat/penalty-trash-failure): 유도 실패 적용 run `outputs/A06/20261228T052517Z-penalty-trash-failure-check-5a757da9`(commit bb0eaba, 사전 가설 3개 중 R4 빈손 1개 지지 → run FAIL 표기). R4 빈손 쥠 16/17 에피소드(정상 기대 1.2), R3 0건. 결과 `docs/analysis/PENALTY_TRASH_FAILURE_20261228.md`.
- 추가: v2 run `outputs/A06/20261228T053002Z-penalty-trash-failure-check-v2-cd96aa4b`(commit 57bcb75). 드는 중 미끄러짐 3건 평가 가능해짐. 새 후보 R7은 정상에서도 같은 길이 안에 약 40% 발동 → 기준점을 정상 쥠 전체 분포로 다시 잡아야 함. R3 여전히 0건.
- 추가: v3 run `outputs/A06/20261228T053404Z-penalty-trash-failure-check-v3-13af0807`(commit a5f2155, post-hoc). R7 기준점 0.0587 rad(정상 쥠 바닥값 p5), 정상 오탐 4/72·1/9. 실패 발동: 이탈 5/9, 빈손 14/15, 드는 중 미끄러짐 1/2 에피소드(표본 부족).
- 추가: 실패 유형 F1–F10, penalty 기준 R1–R8, 데이터 매핑 run `outputs/A06/20261228T054355Z-failure-penalty-type-map-2d650ba1`(PASS, commit e60ca21, 시뮬 241·Trash 33·WBT 33 단위). 결과 `docs/analysis/FAILURE_TYPES_PENALTY_20261228.md`.
- 추가(PR #17 검토 반영): Trash 실패 확인 v4 run `outputs/A06/20261228T060859Z-penalty-trash-failure-check-v4-43be3682`(commit 5f46f1d). taxonomy 규칙대로 INDUCED_RELEASE를 비교에서 뺀 기준 결과다. loss:R7은 5/9에서 4/7 에피소드로 바뀌었다. 유형 매핑 v2 run `outputs/A06/20261228T061019Z-failure-penalty-type-map-v2-caa9297b`(commit 17fb843)에서 F6은 사례 기술만 하고 R3는 보류다. 시뮬 R1·R2·R5 검출률은 라벨과 같은 신호라 순환이며, RL의 R1·R2는 설계 선택이다. 판정 신뢰도 점검(8건 자기 재판정, review-consistency)은 미실행이다. penalty 효과 실험은 계획 초안만 있다(`docs/analysis/PENALTY_EFFECT_EXPERIMENT_PLAN_DRAFT.md`).

## 로컬 worktree 보존 (2026-12-29)
- 아래 세 worktree는 main의 config·코드가 경로로 고정한 입력 run을 담고 있어 지우지 않는다. `git worktree remove`는 git이 무시하는 `outputs/`도 함께 지운다.

| worktree | 고정 입력 run | 고정한 곳 |
|---|---|---|
| `~/humanoid-wt-causes` | `outputs/A01/20261222T051508Z-judgement-merge-702c2aa6`, `outputs/A03/20261222T051624Z-failure-application-v2-c047c3dc` | `configs/a04_failure_relations_exploratory.json`, `src/g1_failure/graph/results_summary.py` |
| `~/humanoid-wt-simpen` | `outputs/A06/20261228T031401Z-sim-box-squeeze-e7ed1520` | `configs/a04_sim_failure_relations_exploratory.json` |
| `~/humanoid-wt-simfull` | `outputs/A06/20261228T105935Z-sim-box-squeeze-7d7c4309` | `configs/a04_sim_failure_relations_fullbody_exploratory.json` |

- 정리하려면 먼저 고정 입력을 보관 폴더로 복사하고 SHA-256을 대조한 뒤 config 경로를 바꾼다. 별도 작업이며 보관 위치와 시점은 미정이다.
- 다른 worktree도 지우지 않는다.
