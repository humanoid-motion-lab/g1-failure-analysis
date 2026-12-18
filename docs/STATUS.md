# 진행 상황 (팀원 4: 실패 분석)

기준 시점: 2026-12-18. 경로의 `~`는 각자의 홈 디렉터리이며, `outputs/`는 git 무시 대상(로컬 run)이다.

## 완료한 단계
| 단계 | 내용 | 근거 |
|---|---|---|
| Phase 0 | 환경·공통 계약·합성 smoke | `reports/PHASE0_VALIDATION.md` |
| T1-0 | 원본에서 비관절 채널 추출, 데이터 사실 a–e | run `20261218T043558Z-t1-0-frame-channels-8c832c42` |
| 실패 유형 체계 v1 | 4축 유형 체계, 판정 시트 검증, 블라인드 클립 37개 | taxonomy SHA `52dcf7fc…`, 판정자 폴더 run `…-446e80db` |
| 문헌 근거 | literature-evidence 계약, 근거 19건(SUMMARY_CHECKED), 이전 산출물 정정 C01–C09 | `docs/literature/`, `docs/corrections/` |
| T1-1/T1-2 | 정상 envelope 보정 v1(FAIL)→v2→v3→v4, 고정, 확인 run 통과 | 아래 run ID |
| 실패 적용 코드 | 판정 결과를 입력으로 한 시도·에피소드·유형 표 계산(이 브랜치, 합성 테스트만) | `src/g1_failure/application/` |

## 고정된 config와 run
| 대상 | 값 |
|---|---|
| 원본 보관본 | `~/.local/share/humanoid-motion-lab/raw/353a0bf/` (SHA256SUMS, PROVENANCE.json) |
| frame_channels | `~/.local/share/humanoid-motion-lab/derived/A02/20261218T043558Z-t1-0-frame-channels-8c832c42/` |
| taxonomy v1 | `configs/taxonomy/failure_mode.json` SHA-256 `52dcf7fc7e3350e0922f198aaaf8831979e8be888b12d1ac7933f343fe347e48` |
| 최종 판정자 폴더 | `~/.local/share/humanoid-motion-lab/review/taxonomy-v1/20261218T053415Z-taxonomy-v1-clips-446e80db/` (37 클립, 611.3 s) |
| 정상 참조 분할 | `configs/reference_split.json` (확인 9 / 참조 72) |
| 보정 v3 / 고정 | run `20261218T072532Z-…-v3-06312a6e`, config `e2349b1c…`, v3-frozen `0cd66535…` |
| 보정 v4 / 고정 | run `20261218T073936Z-…-v4-b50632df`, config `34249a28…`, **v4-frozen `de920f6c8775ce1e99b7f6c066a9259208def3bb4b1c078c384889e7836f0eb5`** (A-nobase + B-nobase, B 판정 불가 0.3 s) |
| 확인 run | `20261218T074103Z-t1-1-envelope-confirmation-v4-e98b20ef` → PASS (부위별 중단 규칙 미발동) |
| 신호 일치도 config | `configs/taxonomy/signal_consistency.json` `ca51f97c…` — 브랜치 `docs/judging-reliability`(PR 미생성, main 미병합) |

## 병합된 PR
- main 대상: #1(온보딩), #2(CLAUDE.md 규칙), #6(T1-1 v1–v3, 리뷰 없이 병합 → #7에서 사후 검토 요청), #7(T1-1 v4), #8(taxonomy v1), #9(문헌 근거·PR 규칙), #10(병합 후 전체 검증 규칙)
- 기능 브랜치 대상(내용은 이후 main 대상 PR로 다시 들어감): #3, #4, #5

## 판정 진행 상태
- 37건 영상 판정: 판정자(팀원 4)가 진행 중. 판정 시트는 이 작업에서 열지 않았다.
- 두 번째 판정자 재판정은 하지 않는다. 대신 신호 일치도 점검과, 판정 완료 3일 이상 뒤 같은 8건 자기 재판정(`docs/taxonomy/BLINDING_NOTES.md`).

## 다음 할 일 (순서)
1. 37건 판정 완료 → `review-validate --require-complete --clip-map … --merged-out outputs/A01/20261218T053415Z-taxonomy-v1-clips-446e80db/merged_judgements.csv`
2. 신호 일치도 점검 실행(점검 코드는 아직 없음, config만 고정됨) → 불일치 목록 보고만
3. `python -m g1_failure failure-apply` (configs/failure_application.json, v4-frozen·taxonomy SHA 고정)
4. 판정 완료 3일 이상 뒤 자기 재판정 8건 → 축별 일치율·κ
5. 결과 보고서 작성, A05 비교(팀원 2 정상 그래프)와 연결

## 아직 정하지 않은 결정
- `docs/judging-reliability` PR 생성 여부와 신호 일치도 점검 코드의 구현 시점
- ~~기준 B 판정 불가 구간~~ → **결정됨(2026-12-18):** 실패 적용에서 판정 불가 0.3 s는 실제 평가 시작 기준(주 결과)으로 하고, 명목 시작(−1.0 s) 기준을 민감도로 함께 계산한다(`configs/failure_application.json` `unjudgeable_window`, SHA `5abb300b…`). v4 보정·확인 run의 코드는 명목 기준이었지만, 정상 참조 72건과 확인 9건 모두 평가가 늦게 시작된 경우가 0건이라 두 기준이 같았다. v4-frozen의 c는 바꾸지 않는다. 적용 결과 보고에는 late_eval_start 시도 수를 항상 넣는다.
- Holm 보정의 검정 묶음: 현재 기준(A/B) × 병합 수준별로 묶는다. 팀 합의 필요.
- L1 정상 기준: 정상 참조의 기준별 창 전체에서의 활동량 중앙값. 정의 검토 필요.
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
