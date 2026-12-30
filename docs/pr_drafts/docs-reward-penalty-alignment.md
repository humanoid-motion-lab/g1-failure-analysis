# PR 초안: 리워드·패널티 정렬표와 PPO 원칙 점검 (docs/reward-penalty-alignment → main)

상태: 초안. PR은 아직 만들지 않았다. 아래 커밋·충돌 정보는 2026-12-30, origin/main bfc14d5 기준이다.

## 요약

- **보상·패널티 정렬표**(`docs/penalty/REWARD_PENALTY_ALIGNMENT.md`): 패널티 규정 v1, 팀원 2 리워드 기준(PR #11 머지본), 팀원 1 PoC를 한 표에 맞췄다. 충돌 목록 15건이 있다.
- **PPO 설계 원칙 점검**(`docs/penalty/PPO_REWARD_DESIGN_PROPOSAL.md`, 제안):
  - 원칙 1–7, 크기 비교, 진척 없음 패널티 정의안, 정책 관측 목표값, 커리큘럼을 다룬다.
  - 7절은 결과별 할인 합이다. 이 절의 표는 `reward_outcomes.py` 출력이라 다시 만들 수 있다.
- **생성 코드:** 회의 자료(`reward_meeting_brief.py`), 진행 현황 HTML(`reward_penalty_status.py`), 결과 할인 합 계산(`reward_outcomes.py`).
- 값은 하나도 확정하지 않았다. 리워드 값은 팀원 2가 결정한다. 이 브랜치는 팀원 2의 `reward_criteria`를 고치지 않는다.

## 주요 결과 (제안 문서 7절, draft4 시작값 기준)

- **원칙 7(가만히 있기가 가장 나쁨) 위반:** `no_attempt` −0.2가 19 s 끝에 한 번만 와서, 할인 값이 −0.00001 ~ −0.03이다(γ 0.99 ~ 0.998).
- **원칙 6(패널티 합 ≤ 1.3):** 사건 벌점만이면 지킨다. 정규화 w = 1e-4로 19 s에 넘어지면 1.385로 넘는다. 할인 없는 기준의 항별 w 상한은 지금 값에서 7.0e-5다.
- **"T_np초 진척 없음 → 종료" 안:** 예시 조합 A·B를 냈다(결정 아님). 어느 경우든 넘어짐 벌점은 1보다 작아야 한다.
- **원칙 1(성공 보상은 큼):** 19 s 성공이 시도 후 실패보다 0.05 이상 나으려면 γ ≥ 0.9968이어야 한다.

## run ID와 SHA-256

출력은 커밋하지 않았다.

| 산출물 | 폴더 | 비고 |
|---|---|---|
| 회의 자료 | outputs/A07/20261230T024539Z-reward-penalty-meeting-brief-623fee4e | |
| 진행 현황 (최신) | outputs/A07/20261230T084722Z-reward-penalty-status-d1043bf9 | HTML SHA-256 f8a17cbffa0e4bee336a8dfa3a8b118cd127e757da8477112187f506e20316ce, 검사 11개 PASS |
| 진행 현황 (이전) | fb029fae, ea7f6d2a, 0cf4befb | 각 폴더에 SUPERSEDED_BY.txt |

- **입력 (manifest.json에 SHA-256 기록):**
  - PR #11 상태(gh 조회 결과: MERGED, 머지 커밋 a8f7660)
  - 머지본 `reward_criteria` json·md
  - 패널티 규정 v1(docs/penalty-rules-v1 1d25da9)
  - 실측 재생 1단계 본 run 6f7e3e8b

## 바뀐 파일 (8개)

- `docs/penalty/REWARD_PENALTY_ALIGNMENT.md`
- `docs/penalty/PPO_REWARD_DESIGN_PROPOSAL.md`
- `src/g1_failure/graph/reward_meeting_brief.py`
- `src/g1_failure/graph/reward_penalty_status.py`
- `src/g1_failure/graph/reward_outcomes.py`
- 테스트 3개

## 한계

- 결과별 범위는 사건 한 번씩과 정규화 상한으로 계산한 경계다. 실제 정책 분포가 아니며 RL로 확인하지 않았다.
- 가장 이른 넘어짐을 1 s로 두었다. 더 이르게 넘어질 수 있으면 c_idle 하한이 커진다.
- 추종 보상은 팀원 1 PoC(30 Hz)를 50 Hz 19 s로 옮긴다는 가정이다.
- 현황 페이지의 S1–S4 표는 시뮬 결과다(실측 재생 1단계).

## 리뷰어(팀원 2)에게 확인을 부탁할 점

1. **원칙 6·7을 리워드 기준에 넣을지:** 넣는다면 원칙 6을 할인 없는 기준으로 잴지.
2. **넘어짐 벌점과 가만히 있기 종료 벌점의 재조정:** 예시 A·B 같은 방향인지, `no_attempt`를 진척 없음 종료로 대체할지.
3. **γ 후보 0.995:** 늦은 성공까지 원칙 1이 성립하려면 약 0.997 이상이 필요하다는 계산을 볼 것.
4. **진척 정의:** "최소 손–상자 거리를 ε 넘게 갱신할 때만"(ε 미정)에 동의하는지.
5. **정렬표 충돌 13번을 해결로 본 판단:** 사건 벌점 −0.05 ≤ 유도 보상 합 0.3, 넘어짐은 종료 처리.

## 병합 정보

- main 대비 7커밋 앞서 있다(이 초안 커밋 제외). main은 이 브랜치보다 앞선 커밋이 없다.
- `git merge-tree --write-tree origin/main origin/docs/reward-penalty-alignment`: 충돌 없음.
- 다른 두 브랜치와 같은 파일을 바꾸지 않는다.
- 생성 코드가 쓰는 `readable_figures`·`failure_relations`는 이미 main에 있다.
