# 이전 산출물 정정 기록

대상은 형제 저장소 `~/humanoid-motion-lab/g1-failure-analysis`(읽기 전용)의 이전 산출물이다. 원본 파일은 수정하지 않고, 이 문서를 정정의 기준으로 삼는다.
문헌 근거는 [literature_evidence.jsonl](../literature/literature_evidence.jsonl)의 `evidence_id`로 연결한다. 현재 모든 근거는 `SUMMARY_CHECKED`다. 보고서에 수치를 인용하려면 `SOURCE_CHECKED` 대조를 먼저 해야 한다.

공통 전제는 다음과 같다. Trash 실패 37건(81–117)은 조작자가 유도한 실패다. 따라서 문헌의 물리 요인(질량, 지연, 발열, 접촉, 리타게팅)은 이 실패의 원인이나 메커니즘이 될 수 없다.

## 정정 대응표

| ID | 문제 문장 (요지) | 위치 | 문제 | 수정안 | 근거 |
|---|---|---|---|---|---|
| C01 | 제목 "Unitree G1 Sim-to-Real 실패 원인 심층 분석"과 첫 문장 "실기에서 확인된 문제는 전역 위치 추정 오차, 단계 간 오차 누적, 열 제약이다" | `outputs/SIM2REAL/20261218T000332Z-e1ffa8b5/SIM2REAL_FAILURE_ROOT_CAUSE_REPORT.md` 제목, 1문단 | 목적에 맞춰 고른 21편의 사례를 G1 실패 원인 일반론처럼 씀. Trash 실패의 원인으로 읽힐 수 있음 | "선별 문헌 21편에서 각 연구 조건으로 보고된 G1 실기 문제 사례. Trash 유도 실패의 원인 분석이 아님" | — |
| C02 | 자체 가설 "접촉·동역학 차이 → 추종 변화 → 전신 보상 → 파지·지지 불안정 → 재파지" | 같은 보고서, "실패 요인과 몸의 반응" 절 | 조작자 유도 실패에는 적용되지 않는 인과 사슬 | "Trash 유도 실패에는 적용하지 않음. 자연 실패 데이터를 확보하면 검정할 가설" | — |
| C03 | SONIC 그림 2K–L을 "가장 구체적인 대응 후보"로 씀 | 같은 보고서, 마지막 절 | 동작 추종 벤치마크이고 조작은 다루지 않음. 실패한 1건도 특정되지 않음. 대응쌍(A) 요건에 맞지 않음 | "범위 밖. 제어기 성능 맥락(U1)으로만 사용" | LIT-001 |
| C04 | SONIC 123/124의 위치를 "3 Materials and Methods / Study Design and 2.4 Discussion"으로 기록 | `outputs/SIM2REAL/…/quantitative_results.csv`, evidence_id `sonic-real-completion` | 수치가 있는 위치가 "2.4 Discussion"으로 확인되지 않음 | "Fig. 2K–L 캡션, §2.1, §3.7" | LIT-001 |
| C05 | 사후 선택한 통계 결과 H01–H06을 "DIRECT_KINEMATIC"으로 분류하고 F07(접촉), F13(복구), F03(기계 구조), F05(지연)에 연결 | `outputs/A04/20261218T002825Z-ca73e62-track-c/paper_hypothesis_validation.csv` | 예: 무릎–허리 상관 변화(H04)를 ASAP의 발목 링크 요인과 연결. H06의 통계적 지연은 제어 지연이 아님 | 분류를 `EXPLORATORY_OBSERVATION (post-hoc)`으로 바꾸고 요인 연결 열을 지움. 문헌 연결은 U1–U3으로만 | LIT-014, LIT-016 |
| C06 | M6 "전역 위치 오차 → 목표 접근 오차", M7 "열/구동 제한 또는 통신 지연 → 추종 이상"을 "논문 근거 및 적용 가설"로 둠 | `outputs/A04/…-track-c/failure_mechanism_summary.csv` | 해당 채널이 없고 실패가 유도된 것이라 적용 대상이 아님 | "Trash 적용 불가 (전역 위치·온도·토크 없음, 실패는 조작자 유도)" | LIT-013 |
| C07 | Holosoma 부록 L을 "일정 시간을 넘긴 첫 파지는 실패"로 요약 | `outputs/SIM2REAL/…/SIM2REAL_FAILURE_ROOT_CAUSE_REPORT.md` Holosoma 문단 | **원문과 불일치** | "파지 시도마다 첫 reach부터 그리퍼가 닫힐 때까지 8 s를 넘으면 실패. 놓친 파지·미끄러짐 뒤 재파지는 물체가 머리 카메라에 보이면 허용" | LIT-011 |
| C08 | HALO 84%를 "Training-time" 조건의 값으로 기록 | `outputs/SIM2REAL/…/quantitative_results.csv`, paper `halo` | **원문과 불일치.** "training-time"은 청킹 조건화 방식의 이름이고, 84%는 held-out 시뮬 평가값 | "training-time 청킹 방식, held-out 100환경 × 10회 시뮬 평가 84% (inference-time 방식 66%)" | LIT-017 |
| C09 | Humanoid World 페달 통 과제 결과를 "0%"로 기록 | `outputs/SIM2REAL/…/SIM2REAL_FAILURE_ROOT_CAUSE_REPORT.md` 표 | 원문은 수치가 아니라 "모두 실패"라고 서술 | "모두 실패 (원문 서술)". 손은 Inspire이고 Dex3가 아님을 병기 | LIT-018 |

## SIM2REAL 후보 상태 변경

외부 연구진에게 데이터 요청 메일은 보내지 않기로 했다(2026-12-18 결정). 이전 판정은 다음처럼 바꾼다.

| 연구 | 이전 판정 | 새 판정 |
|---|---|---|
| SONIC Fig. 2K–L | REQUEST_FIRST | LITERATURE_ONLY_NO_REQUEST |
| Holosoma Table 3 | REQUEST_FIRST | LITERATURE_ONLY_NO_REQUEST |
| FALCON A.6 | REQUEST_FIRST | LITERATURE_ONLY_NO_REQUEST |
| ASAP Table V | REQUEST_FIRST | LITERATURE_ONLY_NO_REQUEST |
| MATCHA IV-H | REQUEST_FIRST | LITERATURE_ONLY_NO_REQUEST |
| RAPT velocity | EXCLUDED_NO_RUN_LINK | 유지 |
| Humanoid World Fig. 7 | EXCLUDED_AGGREGATE | 유지 |
| Humanoid World basket | EXCLUDED_SIM_ONLY | 유지 |
| Ankle tracking CSV | EXCLUDED_OUTCOME_UNKNOWN | 유지 |

- `LITERATURE_ONLY_NO_REQUEST`라는 이름은 manifest의 `access_status = EVIDENCE_ONLY`와 겹치지 않게 정했다.
- 이전 요청 메일 초안(`outputs/A01/20261218T000332Z-e1ffa8b5-deep/DATA_REQUEST_EMAIL_EN.md`)과 연락처 후보(`researcher_contact_candidates.csv`)는 **ARCHIVED** 상태다. 후속 작업에서 쓰지 않는다.
- 검증된 Sim-to-Real 대응쌍(A 분류)은 0건으로 유지한다.

## 문헌 근거 사용 규칙
- 넣을 수 있는 것: 채널 의미와 제어 분담(U1), 지표 정의의 출처(U2), 조건이 다른 참고치(U3, 등급·조건 차이·표본 수를 함께 표기), "문헌의 보고 경향과 일치/불일치" 서술.
- 넣으면 안 되는 것: 논문 요인을 Trash 실패의 원인이나 메커니즘으로 쓰는 것, 논문 수치를 우리 값과 합치거나 통계로 비교하는 것, 대응쌍으로 쓰는 것, 이 문서의 불일치 항목을 고치지 않고 인용하는 것.
- 보고서에서는 우리 관측, 문헌 근거, 해석을 열이나 문단으로 나눈다. 해석 칸에 "원인"이라는 단어를 쓰지 않는다.
