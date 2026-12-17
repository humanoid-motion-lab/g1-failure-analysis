# 팀원 4 분석 등록부

기계 판독 상태는 [analyses/registry.toml](../analyses/registry.toml)에서 관리한다. 실제 분석은 이번 Phase 0에서 시작하지 않았다.

| ID | 담당 및 상태 | 실행 조건 및 입력 | 출력 및 완료 기준 | 분리 후보 |
|---|---|---|---|---|
| A01 | 팀원 4 / READY | A01 착수 지시. 로드맵의 공개 자료 및 원본 후보 | failure_manifest.csv, source_review.md, schema_probe.json. 원본 접근·실측 여부·실패 근거·쌍의 대응성을 기록. 원본이 없으면 실측 후속 분석 BLOCKED | g1-failure-catalog |
| A02 | 팀원 4 / NOT_STARTED | 접근 허가된 A01 원본, 스키마와 로봇 구성 | episodes.parquet·변환 이력. 관절·단위·시간축·결측 확인 | g1-failure-normalize |
| A03 | 팀원 4 / NOT_STARTED | A02 정상/실패 구간, 동일 행동·조건 및 사용 가능 신호 | diagnosis.csv·요약·플롯. 구간별 오차·지연·토크·균형과 실패 시점 근거를 기록 | g1-failure-baseline |
| A04 | 팀원 4 / NOT_STARTED | A03 승인, 공통 엔진·프로필 고정 | 실패 그래프 GEXF/CSV 및 그래프 메타데이터. 계약·관절 ID·Gephi import 검증. 팀원 2는 별도 정상 run을 인계 | g1-joint-graph |
| A05 | 팀원 2·4 / NOT_STARTED | 양측 승인 그래프 및 실측 코호트 적격성, 원본 시계열 | 비교표·가설·불확실성. 관계·중심성·관절 그룹·전후 창과 원본 시계열 검증, 공동 리뷰 | g1-graph-comparison |
| A06 | 팀원 4 / NOT_STARTED | 승인된 A03 진단·A05 비교 및 근거 run | reward_candidates.csv·요약. 후보별 신호·제안 penalty·근거·한계·후속 검증 조건 포함 | g1-failure-integration |

상태는 `NOT_STARTED`, `READY`, `IN_PROGRESS`, `BLOCKED`, `IN_REVIEW`, `COMPLETE`를 사용한다. 실제 진척 시 Issue, 브랜치·승인 commit, 선행 run, 블로커와 검토자를 상태 항목에 추가한다. A01 READY는 로컬 조사 착수 가능 상태다. 원격 Issue·PR은 원격 접근 및 승인 뒤 진행한다. A04에는 별도의 합성 smoke를 허용하되 실측·Gephi 완료 게이트는 유지한다.

분리할 때는 각 실행 단위가 버전 고정 파서·계약, 실행 명령·설정, 최소 검증 fixture 및 결과 규격으로 재현 가능해야 한다. A05 저장소는 팀원 2·4 공통 비교를 위해 Organization 설계에 포함됐으며 승인 전까지 로컬 원격 생성·분리 작업을 보류한다.
