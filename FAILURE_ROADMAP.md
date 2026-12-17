# 팀원4 — 실패 분석 및 Gephi 확장 로드맵

## 원칙
하나의 분석은 하나의 Issue + 브랜치 + 재현 가능한 run으로 관리한다. 기본은 g1-failure-analysis 단일 레포이며 분석마다 독립 레포를 원한다면 아래 A01~A06 이름으로 분리할 수 있다. 공통 파서와 스키마를 복제하지 말고 버전 고정 의존성으로 재사용한다. Gephi는 시각화·탐색 도구이며 인과관계 증명 도구가 아니다.

| 단계 | 분석 레포 이름(분리 시) | 입력 → 결과 | 완료 기준 |
|---|---|---|---|
| A01 | g1-failure-catalog | 공개 자료 → failure_manifest.csv | 원본 접근·실측 여부·실패 근거 기록 |
| A02 | g1-failure-normalize | 원본 → episodes.parquet | 관절/단위/시간축 검증, 결측 표시 |
| A03 | g1-failure-baseline | 정상·실패 → diagnosis.csv | 구간별 오차·지연·균형 지표 및 보고서 |
| A04 | g1-joint-graph | 정규화 데이터 → GEXF/CSV | 그래프 검증 및 Gephi import |
| A05 | g1-graph-comparison | 정상·실패 그래프 → 차이표 | 동일 행동·조건 비교, 불확실성 기록 |
| A06 | g1-failure-integration | 분석 결과 → reward_candidates.csv | 근거·한계·후속 검증 조건 정리 |

## A01 — 기존 계획부터 시작
ASAP(https://agile.human2humanoid.com/), RAPT(https://arxiv.org/abs/2602.01515), SAGE(https://github.com/isaac-sim2real/sage), RoboColosseum(https://huggingface.co/docs/lerobot/en/robocolosseum), Unitree(https://www.unitree.com/data/)는 조사 후보이며 원본 실패 로그 접근은 미확인. 논문/영상만 있는 경우 evidence_only로 표시한다. 실제 실패, sim 실패, sim 성공→real 실패 쌍을 분리한다. 쌍은 동일 정책·명령/목표·작업·초기조건·로봇 구성의 대응 근거를 기록한다. 없는 항목은 unknown. 실제 실패 원본이 없으면 합성 데이터로 파이프라인만 검증하고 실측 분석은 BLOCKED.

## A02~A03 — Gephi 이전 필수 단계
관절 이름/순서, rad/deg, 시간 단위, 제어 주기, 로봇 URDF 버전, 센서 유효성을 확인한다. 원본 시간축을 보존하고 공통 시간축을 별도 생성한다. 정상/실패를 동일 행동 및 단계(접근/파지/운반 등)로 나누고 실패 시작 시점의 근거를 기록한다. 관절 추적 오차 e=q_actual-q_target, 속도, 토크, 몸통 기울기, 접촉·물체 상태(존재할 때만)를 계산한다. 실패 전후 구간 비교와 시계열 플롯을 먼저 만든다. 원인 미확인은 가설로 기록한다.

## A04 — Gephi로 넘어가는 조건과 방법
A03에서 정상·실패 비교 가능한 에피소드와 신호가 확보되거나, 합성 fixture로 분석 경로가 검증되면 시작한다(합성은 별도 결과). Python: numpy, pandas, scipy, networkx, matplotlib, pyarrow. Gephi는 Windows GUI로 설치하고 WSL 산출물을 열도록 한다. GPU 불필요. 설치 버전은 README에 기록.

그래프는 세 층을 분리한다. (1) URDF 기반 구조 그래프: 노드=관절, 엣지=운동학적 연결. (2) 기능 그래프: 노드=관절, 엣지=동일 구간의 오차/속도 신호 상관 또는 지연 상관. (3) 차이 그래프: 실패와 정상의 동일 엣지 통계 차이. 구조 연결과 통계 연결을 혼합하지 않는다. 상관은 움직임 자체나 공통 명령의 영향일 수 있으므로 추적 오차·행동 단계별 분석을 우선한다. 상수 신호와 결측은 제외하고 표본 수를 기록한다.

초기 탐색은 Pearson/Spearman, 지연 상관(방향은 시간 선행 가설만), 에피소드 단위 집계. 프레임을 독립 표본으로 취급하지 않는다. 임계값은 정상 데이터와 민감도 분석으로 결정한다. 동일 에피소드 내 시간 의존성, 행동 속도·하중·정책 차이를 고려한다. 가능하면 에피소드 단위 bootstrap과 다중 비교 보정. 데이터 부족 시 기술 통계만 보고한다.

### Gephi 파일 계약
nodes.csv: Id,Label,body_region,mean_abs_error,valid_episodes
edges.csv: Source,Target,Type,Weight,signed_corr,lag_ms,n_episodes,graph_kind,action_id,phase
Weight는 비음수(abs correlation 또는 abs delta); 부호는 별도 필드. 지연 방향은 별도 directed graph. GEXF도 NetworkX로 생성. 정상/실패/차이 그래프는 동일 노드 ID와 레이아웃을 유지한다.

### Gephi 실행
Data Laboratory → Import Spreadsheet에서 nodes, edges 순서로 import(또는 GEXF 열기). Overview에서 ForceAtlas2는 탐색용으로 사용하고 비교용은 정상 레이아웃 좌표를 고정한다. 노드 크기=오차 또는 weighted degree, 색=신체 영역/오차, 엣지 두께=관계 강도, 색=관계 증가/감소. Statistics에서 weighted degree, community, betweenness(가중치를 거리로 사용할 때 변환 필요)를 탐색한다. PNG/SVG 및 .gephi 저장, 설정과 입력 hash 기록. 중심성이 높은 관절을 원인으로 확정하지 않는다.

## A05 — 실패 원인 후보 도출
예: 실패 전 왼쪽 발목 추적 오차 증가 → 몸통 기울기 증가 → 오른쪽 무릎 보상 동작. 그래프 관계 변화와 원본 시계열을 함께 확인한다. 정상에서도 나타나는 관계인지, 다른 에피소드에서도 반복되는지 확인한다. 센서/접촉/제어 로그로 교차 검증하고 대안 가설을 기록한다. 실제 인과 검증은 통제된 시뮬 교란 또는 실물 실험이 필요하다. 실물 실험은 이번 범위 밖.

## A06 — 후속 학습 전달
reward_candidates.csv: candidate_id, action_id, failure_mode, signal, proposed_penalty, evidence_run, confidence, limitation, validation_needed. 예: 넘어짐/몸통 기울기, 관절 추적 오차, 접촉 실패. 상관계수를 그대로 reward로 쓰지 않는다. 가중치는 후속 시뮬 검증으로 결정. 실제 실패가 없으면 실측 기반이라고 주장하지 않는다.

## 분석별 공통 산출물
README, configs/run.yaml, reports/<run_id>/summary.md, metrics.csv, figures/, input_manifest.json, run.json(commit SHA, 환경, 명령, seed, 입력 hash), tests/. 대형 원본 및 .gephi 파일은 허용된 외부 저장소에 보관하고 경로와 hash만 기록한다.
