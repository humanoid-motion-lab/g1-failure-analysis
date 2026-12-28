# A04 관절 관계 그래프 방법론 (팀원 2 전달용, 탐색 단계)

작성: 팀원 4, 2026-12-28. 상태: **공통 프로필 합의 전 탐색 결과**. 여기의 수치는 확인 결과가 아니며, 합의한 프로필로 다시 계산한다.
목적: 팀원 2의 정상 그래프(S04)와 팀원 4의 실패 그래프(A04)를 같은 방법으로 만들기 위해, 팀원 4가 쓴 방법과 결정이 필요한 항목을 정리한다.

## 1. 한눈에 보기

| 단계 | 팀원 4가 쓴 방법 | 공통 프로필 항목 |
|---|---|---|
| 노드 | 몸통 29관절, 5부위(왼다리 6, 오른다리 6, 허리 3, 왼팔 7, 오른팔 7). 손가락 14개 제외. 관절 순서는 `configs/t1_1_envelope_v4_frozen.json`의 `parts` | 로봇·관절 |
| 신호 | 추종 편차 e = `action.wbc` − `observation.state`(rad). 보조: 관절 위치 | 전처리 |
| 창 | 손 닫힘 상승 에지 기준 −1 ~ +3 s(4 s, 200프레임), pick 단계 안, 닫힘 해제 전까지. 100프레임 미만 창 제외 | 행동 구간 |
| 전처리 | 창마다 관절별 1차 다항 추세 제거, 평활 없음 | 전처리 |
| 엣지 | 창마다 Pearson r. 집단 그래프는 Fisher z 평균(창 동일 가중) | 관계 추정 |
| 가중치 | 그래프 특성은 \|r\|(부호 제거), 최단경로 길이는 1/\|r\|. 부호는 상관 분석과 내보내기에서 보존 | 연결 |
| 임계값 | 주 결과는 임계값 없는 가중 그래프. 민감도로 상위 10/15/20% 이진 그래프 | 연결 |
| 분석 단위 | 실측: 에피소드. 시뮬: run | 통계 |
| 통계 | 순열 검정 10000회, bootstrap 10000회, 95% CI, seed 20261228, Holm(표 하나가 한 묶음)과 BH | 통계 |

## 2. 데이터
- 실측: Trash Dex3 데이터 rev 353a0bf, 50 Hz.
  - 유도 실패 에피소드의 판정 구간(실패 첫 시도 18개, 첫 재파지 23개, 둘 다 있는 에피소드 17개).
  - 정상 참조 64개: 참조 분할 72개에서 자연 실패 후보 8개(6, 7, 24, 36, 53, 56, 73, 76)를 뺐다.
- 시뮬(합성): MuJoCo 상자 쥐기 360회(9개 섭동 계열 × 40회). 하체는 GR00T 정책, 팔은 스크립트 IK다.
  - 29관절 목표값·위치를 모두 기록하도록 다시 생성했다. 기존 시뮬과 라벨·사건·배열이 비트 단위로 같다.
  - 실측과 섞지 않는다. `SIM_FAILURE`/`SIM_SUCCESS`로 표기한다.
- 창 앵커: 실측은 손 명령 닫힘 상승 에지(debounce 5프레임, 가장 긴 닫힘), 시뮬은 스크립트 `squeeze` 단계 시작이다.

## 3. 상관 그래프
1. 창의 29관절 편차 행렬(프레임 × 관절)에서 관절별로 1차 추세를 제거한다.
2. 관절 쌍 406개의 Pearson r을 구한다(분산 0 관절은 NaN).
3. 집단 그래프는 r을 Fisher z로 바꿔 창 평균을 내고 다시 r로 되돌린다.
4. 부위 지표는 부위 5×5 행렬(15칸, 평균 \|r\|), 전체 연결 강도(평균 \|r\|), 고정 부위 분할 모듈성, 왼팔–몸통(허리+다리) 강도다.
- 계산 코드: g1-graph-core c9d55a8(`relations`, `metrics`, `stats`).

## 4. 그래프 특성 (이번에 추가)
가중치 W = \|r\|(대각 0), 길이 = 1/W. numpy로 직접 구현했고, 무작위 그래프에서 networkx 결과와 1e-15 안에서 같음을 확인했다.

| 수준 | 특성 | 정의 |
|---|---|---|
| 노드 | 강도 | Σ_j W_ij |
| 노드 | 매개 중심성 | Brandes, 길이 1/W, 동률 경로 분할, (n−1)(n−2)/2로 정규화 |
| 노드 | 참여 계수 | 1 − Σ_m (s_im/s_i)², m은 고정 5부위 |
| 노드 | 군집 계수 | Onnela 가중 군집(최대 가중치로 나눈 뒤 삼각형 기하평균) |
| 전체 | 평균 군집, 전역 효율 | 전역 효율 = 1/최단경로 길이의 평균 |
| 전체 | 탐지 모듈성 Q, 모듈 수 | Newman leading eigenvector 반복 분할(결정적, seed 불필요) |
| 전체 | 모듈–부위 일치 | 탐지 모듈과 고정 5부위의 adjusted Rand index |
| 전체 | 기준 그래프 거리 | 406쌍 Fisher z 차이의 RMS. 기준 = 실측 정상 참조 평균(자기 에피소드 제외), 시뮬 nominal 성공 평균 |
| 연결 묶음 | NBS | 쌍별 t가 임계값(주 3.0, 민감도 2.5·3.5)을 넘는 엣지의 연결 성분. 크기(엣지 수)를 순열 최대 성분 분포와 비교(FWER) |

## 5. 비교 설계
- 실측 주 비교: 같은 에피소드의 실패 첫 시도 대 첫 재파지(부호 뒤집기 순열). 세션 차이가 없다.
- 실측 보조 비교: 각각 대 정상 참조(라벨 순열). 세션 차이가 섞인다.
- 시뮬 주 비교: 같은 섭동 계열 안의 실패 대 성공(계열 안에서 라벨 순열, 가중치 n_s·n_f/(n_s+n_f)).
  - 쓴 계열: box_pos_error, carry_walk, low_friction, one_hand_offset, push. 각 계열에 실패·성공이 3개 이상 있어야 한다.
- 시뮬 보조 비교: 실패 라벨별 대 nominal 성공. 섭동 조건 차이가 섞인다.
- 다중 비교: 대비마다 전체 특성 6개를 한 묶음으로, 노드 특성마다 29관절을 한 묶음으로 Holm을 하고 BH를 함께 적는다. 노드 특성은 대비마다 116개다.

## 6. 민감도 (CLAUDE.md 5종)

| 민감도 | 방법 |
|---|---|
| 구간 길이 통제 | 창 앞 2 s만 사용. 창 길이와 강도의 Spearman 점검 |
| 추세 제거 전후 | 0차·2차 추세 제거 |
| 창 위치 | ±0.5 s 이동. 실측은 pick 시작 기준 창(A), 시뮬은 들기 단계 창 |
| 정상 참조 변경 | 정상 참조를 둘로 나눈 각 절반(seed 고정), 자연 실패 후보 포함. 시뮬은 성공 전체 |
| 단위 하나씩 제외 | 실측 에피소드, 시뮬 섭동 계열 |
| 추가 | 상위 10/15/20% 이진 그래프, 위치 그래프, NBS 임계값 2.5·3.5 |

## 7. 실행 기록과 재현

| 분석 | run(`outputs/A04/`) | commit |
|---|---|---|
| 실측 상관 그래프 | `20261228T093839Z-a04-failure-relations-exploratory-bc4f6ea6` | 37abce4 |
| 시뮬 팔 14관절 | `20261228T102713Z-a04-sim-failure-relations-exploratory-7e8d6d80` | d171f53 |
| 시뮬 29관절 | `20261228T112513Z-a04-sim-failure-relations-fullbody-exploratory-4f47fb38` | 4f01ed1 |
| 그래프 특성 v1, 실측 | `20261228T114549Z-a04-graph-features-exploratory-real-8cb7b219` | 01b8b1f |
| 그래프 특성 v1, 시뮬 | `20261228T114614Z-a04-graph-features-exploratory-sim-30c8a9db` | 01b8b1f |
| 그래프 특성 v2(민감도 확장), 실측 | `20261228T115406Z-a04-graph-features-exploratory-v2-real-cb9edb22` | 174596e |
| 그래프 특성 v2(민감도 확장), 시뮬 | `20261228T115437Z-a04-graph-features-exploratory-v2-sim-9e7ffa14` | 174596e |

```bash
uv run --locked python -m g1_failure failure-relations --output-root <outputs>
uv run --locked python -m g1_failure sim-failure-relations --config configs/a04_sim_failure_relations_fullbody_exploratory.json --output-root <outputs>
uv run --locked python -m g1_failure graph-features --dataset real --config configs/a04_graph_features_exploratory_v2.json --output-root <outputs>
uv run --locked python -m g1_failure graph-features --dataset sim --config configs/a04_graph_features_exploratory_v2.json --output-root <outputs>
```

- 시뮬 생성은 `uv run --locked --group sim python -m g1_failure sim-generate`로 한다(브랜치 `feat/sim-full-body-log`). `--group sim`이 없으면 모든 run이 오류로 끝난다.
- 그래프 특성 run은 같은 입력에서 수치 파일이 바이트 단위로 같게 다시 나온다(확인함).

## 8. Gephi 시각화
각 그래프 특성 run 폴더에 두 종류의 파일이 있다.

| 폴더 | 내용 | 용도 |
|---|---|---|
| `gephi/<그래프>/` | `nodes.csv`, `edges.csv`, `graph.gexf`, `graph.json`. 공통 계약(`docs/JOINT_GRAPH_CONTRACT.md`) 형식, `graph.export`로 검증 | 팀 공통 비교용 |
| `gexf/<그래프>.gexf` | 노드 특성(강도·매개·참여·군집·탐지 모듈), 부위 색, 원형 고정 좌표. 차이 그래프는 엣지 t, Fisher z 차이, NBS 성분 번호 | 탐색용 |

- 그래프 목록:
  - 실측: `real_normal`, `real_failure_first`, `real_regrasp_first`, 차이 `real_failure_first_minus_regrasp_first`
  - 시뮬: `sim_success`, `sim_failure`, 차이 `sim_failure_minus_success`
- 공통 계약 파일의 값:
  - `Weight`: \|r\| 또는 \|차이\|
  - `signed_corr`: r
  - `signed_delta`: 주 비교의 Fisher z 차이(실측은 짝지은 차이, 시뮬은 계열 안 차이)
  - `profile_sha256`: 프로필 승인 전이라 null
  - `mean_abs_error`: 아직 비움

Gephi에서 여는 순서(`docs/GEPHI_WORKFLOW.md`를 따른다):
1. File > Open에서 `.gexf`를 연다. 무방향, 노드 29, 엣지 406인지 확인한다.
2. Layout: `gexf/` 파일은 부위별 원형 좌표가 들어 있어 레이아웃 없이 비교할 수 있다. ForceAtlas2는 탐색용으로만 쓰고, 쓸 경우 Gephi 버전과 설정을 기록한다.
3. Appearance:
   - 노드 색: Partition `region`(또는 `body_region`)이나 `module`
   - 노드 크기: Ranking `betweenness`나 `strength`
   - 엣지 색: `sign`
   - 엣지 두께: `Weight`
4. Filters: Edge Weight 범위(예: \|r\| ≥ 0.3)를 걸고, 차이 그래프는 `nbs_component` ≥ 0만 남긴다.
5. Preview에서 PNG/SVG로 내보낸다. `.gephi` 파일과 함께 run 폴더 밖 승인 경로에 두고 해시를 기록한다.
- 이 환경에는 Gephi가 설치돼 있지 않아, 파일 생성과 형식 검사(XML 파싱, networkx 읽기, 계약 스키마)까지만 했다. Gephi 버전은 연 사람이 기록한다.

## 9. 탐색 결과 요약 (합의 전, 인용 금지)
최종 run은 v2 config(`configs/a04_graph_features_exploratory_v2.json`)로 돌렸다.
- 실측: `20261228T115406Z-a04-graph-features-exploratory-v2-real-cb9edb22`
- 시뮬: `20261228T115437Z-a04-graph-features-exploratory-v2-sim-9e7ffa14`
- v2는 v1과 정의가 같고, v1에서 빠졌던 NBS·노드 지표 민감도를 더했다. 독립 통계 검토의 지적을 반영해 v1 결과를 본 뒤 추가한 것이다.
- 주 결과 파일은 v1과 바이트 단위로 같다.

**실측: 실패 첫 시도 대 첫 재파지, 17 에피소드**
- 전체 지표 6개와 노드 지표 116개(지표별 29관절 Holm, BH 병기) 중 보정 뒤 남은 것은 없다.
- 평균 군집 계수는 실패에서 조금 낮았다(−0.023, p 0.059). 추세를 제거하지 않으면 Holm p 0.031이 되고, 나머지 민감도에서는 기준을 넘지 못한다.
- NBS(406쌍, 임계값 3개 탐색):
  - |t| > 3.0인 쌍은 19개로, 우연 기대(약 3개)보다 많았다. 최대 성분은 17개 엣지이고 FWER p ≤ 1/5001이다.
  - 창 길이·추세 차수·창 이동과 에피소드 하나씩 제외 17가지에서 모두 p ≤ 0.012로 유지됐다.
  - 해석 범위: 실패와 재파지 사이에 쌍별 상관 차이가 어딘가에 있다는 전체(omnibus) 근거일 뿐이다.
    - 개별 쌍이나 성분 모양은 해석하지 않는다.
    - 성분 안 엣지의 부호가 섞여 있다(+9/−8).
    - 실패는 항상 재파지보다 먼저 오고, 창에 미끄러짐 동작이 들어갈 수 있다.
- 집단 그래프의 탐지 모듈은 2–3개이고, 해부 부위와의 일치도는 낮다(ARI 0.07–0.20).

**시뮬(합성): 같은 섭동 계열 안 실패 대 성공, 200 run**
- 노드 지표 8개가 지표별 Holm을 통과했다(허리 pitch 강도·참여·군집 감소, 손목 yaw 매개 중심성 증가, 오른팔꿈치·오른손목 pitch 참여 감소 등).
  - 민감도 14가지에서 Holm 유지는 3–8개에 그쳤다.
  - 한 손 위치 오차(`one_hand_offset`) 계열을 빼면 모두 사라졌다. 이 결과는 그 계열에 기댄 것이다.
- NBS: 15개 엣지, p 0.022. `one_hand_offset` 계열을 빼면 p 0.085로 사라진다.
- 시뮬 라벨이 섭동 크기와 겹칠 수 있고 팔 궤적은 스크립트다. 실측 해석에 쓰지 않는다.

**비교 수:** 대비마다 전체 6개와 노드 116개, NBS 임계값 3개다. 민감도 행 수는 run 폴더의 `sensitivity_*.csv`를 본다. 원인은 미확정이다.

## 10. 팀원 2와 맞춰야 할 것
1. 정상 집단: 정상 64(8건 모두 제외) 또는 69(6·7·36만 제외).
2. 주 창: 닫힘 기준 창(B)과 pick 시작 창(A) 중 무엇을 주 창으로 할지.
3. 기준선: 추종 편차에서 정상 참조 중앙값(같은 관절·단계·stream_mode)을 뺄지.
4. 가중치와 부호: 그래프 특성에 \|r\|을 쓸지, 양·음을 나눈 그래프를 따로 볼지.
5. 임계값(`edge_threshold`): 임계값 없는 가중 그래프를 주로 할지, 상위 비율로 자를지, 비율은 얼마로 할지.
6. 중심성(`centrality`)과 커뮤니티: 강도·매개·참여·군집 중 주 지표, 거리 변환(1/w 또는 −log w), 커뮤니티 방법(leading eigenvector는 결정적, Louvain은 seed 필요).
7. NBS: 주 임계값과 순열 수. 실측 단위가 적어(17) 임계값 민감도가 크다.
8. 통계 블록(bootstrap·순열 횟수, 신뢰수준, seed)을 프로필에 둘지, 분석별 config에 둘지.
9. 출력: 공통 계약 형식(Nodes/Edges CSV, GEXF, graph.json)에 노드 특성 열을 더할지. `mean_abs_error`를 채울 기준.
10. 엔진: g1-graph-core에 경로·군집·커뮤니티·NBS를 넣을지. 지금은 팀원 4 저장소의 numpy 구현이다.
