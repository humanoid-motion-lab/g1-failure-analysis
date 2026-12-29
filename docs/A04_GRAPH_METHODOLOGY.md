# A04 관절 관계 그래프 방법론 (팀원 2 전달용, 탐색 단계)

작성: 팀원 4, 2026-12-28. 갱신: 2026-12-29(그림, 구간 유사도, 실패 유형별 그래프, 팀원 2 요청, 12절 실행 안내 추가, 정상 64·주 창 B 합의와 32번 민감도). 상태: **공통 프로필 합의 전 탐색 결과**. 여기의 수치는 확인 결과가 아니며, 합의한 프로필로 다시 계산한다.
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
  - 정상 참조 64개: 참조 분할 72개에서 자연 실패 후보 8개(6, 7, 24, 36, 53, 56, 73, 76)를 뺐다. 자연 실패 후보 8개 = 실패 7개(6, 7, 24, 36, 53, 73, 76. PR #5, 12-21 다시 잡기 전수 검수 이후 놓침도 C3 실패로 봄) + 회복 시연 1개(56).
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
| 구간 유사도, 실측 | `20261229T002428Z-a04-window-similarity-exploratory-real-45138fdf` | 75ac641 |
| 구간 유사도, 시뮬 | `20261229T002447Z-a04-window-similarity-exploratory-sim-0895ba89` | 75ac641 |
| 실패 유형별 그래프, 실측 | `20261229T004307Z-a04-failure-type-graphs-exploratory-real-043b99e7` | fb2ef07 |
| 실패 유형별 그래프, 시뮬 | `20261229T004337Z-a04-failure-type-graphs-exploratory-sim-f5557158` | fb2ef07 |

```bash
uv run --locked python -m g1_failure failure-relations --output-root <outputs>
uv run --locked python -m g1_failure sim-failure-relations --config configs/a04_sim_failure_relations_fullbody_exploratory.json --output-root <outputs>
uv run --locked python -m g1_failure graph-features --dataset real --config configs/a04_graph_features_exploratory_v2.json --output-root <outputs>
uv run --locked python -m g1_failure graph-features --dataset sim --config configs/a04_graph_features_exploratory_v2.json --output-root <outputs>
uv run --locked python -m g1_failure window-similarity --dataset real --output-root <outputs>
uv run --locked python -m g1_failure window-similarity --dataset sim --output-root <outputs>
uv run --locked python -m g1_failure failure-type-graphs --dataset real --output-root <outputs>
uv run --locked python -m g1_failure failure-type-graphs --dataset sim --output-root <outputs>
```
- 구간 유사도 config: `configs/a04_window_similarity_exploratory.json`. 실패 유형별 config: `configs/a04_failure_type_graphs_exploratory.json`. 둘 다 실행 전에 고정했고 SHA-256이 run.json에 있다.
- 실패 유형별 run은 그림 배치만 고친 뒤 다시 돌린 것이다. 첫 run(`…-real-4f9fdabd`, `…-sim-3471bf06`, commit 2d56f8a)과 수치 파일이 바이트 단위로 같다.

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
- Gephi 데스크톱은 쓰지 않았다. 그림은 두 가지로 만들었다(2026-12-29).
  - matplotlib: `python -m g1_failure.graph.graph_feature_viz <그래프 특성 run 폴더> <real|sim>`이 GEXF의 좌표·색을 그대로 써서 run 폴더 안 새 `viz/`에 그린다.
  - Gephi Toolkit 0.11.4(공식 GitHub 릴리스 jar, SHA-256 `2a2f8226…5afa`, 저장소 밖에 둠), OpenJDK 21:
    `java -cp <jar> scripts/gephi/GephiPreviewExport.java <run_dir> <jar> [출력 폴더] [형식]`.
    run 폴더 안 새 `viz_gephi/`에 SVG·PDF·PNG를 쓰고, jar 해시·Java 버전·설정을 `manifest.json`에 남긴다.
- 읽기 쉬운 그림(2026-12-29 추가): `python -m g1_failure.graph.readable_figures <run 폴더> …`가 이미 있는 run 파일로 다시 그려 run 폴더 안 새 `viz_readable/`에 쓴다. 새 통계는 계산하지 않는다.
  - 관절 그래프는 406쌍 중 가장 강한 25쌍만 그리고, 차이 그래프는 차이 점수 \|t\| > 3인 쌍만 따로 그린다. 관절 이름과 지표 이름은 쉬운 한국어로 바꿨다(예: `global_efficiency` → 전체 연결 효율, `left_hip_pitch` → 왼 엉덩이·앞뒤).
  - 대리 신호 검정은 지표마다 실제 값(점)과 비교 범위(평균 ± 2SD 막대)를 그리고 판정을 말로 적는다. 실패 대 다시 잡기 비교와 실패 유형 비교는 "차이 있음/없음" 표로 그린다.
  - 구간 유사도 지도는 같은 고전 MDS 좌표를 쓰고, 가장 닮은 구간 2개와만 잇고 번호 라벨은 뺐다.
  - 범례 수정판(`--out viz_readable_v2`): 빨강은 "두 관절의 추종 오차가 같은 방향으로 함께 변함", 파랑은 반대 방향이다. 관절 그림마다 "추종 오차(목표 자세 − 실제 자세)끼리의 상관이며, 관절 움직임 자체의 상관이 아님"과 "406쌍 중 가장 강한 25쌍만 표시. 패널마다 고른 쌍이 다르므로 선의 유무를 패널끼리 비교하지 않음"을 적었다. 첫 `viz_readable/`은 덮어쓰지 않고 남겨 두었다.
  - PNG는 화면이 있어야 나온다. `-Djava.awt.headless=true`로는 SVG·PDF만 나온다.
- 엣지 색은 r(집단 그래프) 또는 t(차이 그래프)의 부호다. 차이 그래프의 빨강은 "실패에서 Fisher z가 더 큼"이며, \|r\|이 커졌다는 뜻이 아니다(실측 19쌍 중 11쌍만 일치).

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

### 9-2. 구간 유사도 그래프 (2026-12-29 추가)
- 질문: 관절 하나하나가 아니라 행동 구간(창) 전체끼리 관절 관계가 얼마나 닮았는가.
- 방법: 창 하나의 406쌍 Fisher z 벡터를 만들고, 두 창의 유사도 = 두 벡터의 Pearson r로 정의한다. 그림은 k-NN(k=5) 그래프와 고전 MDS 좌표다(결정적).
- 주 검정(실측):
  - P1: 같은 상태(실패끼리, 재파지끼리)가 다른 상태보다 더 닮는가. 에피소드 안에서 상태를 바꾸는 순열을 썼다.
  - P2: 같은 에피소드의 두 창이 다른 에피소드보다 더 닮는가.
- 주 검정(시뮬): P1은 계열 안 라벨 순열, P2는 계열 신호(같은 계열끼리 더 닮는가)다.

| 데이터 | P1 같은 상태 | P2 |
|---|---|---|
| 실측 | +0.046, Holm p 0.0002. 모든 민감도에서 유지, 에피소드 하나씩 제외 시 +0.039 ~ +0.053 | 같은 에피소드 +0.010, Holm p 0.53 |
| 시뮬(합성) | +0.002, Holm p 0.62. 추세 0차(p 0.016)와 들기 창(p 0.003)에서만 작음, 계열 하나씩 제외 시 모두 n.s. | 같은 계열 +0.111, Holm p 0.0002, 유지 |

- 실측 평균 유사도: 실패끼리 0.186, 재파지끼리 0.234, 실패–재파지(다른 에피소드) 0.165, 같은 에피소드 실패–재파지 0.174, 정상끼리 약 0.31.
- 실측은 창 길이와 평균 유사도의 상관이 ρ 0.35다. 실패 창이 짧은 편이라 길이가 일부 섞일 수 있다(구간 길이 통제 민감도로는 유지).
- 실측 해석 범위: 실패 상태와 재파지 상태가 구간 단위로 구분된다는 관측이다. 실패가 항상 재파지보다 먼저 오므로 순서 효과와 분리되지 않는다. 원인은 미확정이다.

### 9-3. 실패 유형별 그래프 (2026-12-29 추가)
두 번째 판정자 재판정은 취소됨(PR #12). 유형은 판정자 1인 판정 기준

- 유형 정의(실행 전 config 고정):
  - 실측: 첫 실패 시도의 영상 판정 manner(taxonomy v1). NO_REACH 10개와 CONTACT(EMPTY_CLOSE·SLIP_OR_DROP·INDUCED_RELEASE를 묶음) 7개 짝이다. 하위 유형은 짝이 2–3개라 기술 통계만 냈다.
  - 시뮬: 실패 라벨 7개. 유형이 섭동 계열과 묶여 있어 같은 계열 안 비교만 주 결과로 본다. NO_CONTACT는 같은 계열에 성공이 없어 보조 비교만 했다.
- 비교와 결과:

| 비교 | 결과 |
|---|---|
| 실측 R1/R2: 유형별 실패 대 재파지, 유형 간 차이(전체 지표 6개) | Holm 통과 없음. 가장 작은 p는 CONTACT 모듈성 +0.014(p 0.043, Holm 0.26) |
| 실측 R3: 같은 유형의 실패 창끼리 더 닮는가 | +0.017, p 0.17. 대조(재파지 창) −0.021, p 0.22. 창 +0.5 s 이동에서만 p 0.046 |
| 실측 보조: 유형별 실패 대 정상 | NO_REACH 기준 그래프 거리 +0.075, Holm 0.001(정상 절반 둘 다 유지). CONTACT는 Holm 0.050. 세션 차이가 섞인다 |
| 시뮬 S1: 유형별 실패 대 성공(계열 안, 6유형) | Holm 통과 없음 |
| 시뮬 S2: 같은 유형끼리 더 닮는가(계열 안, 162 run, 6계열) | +0.049, p ≤ 1/10001. 민감도와 계열 제외에서 유지. **창 앞 2 s만 쓰면 p 0.57로 사라진다** |
| 시뮬 보조: 유형별 대 nominal 성공 | 13개 지표가 Holm 통과. 섭동 조건 차이가 섞인다 |
| 실측–시뮬 대응: 실측 집단 그래프 대 시뮬 라벨 집단 그래프(Spearman, Mantel 노드 순열, BH) | 실측 실패·재파지는 시뮬 모든 라벨과 +0.11 ~ +0.20(q < 0.05). 유형끼리 맞는 짝은 없다. 실측 정상은 +0.04 ~ +0.09(n.s.) |

- 시뮬 S2는 쥔 뒤 1 s 이후(들기 단계)에서만 나타난다. 시뮬 유형은 그 단계의 사건(미끄러짐, 떨어뜨림 등)으로 정해지므로, 같은 사건이 두 번 측정된 것일 수 있다.
- 비교 수:
  - 실측: 주 18, 유형 구조 2, 보조 12, 민감도 행 124, 하나씩 제외 행 12.
  - 시뮬: 주 36, 유형 구조 1, 보조 42, 민감도 행 469, 대응 32칸.
- 원인은 미확정이다.

## 10. 팀원 2와 맞춰야 할 것
1. 정상 집단: 합의됨(2026-12-29, 팀원 2·4): 정상 64(자연 실패 후보 8건 모두 제외).
   - 자연 실패 후보 8개 = 실패 7개(6, 7, 24, 36, 53, 73, 76. PR #5, 12-21 다시 잡기 전수 검수 이후 놓침도 C3 실패로 봄) + 회복 시연 1개(56).
   - 69는 예전 판정 기준(C3 실패 6, 7, 36만 제외)이다. 지금 기준으로는 실패 4개와 회복 시연 1개가 섞여 채택하지 않음.
   - 32번 제외 63개(민감도): 32번 창 B(7.54–11.54초, 손 닫힘 8.54초 기준)가 판정자 재검수(2026-12-28) 라벨(1.42–11.98초 왼손 잡초뽑기) 안에 들어가, 창 B의 대상 물체가 불확실하다. 손은 8.54초에 닫혀 24.68초까지 유지된다. 봉투가 아니라고 단정하지 않으며, 주 집단은 합의대로 64로 둔다.
2. 주 창: 합의됨(2026-12-29, 팀원 2·4): 주 창 B, A는 민감도.
   - 창 B 길이는 64개 중 55개가 200프레임(4.0초)이고, 9개는 기준점 +3초가 pick 단계 끝을 넘어 그 경계에서 잘려 더 짧다. 전체 범위는 168~200프레임(3.36~4.0초)이다. 창 길이는 `windows.csv`의 `n_frames`에 창별로 기록하고, 비교·상호작용 분석에서 공변량으로 본다.
3. 기준선: 추종 편차에서 정상 참조 중앙값(같은 관절·단계·stream_mode)을 뺄지.
4. 가중치와 부호: 그래프 특성에 \|r\|을 쓸지, 양·음을 나눈 그래프를 따로 볼지.
5. 임계값(`edge_threshold`): 임계값 없는 가중 그래프를 주로 할지, 상위 비율로 자를지, 비율은 얼마로 할지.
6. 중심성(`centrality`)과 커뮤니티: 강도·매개·참여·군집 중 주 지표, 거리 변환(1/w 또는 −log w), 커뮤니티 방법(leading eigenvector는 결정적, Louvain은 seed 필요).
7. NBS: 주 임계값과 순열 수. 실측 단위가 적어(17) 임계값 민감도가 크다.
8. 통계 블록(bootstrap·순열 횟수, 신뢰수준, seed)을 프로필에 둘지, 분석별 config에 둘지.
9. 출력: 공통 계약 형식(Nodes/Edges CSV, GEXF, graph.json)에 노드 특성 열을 더할지. `mean_abs_error`를 채울 기준.

### 10-1. 해석 한계 (정상 집단)
- 정상 64개 대부분은 표본 검수와 다시 잡기 전수 검수로 정상으로 인정한 것으로, 에피소드마다 영상을 본 것은 아니다.
- 32번처럼 창 B의 대상 물체가 불확실한 창이 있을 수 있다. 32번은 63개 민감도로 따로 확인한다(10절 1번).
- 창 길이가 창마다 다르다(168~200프레임). 창 길이를 공변량으로 본다(10절 2번).
10. 엔진: g1-graph-core에 경로·군집·커뮤니티·NBS를 넣을지. 지금은 팀원 4 저장소의 numpy 구현이다.

## 11. 팀원 2에게 요청: 성공 행동 분석과 상호작용 분석 준비 (2026-12-29)
다음 단계 계획은 다음과 같다.
1. 팀원 2가 성공(정상 파지) 행동의 관절 관계 그래프를 분석한다(S04).
2. 팀원 4가 그 결과와 실패 결과 사이에 상호작용이 있는지 본다.
3. 그래프로 관계를 해석해도 되는지 함께 판단한다.

아래 값은 제안이다. 공통 프로필의 DRAFT 값은 합의 전에 채우지 않는다.

### 11-1. 성공 행동 분석에서 받고 싶은 산출물
12절대로 `success-graphs` 명령을 돌리면 아래 형식으로 나온다. 상호작용 분석은 창 단위로 맞대야 해서 집단 그래프만으로는 부족하다.

| 산출물 | 내용 | 파일(12절 d) |
|---|---|---|
| 창 목록 | 창 ID, 에피소드 ID, 시작·끝 프레임, 앵커 정의, 단계, stream_mode, 창 길이 | `windows.csv` |
| 창별 엣지 | 창마다 406쌍 r과 Fisher z. 관절 순서는 `configs/t1_1_envelope_v4_frozen.json`의 `parts`(29관절) | `window_edges.csv` |
| 집단 그래프 | 공통 계약 형식(`docs/JOINT_GRAPH_CONTRACT.md`: Nodes/Edges CSV, GEXF, graph.json) | `gephi/<그래프 ID>/` |
| 그래프 특성 | 이 문서 4절 정의의 창별 값과 집단 그래프 값 | `window_features.csv`, `group_graph_features.csv` |
| 실행 기록 | run.json(config SHA-256, commit, 입력 해시) | `run.json` |

- 정상 집단은 64로 합의했다(10절 1번, 2026-12-29). 실패 쪽 기준 그래프와 같다.
- 파일 자체는 저장소에 올리지 않는다(`outputs/`는 git 제외). 경로와 SHA-256으로 알려 준다.

### 11-2. 상호작용 분석 계획 (팀원 4, 실행 전 config 고정)
| 질문 | 비교 | 단위·검정 |
|---|---|---|
| Q1. 실패에서 바뀌는 관계가 성공 그래프의 강한 관계인가 | 성공 집단 그래프 \|r\|(406쌍) 대 실패−재파지 짝 차이 dz. 유형(NO_REACH/CONTACT)별로 다른가 | Spearman, Mantel 노드 순열. 유형 차이는 에피소드 라벨 순열 |
| Q2. 재파지가 성공 쪽으로 돌아가는가, 유형마다 다른가 | 창마다 성공 기준 그래프와의 유사도(9-2 정의). 상태(실패/재파지) × 유형 상호작용 | 에피소드 안 짝 차이, 유형 간 라벨 순열 |
| Q3. 성공 구조의 어떤 부분(부위·모듈)에서 차이가 모이는가 | 성공 그래프의 탐지 모듈·부위별로 Q1의 dz를 묶음 | 모듈 라벨 순열. 모듈 수만큼 Holm |
| 시뮬 대조 | 같은 질문을 시뮬 성공·실패 유형으로(계열 안). 실측과 섞지 않는다 | run, 계열 안 순열 |

- 실측 짝이 NO_REACH 10, CONTACT 7이라 상호작용 검정력은 낮다. 차이가 없을 때 "없다"고 말할 수 없다는 점을 미리 적어 둔다.
- 5종 민감도(6절)와 비교 수를 함께 보고한다. 원인은 미확정으로 둔다.

### 11-3. 그래프 관계로 해석해도 되는지 판단할 기준 (제안)
아래를 통과하지 못한 그래프 지표는 "기술적 요약"으로만 쓰고, 관절 사이 관계로 해석하지 않는다.
1. **재현성:** 성공 그래프를 에피소드 기준 반으로 나눈 두 그래프의 406쌍 Spearman과, 에피소드 하나씩 제외한 변동. 모듈은 반분 간 ARI로 본다.
2. **무작위 대조:** 같은 관절 신호의 위상 무작위화(또는 창 안 시간 이동) 대리 신호로 만든 그래프와 차이가 나는가. 강도 보존 재배선 그래프와 군집·효율·모듈성이 다른가.
3. **엣지 수준보다 나은가:** 전체·노드 지표의 차이가 엣지 평균 \|r\| 하나로 설명되는가(평균 \|r\|을 통제해도 남는가).
4. **창 길이와 순서:** 창 길이 통제, 실패가 재파지보다 먼저 오는 순서 효과를 분리할 수 있는가.
5. **제어기 구조:** 다리 목표가 조작자 SMPL 자세를 따르는 POSE 모드에서는(CLAUDE.md 연구 맥락), 관절 사이 상관이 제어기 입력 공변을 반영할 수 있다. 관계 해석은 "관측된 공변"까지로 한다.
- 지금까지 실패 쪽에서 확인된 것은 1번 일부(에피소드 하나씩 제외)와 4번 일부(창 길이 민감도)다. 2·3번은 아직 하지 않았다.

## 12. 팀원 2 실행 안내
이 절은 처음 보시는 분도 순서대로 따라 하실 수 있도록 썼습니다. 막히는 곳이 있으면 언제든 팀원 4에게 물어봐 주세요.

### a) 이 작업의 목적
성공(정상 파지) 그래프와 실패 그래프를 맞대어 보려면, 두 그래프를 같은 신호·같은 창·같은 계산으로 만들어야 합니다. 방법이 조금만 달라도 두 그래프의 차이가 행동의 차이인지 방법의 차이인지 구분할 수 없게 됩니다.
그래서 실패 쪽(A04)에서 쓴 방법을 그대로 쓰는 `success-graphs` 명령을 준비했습니다. 이 명령은 정상 참조 에피소드의 파지 창만 읽고, 실패 판정 자료는 읽지 않습니다. 신호, 창, 추세 차수, 상관 계산, 그래프 지표 정의는 실패 쪽 config(`configs/a04_failure_relations_exploratory.json`, `configs/a04_graph_features_exploratory_v2.json`)에서 그대로 가져오고 새로 정하지 않습니다.

### b) 합의된 설정 (새로 정하실 것은 없습니다)
2026-12-29에 팀원 2·4가 아래와 같이 합의했습니다. `configs/success_graphs.json`의 기본값이 이 합의와 같으므로 그대로 실행하시면 됩니다.

| 항목 | 주 실행 | 민감도 실행 | 설명 |
|---|---|---|---|
| 정상 집단 (`normal_cohort`) | **64** | 63 | 64는 참조 분할 72개에서 자연 실패 후보 8개(6, 7, 24, 36, 53, 56, 73, 76)를 모두 뺀 집단으로, 실패 쪽 기준 그래프와 같습니다. 63은 64에서 32번을 더 뺀 집단입니다 |
| 주 창 (`primary_window`) | **B** | A | B는 손 명령이 닫히는 순간(상승 에지) 기준 −1 ~ +3 s, 4 s 창입니다. A는 pick 단계 시작(걷기 끝)부터 최대 12 s 창으로, 창 길이가 에피소드마다 다릅니다 |

- 자연 실패 후보 8개 = 실패 7개(6, 7, 24, 36, 53, 73, 76. PR #5, 12-21 다시 잡기 전수 검수 이후 놓침도 C3 실패로 봄) + 회복 시연 1개(56)입니다.
- 69는 예전 판정 기준(C3 실패 6, 7, 36만 제외)입니다. 지금 기준으로는 실패 4개와 회복 시연 1개가 섞여 채택하지 않았습니다. 69는 돌리지 않으셔도 됩니다.
- 32번을 뺀 63개 민감도를 하는 이유: 32번 창 B(7.54–11.54초, 손 닫힘 8.54초 기준)가 판정자 재검수(2026-12-28) 라벨(1.42–11.98초 왼손 잡초뽑기) 안에 들어가, 창 B의 대상 물체가 불확실합니다. 손은 8.54초에 닫혀 24.68초까지 유지됩니다. 봉투가 아니라고 단정한 것은 아니며, 주 집단은 64 그대로입니다.
- 창 길이: 64개 창 중 55개가 200프레임(4.0초)이고, 9개는 기준점 +3초가 pick 단계 끝을 넘어 그 경계에서 잘렸습니다. 전체 범위는 168~200프레임(3.36~4.0초)입니다. 창 길이는 `windows.csv`의 `n_frames`에 창별로 남으며, 비교·상호작용 분석에서 공변량으로 봅니다.

### c) 준비
1. **브랜치 받기**
   ```bash
   git clone https://github.com/humanoid-motion-lab/g1-failure-analysis.git
   cd g1-failure-analysis
   git checkout analysis/a04-failure-relations-exploratory
   ```
2. **uv 환경 설치** (Python 3.12, 잠금 파일 그대로)
   ```bash
   uv sync --locked
   ```
3. **그래프 계산 엔진 받기**: 홈 폴더 바로 아래 `~/g1-graph-core`에 두고, 고정 commit으로 맞춰 주세요. 명령은 이 폴더가 깨끗한지(수정 없음)와 commit을 확인합니다.
   ```bash
   git clone https://github.com/humanoid-motion-lab/g1-graph-core.git ~/g1-graph-core
   git -C ~/g1-graph-core checkout c9d55a8c7ff3626fd56c4896787e3166e3a32202
   ```
4. **데이터 받기**
   - 데이터셋: `mncai/G1_Dex3_Trash_LocoManipulation`(Hugging Face, Apache-2.0), 고정 revision `353a0bfd9c375685de3076f60012db5425779005`.
   - 명령이 직접 읽는 원본 파일은 에피소드 메타데이터(`meta/episodes.jsonl`, pick 단계 경계가 들어 있음) 하나입니다. 아래처럼 저장소 밖에 받아 주세요.
     ```bash
     mkdir -p ~/.local/share/humanoid-motion-lab/success-inputs
     curl -L -o ~/.local/share/humanoid-motion-lab/success-inputs/episodes.jsonl \
       https://huggingface.co/datasets/mncai/G1_Dex3_Trash_LocoManipulation/resolve/353a0bfd9c375685de3076f60012db5425779005/meta/episodes.jsonl
     ```
   - 나머지 두 파일은 원본에서 만든 중간 파일입니다. 다시 만들려면 이전 저장소의 산출물이 필요해서, 팀원 4가 공유 드라이브로 두 파일과 SHA256SUMS를 보내 드립니다. 받은 폴더에서 `sha256sum -c SHA256SUMS`로 확인한 뒤 `--data-dir`로 지정해 주세요. 위 `episodes.jsonl`과 같은 폴더에 두시면 됩니다.

     | 파일 | 내용 | 크기 |
     |---|---|---|
     | `standardized_joint_series.parquet` | 관절별 위치·목표 시계열(A02 표준화 결과) | 약 120 MB |
     | `frame_channels.parquet` | 프레임별 stream_mode, 손 명령, URDF 범위 초과 표시(T1-0 결과) | 약 125 MB |

   - 세 파일의 SHA-256이 아래와 같은지 확인해 주세요. 명령도 실행할 때 다시 확인하고, 다르면 멈춥니다.
     ```bash
     cd ~/.local/share/humanoid-motion-lab/success-inputs && sha256sum *
     # 681ffce093efb10c0d7d3edd751b8cb92a2040c457fae59d33b075bef63580c6  episodes.jsonl
     # 9ce2a625db64cf7a0c54a98b6ea0ca86725eec7f903b0ec2775ab6844240b510  frame_channels.parquet
     # 351859eb33d9abc71209619f5209626001c0d559c0103d3c5d3fbe94a1bdae86  standardized_joint_series.parquet
     ```
   - **원본과 중간 파일은 저장소에 넣지 않습니다.** 저장소 밖(위 폴더)에 두고, 경로와 SHA-256으로만 가리킵니다. 데이터는 Apache-2.0이므로 다른 곳에 옮길 때는 데이터셋의 LICENSE를 함께 둡니다.

### d) 실행
1. 기본값(합의된 정상 64, 창 B)이면 그대로 실행하시면 됩니다.
   ```bash
   uv run --locked python -m g1_failure success-graphs --data-dir ~/.local/share/humanoid-motion-lab/success-inputs
   ```
2. 이어서 민감도 실행 두 개(창 A, 정상 63)를 돌려 주세요. `configs/success_graphs.json`을 복사해 한 항목만 바꾸고, 커밋한 뒤 `--config`로 지정합니다. 명령은 커밋하지 않은 변경이 있으면 실행하지 않습니다. 결과에 남는 config SHA-256이 실행 전에 고정한 설정의 증거가 되기 때문입니다.
   ```bash
   cp configs/success_graphs.json configs/success_graphs_window_a.json   # primary_window를 "A"로 수정
   git add configs/success_graphs_window_a.json && git commit -m "config: success graphs, window A"
   uv run --locked python -m g1_failure success-graphs --config configs/success_graphs_window_a.json --data-dir ~/.local/share/humanoid-motion-lab/success-inputs

   cp configs/success_graphs.json configs/success_graphs_n63.json   # normal_cohort를 "63"으로 수정
   git add configs/success_graphs_n63.json && git commit -m "config: success graphs, normal 63 (without episode 32)"
   uv run --locked python -m g1_failure success-graphs --config configs/success_graphs_n63.json --data-dir ~/.local/share/humanoid-motion-lab/success-inputs
   ```
- 예상 실행 시간: 1분 이내입니다(팀원 4 환경에서 약 17초).
- 결과는 `outputs/A04/<실행 시각>-success-graphs-n64-B-<무작위 8자>/`에 새 폴더로 생깁니다. 기존 폴더는 덮어쓰지 않습니다.

| 파일 | 뜻 |
|---|---|
| `windows.csv` | 창 목록입니다. 창 ID, 에피소드, 앵커 정의, 단계, 첫·끝 프레임, 프레임 수, stream_mode, 분석 포함 여부(100프레임 미만은 제외), 분산이 0이라 빠진 관절 |
| `window_edges.csv` | 창마다 관절 쌍 406개의 r과 Fisher z입니다(창 × 406행) |
| `window_features.csv` | 창마다 그래프 지표입니다. 전체 지표 6개(평균 군집, 전역 효율, 탐지 모듈성, 모듈 수, 모듈–부위 일치, 기준 그래프 거리)와 관절별 강도·매개·참여·군집(29 × 4). 기준 그래프 거리의 기준은 자기 에피소드를 뺀 정상 평균입니다 |
| `group_r_<그래프 ID>.csv` | 집단 그래프의 29 × 29 r 행렬입니다(창별 Fisher z를 같은 가중으로 평균한 뒤 r로 되돌림) |
| `group_graph_features.csv`, `group_communities.csv` | 집단 그래프의 전체 지표와 관절별 탐지 모듈 |
| `gephi/<그래프 ID>/` | 공통 계약 형식(`nodes.csv`, `edges.csv`, `graph.gexf`, `graph.json`)입니다 |
| `gexf/<그래프 ID>.gexf` | Gephi에서 바로 열 수 있는 그림용 파일입니다(부위 색, 원형 좌표) |
| `summary.json` | 창 수, 노드·쌍 수, 집단 그래프 평균 \|r\|, 지표 요약 |
| `run.json` | 실행 기록입니다. commit, config와 입력 파일의 SHA-256, 명령, 환경, 점검 결과(PASS/FAIL) |

### e) 결과가 맞게 나왔는지 확인하는 법
기본값(정상 64, 창 B)으로 돌리셨다면 `summary.json`과 `run.json`에서 아래 값이 나와야 합니다. 팀원 4가 commit 1b7da33으로 돌린 값이며, 실패 쪽 기존 run(`…-v2-real-cb9edb22`)의 정상 기준 그래프와 406쌍 모두 같았습니다(최대 차이 0).

| 확인할 값 | 나와야 하는 값 |
|---|---|
| `run.json`의 `results.status` | `PASS`(점검 3개 모두 PASS) |
| 창 수 / 분석에 포함된 창 | 64 / 64 (제외 없음) |
| 창 길이 | 168 ~ 200프레임(3.36 ~ 4.0초). 200프레임 55개, pick 단계 끝에서 잘린 창 9개. stream_mode는 모두 1 |
| 노드 수 / 관절 쌍 수 | 29 / 406 |
| 집단 그래프 평균 \|r\| | 0.1822 |
| 집단 그래프 평균 군집 / 전역 효율 / 탐지 모듈성 | 0.1740 / 0.2313 / 0.1064 |
| 탐지 모듈 수 / 모듈–부위 일치(ARI) | 3 / 0.0945 |

- 소수 넷째 자리까지 같으면 정상입니다. 컴퓨터에 따라 마지막 자리 몇 개가 다를 수 있어 파일 SHA-256은 같지 않을 수 있습니다.
- 민감도 실행 값: 정상 63·창 B는 창 63개(168~200프레임, 200프레임 54개), 집단 그래프 평균 \|r\| 0.1830, 평균 군집 / 전역 효율 / 탐지 모듈성 0.1758 / 0.2324 / 0.1058, 모듈 수 3, ARI 0.0945였습니다(팀원 4의 확인 실행, `run.json` PASS). 정상 64·창 A의 집단 그래프 평균 \|r\|은 0.1845(창 64개)였습니다. 채택하지 않은 정상 69·창 B는 0.1786(창 69개)이었습니다.

### f) 결과 전달
- 결과 폴더는 저장소에 올리지 않습니다(`outputs/`는 git에서 제외되어 있습니다).
- 대신 팀원 4에게 아래 세 가지를 알려 주세요.
  1. 결과 폴더 경로(run ID)
  2. `run.json`의 SHA-256(`sha256sum run.json`). `run.json` 안에 나머지 파일의 SHA-256이 모두 들어 있습니다
  3. 각 결과 폴더의 정상 집단과 창(주 실행 64·B, 민감도 실행 64·A와 63·B)
- 파일을 옮길 때는 팀원 4와 정한 경로로 옮기고, 받은 쪽에서 SHA-256을 다시 확인합니다.

### g) 막히면
- 설치, 데이터, 명령 오류, 결과 값이 위와 다를 때 모두 팀원 4에게 물어봐 주세요. 오류 메시지 전체와 `run.json`(있으면)을 함께 보내 주시면 빨리 확인할 수 있습니다.
