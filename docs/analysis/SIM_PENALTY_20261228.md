# 파지 실패 penalty 기준점: 실데이터 후보와 MuJoCo 합성 실패 보정 (2026-12-28, 탐색적)

A06(Reward/Penalty 후보) 형식으로 정리했지만, 선행 단계(A03 진단, A05 비교)가 아직 승인되지 않았다.
그래서 정식 A06 완료가 아니다. `analyses/registry.toml`의 A06 상태는 바꾸지 않는다.
모든 시뮬 결과는 SIM_FAILURE / SIM_SUCCESS이고 provenance는 simulated다. 실제 로봇 실패로 쓰지 않는다.

## 1. 실데이터 후보 (WBT BrainCo 판정, 탐색적)

### 대상과 기준
- 데이터: Unitree `G1_WBT_Brainco_*` 세 과제, 30 fps.
  - 베개(Cushion 재업로드분 포함)
  - Clothes
  - Multiple_Cushions
- 판정: 실패 시도 39건 중 물체를 잘못 놓거나 넘어져서 다시 잡은 6개 클립을 뺀 33건을 썼다(판정자 결정).
- 정상 기준: 후보로 뽑히지 않은 에피소드.

| 과제 | 에피소드 | 쥠 구간 |
|---|---|---|
| 베개 | 275 | 543 |
| Clothes | 158 | 1045 |
| Multiple_Cushions | 361 | 1529 |

### 실패 전 신호의 재현 확인
- 베개 탐색에서 고른 두 신호(손가락 잔차 낮음, 양손 간격 이상)를 config로 먼저 고정했다(저장소 밖, SHA `b49fcdae…`).
- 그다음 새 과제(Clothes, Multiple_Cushions)에 적용했다.
- 결과: SLIP_OR_DROP 2/12건, 우연 기대 3.6건. 재현되지 않았다.
- 결론: 실패를 미리 알려 주는 신호는 찾지 못했다. penalty는 사건형으로 설계한다.

### 사건형 후보 (라벨을 본 뒤 정한 기준이다. 비교한 신호는 5개)

| 후보 | 기준(정상 분포) | 결과 |
|---|---|---|
| 양손 과제 한 손 이탈 | 정상 p99 초과(베개 1.28 s, Multiple_Cushions 4.6 s) | 양손 SLIP 13건 중 9건 |
| 짧은 쥠·재파지 | 정상 p1 미만(2.2–4.9 s) | SLIP 13/17 |
| 빈손 쥠(손가락 잔차) | 정상 p5 이하 | 6/21 |
| 쥔 채 미끄러짐(손가락 상태) | – | 0/17. 손가락 상태로는 보이지 않음 |
| 허공 파지 | – | 물체 위치가 없어서 정의할 수 없음 |

- 짧은 쥠은 후보를 짧은 쥠·여러 번 쥠 기준으로 골랐기 때문에 과대평가됐다.

## 2. MuJoCo 합성 실패 (`sim-generate`)

### run과 설정
- run `outputs/A06/20261228T031401Z-sim-box-squeeze-e7ed1520`, commit 91a357b.
- config `configs/sim_box_squeeze.json`(`4b013080…`).
- 배열은 저장소 밖 derived root에 있다. 파일별 SHA는 manifest에 있다.

### 모델 (`~/.local/share/humanoid-motion-lab/models/`, 출처와 SHA는 config에 있음)
- 로봇: mujoco_menagerie `unitree_g1/g1_with_hands.xml`(0b8773a). 손당 관절 7개로 Dex3와 구성이 같다.
- 하체: NVlabs/GR00T-WholeBodyControl decoupled WBC Balance/Walk ONNX(1e1ec4f, NVIDIA Open Model License).
  - CPU onnxruntime으로 돈다.
  - 실데이터 제어기인 GEAR-SONIC은 CUDA·TensorRT가 필요해서 쓰지 않았다.

### 과제
- 탁자 위 상자(약 1 kg)를 양손으로 눌러 잡고 15 cm 들어 3 s 유지한 뒤 내려놓는다. 동작은 스크립트로 짰다.
- 접촉은 손바닥마다 스프링으로 받친 구 4개(합성 단순화)로만 일어난다.
- 팔은 IK + PD + 중력 보상으로 움직인다.

### 실패 주입 9개 군 × 40회 = 360회 (오류 0)

| 주입군 | 바꾼 조건 |
|---|---|
| nominal | 기본 조건 |
| low_friction | 마찰 0.05–0.6 |
| heavy | 무게 1.5–5 kg |
| weak_squeeze | 누르는 깊이 부족 |
| box_pos_error | 상자 위치 인식 오차 ±12 cm |
| one_hand_offset | 한 손 위치 오차 |
| early_release | 한 손 또는 양손을 일찍 놓음 |
| push | 50–400 N으로 밂 |
| carry_walk | 들고 걷기 ±0.1–0.4 m/s |

- nominal 군은 39/40 성공했다.

### 정답 라벨 (시뮬 특권 정보로 규칙 판정, `simfail/labels.py`)

| 라벨 | 건수 |
|---|---|
| SUCCESS | 119 |
| LIFT_SLIP | 100 |
| DROP | 57 |
| NO_CONTACT | 26 |
| ONE_HAND | 19 |
| OTHER_FAIL(덜 들림) | 17 |
| FALL | 15 |
| TOPPLE | 7 |

## 3. 기준점 보정 (`sim-calibrate`)

### run과 방법
- run `outputs/A06/20261228T034405Z-sim-penalty-calibration-9f7e6e10`, commit 02f8aea.
- config `configs/sim_penalty_calibration.json`(`f1d75685…`)은 실행 전에 커밋·push했다.
- 기준점은 성공 60건에서 잡았다(run_id 순 교대 분할).
- 오탐은 나머지 성공 59건으로 쟀다. 분할을 바꾼 결과도 같이 냈다.
- 백분위(p1/p99)와 지속 시간(0.3 s)은 같은 과제의 프로토타입을 본 뒤 정했다. 그래서 탐색적이다. 비교한 후보는 6개다.

### 결과 (`sim_penalty_reward_candidates_20261228.csv`)

| 후보 | 실로봇에서 관측 | 기준점 (분할 교대) | 잡힌 실패 | 성공 오탐 (분할 교대) |
|---|---|---|---|---|
| R1 손 안 물체 미끄러짐 | 불가 | 2 cm(고정) | DROP 57/57, LIFT_SLIP 100/100, ONE_HAND 19/19, NO_CONTACT 26/26 | 2/59, 3/60 |
| R2 손 접촉력 소실 | 촉각 센서가 있을 때만 | 2.34 N, 2.07 N | DROP 55/57, FALL 15/15, ONE_HAND 19/19, LIFT_SLIP 75/100 | 0/59, 0/60 |
| R3 팔 추종 잔차 소실 | 가능 | 0.0515 rad, 0.0521 rad | ONE_HAND 19/19, NO_CONTACT 26/26, LIFT_SLIP 80/100, DROP 41/57 | 2/59, 2/60 |
| R4 빈손 쥠(누른 뒤 잔차) | 가능 | 0.047 rad, 0.048 rad | NO_CONTACT 22/26 | 1/59, 1/60 |
| R5 몸 기울기 | 가능(IMU) | 6.3°, 6.0° | FALL 15/15(중앙값 0.18 s 전), DROP 32/57 | 5/59, 7/60 |
| R6 짧은 쥠·재파지 | 가능 | 실데이터 p1 | 시뮬로는 검증 불가 | – |

- 양손 잔차 비대칭(X1)은 한 손 이탈을 0/19건 잡았다. 주로 밀기와 넘어짐에 반응했다. 그래서 후보에서 뺐다.

## 4. 해석
- **실데이터와 시뮬이 함께 지지하는 후보: 한 손 이탈 / 하중 소실(R3)**
  - 실데이터에서는 양손 SLIP 13건 중 9건이, 시뮬에서는 ONE_HAND 19건 전부가 잡혔다.
  - 실로봇에서도 관측할 수 있다. IL 실패 구간 검출과 RL penalty에 함께 쓸 수 있다.
- **RL에서는 특권 정보 항이 가장 정확하다: R1, R2**
  - 오탐이 거의 없다.
  - 낙하와 넘어짐을 사건 직전이나 직후에 잡는다.
- **몸 기울기(R5)는 약한 shaping으로만 쓴다.** 들고 걷기 성공에서도 기울어서 오탐이 5–7/60이다.
- **penalty 크기(가중치)는 이 데이터로 정할 수 없다.** RL 실험에서 정해야 한다. 원인은 미확정이다.

## 5. 한계와 후속
- **시뮬 단순화:** 강체 상자와 패드 접촉으로 단순화했다. 봉투·쿠션 같은 변형체, 손가락 파지, 재파지 행동이 없다.
- **제어기 차이:** 실데이터를 수집한 GEAR-SONIC이 아니라 decoupled WBC다.
- **과제 범위:** 과제는 하나이고 조작자는 스크립트다.
- **기준점 의존성:** 기준점은 합성 성공 run의 변동(무게 0.7–1.3 kg, 마찰 0.8–1.2)에 의존한다.
- **후속 1:** 실로봇에 쓰기 전에 R3·R4·R5 기준점을 실제 정상 데이터(Trash Dex3)로 다시 맞춘다.
- **후속 2:** SONIC 제어기와 변형체 물체로 다시 확인한다.
