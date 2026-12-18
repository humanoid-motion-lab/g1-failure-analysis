# S02 조사: 자율 정책(UnifoLM WLA) 자연 실패 — 메타데이터·스키마 조사 (2026-12-18)

S02는 Trash(유도 실패, 원격조종) 분석과 섞지 않는다. Trash의 고정 config, taxonomy, 판정 절차는 그대로 둔다.
이 문서는 조사 기록이며 분석 결과가 아니다. 데이터·파생 데이터·영상 캡처는 저장소에 두지 않는다(라이선스 없음, 내부 분석만).

## 1. 대상과 고정 리비전

| 작업 | 데이터셋 | 리비전 | 파일 | 데이터 | 영상 | 합계 |
|---|---|---|---|---|---|---|
| 상자 운반 | `untuitivist/g1-carry-box-wla-evals` | `a1c7e8bab8d1bc0ca51ddbdeeed8e277bcabd872` | 109 | 17.0 MB | 99 MB | 116 MB |
| 수건 개기 | `untuitivist/g1-fold-towel-wla-evals` | `189cbcca892e018a65716dabf4f03055c38e7b33` | 109 | 59.4 MB | 319 MB | 378 MB |
| 열쇠 걸기 | `untuitivist/g1-hang-keys-wla-evals` | `2724443dbbcfee9b3ad11160c8274a98df98c586` | 109 | 28.3 MB | 144 MB | 172 MB |
| 접시 꽂기 | `untuitivist/g1-plate-into-rack-wla-evals` | `5891ba5c5024322a667b27f7302b7bce2ee2baca` | 109 | 26.9 MB | 179 MB | 207 MB |
| 빨래 넣기 | `untuitivist/g1-load-clothes-washing-machine-wla-evals` | `2ec83b52be5c0af7c1f53383ea64ce786efebf75` | 109 | 32.3 MB | 232 MB | 265 MB |

- 크기는 공개 트리 스냅샷(Hugging Face API, 위 리비전)으로 계산했다. 5개 합계 약 1.14 GB.
- 데이터셋 이름에는 `-wla-evals`가 붙는다. 같은 계정에 `g1-comparison-bend-{carry-box,hang-keys,fold-towel}-wla-evals` 3개가 더 있다(이번 범위 밖, 조사하지 않음).
- 리비전은 조사 시점의 최신 커밋이다. 팀원 2가 적은 고정 리비전과의 대조는 빨래 넣기(`2ec83b52`)만 확인했다.

## 2. 라이선스·이용 조건

- 다섯 데이터셋 모두 카드에 `license` 필드가 없고, 파일 트리에 LICENSE 파일이 없다.
- 접근 제한(gated) 없음, 비공개(private) 아님. 로그인 없이 내려받을 수 있다.
- "private preview" 문구는 빨래 넣기 README 본문 첫 문장 한 곳에만 있다:
  "This private preview contains 25 laundry-task evaluation episodes, 63,371 execution frames and 75 synchronized head and wrist videos."
  저장소 자체는 공개 상태이므로, 공개자가 비공개 미리보기로 만든 뒤 공개로 바꾼 흔적으로 보인다. 의미는 공개자 확인 전까지 미확정이다.
- 결정(팀원 4, 2026-12-18): 라이선스가 없으므로 내부 분석만 한다. 데이터·파생 데이터·영상 캡처는 커밋하지 않고 경로와 SHA-256만 기록한다.
  외부 발표 전에 이용 조건을 확인한다. 지금은 공개자에게 문의하지 않는다.

## 3. 평가 기록(`evaluation_manifest.jsonl`)

- 줄마다 한 에피소드: `episode_index`, `source_relative`, `source_sha256`(원본 파일별 SHA-256), `original_episode`.
- `original_episode`: `format`(`robocolosseum-episode-v1`), `id`, `task`, `model`(`UnifoLM WLA`), `prompt`, `eligible`, `state`, `review`, `outcome`(success/failure),
  `started_at`, `ended_at`, `steps`, `reason`, `note`, `reviewed_at`, `assessment`.
- `assessment`: `version`(`g1-partial-progress-v1`), `criterion`(정수), `termination`(`normal` 또는 `timeout_210s`), `duration_s`, `execution_s`, `clock_start`, `clock_end`, `evidence`(비공개 원본 파일 경로, `shared: false`).
- criterion의 공식 정의 문서는 찾지 못했다. README, `meta/info.json`, 평가 기록, 같은 작업의 RoboColosseum 원본 데이터셋 카드 어디에도 없다.
  `meta/info.json`의 `native_eval.scoring`에는 "Original review metadata preserved verbatim; highest-criterion project rule, not independently re-reviewed."만 있다.
- 해석: criterion = N은 "N단계까지 완료"이고, criterion 최댓값은 작업의 단계 수와 같다(**팀원 2 해석, 출처 확인 중**).
  아래 표에서 125개 에피소드 모두 `outcome = success`와 `criterion = 단계 수`가 정확히 일치한다. 해석과 모순은 없지만 정의를 증명하지는 않는다.

### 작업별 집계(평가 기록 재집계)와 팀원 2 요약 대조

| 작업 | 단계 수(팀원 2) | 성공 | 실패 | criterion별 에피소드(실패) | criterion별 에피소드(성공) | 팀원 2 요약과 |
|---|---|---|---|---|---|---|
| 상자 운반 | 7 | 0 | 25 | 2: 25개(0–24) | — | 일치 |
| 수건 개기 | 5 | 0 | 25 | 2: 7개, 4: 18개 | — | 일치 |
| 열쇠 걸기 | 6 | 0 | 25 | 1: 14개, 2: 1개, 5: 10개 | — | 일치 (criterion 5는 "5단계까지 완료, 6단계에서 실패") |
| 접시 꽂기 | 5(이름 미공개) | 2 | 23 | 1: 15개, 2: 2개, 4: 6개 | 5: 2개 | 일치 |
| 빨래 넣기 | 5(이름 미공개) | 12 | 13 | 1: 2개, 2: 7개, 3: 1개, 4: 3개 | 5: 12개 | 일치 |

- 빨래 넣기 에피소드 번호: 실패 criterion 1 = 7, 18 / 2 = 8, 10, 11, 15, 19, 20, 23 / 3 = 24 / 4 = 1, 13, 21; 성공(5) = 0, 2, 3, 4, 5, 6, 9, 12, 14, 16, 17, 22.
- 다른 작업의 에피소드 번호: 접시 꽂기 실패 1 = 2, 3, 4, 5, 7, 9, 10, 14, 15, 16, 19, 20, 21, 23, 24 / 2 = 13, 18 / 4 = 0, 1, 11, 12, 17, 22, 성공 = 6, 8.
  열쇠 걸기 1 = 0, 1, 2, 3, 9, 11, 13, 14, 15, 18, 20, 22, 23, 24 / 2 = 12 / 5 = 4, 5, 6, 7, 8, 10, 16, 17, 19, 21.
  수건 개기 2 = 6, 7, 11, 14, 17, 18, 22 / 4 = 나머지 18개.
- 팀원 2 요약에는 단계별 에피소드 번호가 없어 번호 대조는 하지 못했다(개수만 대조).
- 단계 이름(중국어 원문 번역)의 출처는 팀원 2가 확인 중이다. 이 저장소에서는 확인하지 못했다.
- 기타: 모든 에피소드 `review = valid`, `eligible = true`, `state = closed`. 종료는 수건 개기 25개 전부와 열쇠 걸기 6개가 `timeout_210s`, 나머지는 `normal`(`reason = stopped`).

## 4. 스키마(5개 공통, `meta/info.json`)

- LeRobot v3.0, `robot_type = unitree_g1`, 30 fps(실행 프레임 기준), 작업 1개, 에피소드 25개씩.
- 특징 이름(`names`)은 모두 비어 있다. 관절 이름은 데이터셋 안에 없다.

| 채널 | 차원 | 내용(공개자 설명) |
|---|---|---|
| `observation.state` | 29 | 측정 관절 위치. 순서 미공개(아래 5절 후보) |
| `action` | 37 | 기록된 클라이언트 목표: pivot 7, 왼팔 7, 오른팔 7, tau 14, 왼쪽 그리퍼 1, 오른쪽 그리퍼 1. "Pre-final-gripper-limiter target, not DDS receipt." |
| `policy.selected_action` | 21 | 정책 출력: pivot 7, 왼손 끝 xyz·rpy 6, 오른손 끝 xyz·rpy 6, 그리퍼 1·1 |
| `source.*` | 각 1 | `monotonic_s`, `execution_time_s`, `elapsed_s`, `image_monotonic_ns`, `image_age_s`, `image_index` |
| `observation.image_reused` | 1 | 이전 카메라 관측을 다시 쓴 프레임 표시 |
| 영상 | 3 | `head`, `left_wrist`, `right_wrist`, 320×448 RGB |

- 없는 것: 측정 토크, 관절 속도, IMU(몸통 방향·중력), 접촉력, 손가락 관절 상태, 그리퍼 상태, 단계(서브태스크) 라벨.
- 손 구성: Dex3가 아니다. 그리퍼 명령이 손마다 1차원이다(1자유도 그리퍼로 보이며 모델명은 미확인).
- `tau14`는 목표(명령) 값이다. 측정 토크가 아니다.
- 영상: "BGR source converted to RGB H264; latest recorded observation at or before publication held causally. Not a 30Hz camera recording."

## 5. 빨래 넣기 스키마 조사 (다운로드 후, 분석 아님)

- 원본: `~/.local/share/humanoid-motion-lab/raw/s02/g1-load-clothes-washing-machine-wla-evals@2ec83b5/` (읽기 전용).
  109개 파일, 264,900,015 B. 공개 트리와 대조: LFS sha256 102개, git blob SHA-1 7개, 불일치 0.
  `SHA256SUMS` SHA-256 `3a15cfa513ae3f49cc764a2becdc90ec0b729f8d0b77301794fc54446f3f88d1`,
  `PROVENANCE.json` SHA-256 `e751a4b1b38bf25a3e5b0d346337cae2a994c3220e2bbe9e4e2f2efa70c12ba7`.
- 공개자 검증 기록(`validation_report.json`): passed, `state_action_equal_to_raw = true`, `full_lerobot_python_loader_tested = false`.

### 5.1 `observation.state` 29개 관절 순서

- 평가 데이터셋 안에는 이름이 없다. UnifoLM 공개 코드와 RoboColosseum 형식 문서는 이번에 찾지 못했다(조사 범위: 데이터셋 카드와 파일).
- 같은 작업의 RoboColosseum 원본 데이터셋 `RoboColosseum/g1-load-clothes-washing-machine`(리비전 `7a3c76bdca95d9cf59d65bc00b89d9a97d8c6614`, 원격조종 시연 100개, 별도 데이터셋)의 `meta/info.json`은
  29개 이름을 Unitree G1 모터 순서로 적는다: 왼다리 6(hip pitch, roll, yaw, knee, ankle pitch, roll), 오른다리 6, 허리 3(yaw, roll, pitch), 왼팔 7(shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw), 오른팔 7.
- **후보(확정 아님):** 평가 데이터셋도 같은 순서. 근거:
  1. 앞 15개(다리·허리)는 표준편차 0.01–0.04 rad, 뒤 14개(팔)는 0.09–0.30 rad.
  2. `action`의 왼팔 7·오른팔 7 목표 범위가 `state` 15–21, 22–28 범위와 거의 같다.
  3. G1 29관절 URDF(xr_teleoperate `f7bdf9c`) 제한과 대조하면 28개가 범위 안이고, 5번(왼쪽 ankle roll) 최솟값 −0.323 rad가 하한 −0.262 rad를 0.06 rad 넘는다.
  범위 대조만으로는 순서를 가리지 못한다(관절 하나에 들어맞는 이름이 중앙값 22개). 공개자 확인 전까지 후보로만 쓴다.

### 5.2 `action`(37)과 `policy.selected_action`(21)

| 위치 | `action` | `policy.selected_action` | 메모 |
|---|---|---|---|
| 0–6 | pivot 7 | pivot 7 | 두 채널의 범위가 같다. RoboColosseum 원본 이름: `pivot_vx, pivot_vy, pivot_vyaw, pivot_roll, pivot_pitch, pivot_yaw, pivot_height`. 평가 데이터에서 3–5는 항상 0, 6은 약 0.735. 몸통(보행) 명령으로 보이며 평가 데이터셋의 정의는 미확인 |
| 7–13 / 7–12 | 왼팔 관절 목표 7 | 왼손 끝 xyz·rpy 6 | 정책은 손끝 자세를 내고, 클라이언트가 관절 목표로 바꾼 것으로 보인다(변환 방식 미확인) |
| 14–20 / 13–18 | 오른팔 관절 목표 7 | 오른손 끝 xyz·rpy 6 | |
| 21–34 | tau 14 | — | 범위 약 −7.7–2.8. 팔 14관절의 토크 목표로 보이나 단위·용도 미확인. 측정값 아님 |
| 35–36 / 19–20 | 그리퍼 1·1 | 그리퍼 1·1 | 범위 0–4.2, 단위 미확인 |

### 5.3 실행 시간과 경과 시간, 이미지 재사용 (에피소드 25개)

| 묶음 | 수 | 프레임(최소/중앙/최대) | 실행 시간 s | 경과−실행 s | 경과/실행 | 이미지 재사용 비율 |
|---|---|---|---|---|---|---|
| 성공 | 12 | 870 / 2117 / 3330 | 29.0 / 70.6 / 111.0 | 12.7 / 31.2 / 49.4 | 1.41 / 1.44 / 1.46 | 0.966–0.967 |
| 실패 | 13 | 1748 / 2660 / 4056 | 58.2 / 88.6 / 135.2 | 25.7 / 38.6 / 59.5 | 1.43 / 1.44 / 1.44 | 0.966–0.967 |

- 경과/실행 비율이 거의 일정(1.41–1.46)하다. 추론 대기가 실행 타임라인에서 압축됐다는 공개자 설명과 맞는다.
- 이미지 재사용 비율 약 96.7%: 새 카메라 관측은 실행 시간 약 1초에 한 번이다. 영상 판정의 시간 해상도는 약 1초로 본다.
- 종료 방식은 25개 모두 `normal`(`reason = stopped`)이다. 실패도 시간 초과가 아니라 정지로 끝났다.

### 5.4 에피소드별 표

| 에피소드 | 결과 | criterion | 종료 | 프레임 | 실행 s | 경과 s |
|---|---|---|---|---|---|---|
| 0 | 성공 | 5 | normal | 2060 | 68.6 | 99.5 |
| 1 | 실패 | 4 | normal | 2660 | 88.6 | 127.2 |
| 2 | 성공 | 5 | normal | 2154 | 71.8 | 103.1 |
| 3 | 성공 | 5 | normal | 2411 | 80.3 | 116.9 |
| 4 | 성공 | 5 | normal | 870 | 29.0 | 41.7 |
| 5 | 성공 | 5 | normal | 2190 | 73.0 | 104.8 |
| 6 | 성공 | 5 | normal | 1917 | 63.9 | 91.9 |
| 7 | 실패 | 1 | normal | 1934 | 64.4 | 92.3 |
| 8 | 실패 | 2 | normal | 2479 | 82.6 | 118.8 |
| 9 | 성공 | 5 | normal | 3330 | 111.0 | 160.4 |
| 10 | 실패 | 2 | normal | 3720 | 124.0 | 178.3 |
| 11 | 실패 | 2 | normal | 2087 | 69.5 | 99.9 |
| 12 | 성공 | 5 | normal | 2913 | 97.1 | 139.3 |
| 13 | 실패 | 4 | normal | 1770 | 59.0 | 84.9 |
| 14 | 성공 | 5 | normal | 1350 | 45.0 | 63.5 |
| 15 | 실패 | 2 | normal | 3718 | 123.9 | 177.5 |
| 16 | 성공 | 5 | normal | 2080 | 69.3 | 100.0 |
| 17 | 성공 | 5 | normal | 2550 | 85.0 | 121.2 |
| 18 | 실패 | 1 | normal | 2460 | 82.0 | 117.7 |
| 19 | 실패 | 2 | normal | 3289 | 109.6 | 157.7 |
| 20 | 실패 | 2 | normal | 3793 | 126.4 | 182.5 |
| 21 | 실패 | 4 | normal | 1748 | 58.2 | 83.9 |
| 22 | 성공 | 5 | normal | 1962 | 65.4 | 94.2 |
| 23 | 실패 | 2 | normal | 4056 | 135.2 | 194.7 |
| 24 | 실패 | 3 | normal | 3870 | 129.0 | 186.1 |

## 6. Trash와의 차이

| 항목 | Trash (`mncai/G1_Dex3_Trash_LocoManipulation`) | S02 (`untuitivist/*-wla-evals`) |
|---|---|---|
| 로봇·손 | G1 + Dex3(손가락 14관절 상태 포함, 43관절) | G1 29관절 + 1자유도 그리퍼(손 상태 없음) |
| 제어 | PICO VR 원격조종 + GEAR-SONIC 전신 제어기 | 자율 정책 UnifoLM WLA(몸통 pivot 명령 + 손끝 자세 + 그리퍼) |
| fps | 50 Hz | 30 Hz 실행 프레임(추론 대기 압축, 경과 시간 별도) |
| 관절 이름 | 공개(A02 시계열) | 없음(후보 순서만) |
| 측정 채널 | 관절 위치, 몸통 방향·투영 중력, 손 명령 | 관절 위치만. 토크·속도·IMU·접촉 없음 |
| 영상 | ego 1개, 30 fps 센서 | 머리·양 손목 3개, 실제 갱신 약 1초당 1장 |
| 실패 성격 | 조작자가 의도적으로 낸 유도 실패(INDUCED) | 정책 평가 중 자연 실패(NATURAL) |
| 결과 기록 | 영상 판정(진행 중), 공개자 단계 구간 | 평가자 outcome + criterion(진행 단계), 재검토 없음 |
| 성공·실패 대조 | 정상(0–80)과 실패(81–117)가 다른 세션 | 같은 작업·같은 정책 안에서 성공 12 / 실패 13(빨래 넣기), 접시 꽂기 2 / 23 |
| 라이선스 | Apache-2.0 | 없음(내부 분석만) |
