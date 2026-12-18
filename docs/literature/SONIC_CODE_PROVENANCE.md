# SONIC 코드 근거의 버전 기록

문헌 근거 중 코드 항목(LIT-003–006, LIT-009)이 어느 커밋을 참조했는지 기록한다. 조사는 공개 페이지와 공개 API만 읽었다(2026-12-18, 에이전트 요약 대조, `SUMMARY_CHECKED`).

## 결론
- 인용 기준은 `NVlabs/GR00T-WholeBodyControl` HEAD `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`(2026-11-03)다.
- **데이터 수집 시점의 코드 커밋은 미확인이다.** 공개 메타데이터에 녹화 날짜가 없다.
- 수집 시점에 가장 가까운 후보는 `a0732b6`(2026-08-21, 신뢰도 MEDIUM)이다. 이 후보와 HEAD 사이에 StreamMode 정의, 목표값 공식(클리핑 없음), 손 트리거 로직은 바뀌지 않았다.
- `motor_gain_scaling`(v1.1 발목 pitch kp/kd 1.5배)은 데이터 업로드 **이후** main에 들어왔다. 수집 시점 근거로 쓰지 않는다.

## 날짜 대조 (UTC)

| 사건 | 커밋 | 일시 |
|---|---|---|
| HF 데이터셋 첫 커밋 | b1c5cdf | 2026-09-03 09:25 |
| 데이터 본체 업로드 | 60fa1ef–d1a98f3 | 2026-09-03 09:40–09:54 |
| 분석 대상 rev (문서·메타 정리) | 353a0bf | 2026-10-20 01:10 |
| HF `nvidia/GEAR-SONIC`에 `sonic_v1_1` 경로 생성 | 3c82700 | 2026-07-27 23:47 |
| GitHub `policy/sonic_v1_1/observation_config.yaml` main 병합 | 7d7ab85 | 2026-07-28 22:38 |
| GitHub README "v1.1" (**후보**) | a0732b6 | 2026-08-21 04:45 |
| GitHub `motor_gain_scaling` main 병합 (PR #267) | 087f9ac | 2026-09-03 20:04 (업로드보다 뒤) |
| GitHub HEAD | 1e1ec4f | 2026-11-03 00:27 |

- GitHub 저장소에는 release와 tag가 없다.
- lerobot `a445d9c` 고정은 2026-02 이후 HEAD까지 그대로라 커밋 범위를 좁히는 데 쓸 수 없다.

## 인용 파일 (HEAD 기준)
링크 접두어: `https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/`

| 파일 | 줄 | 내용 | 후보 대비 변경 |
|---|---|---|---|
| `gear_sonic/scripts/pico_manager_thread_server.py` | L126–132 | StreamMode 0–5 | 문자열 5줄만 변경, 로직 동일 |
| 같은 파일 | L492–513 | 손 트리거 0.5 이진 처리 | 동일 |
| `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp` | L176–180 | 500/50/10/100 Hz | 줄 번호 몇 줄 이동 |
| 같은 파일 | L236–246 | IDLE 재적응 0.10 / 0.05 / 0.045 rad | 줄 번호 몇 줄 이동 |
| 같은 파일 | L3154–3162 | 목표 = 기본각 + 행동 × scale, 클리핑 없음 | 공식 동일 |
| `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/dex3_hands.hpp` | — | Dex3 손 명령 처리 | 동일 |
| `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp` | — | action scale | 동일 |
| `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/output_interface/zmq_output_handler.hpp` | L339–346 | 내보내는 목표 = 무클리핑 q_target | 동일 |
| `gear_sonic/scripts/run_data_exporter.py` | L584–604, L663–665 | action.wbc, motion_token 기록 | 동일 |
| `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/motor_gain_scaling.cpp` | — | 발목 게인 스케일 | **후보 시점에 없음** |

## 확인하지 못한 것
- 실제 녹화 날짜와 수집자가 쓴 로컬 체크아웃
- 배포 바이너리 빌드 시점과 Kp/Kd 스케일 옵션 사용 여부
- HF v1.1 onnx 파일이 2026-07-27 이후 바뀌었는지 (커밋 제목만 확인, 파일 해시 미확인)
- 후보 커밋 기준의 정확한 줄 번호 (수집 시점 기준으로 인용하려면 `a0732b6`에서 다시 확인)
