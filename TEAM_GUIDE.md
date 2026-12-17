# G1 행동 데이터 분석 — 팀 공동 개발 가이드

## 1. 목표와 범위
인간 모션과 실제 G1 행동의 공통 부분을 검증하고 학습 가능한 행동을 선정한다. 장소·업무·목표 수량은 미정이다. 실제 로봇 실험 및 강화학습은 이번 단계의 필수 범위가 아니다. Organization 이름은 humanoid-motion-lab(가칭), 초기에는 비공개를 권장한다.

## 2. 저장소와 책임
| 저장소 | 책임 | 주요 산출물 |
|---|---|---|
| .github | 관리자 | 팀 규칙, PR 템플릿, 온보딩 |
| motion-contracts | 전원, 팀원3 관리 | JSON Schema, 행동 사전, 예제 |
| human-motion-analysis | 팀원1 | human_manifest.csv, segments.parquet |
| g1-success-analysis | 팀원2 | g1_manifest.csv, success_segments.parquet |
| human-g1-matching | 팀원3 | candidates.csv, approved_pairs.csv, 비교 영상 |
| g1-failure-analysis | 팀원4 | failure_manifest.csv, diagnosis.csv, 그래프 및 보고서 |
| motion-integration | 전원 | 승인 행동 목록, 시나리오 결정 기록 |

## 3. 시작 절차
관리자가 GitHub 웹에서 Organization을 생성하고 팀원을 초대한다. 2FA를 사용하고 최소 권한을 부여한다. 각 담당 저장소에는 Write 권한, 공통 규격 저장소는 PR 기반 변경을 적용한다. main 직접 push 금지, 가능하면 ruleset으로 PR 및 CI 통과 요구(플랜 제약 시 팀 규칙으로 적용). 원본 데이터 공개 권한은 별도 확인한다.

각 팀원은 Windows/WSL2 또는 Linux에서 Git, GitHub CLI, uv, Python 3.11을 준비한다. `gh auth login`, `gh auth status`, `gh repo clone ORG/REPO`, `cd REPO`, `uv sync`, `uv run pytest` 순서로 실행한다. 기존 인증·설치 상태는 재사용한다. Python 3.11은 초기 분석 공통 제안이며 GMR 등 충돌 도구는 별도 환경으로 격리한다.

## 4. 공통 레포 구조
```text
README.md / AGENTS.md / pyproject.toml / uv.lock
src/<package>/     # 분석 코드
configs/           # 실행 설정
schemas/           # 계약 버전 참조
scripts/           # 다운로드·실행 진입점
 tests/            # 단위 및 smoke test
 data/raw/         # git 제외
 data/processed/   # git 제외
 examples/         # 공개 가능한 작은 합성 fixture
 reports/          # 요약 및 재현 명령
 artifacts/        # 대형 결과 git 제외
 .github/workflows/ci.yml
```
원본, 개인정보, 토큰, 모델 가중치, 영상은 기본적으로 커밋하지 않는다. 데이터는 출처·라이선스·SHA256·버전으로 추적한다. 작은 허용 산출물만 PR에 포함한다.

## 5. 팀별 실행 절차
### 팀원1: 인간 모션
AMASS/BABEL 접근·라이선스 확인 → 파일 목록과 라벨 연결 → 시작/끝 구간 추출 → FPS·좌표계·관절 이름 확인 → SMPL 계열 관절 복원 및 샘플 재생 → 행동별 집계. 누락 라벨은 unknown. 팀원3에 원본 ID, 구간, 관절 표현, 단위, 객체 정보 유무 전달.
### 팀원2: G1 성공
Unitree 공식 카탈로그, RoboColosseum, 연구기관 공개 자료 조사 → 실제 측정/변환/시뮬 구분 → Parquet/NPZ/영상 등 스키마 검사 → 성공 라벨의 근거 확인 → 관절 순서 및 제어 명령 확인 → 성공 구간과 수량 집계. 시연이라는 이유만으로 성공 확정 금지. 팀원3·4에 동일 정책/작업/로봇 버전과 성공 기준 전달.
### 팀원3: 매칭
초기 합성 fixture로 파서·재생기 개발 → 행동 사전 합의 → 의미·목적·물체 조건 매칭 → GMR 등으로 retargeting → 좌표·FPS 정렬 → 필요 시 DTW(원래 시간축도 보존) → 동시 재생 → 관절 한계·말단 위치·접촉 검수 → 승인/보류/제외. 동일 행동 유형과 실제 일대일 대응은 구분한다.
### 팀원4: 실패
실제 실패 사례와 공개 원본을 구분하여 조사 → 정상/실패 구간과 근거 수집 → 동일 정책의 sim/real 쌍 확인 → 기본 오차·지연·토크·균형 분석 → 기준선 보고서 승인 후 Gephi 분석으로 확장. 상세 절차는 FAILURE_ROADMAP.md.

## 6. 공통 데이터 계약 v0.1 제안
manifest 필드: schema_version, dataset_id, episode_id, segment_id, action_id, source_url, source_version, license, provenance(human_measured/robot_measured/retargeted/simulated/unknown), outcome(success/failure/unknown), outcome_evidence, robot_model, policy_id, pair_id, start_s, end_s, fps, joint_schema_id, units, frame_id, data_uri, sha256. 모르는 값은 null, 성공/실패는 unknown 허용. 시계열은 episode_id, timestamp_s, joint_id, position_rad, velocity_rad_s, target_rad, torque_nm, validity 등을 사용하고 없는 채널은 null. 좌표계와 quaternion 순서 명시. 원본 보존, 변환 이력 기록. 계약 변경은 버전과 migration 예제 포함 PR로 승인.

## 7. 협업 규칙
Issue 하나에 목표·입력·완료 기준·담당자 지정. 브랜치 `feat/issue-번호-설명` 또는 `analysis/issue-번호-설명`. 작은 PR, 최소 1명 교차 리뷰, CI(ruff/pytest), 재현 명령 및 실제 실행 결과 첨부. 데이터가 없으면 BLOCKED로 표시하고 합성 테스트를 실제 검증으로 표현하지 않는다. 분석 결과는 run_id, commit SHA, config, input hash, metrics, limitations을 기록한다. GitHub Projects에 Backlog/Ready/In progress/Review/Done/Blocked 운영.

## 8. 통합 게이트
G0: 모든 레포 clone 및 smoke test, 계약 승인. G1: 팀원1·2·4 데이터 목록과 접근성 검증. G2: 공통 행동 1종 end-to-end 테스트(실데이터 없으면 별도 합성 smoke). G3: 매칭 승인 목록과 실패 분석 결과 통합. G4: 장소별 필수 행동 커버리지·데이터 품질·시뮬 구현 난이도로 시나리오 선정. 일정과 수량은 G1 이후 합의한다.
