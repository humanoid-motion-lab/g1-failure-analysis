# Codex 실행 프롬프트 모음

## P0 — Organization 및 공통 환경 초기화 (관리자)
```text
너는 G1 행동 데이터 분석 프로젝트의 개발 인프라 담당자다. Windows+WSL2 Ubuntu, uv, GitHub CLI 기반으로 진행한다. 기존 환경과 인증을 확인하되 불필요한 재설치를 하지 마라. Organization 이름은 사용자에게 확인하고 실제 존재 및 권한을 확인하라. Organization 생성/팀원 초대/유료 설정/공개 전환은 임의 수행하지 말고 필요한 웹 UI 절차를 안내하라. 승인된 Organization에만 private 저장소 .github, motion-contracts, human-motion-analysis, g1-success-analysis, human-g1-matching, g1-failure-analysis, motion-integration을 생성하라. 기존 레포가 있으면 덮어쓰지 마라. TEAM_GUIDE.md 계약과 구조를 반영하라. Python 3.11+uv 공통 환경, ruff, pytest, CI, AGENTS.md, README, .gitignore, Issue/PR 템플릿, 작은 합성 fixture를 구축하라. 계약 JSON Schema와 유효/무효 예제 테스트를 구현하라. 원본 데이터 및 비밀은 커밋하지 마라. 생성 전 계획과 대상 목록을 제시하고 승인 후 실행하라. 실제 clone/sync/test 결과와 권한 제한, 미실행 항목을 보고하라. 학습·대량 다운로드는 하지 마라.
```

## P1 — 팀원 공통 레포 시작
```text
TEAM_GUIDE.md를 읽고 내 담당 저장소 [REPO]만 작업하라. motion-contracts의 승인 버전을 확인하고 고정하라. Issue를 만들고 작업 브랜치를 생성하라. uv 환경과 src/tests/configs/scripts/reports를 구축하고 CLI --help 및 합성 smoke test를 실행하라. README에 데이터 출처, 라이선스, 실행 명령, 출력 스키마, 미확인 사항을 기록하라. 실제 데이터는 접근 허용 범위에서 작은 샘플만 사용하라. 합성/실측을 구분하라. 테스트와 diff 검토 후 PR을 생성하고 main에 직접 push하지 마라. 권한이 없으면 로컬 결과와 필요한 명령을 보고하라.
```

## P2 — 팀원4 첫 실행: 실패 데이터 조사
```text
내 담당은 g1-failure-analysis다. FAILURE_ROADMAP.md의 A01만 진행하라. ASAP/RAPT/SAGE/RoboColosseum/Unitree 공식 자료와 원본 데이터 링크를 조사하고 접근 가능 여부, 라이선스, 로봇 모델, 실측/시뮬/변환, 실패 근거, 정책 ID, 정상 대응 데이터, sim-real 쌍의 근거를 기록하라. 논문에서 실패를 보고한 것과 실제 실패 로그를 다운로드할 수 있는 것을 분리하라. 가능한 경우 허용된 소량 원본의 스키마와 파일 해시를 검증하라. failure_manifest.csv, source_review.md, schema_probe.json, 테스트를 작성하라. 미확인 값은 null/unknown. 원본 미확보 시 BLOCKED를 명시하라. Gephi, 학습, 대량 다운로드는 아직 진행하지 마라. Issue/branch/PR 및 재현 명령을 남겨라.
```

## P3 — 분석 단계 반복용 (A02~A06)
```text
FAILURE_ROADMAP.md의 [A02/A03/A04/A05/A06 중 하나]만 실행하라. 이전 단계의 승인된 commit과 run_id를 입력으로 고정하라. 시작 전 입력/가정/완료 기준/필요 데이터/출력 경로를 제시하라. 기존 분석 결과는 수정하지 말고 새 run_id로 저장하라. 계약 검증, 작은 fixture 테스트, 허용된 실데이터 실행을 구분하라. 실제 데이터가 부족하면 BLOCKED 및 합성 smoke 결과를 별도 보고하라. run.json, config, input hash, metrics, figures, summary, 테스트를 남겨라. 관측된 관계를 인과로 확정하지 마라. Issue와 분석 브랜치로 작업하고 PR에 재현 명령 및 제한 사항을 기록하라. 다음 단계는 승인 전 실행하지 마라.
```

## P4 — Gephi 전환 전용 (A04)
```text
A03 승인 결과를 확인하고 Gephi 분석을 시작하라. URDF 구조 그래프, 정상 기능 그래프, 실패 기능 그래프, 차이 그래프를 분리하라. 관절 노드와 엣지 정의, 행동 구간, 신호 선택, 결측 처리, 상관 방법, 표본 수, 임계값 민감도를 명시하라. NetworkX로 nodes.csv, edges.csv, GEXF를 생성하고 노드 ID 일치/중복/유효 가중치 테스트를 작성하라. 정상과 실패는 동일 노드 좌표로 비교하도록 설정을 기록하라. Gephi GUI를 직접 실행할 수 없으면 Windows에서 import 및 SVG/PNG 저장 절차를 제공하고 GUI 검증을 완료했다고 주장하지 마라. 상관·중심성은 실패 원인 후보이며 원본 시계열과 교차 검증하라. 실제 원본 미확보 시 합성 그래프만 별도로 생성하라.
```
