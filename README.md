# G1 실패 행동 분석

인간 모션과 실제 Unitree G1 행동을 연결해 학습 가능한 행동을 검증하는 프로젝트의 팀원 4 개발 루트다. 현재 Phase 0에서는 공통 계약, 실행 기록, CPU 기반 합성 그래프 검증 경로를 준비한다. 적용 장소와 업무는 미정이다.

## 팀원 4 시작하기

Organization 초대를 수락하고 접근을 확인한 뒤 Clone한다.

```bash
gh auth status
gh repo clone humanoid-motion-lab/g1-failure-analysis
cd g1-failure-analysis
```

저장소 루트에서 [Codex 시작 프롬프트](docs/START_PROMPT.md)를 전달한다. 첫 단계는 A01 출처 조사다.
실패 관절 그래프와 정상·실패 공동 비교의 인계 기준은 [공통 그래프 계약](docs/JOINT_GRAPH_CONTRACT.md)과
[비교 절차](docs/NORMAL_FAILURE_COMPARISON.md)를 따른다.

## 환경과 합성 검증

```bash
uv sync --locked
uv run --locked python -m g1_failure --help
bash scripts/verify_phase0.sh
```

Linux x86-64 (WSL2 Ubuntu 포함), Python 3.12를 사용한다. 합성 산출물은 `outputs/PHASE0/<run_id>/`에 저장된다. 데이터 출처와 라이선스 등급은 [데이터 계약](docs/DATA_CONTRACT.md)에서 관리한다. Gephi Desktop 설치 및 버전은 이번 환경에서 미확인이다.

- [팀 온보딩](docs/TEAM_ONBOARDING.md) · [환경](docs/ENVIRONMENT_SETUP.md) · [Organization](docs/ORGANIZATION_SETUP.md)
- [공통 그래프 계약](docs/JOINT_GRAPH_CONTRACT.md) · [정상·실패 비교](docs/NORMAL_FAILURE_COMPARISON.md) · [Gephi](docs/GEPHI_WORKFLOW.md)
- [분석 절차](docs/ANALYSIS_WORKFLOW.md) · [단계 등록부](docs/ANALYSIS_REGISTRY.md)
- [검증 기록](reports/PHASE0_VALIDATION.md) · [다음 단계](reports/NEXT_PHASE_PLAN.md)

원본 [TEAM_GUIDE.md](TEAM_GUIDE.md), [FAILURE_ROADMAP.md](FAILURE_ROADMAP.md), [CODEX_PROMPTS.md](CODEX_PROMPTS.md)는 보존된다. 현재 역할과 절차는 [개정본](docs/revisions/)을 적용한다.
