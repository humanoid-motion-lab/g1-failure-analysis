# Phase 0 검증 기록

**PARTIAL** · 2026-12-17 KST. 로컬 환경, 공통 계약, 합성 실행 및 온보딩을 검증했다. 현재 루트의 Git 메타데이터 쓰기와 GitHub 원격 운영, 팀 계약 승인이 남아 있다.

## 검증 결과

| 항목 | 상태 | 근거 |
|---|---|---|
| WSL2, Python, uv | PASS | Ubuntu 24.04.4 x86-64/WSL2, CPython 3.12.14, uv 0.12.8 |
| 가상환경 및 잠금 의존성 | PASS | `uv venv --offline`, `uv sync --offline --locked`. 프로젝트 포함 27개 설치 |
| 라이브러리 import | PASS | NumPy 2.5.5, Pandas 3.0.6, PyArrow 25.0.1, SciPy 1.18.1, NetworkX 3.7, Matplotlib 3.11.2, Pytest 9.2.0, Ruff 0.16.7, jsonschema 4.26.0 |
| Pytest | PASS | 20 passed |
| Ruff | PASS | `ruff check .` All checks passed |
| 공통 계약 | PASS (로컬) | 6개 JSON Schema 구조, 합성 manifest·공통 프로필, 유효/무효 분류와 대응 레코드 검증. 팀 승인 미실행 |
| 합성 CSV/GEXF | PASS | NetworkX GEXF 재로딩 및 Nodes/Edges CSV 개수 일치, 2개 노드와 1개 엣지 |
| GitHub Actions 정적 검토 | PASS | YAML 파싱, push/PR 트리거, contents read, Action SHA 및 sync/lint/test/smoke 명령 검토 |
| GitHub 호스팅 Actions 실행 | NOT_RUN | 원격 저장소와 최초 push 승인 대기 |
| Git 상태 및 원격 확인 | BLOCKED | `git status`, `git remote -v`, `git rev-parse --verify HEAD`는 저장소 부재로 종료. `git init -b main`은 루트의 `.git` 읽기 전용으로 실패 |
| GitHub CLI 인증 및 조회 | BLOCKED | 계정 토큰 무효 보고, GitHub API 연결 실패. 동일 계정 GitHub 연결 도구의 Organization 및 멤버십 목록은 둘 다 0개 |
| Gephi Windows Desktop | NOT_RUN | Windows interop 차단으로 설치·버전·GUI import 미확인 |
| A01~A06 실측 실행 | NOT_RUN | Phase 0 범위에 따라 합성 검증만 수행 |

실행 기록은 로컬 `outputs/PHASE0/20261217T083545Z-ba5ca95692fd4028afda38bf2d5130c1/run.json`에 있다. 이 run의 개발 루트 commit SHA는 null이다. 원본 기획 문서 세 개의 SHA-256은 작업 전후 동일하다.

## 설계 변경 및 현재 환경과의 차이

| 원래 기획 | Phase 0 개정 |
|---|---|
| 팀원 2는 실측 정상 행동 분석, 팀원 4는 실패 및 그래프 비교 | 팀원 2 정상 그래프, 팀원 4 실패 그래프, A05는 공동 적격성 검토와 비교 승인 |
| 저장소 7개, A05는 독립 분석 후보 | `g1-graph-core`와 `g1-graph-comparison`을 포함한 9개. 엔진·프로필 버전 고정, 양측 run 인계와 공통 비교 규격 설계 |
| Python 3.11 공통 제안 | 인터프리터 가용성에 따라 Python 3.12 및 Linux x86-64로 고정. 온라인 새 설치와 호스팅 CI는 미검증 |
| `schemas/`, `artifacts/`, `reports/<run_id>/` | 스키마는 패키지 설치에 포함하고 루트 `contracts/`에서 연결. 검증 산출물은 `outputs/<analysis_id>/<run_id>/`, 검토 보고는 `reports/` |
| 초기 문서의 A04 합성 진행 허용 | 합성 smoke와 실측/Gephi 승인 게이트를 구분해 상태를 관리 |
| 기본 uv 캐시와 온라인 레지스트리 | 기본 캐시 읽기 전용 및 DNS 접근 제한으로 임시 캐시 사본·기존 PyPI wheel 메타데이터로 잠금 생성. 최종 lock은 표준 PyPI 주소와 해시를 포함하며 일반 프로젝트 구성에서 `--offline --locked` 검증 |
| 원본 문서 갱신과 Git 이력 | 루트의 원본 3개는 그대로 보존하고 `docs/revisions/`에 개정본 배치. 별도 스냅샷에서 원본과 Phase 0을 두 커밋으로 보존하는 Git 번들을 제공 |

통합 게이트 G0에는 Organization 구성, 모든 저장소 Clone/스모크 및 공통 계약 승인이 남아 있다. Phase 0 합성 그래프의 결과는 실측 수집, G1 비교 또는 Gephi 분석 결과로 집계하지 않는다.
