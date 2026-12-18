# 개발 환경

WSL2 Ubuntu 24.04.4 x86-64에서 Python 3.12.14, uv 0.12.8, Git 2.43.0, GitHub CLI 2.45.0을 사용했다. 시스템 Python은 3.12.3이다. 원본 가이드의 Python 3.11은 설치된 인터프리터에서 찾을 수 없었고 네트워크 DNS 제한이 있었다. Python 3.12로 선정해 lock과 CI에 반영했다. 분석 및 CI 대상은 Linux x86-64이며 Windows에서는 WSL2를 사용한다. Windows 호스트 버전 조회는 WSL interop 제한으로 미확인이다.

1. Windows에서 WSL2 Ubuntu를 준비하고 프로젝트를 WSL 파일시스템 아래에 Clone한다. Ubuntu 사용자 공간에서 실행한다. [Microsoft WSL 설치](https://learn.microsoft.com/windows/wsl/install)
2. `git --version`, `gh --version`, `uv --version`을 실행한다. 기존 도구를 사용하고 빠진 도구만 설치한다. Git·GitHub CLI는 Ubuntu 패키지나 공식 배포본을 사용하고, uv는 공식 설치 안내를 따른다. [uv 설치](https://docs.astral.sh/uv/getting-started/installation/)
3. 3.12가 없으면 네트워크 접근이 가능한 환경에서 `uv python install 3.12`를 실행한다. `uv sync --locked`로 `.venv`와 잠금 의존성을 준비한다.
4. `bash scripts/verify_phase0.sh`를 실행한다. GPU는 합성 그래프와 기본 통계 경로에 필요하지 않다. Linux 헤드리스 플롯 저장은 추후 `MPLBACKEND=Agg`를 사용한다.
5. git worktree에서는 메인 저장소의 `.venv`를 쓰지 않는다. worktree 안에서 `uv sync --locked`로 별도 `.venv`를 만들거나 `UV_PROJECT_ENVIRONMENT`로 다른 경로를 지정한다. 메인 `.venv`를 지정하면 프로젝트 설치 경로가 worktree로 바뀐다.

이번 세션의 기본 uv 캐시 위치는 읽기 전용이었다. 기존 PyPI 캐시 사본을 쓰기 가능한 임시 경로로 옮겨 네트워크 없이 검증했다. 새 환경의 통상적인 설치에는 의존성 다운로드가 필요하다. 실제 검증 범위는 [검증 기록](../reports/PHASE0_VALIDATION.md)에 있다.

Windows Gephi 설치 여부와 버전은 확인되지 않았다. [Gephi 절차](GEPHI_WORKFLOW.md)에서 수동 설치와 파일 열기 방법을 확인한다.
