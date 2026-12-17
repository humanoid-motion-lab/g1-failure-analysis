# 팀 온보딩

대상 Organization 이름과 담당 저장소는 관리자에게 확인한다. GitHub 초대를 수락하고 2FA를 설정한다. 승인된 권한을 사용해 아래를 WSL2 Ubuntu 또는 Linux x86-64에서 진행한다.

1. `git --version`, `gh --version`, `uv --version`으로 설치를 확인한다. 빠진 도구만 해당 설치 가이드에 따라 설치하고 `uv python install 3.12`로 팀원 4 환경을 준비한다. 담당 저장소가 별도 Python 환경을 고정했다면 그 버전을 따른다. [환경 가이드](ENVIRONMENT_SETUP.md)
2. `gh auth status`로 인증을 확인한다. 필요한 경우 `gh auth login -h github.com --web`을 실행한다. `gh api --paginate user/orgs --jq '.[].login'`으로 승인된 Organization 접근을 확인한다.
3. 아래 예시의 `ORG`와 `REPO`를 승인된 이름으로 바꾼다. 저장소 초기 push 이후 `gh repo clone "${ORG}/${REPO}"`, `cd "$REPO"`로 이동하고 `uv sync --locked`를 실행한다.
4. `gh issue create`로 목표·입력 버전과 라이선스·담당자·완료 기준을 기록한다. 발급된 번호에 맞춰 `git switch -c analysis/issue-23-a01`을 실행한다. 코드 변경은 `feat/issue-23-설명` 형식을 사용한다.
5. 저장소 루트에서 Codex 세션을 열고 `AGENTS.md`, 계약 버전, 해당 Issue 및 [개정 프롬프트](revisions/CODEX_PROMPTS.md)를 읽도록 요청한다. 한 단계의 입력, 결과, 완료 기준과 범위를 함께 지정한다.
6. [데이터 계약](DATA_CONTRACT.md), `motion-contracts` 승인 태그 또는 SHA와 [그래프 공통 계약](JOINT_GRAPH_CONTRACT.md)을 확인한다. 합성 데이터에 SYNTHETIC_FIXTURE를 표기하고 원본 로그와 인증 정보는 승인된 외부 경로에 저장한다.
7. `uv run --locked ruff check .`와 `uv run --locked pytest`를 실행한다. 팀원 4는 `bash scripts/verify_phase0.sh`로 합성 엔드투엔드 검증도 실행한다. 분석 접근 제한, 입력 부족과 미실행 검증을 PR에 기록한다.
8. `git status --short`로 포함 파일을 검토하고 작업 브랜치를 커밋한다. 최초 push 작업에 필요한 사용자 승인을 받은 뒤 `git push -u origin HEAD`, `gh pr create --base main`을 실행한다. PR에는 Issue, 명령, 커밋, 입력·결과 해시, 테스트 결과와 제한을 추가한다. 승인된 작업 브랜치에 push하고 최소 한 명의 교차 리뷰를 받는다.
9. 승인된 PR, run ID, 계약·패키지 버전과 허용된 결과 저장 경로를 수신 팀원에게 전달한다. 팀원 1·2는 구간 및 근거를 팀원 3에 전달한다. 팀원 2·4는 동일 엔진과 프로필을 고정하고 결과를 서로 전달해 비교 적격성과 A05 결과를 공동 승인한다. 팀원 4는 A06 후보를 통합 팀에 전달한다. [비교 인계 항목](NORMAL_FAILURE_COMPARISON.md)

GitHub Projects 상태는 Backlog, Ready, In progress, Review, Done, Blocked를 사용한다. 단계 등록부의 상태는 해당 Issue 및 승인 run과 함께 갱신한다.
