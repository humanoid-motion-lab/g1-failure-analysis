# GitHub Organization

GitHub CLI 로컬 계정은 인증 상태 검사에서 토큰이 무효로 보고됐고 `gh api`는 연결에 실패했다. 연결된 GitHub 도구에서 동일 계정의 Organization 목록과 멤버십 목록을 조회한 결과 둘 다 0개였다. 이는 해당 계정 연결에서 확인된 범위이며, 가칭의 전역 사용 가능 여부와 기존 저장소 존재 여부는 미확인이다.

## 웹에서 생성

1. 대상 GitHub 계정으로 로그인해 프로필 → **Settings** → **Access** 섹션의 **Organizations** → **New organization**으로 이동한다.
2. 승인받은 이름, 연락 이메일과 소유 유형을 입력하고, 확정된 요금제를 선택해 화면의 검증 및 생성을 완료한다. 이름과 요금제는 사용자 확인을 거친다.
3. **People**에서 승인된 계정을 초대하고, 담당 저장소에는 필요 범위에서 Write를 부여한다. 공통 계약·엔진·비교 저장소는 PR 기반 공동 검토를 적용한다.
4. 인증된 터미널에서 `gh auth login -h github.com --web`, `gh auth status`, `gh api --paginate user/orgs --jq '.[].login'`, `gh repo list "$ORG" --limit 100`으로 접근과 중복을 확인한다.
5. 승인된 목록 중 빠진 저장소만 Private으로 생성한다. 팀원 초대, 권한 변경과 최초 push는 각각 대상 확인 후 진행한다. 플랜에 따라 main PR·CI ruleset을 적용할 수 있는지 확인하고, 제약이 있으면 팀 규칙으로 운영한다. [GitHub Organization 생성 안내](https://docs.github.com/en/organizations/collaborating-with-groups-in-organizations/creating-a-new-organization-from-scratch)

기본 제안은 9개 Private 저장소다. `.github`, `motion-contracts`, `human-motion-analysis`, `g1-success-analysis`, `human-g1-matching`, `g1-failure-analysis`, `g1-graph-core`, `g1-graph-comparison`, `motion-integration`. 담당 및 의존성은 [개정 팀 가이드](revisions/TEAM_GUIDE.md)를 따른다.

현재 경로의 `.git`은 빈 읽기 전용 마운트다. 같은 경로에서 Git 메타데이터를 쓸 수 있는 환경이 확보되면 `git status`로 재확인하고, 저장소가 여전히 없을 때만 `git init -b main`을 실행한다. 첫 커밋에는 원본 기획서를 별도 커밋으로 남긴 뒤 개정본 및 Phase 0 산출물을 후속 커밋으로 기록할 수 있다.

현재 루트에서 Git을 초기화할 수 없는 동안 `outputs/phase0-history.bundle`에 원본 기획서 커밋과 Phase 0 개정 커밋을 보관한다. 별도 탐색 디렉터리에서 `git clone <저장소 루트>/outputs/phase0-history.bundle phase0-review`로 이력을 검토할 수 있다. 이 접근은 현재 작업 디렉터리의 Git 마운트를 변경하지 않는다.

## main 브랜치 보호와 병합 규칙 (2026-12-18 적용)

| 저장소 | 필요 승인 | 새 커밋 시 승인 무효화 | 필수 CI | 최신 main 반영(strict) | force push·삭제 | 관리자 강제 |
|---|---|---|---|---|---|---|
| g1-failure-analysis | 1 | 예 | `validate` | 아니오 | 금지 | 아니오 |
| motion-contracts | 2 | 예 | `validate` | 아니오 | 금지 | 아니오 |

- main에는 PR로만 병합한다. PR 작성자는 자기 PR을 승인할 수 없다.
- 관리자 우회(관리자 강제 꺼짐)는 리뷰어가 없거나 CI 환경이 고장 난 긴급 상황에만 쓴다. 사용하면 해당 PR에 사유를 남긴다.
- PR은 main만 base로 연다. 스택이 필요하면 아래 PR이 main에 병합된 뒤 다음 PR을 연다.
- 병합은 필수 리뷰어의 승인을 받은 뒤에만 한다. 기능 브랜치(다른 PR의 head)로의 병합은 하지 않는다.
- 한 저장소에서 여러 에이전트 세션이 같은 계정으로 GitHub 작업(PR 생성·병합·설정 변경)을 하지 않는다.
- 충돌 해결·병합 커밋(GitHub 웹의 Update branch 포함) 후에는 scripts/verify_phase0.sh 전체를 실행하거나 CI 결과를 확인한 뒤 진행한다.
- PR 충돌은 GitHub 웹에서 해결하지 않는다. PR 작성자(또는 작성자의 작업 세션)가 로컬에서 해결하고 scripts/verify_phase0.sh 전체를 실행한 뒤 push한다. 웹 충돌 해결로 생긴 사례: 8c6627b(import 중복), bdd4c61(parse_args 중복).
- 2026-12-18 기록: #3·#4·#5가 리뷰 없이 기능 브랜치로 병합되고 #6이 승인 없이 main에 병합되어, 위 규칙으로 바꾸고 해당 내용을 main 대상 PR로 다시 검토한다.

## PR 단위 (2026-12-18, #14 병합 이후 적용)
- PR은 단계가 끝났을 때만 연다. 단계 안의 작업은 한 브랜치에 계속 커밋하고 push만 한다.
- 사전 등록의 증거는 push된 커밋의 시각이다. 무언가를 고정하면 바로 push하고, 그 커밋 SHA를 `docs/STATUS.md`에 기록한다.
- 남은 PR: ① 판정 보조 단계(`feat/judging-replay`), ② 판정 결과·실패 적용 결과, ③ 최종 보고서. 그 밖의 PR은 팀원 4가 요청할 때만 연다.
- 이유: PR이 잦으면 리뷰 부담이 커지고, 새 커밋이 승인을 무효화하며, 병합 충돌이 반복됐다.
- 병합은 사람이 하고, push 전에는 `bash scripts/verify_phase0.sh` 전체를 실행한다(기존 규칙 유지).
