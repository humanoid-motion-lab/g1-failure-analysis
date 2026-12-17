# Codex 실행 프롬프트 개정 1

[원본 프롬프트](../../CODEX_PROMPTS.md)의 범위 제한과 검토 절차를 유지한다.

## P0 — 환경 및 Organization

승인된 Organization과 공개 범위를 확인한 뒤 기존 저장소를 재사용하라. 제안 목록은 .github, motion-contracts, human-motion-analysis, g1-success-analysis, human-g1-matching, g1-failure-analysis, g1-graph-core, g1-graph-comparison, motion-integration이다. 원격 생성, 초대, 권한 변경, 최초 push는 작업별 사용자 승인 후 수행하라. Phase 0에서 공통 그래프 엔진과 비교는 규격과 합성 테스트까지만 진행하라.

## P1 — 담당 저장소 시작

[온보딩](../TEAM_ONBOARDING.md)을 따라 담당 저장소와 계약 버전을 확인하라. 팀원 2는 정상 행동·정상 그래프, 팀원 4는 실패 행동·실패 그래프를 담당한다. 공동 승인한 동일 그래프 엔진과 프로필을 고정하라.

## P2 — 팀원 4의 A01

[다음 단계 문서](../../reports/NEXT_PHASE_PLAN.md)의 A01 프롬프트를 사용하라.

## P3 — 단계 반복

A02~A06 중 명시된 한 단계만 수행하라. [등록부](../ANALYSIS_REGISTRY.md)의 선행 조건, 승인 커밋과 run ID를 확인하라. A05는 팀원 2·4 합의에 따라 [비교 절차](../NORMAL_FAILURE_COMPARISON.md)를 적용하고 A06에는 비교 승인 run을 전달하라. 데이터가 부족하면 실측 결과를 BLOCKED로 표시하라.

## P4 — A04 그래프 인계

정상과 실패 담당자는 각각 승인된 시계열 및 공통 프로필을 기반으로 같은 버전의 `g1-graph-core`에서 결과를 생성하라. 그래프, 입력 해시, 코드 버전과 Gephi 레이아웃 식별자를 전달하라. 합성·실측과 Gephi GUI 검증 여부를 실행 기록에 명시하라.
