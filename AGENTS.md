# g1-failure-analysis 작업 지침

- 이번 Phase 0에서는 환경과 계약, 합성 smoke만 작업한다. 원본 조사 시작은 별도 A01 지시에 따른다.
- 유효한 운영 지침은 docs/revisions/의 개정본과 docs/의 세부 계약이다. 루트의 초기 기획서는 원본으로 보존한다.
- 팀원 2는 정상 그래프, 팀원 4는 실패 그래프를 맡고 비교와 공통 그래프 프로필을 공동 검토한다.
- 모든 fixture를 SYNTHETIC_FIXTURE로 표기한다. 분석 단계·run ID별 새 출력 경로를 사용한다.
- 원본·개인정보·비밀·재배포 제한 파일을 저장소에 두지 않는다. 실제 로그 출처와 라이선스는 승인된 경로에서 관리한다.
- 변경 후 `uv run --locked ruff check .`, `uv run --locked pytest`를 실행한다.
- 원격 생성·초대·권한 변경·최초 push는 사용자 승인 후 수행한다.
