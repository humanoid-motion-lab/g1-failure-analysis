# 분석 실행과 재현성

분석 단계별로 Issue·브랜치·승인된 입력 버전·run을 연결한다. [단계 등록부](ANALYSIS_REGISTRY.md)에서 실행 조건을 확인하고 단계별 필요 데이터, 사용 근거, 실측 비교 가능성 및 완료 기준을 PR에 기록한다. 실제 입력이 부족하면 `BLOCKED`로 기록한다.

## 실행 경로

`outputs/<analysis_id>/<run_id>/`를 매번 새로 생성한다. Phase 0에서는 `uv run --locked python -m g1_failure smoke`가 UTC 시각과 UUID로 새 경로를 만들고 합성 그래프, CSV/GEXF, 설정 스냅샷, lock 사본과 run.json을 저장한다. 동일 입력 재실행도 새 run에 보관한다. 수동 편집이 필요하면 새 run으로 기록한다.

| run.json 필드 | 의미 |
|---|---|
| analysis_id, run_id, executed_at | 단계, 실행 식별자, UTC 오프셋이 포함된 실행 시각 |
| git_commit_sha | 실행한 커밋. 커밋 없는 합성 테스트에서만 null 허용 |
| data_category, inputs | 출처 분류, 각 입력 출처·버전·SHA-256 |
| config, command | 스냅샷 상대 경로·해시 및 실제 실행 인수. 설정에 알고리즘 seed 포함 |
| environment | Python, 플랫폼과 잠금 의존성의 경로·해시 |
| results, generated_files | 상태·요약, 생성 파일의 상대 경로 및 SHA-256. 자기 참조가 생기는 run.json은 파일 해시 목록에서 제외 |
| tests, limitations, next_stage_ready | 실제 테스트 결과·근거, 미실행 및 한계, 다음 단계 적격성 |

향후 실제 실행은 승인된 커밋에서 실행하고 작업 트리 청결 여부를 검토한다. 허용된 원본과 대형 결과는 승인 외부 위치에 보관한다. 보고서에서 `run_id`, 입력·출력 해시 및 접근 경로를 연결하고 small fixture 및 검토용 요약은 PR에 첨부한다. 반복 실행의 기준 결과가 어느 run인지 승인 PR에 남긴다. 팀원 2·4의 공통 비교는 양측 승인 run과 엔진·프로필 해시를 참조한다.
