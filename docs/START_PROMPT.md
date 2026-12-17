# Codex 시작 프롬프트 — 팀원 4

아래 내용을 저장소 루트에서 Codex에 전달한다.

```text
내 담당 저장소는 g1-failure-analysis다. README.md, AGENTS.md, docs/revisions/의 개정본,
docs/TEAM_ONBOARDING.md, docs/ANALYSIS_REGISTRY.md, reports/NEXT_PHASE_PLAN.md를 읽어라.
WSL2 또는 Linux에서 기존 Git, gh, uv와 Python 3.12를 확인한다. 처음 Clone한 경우 uv sync --locked로
환경을 구축한다. 이미 검증된 환경은 재사용한다.

첫 Issue 초안은 “A01 — G1 실패 출처 및 원본 로그 접근성 조사”다. 입력 후보, 공식 근거, 접근과
라이선스, 실측 분류, 작업 범위, 산출물, 완료 기준 및 검토자를 기록한다. 착수 지시 후
reports/NEXT_PHASE_PLAN.md의 A01 프롬프트를 실행하고 승인된 Issue의 작업 브랜치를 사용한다.

논문·영상만 있는 증거, 다운로드 허용 원본, 실측 여부, 실패 판정 및 Sim-to-Real 대응 근거를
구분한다. 접근 권한을 확인한 소량 표본에 한해 입력 스키마와 SHA-256을 검증한다.
failure_manifest.csv, source_review.md, schema_probe.json, run.json과 재현 명령을 남긴다.
실측 원본이 없으면 후속 실측 분석을 BLOCKED로 기록한다.

변경 검증은 uv run --locked ruff check . 및 uv run --locked pytest를 사용하고
합성·실측, 로컬·호스팅 결과를 각각 남긴다. 수신 팀원에게 승인 PR·commit·run ID와
계약/설정·입출력 해시·허용 위치·한계를 전달한다. 팀원 2에 정상 비교 조건과 데이터 요구를
공유하되 A02~A06, Gephi, 대량 다운로드와 학습은 후속 승인 단계에 둔다.
```
