# 다음 단계 — A01

A01의 공개 자료 검토는 사용자 착수 지시 후 로컬에서 진행 가능하다. 원격 Issue·PR에는 확정된 Organization, 저장소, 접근 권한이 필요하다. 원본 접근과 실측 실패 판정이 확인될 때까지 A02~A06 실측 실행은 대기한다. 정상 그래프는 팀원 2가 담당하며, 이후 팀원 2·4가 공통 엔진과 프로필을 승인하고 A05를 공동 수행한다.

## 다음 Codex 프롬프트

```text
현재 작업은 g1-failure-analysis의 A01에 한정한다. docs/revisions/FAILURE_ROADMAP.md,
docs/ANALYSIS_REGISTRY.md, docs/DATA_CONTRACT.md, 원본 FAILURE_ROADMAP.md의 조사 후보를
확인하라. ASAP, RAPT, SAGE, RoboColosseum, Unitree의 공식 문서와 원본 로그 링크를 조사하고,
출처·버전·라이선스·접근 여부·로봇 모델과 실측/시뮬/변환·성공/실패 근거·정책 ID를 기록하라.
논문·영상 근거만 있으면 EVIDENCE_ONLY, 판정 근거가 부족하면 UNKNOWN을 사용하라. 동일
정책·명령·행동·초기 조건·로봇 구성 및 대응 실행 근거가 있는 검증 로그만 Sim-to-Real 쌍으로
분류하라. 허용된 소량 원본이 있으면 스키마와 SHA-256을 검사하라. failure_manifest.csv,
source_review.md, schema_probe.json, 재현 명령과 run.json을 남겨라. 원본 미확보 시 실측
후속 분석을 BLOCKED로 표시하라. 원격 접근과 권한이 승인된 경우에만 Issue·브랜치·PR을
사용하라. 대량 다운로드, A02~A06, Gephi, 시뮬레이션과 학습은 시작하지 마라.
```
