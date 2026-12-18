# 실패 발생 방식 판정의 블라인드 한계와 다음 버전 규칙

## 현재(v1) 한계: 절차적 블라인드
`configs/taxonomy/review_clips.json`의 `clip_seed`와 `rerate.seed`가 공개 브랜치에 있다. 원본 릴리스와 코드가 있으면 클립 ID↔에피소드 대응표와 재판정 대상을 누구나 다시 계산할 수 있다.
따라서 v1의 블라인드는 기술적 차단이 아니라 **절차적 블라인드**다. 대응표는 계산할 수 있지만, 판정자와 재판정자는 판정을 마칠 때까지 대응표를 계산하거나 조회하지 않는다.
이미 생성한 클립은 다시 만들지 않는다(최종 run `20261218T053415Z-taxonomy-v1-clips-446e80db`).

## 다음 버전 규칙 제안
- config에는 seed 값 대신 seed의 SHA-256만 둔다(`clip_seed_sha256`, `rerate_seed_sha256`).
- 실제 seed는 admin 경로(`~/.local/share/humanoid-motion-lab/review-admin/<taxonomy 버전>/seeds.json`)에만 보관하고 저장소에 커밋하지 않는다.
- 클립 생성 도구는 admin 경로의 seed를 읽고, 그 SHA-256이 config 값과 같을 때만 실행한다. run.json에는 seed의 SHA-256만 기록한다.
- 판정 완료 후(판정 시트 검증 통과 뒤) seed를 공개해 재현성을 회복한다.
