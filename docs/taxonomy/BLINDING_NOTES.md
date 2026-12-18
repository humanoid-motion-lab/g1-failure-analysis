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

## 판정 신뢰도 확인 방식 변경 (2026-12-18)
taxonomy v1(`configs/taxonomy/failure_mode.json`, SHA-256 `52dcf7fc7e3350e0922f198aaaf8831979e8be888b12d1ac7933f343fe347e48`)은 수정하지 않는다. taxonomy의 `rerating` 항목(팀원 2 재판정, 축별 Cohen's κ)은 아래 방식으로 대체하고, 그 사실을 이 문서에 기록한다.

1. **두 번째 판정자 재판정은 하지 않는다.** 재판정용 시트(review-admin의 `rerate/`)는 쓰지 않는다.
2. **신호 일치도 점검:** [signal_consistency.json](../../configs/taxonomy/signal_consistency.json)에 범주별로 신호에서 예상되는 패턴을 판정 결과를 보기 전에 고정한다. 판정 시트 병합 결과와 대조해 불일치를 **목록으로만** 보고한다. 불일치로 판정을 고치지 않고, 불일치 목록을 분석 입력으로 쓰지 않는다.
3. **자기 재판정:** 37건 판정을 마친 날로부터 3일 이상 지난 뒤, 기존 재판정 대상과 같은 8건(`outputs/A01/20261218T053415Z-taxonomy-v1-clips-446e80db/admin/rerate_selection.csv`)을 판정자 본인이 다시 판정한다.
   - 순서는 새 seed로 섞는다. seed 값은 review-admin 경로에만 두고, 저장소에는 SHA-256만 기록한다(위 "다음 버전 규칙 제안"과 같은 방식).
   - 첫 판정 시트와 신호 일치도 결과는 재판정이 끝날 때까지 다시 보지 않는다.
   - 결과는 축별 일치율과 Cohen's κ로 보고한다. 같은 판정자의 반복 일치도이므로 판정자 간 신뢰도로 쓰지 않는다.
4. **한계:** 자기 재판정은 판정자 개인의 일관성만 보여 준다. 신호 일치도는 신호로 볼 수 있는 범주에만 적용되며(봉투 위치·자세는 신호 없음), 신호와 영상이 다른 것을 측정하므로 불일치가 곧 오판은 아니다.
