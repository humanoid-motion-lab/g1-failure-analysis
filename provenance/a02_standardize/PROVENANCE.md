# standardize_full.py 보존 기록

`standardized_joint_series.parquet`(A02 표준화 결과)을 만든 스크립트를 원본 그대로 보존한다. 코드는 한 글자도 고치지 않았다.

## 이 스크립트는 보존용이다
- 실행 경로(`python -m g1_failure` 명령)나 테스트에 연결하지 않는다. 저장소 린트(ruff)에서도 `provenance/`는 제외했다(`pyproject.toml`의 `extend-exclude`). 원본을 고치지 않기 위해서다.
- 원본에서 parquet을 다시 만드는 명령은 아직 구현하지 않았다.

## 원본
- 원래 경로: `~/humanoid-motion-lab/g1-failure-analysis/outputs/A02/20261218T000332Z-e1ffa8b5-full/standardize_full.py` (형제 저장소 체크아웃의 run 폴더, git에 들어 있지 않음. 읽기 전용으로 복사만 했다)
- 원본 SHA-256: `ccc1f57372b86676f97abb360b3ba62eee6f3ec2573f8b588878dfcf51380355`
- 복사본(`provenance/a02_standardize/standardize_full.py`) SHA-256: `ccc1f57372b86676f97abb360b3ba62eee6f3ec2573f8b588878dfcf51380355`. 원본과 같다(`cmp`로 바이트 단위 일치 확인, 2026-12-29).
- 크기: 6,243 bytes. 같은 run의 run.json `generated_files`에도 이 파일이 같은 SHA-256으로 기록돼 있다.

## 이 스크립트로 만든 run
- run 폴더: `20261218T000332Z-e1ffa8b5-full` (analysis_id A02, executed_at 2026-12-18T00:03:32Z)
- run.json의 `git_commit_sha`: `ca73e6251036a14096d9d758a725cd8a27a4a7cd` (형제 저장소). 스크립트 자체는 그 커밋에 들어 있지 않고 run 폴더에만 있었다.
- run.json의 `command`: `standardize_full.py`. 스크립트는 인자 세 개(원본 데이터 폴더, A01 run 폴더, 출력 폴더)를 받는다. 실제 인자 값은 run.json에 기록돼 있지 않다.
- config: `outputs/A02/20261218T000332Z-e1ffa8b5-full/preprocessing_config.json`, SHA-256 `fe7bf530caa442ecd53e1035921bc91395506b3d758f7775be496c137daf5de2`
- 환경: Python 3.12.14, uv.lock SHA-256 `24ae6f90db610cafe17dafcfc21a27b50a6b90061de4e5a0051934fca1381d7d`
- 주요 산출물: `standardized_joint_series.parquet`, SHA-256 `351859eb33d9abc71209619f5209626001c0d559c0103d3c5d3fbe94a1bdae86`(119,825,511 bytes). 같은 run에서 `frame_derivatives.parquet`, `standardized_episode_manifest.csv`, `preprocessing_validation.json`, `A02_FULL_REPORT.md`도 나왔다.

## 입력
### 원본 데이터
- `mncai/G1_Dex3_Trash_LocoManipulation`, revision `353a0bfd9c375685de3076f60012db5425779005`(Apache-2.0)의 `data/chunk-000/episode_*.parquet` 118개, `meta/info.json`, `meta/episodes.jsonl`. 스크립트가 원본 폴더에서 직접 읽는다.

### A01 보조 파일 세 개 (복사하지 않음)
데이터에서 나온 파일이라 저장소에 넣지 않고 경로와 SHA-256만 적는다. 모두 `~/humanoid-motion-lab/g1-failure-analysis/outputs/A01/20261217T094305Z-445668ed-scale/` 안에 있다.

| 파일 | SHA-256 | 크기 | run.json 입력 목록 |
|---|---|---|---|
| `download_inventory.json` | `0e0a9dbd554f966369fa8abd30b2673575be9720d6b6d92fd0892ecea4eccc87` | 164,150 bytes | 있음(같은 SHA) |
| `joint_mapping.csv` | `9f8787e38c8639ed0c6eba08391bad5f58bdf1f1925bdb4af5fbcc5b7ffd9b64` | 874,339 bytes | 있음(같은 SHA) |
| `schema_probe_full.json` | `04861aefd13278681d73f581fe20cd2fec26677d5cb05c98cba4688d883e1e1b` | 8,113 bytes | **없음**. 스크립트는 읽지만 run.json `inputs`에 빠져 있다. SHA는 2026-12-29에 지금 파일로 계산한 값이며, 실행 당시와 같다는 기록은 없다 |
