# Gephi 작업 흐름

실측 분석은 A03의 비교 가능 구간·신호 검토와 A04의 공통 프로필 승인 이후 시작한다. Phase 0의 WSL 내보내기 경로는 아래 합성 파일로 확인한다.

```bash
uv run --locked python -m g1_failure smoke
```

1. Windows에서 Gephi Desktop 설치 프로그램을 내려받아 실행하고 설치 버전을 기록한다. 이번 세션에서는 Windows 앱 실행과 설치 버전 확인이 불가능했다. [Gephi 공식 설치 안내](https://gephi.org/quickstart/)
2. WSL에서 생성한 파일을 승인된 경로로 옮기거나 Windows Explorer의 WSL 공유 위치에서 접근한다. Gephi에서 `graph.gexf`를 열거나 Data Laboratory의 Import Spreadsheet에서 `nodes.csv`, `edges.csv` 순서로 가져온다. 노드 수, 엣지 수, 방향, 부호와 가중치를 확인한다. SYNTHETIC_FIXTURE는 별도 프로젝트로 열어 실제 G1 결과와 혼동을 방지한다.
3. ForceAtlas2는 탐색용으로만 사용한다. 비교 시 동일 노드 ID·좌표·스타일을 사용하고 레이아웃 버전과 Gephi 버전을 기록한다. 크기는 추적 오차 또는 weighted degree, 색은 관절 영역·변화 부호 등 정해진 의미를 사용한다.
4. 중심성과 커뮤니티 계산에 사용한 파라미터·seed를 기록한다. 강도를 최단거리 통계에 넣을 때 거리 변환과 연결되지 않은 노드의 처리 방식을 남긴다. PNG/SVG와 `.gephi` 파일은 승인 저장 경로에 두고 run에 해시와 입력을 기록한다.

원본 시계열과 함께 추적 오차·접촉·명령·실패 이벤트를 확인한다. 프레임을 독립 표본으로 집계하지 않고 에피소드 단위 집계와 가능할 때 bootstrap 및 다중 비교 보정을 적용한다. 상관, 중심성, 시간 선행의 해석은 [비교 절차](NORMAL_FAILURE_COMPARISON.md)를 따른다.
