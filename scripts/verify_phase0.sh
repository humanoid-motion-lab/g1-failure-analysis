#!/usr/bin/env bash
set -euo pipefail

uv sync --locked
uv run --locked python -c 'import numpy, pandas, pyarrow, scipy, networkx, matplotlib, pytest, ruff, jsonschema'
uv run --locked ruff check .
uv run --locked pytest
uv run --locked python -m g1_failure validate manifest tests/fixtures/synthetic_manifest.json
uv run --locked python -m g1_failure validate joint-graph-config configs/joint_graph.draft.json
uv run --locked python -m g1_failure smoke
bash scripts/check_cli.sh
