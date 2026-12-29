"""Success-graph helpers on synthetic inputs (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_failure.graph import success_graphs as sg
from g1_failure.validation import validate

ROOT = Path(__file__).parents[1]


def test_config_validates_and_defaults_match_failure_side():
    cfg = json.loads((ROOT / "configs" / "success_graphs.json").read_text(encoding="utf-8"))
    validate("success-graphs-config", cfg)
    base = json.loads(
        (ROOT / "configs" / "a04_failure_relations_exploratory.json").read_text(encoding="utf-8")
    )
    assert cfg["normal_cohort"] == "64" and cfg["primary_window"] == "B"
    assert sorted(cfg["cohorts"]["64"]) == sorted(base["normal"]["exclude_episodes"])
    assert set(cfg["cohorts"]["69"]) < set(cfg["cohorts"]["64"])
    assert set(cfg["cohorts"]["63"]) == set(cfg["cohorts"]["64"]) | {32}
    assert "judgements" not in cfg["base_inputs_used"]


def test_cohort_episodes():
    assert sg.cohort_episodes(range(10), [2, 5]) == [0, 1, 3, 4, 6, 7, 8, 9]


def test_window_bounds_and_empty_window():
    ep = SimpleNamespace(frame=np.arange(10, 20), stream_mode=np.array([1] * 5 + [2] * 5))
    mask = np.zeros(10, bool)
    mask[3:7] = True
    assert sg.window_bounds(ep, mask) == (13, 16, 4, [1, 2])
    assert sg.window_bounds(ep, np.zeros(10, bool)) == (None, None, 0, [])


def test_pick_columns():
    ep = SimpleNamespace(pick_start=250, pick_end=600)
    cols = sg.pick_columns(ep, 350, 50)
    assert cols == {
        "pick_start_frame": 250,
        "pick_end_frame": 600,
        "start_since_pick_s": 2.0,
        "pick_rel_start": round(100 / 350, 4),
    }
    empty = sg.pick_columns(ep, None, 50)
    assert empty["start_since_pick_s"] is None and empty["pick_rel_start"] is None
    assert empty["pick_start_frame"] == 250


def test_edge_rows_cover_upper_triangle():
    r = np.corrcoef(np.random.default_rng(0).standard_normal((50, 4)).T)
    r[0, 1] = r[1, 0] = np.nan
    rows = sg.edge_rows("w", ["a", "b", "c", "d"], r)
    assert len(rows) == 6
    assert rows[0]["r"] is None and rows[0]["fisher_z"] is None
    assert rows[1]["fisher_z"] == pytest.approx(np.arctanh(r[0, 2]))


def test_resolve_inputs_checks_sha(tmp_path):
    files = {}
    for name, fname in sg.INPUT_FILES.items():
        p = tmp_path / fname
        p.write_bytes(name.encode())
        files[name] = p
    import hashlib

    cfg = {
        "inputs": {
            k: {"path": "unused", "sha256": hashlib.sha256(k.encode()).hexdigest()}
            for k in sg.INPUT_FILES
        }
    }
    assert sg.resolve_inputs(cfg, tmp_path) == files
    cfg["inputs"]["episodes_jsonl"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        sg.resolve_inputs(cfg, tmp_path)


def test_compare_group_graph(tmp_path):
    r = np.corrcoef(np.random.default_rng(1).standard_normal((40, 3)).T)
    for name, m in (("a.csv", r), ("b.csv", r + 1e-15)):
        np.savetxt(tmp_path / name, m, delimiter=",", header="x,y,z", comments="")
    diff, same = sg.compare_group_graph(tmp_path / "a.csv", tmp_path / "b.csv")
    assert same and diff < 1e-12
