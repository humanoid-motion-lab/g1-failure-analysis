"""SYNTHETIC_FIXTURE tests of the interaction-checks helpers and the input format check."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import ValidationError

from g1_failure.graph import interaction_checks as ic
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/a04_interaction_exploratory.json").read_text(encoding="utf-8"))
JOINTS = ("ja", "jb", "jc")


def _write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(header)
        w.writerows(rows)


def _success_run(tmp_path, windows_columns=None, drop_edge=False):
    spec = CFG["success_run"]
    d = tmp_path / "run"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"analysis_id": "A04", "results": {"status": "PASS"}}))
    (d / "summary.json").write_text(json.dumps({"normal_cohort": "64", "primary_window": "B"}))
    cols = windows_columns or spec["windows_columns"]
    rows = []
    for e in (1, 2):
        base = {
            "window_id": f"normal-{e:03d}-B",
            "episode": e,
            "anchor": "a",
            "phase": "pick",
            "first_frame": 10,
            "last_frame": 209,
            "n_frames": 200,
            "stream_modes": "1",
            "kept": "True",
            "invalid_joints": "",
            "pick_start_frame": 0,
            "pick_end_frame": 400,
            "start_since_pick_s": 0.2,
            "pick_rel_start": 0.025,
        }
        rows.append([base.get(c, "") for c in cols])
    _write(d / "windows.csv", cols, rows)
    edges = []
    for e in (1, 2):
        for a, b in (("ja", "jb"), ("ja", "jc"), ("jb", "jc")):
            edges.append([f"normal-{e:03d}-B", a, b, 0.5, 0.549])
    if drop_edge:
        edges = edges[1:]
    _write(d / "window_edges.csv", spec["edges_columns"], edges)
    _write(
        d / "window_features.csv",
        ["window_id", "episode", "mean_clustering", "global_efficiency"],
        [["normal-001-B", 1, 0.1, 0.2], ["normal-002-B", 2, 0.1, 0.2]],
    )
    return d


def test_config_validates():
    validate("interaction-config", CFG)
    assert CFG["match"]["seconds_range"] == [1.46, 4.82]
    assert CFG["match"]["min_matched_normal"] == 30
    assert len(CFG["success_run"]["windows_columns"]) == 14
    bad = json.loads(json.dumps(CFG))
    bad["match"]["primary"] = "relative"
    with pytest.raises(ValidationError):
        validate("interaction-config", bad)


def test_check_success_run_accepts_expected_format(tmp_path):
    d = _success_run(tmp_path)
    assert ic.check_success_run(d, CFG["success_run"], JOINTS, [1, 2]) == []


def test_check_success_run_reports_differences(tmp_path):
    d = _success_run(tmp_path, windows_columns=CFG["success_run"]["windows_columns"][:10])
    problems = ic.check_success_run(d, CFG["success_run"], JOINTS, [1, 2])
    assert len(problems) == 1 and "windows.csv columns differ" in problems[0]
    (tmp_path / "x").mkdir()
    d2 = _success_run(tmp_path / "x", drop_edge=True)
    problems = ic.check_success_run(d2, CFG["success_run"], JOINTS, [1, 2, 3])
    assert any("episodes differ" in p for p in problems)
    assert any("without 3 edges" in p for p in problems)
    (d2 / "window_features.csv").unlink()
    assert ic.check_success_run(d2, CFG["success_run"], JOINTS, [1, 2])[0].startswith("missing")


def test_r_from_edges_and_region_cells():
    rows = [
        {"window_id": "w", "joint_a": "ja", "joint_b": "jb", "r": "0.5"},
        {"window_id": "w", "joint_a": "ja", "joint_b": "jc", "r": "-0.2"},
        {"window_id": "w", "joint_a": "jb", "joint_b": "jc", "r": "0.1"},
    ]
    r = ic.r_from_edges(rows, JOINTS)["w"]
    assert r[0, 1] == r[1, 0] == 0.5 and r[2, 2] == 1.0
    cells = ic.region_cells(r, ["A", "A", "B"], ["A", "B"])
    assert cells == pytest.approx(
        {"cell:A|A": 0.5, "cell:A|B": 0.15, "cell:B|B": np.nan}, nan_ok=True
    )


def test_label_perm_test_finds_effect_and_null():
    rng = np.random.default_rng(1)
    label = np.array([1.0] * 15 + [0.0] * 30)
    cov = [rng.normal(size=45), rng.normal(size=45)]
    y = 2.0 * label + 0.3 * cov[0] + rng.normal(scale=0.5, size=45)
    b, p = ic.label_perm_test(y, label, cov, 499, 3)
    assert b == pytest.approx(2.0, abs=0.5) and p < 0.01
    _, p0 = ic.label_perm_test(rng.normal(size=45), label, cov, 499, 3)
    assert p0 > 0.01


def test_mantel_and_welch():
    rng = np.random.default_rng(2)
    n = 8
    iu = np.triu_indices(n, k=1)
    node = rng.normal(size=n)
    a = np.abs(np.add.outer(node, node))[iu]
    rho, p = ic.mantel(a, 2 * a + 0.01 * rng.normal(size=len(a)), n, 499, 4)
    assert rho > 0.95 and p < 0.05
    za = rng.normal(1.0, 1.0, size=(20, 3))
    zb = rng.normal(0.0, 1.0, size=(25, 3))
    assert np.all(ic.welch_t(za, zb) > 0)
    assert ic.group_abs_r(np.full((4, 2), np.arctanh(-0.3))) == pytest.approx([0.3, 0.3])


def test_verdict_rules():
    assert ic.m1_verdict(0.01, 0.2, [0.1, 0.3], True, 0.05) == "차이 있음(잠정)"
    assert ic.m1_verdict(0.01, 0.2, [0.1, -0.3], True, 0.05) == "차이 불안정"
    assert ic.m1_verdict(0.2, 0.2, [0.1], True, 0.05) == "차이 확인 안 됨"
    assert ic.m1_verdict(0.01, 0.2, [0.1], False, 0.05) == "주 분석 안 함(기술 통계만)"
    assert ic.m2_verdict(0.01, -0.4, [-0.1, -0.2], True, 0.05) == "관련 있음(잠정)"
    assert ic.m2_verdict(0.01, -0.4, [0.1], True, 0.05) == "관련 불안정"
    assert ic.in_range(1.46, 1.46, 4.82) and not ic.in_range(4.83, 1.46, 4.82)
    assert not ic.in_range(None, 0, 1)


def test_v2_config_validates_and_keeps_v1():
    """The v2 config adds only M1c and the documented fields (reads configs only, no data)."""
    root = Path(__file__).resolve().parents[1]
    v1 = json.loads((root / "configs/a04_interaction_exploratory.json").read_text("utf-8"))
    v2 = json.loads((root / "configs/a04_interaction_exploratory_v2.json").read_text("utf-8"))
    validate("interaction-config", v2)
    changed = {k for k in v2 if v2.get(k) != v1.get(k)}
    assert changed == {"run_label", "description", "session_control", "limitations"}
    assert v2["limitations"][: len(v1["limitations"])] == v1["limitations"]
    assert v2["description"].startswith(v1["description"])
    bad = dict(v2, session_control=dict(v2["session_control"], comparison="other"))
    with pytest.raises(ValidationError):
        validate("interaction-config", bad)


def test_combine_m1_m1c_rules():
    yes, no, uns = ic.M1_YES, ic.M1_NO, "차이 불안정"
    assert ic.combine_m1_m1c(yes, 0.3, yes, 0.1) == ic.JOINT_SESSION
    assert ic.combine_m1_m1c(yes, 0.3, yes, -0.1) == yes
    assert ic.combine_m1_m1c(yes, -0.3, no, 0.0) == ic.JOINT_FAILURE
    assert ic.combine_m1_m1c(yes, 0.3, uns, 0.2) == yes
    assert ic.combine_m1_m1c(no, 0.0, yes, 0.2) == no
    assert ic.combine_m1_m1c(uns, 0.1, no, 0.0) == uns
