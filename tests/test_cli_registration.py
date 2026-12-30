"""CLI registration regressions (web conflict resolutions dropped or reordered CLI blocks).

Cases: 8c6627b duplicated an import and dropped the envelope-freeze-merge `return`;
bdd4c61 left two parse_args calls (failure-apply registered too late) and dropped the
review-consistency `return`.
"""

import argparse
import inspect
import json
import re
from pathlib import Path

import pytest

import g1_failure.__main__ as cli
from g1_failure.application import gate

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = sorted(
    [
        "validate",
        "smoke",
        "frame-channels",
        "review-clips",
        "review-validate",
        "envelope-calibrate",
        "envelope-freeze",
        "envelope-freeze-merge",
        "envelope-confirm",
        "review-consistency",
        "failure-apply",
        "l1-reference",
        "cause-features",
        "failure-relations",
        "sim-failure-relations",
        "graph-features",
        "window-similarity",
        "failure-type-graphs",
        "success-graphs",
        "motion-coordination",
        "urdf-coordination",
        "motion-coordination-stage2",
        "graph-null-checks",
        "p1-order-checks",
        "interaction-checks",
        "review-replay",
        "review-gui",
        "sim-generate",
        "sim-calibrate",
        "penalty-normal-recalibrate",
        "penalty-failure-check",
        "penalty-type-map",
    ]
)


class Captured(Exception):
    pass


def registered_commands(monkeypatch):
    """Sub-commands present on the parser at the moment main() parses arguments."""

    def capture(self, args=None, namespace=None):
        raise Captured(self)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(Captured) as caught:
        cli.main(["validate"])
    parser = caught.value.args[0]
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return sorted(action.choices)


def test_single_parse_args_call():
    assert inspect.getsource(cli.main).count("parse_args(") == 1


def test_registered_commands_match_expected_and_handlers(monkeypatch):
    registered = registered_commands(monkeypatch)
    assert registered == EXPECTED
    handled = set(re.findall(r'args\.operation == "([a-z0-9-]+)"', inspect.getsource(cli.main)))
    assert handled | {"smoke"} == set(registered)  # smoke is the final else branch


@pytest.mark.parametrize("command", EXPECTED)
def test_every_command_help_exits_zero(command):
    with pytest.raises(SystemExit) as caught:
        cli.main([command, "--help"])
    assert caught.value.code == 0


def test_failure_apply_reaches_the_judgement_gate(tmp_path):
    config = json.loads((ROOT / "configs" / "failure_application.json").read_text())
    config["frozen_config"]["path"] = str(ROOT / config["frozen_config"]["path"])
    config["taxonomy"]["path"] = str(ROOT / config["taxonomy"]["path"])
    config["l1_normal_reference"]["path"] = str(ROOT / config["l1_normal_reference"]["path"])
    config["judgements"]["path"] = str(tmp_path / "missing.csv")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(gate.FailureDataLocked):
        cli.main(["failure-apply", "--config", str(path), "--output-root", str(tmp_path)])


@pytest.mark.parametrize(
    "argv, target, attribute",
    [
        (["envelope-freeze-merge", "run"], cli.calibrate_v2, "freeze_merge"),
        (["review-consistency", "--judgements", "j.csv"], cli.consistency, "run"),
        (["failure-apply"], cli.failure_apply, "run"),
        (["l1-reference"], cli.l1_reference, "run"),
        (["envelope-confirm"], cli.confirm, "run"),
        (["sim-generate"], cli.sim_generate, "run"),
        (["sim-calibrate"], cli.sim_calibrate, "run"),
        (["penalty-normal-recalibrate"], cli.penalty_normal, "run"),
        (["penalty-failure-check"], cli.penalty_failure, "run"),
        (["penalty-type-map"], cli.penalty_types, "run"),
    ],
)
def test_handlers_return_without_falling_through(monkeypatch, argv, target, attribute):
    def fall_through(*args, **kwargs):
        raise AssertionError("handler fell through to the smoke branch")

    monkeypatch.setattr(target, attribute, lambda *a, **k: {})
    monkeypatch.setattr(cli, "smoke", fall_through)
    cli.main(argv)
