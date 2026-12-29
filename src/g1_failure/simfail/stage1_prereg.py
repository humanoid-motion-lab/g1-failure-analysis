"""Checks for the synthetic generation v2 stage 1 pre-registration config (no generation here).

A config with status FROZEN must have every decision CONFIRMED; a draft may hold PROPOSED values.
Holm cells must point at stage-1 target criteria and known causes; test counts must add up."""

from jsonschema import ValidationError

from g1_failure.validation import validate

REAL_ONLY = ("R4", "R7")


def pending_decisions(node, path=""):
    """Dotted paths of every decision object whose status is PROPOSED."""
    out = []
    if isinstance(node, dict):
        if set(node) == {"value", "status", "basis"}:
            return [path] if node["status"] == "PROPOSED" else []
        for key, value in node.items():
            out += pending_decisions(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            label = i
            if isinstance(value, dict):
                label = value.get("cause_id", value.get("criterion_id", i))
            out += pending_decisions(value, f"{path}[{label}]")
    return out


def check(config):
    """Schema plus cross-field rules. Returns the list of pending decisions."""
    validate("sim-v2-stage1-config", config)
    causes = [c["cause_id"] for c in config["causes"]]
    if len(set(causes)) != len(causes):
        raise ValidationError("cause_id values must be unique")
    criteria = {c["criterion_id"]: c for c in config["penalty"]["criteria"]}
    if len(criteria) != len(config["penalty"]["criteria"]):
        raise ValidationError("criterion_id values must be unique")
    targets = {k for k, c in criteria.items() if c["sim_status"] == "STAGE1_TARGET"}
    for k in targets:
        if criteria[k]["threshold"] is None:
            raise ValidationError(f"{k}: a stage-1 target criterion needs a threshold")
    counts = {}
    for fam in config["comparisons"]["holm_families"]:
        if "cells" in fam:
            cells = [tuple(c) for c in fam["cells"]]
        else:
            fam_causes = causes if fam["causes"] == "all" else fam["causes"]
            cells = [(r, c) for r in fam["criteria"] for c in fam_causes]
        for r, c in cells:
            if r not in targets:
                raise ValidationError(f"{fam['family_id']}: {r} is not a stage-1 target criterion")
            if c not in causes:
                raise ValidationError(f"{fam['family_id']}: unknown cause {c}")
        if len(set(cells)) != len(cells):
            raise ValidationError(f"{fam['family_id']}: repeated cell")
        counts[fam["family_id"]] = len(cells)
    n_tests = dict(config["comparisons"]["n_tests"])
    total = n_tests.pop("total")
    if n_tests != counts or total != sum(counts.values()):
        raise ValidationError(f"n_tests {config['comparisons']['n_tests']} != cells {counts}")
    for k in REAL_ONLY:
        if criteria[k]["sim_status"] != "REAL_ONLY_NOT_VALIDATED_IN_SIM":
            raise ValidationError(f"{k} must stay real-only in stage 1")
    pending = pending_decisions(config)
    if config["status"] == "FROZEN" and pending:
        raise ValidationError(f"FROZEN config has PROPOSED values: {pending}")
    return pending
