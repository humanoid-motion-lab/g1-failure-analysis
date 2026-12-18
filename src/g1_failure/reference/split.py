"""Normal reference split: validation and the guard that keeps failure episodes out."""

import json
from pathlib import Path

from jsonschema import ValidationError

from g1_failure.validation import validate


class ForbiddenEpisodeError(ValueError):
    """Raised when code asks for an episode outside the allowed split members."""


def load_split(path):
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    validate("reference-split", split)
    confirm, reference = set(split["confirm"]), set(split["reference"])
    if confirm & reference:
        raise ValidationError(f"confirm and reference overlap: {sorted(confirm & reference)}")
    low, high = split["forbidden_range"]
    members = confirm | reference
    clash = sorted(e for e in members if low <= e <= high)
    if clash:
        raise ValidationError(f"split members inside forbidden range: {clash}")
    expected = set(range(min(members), low))
    if members != expected:
        raise ValidationError(
            f"split must cover {min(members)}..{low - 1} exactly; "
            f"missing {sorted(expected - members)}, extra {sorted(members - expected)}"
        )
    return split


def require_allowed(episodes, split, roles):
    """Return the sorted episodes if all belong to the given split roles, else raise."""
    allowed = set().union(*(set(split[role]) for role in roles))
    low, high = split["forbidden_range"]
    episodes = sorted(int(e) for e in episodes)
    forbidden = [e for e in episodes if low <= e <= high]
    if forbidden:
        raise ForbiddenEpisodeError(f"episodes {forbidden} are in the forbidden range")
    outside = [e for e in episodes if e not in allowed]
    if outside:
        raise ForbiddenEpisodeError(f"episodes {outside} are not in roles {roles}")
    return episodes


def flagged(split, flag):
    return sorted(int(e) for e, flags in split["flags"].items() if flag in flags)
