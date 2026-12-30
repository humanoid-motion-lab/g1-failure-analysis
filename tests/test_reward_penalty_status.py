"""Reward-penalty status page helpers (SYNTHETIC_FIXTURE strings only)."""

from g1_failure.graph import reward_penalty_status as rps


def test_owner_names_never_reach_the_page():
    assert rps.owner_ko("team-member-2-somebody (reward owner)") == "팀원 2"
    assert rps.owner_ko("team member 2 PoC") == "팀원 2"
    assert rps.owner_ko("team member 4 (team lead)") == "팀원 4"


def test_cited_decisions_are_letters_a_to_o():
    ids = {i for *_, ids in rps.GLANCE for i in ids} | {
        i for _, ids, _, _ in rps.PRINCIPLES for i in ids
    }
    assert ids <= set("ABCDEFGHIJKLMNO")
    assert len(rps.PRINCIPLES) == 5 and len(rps.FOLLOW_UPS) == 4


def test_page_text_uses_team_numbers_only():
    text = " ".join(" ".join(map(str, r)) for r in rps.GLANCE + rps.PRINCIPLES + rps.FOLLOW_UPS)
    assert "팀원" in text and "team-member-" not in text
