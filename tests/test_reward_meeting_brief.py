"""Meeting-brief helpers on synthetic inputs (SYNTHETIC_FIXTURE)."""

import numpy as np

from g1_failure.graph import reward_meeting_brief as rb

# SYNTHETIC_FIXTURE: a tiny markdown document with two sections and tables
DOC = """# title

## 1. first

| a | b |
|---|---|
| x \\| y | **bold** `code` |
| 2 | 3 |

## 2. second

- item

| c |
|---|
| <z> |
"""


def test_sections_and_tables():
    sec = rb.md_sections(DOC)
    assert list(sec) == ["1. first", "2. second"]
    rows = rb.md_tables(sec["1. first"])[0]
    assert rows == [{"a": "x | y", "b": "**bold** `code`"}, {"a": "2", "b": "3"}]
    assert rb.md_tables(sec["2. second"])[0] == [{"c": "<z>"}]


def test_inline_escapes_then_formats():
    assert rb.inline("**a** `b` <c>") == "<b>a</b> <code>b</code> &lt;c&gt;"


def test_leaks_ignore_image_payloads():
    assert rb.leaks("data:image/png;base64,Y2xpcA== ok") == []
    assert rb.leaks("see /home/user and clip_3a") == ["/home/", "clip_3a"]
    assert rb.leaks("reward cap (clip)") == []


def test_matrix_agreement():
    rng = np.random.default_rng(0)  # SYNTHETIC_FIXTURE
    a = rng.uniform(-1, 1, (6, 6))
    a = (a + a.T) / 2
    out = rb.matrix_agreement(a, a)
    assert out["pearson"] > 0.999 and out["sign_agreement"] == 1.0
    assert out["top10_overlap"] == 10 and out["n_pairs"] == 15
