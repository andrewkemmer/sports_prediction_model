"""What the NHL run log says about the clean-D0 coefficients that serve."""
from __future__ import annotations

try:
    from master_pipeline import _f0_fold_evidence, _f0_serving_note
except ImportError:
    from backend.master_pipeline import _f0_fold_evidence, _f0_serving_note


def _diag(**over):
    base = {
        "folds_scored": 97,
        "a_pinned_folds": 0,
        "bA_mean": 0.1572,
        "bA_row_weighted": 0.1551,
        "bA_last_fold": 0.4059,
    }
    base.update(over)
    return base


def test_the_evidence_line_reports_the_served_fit_and_fold_mean():
    line = _f0_fold_evidence({"bA": 0.0}, _diag())
    assert "b_A +0.0000 served" in line
    assert "+0.1572 mean" in line
    assert "+0.1551 row-weighted" in line
    assert "+0.4059 last fold" in line
    assert "0/97 fold(s)" in line


def test_the_serving_note_says_the_card_is_the_price_when_pinned():
    note = _f0_serving_note({"bA": 0.0})
    assert note is not None
    assert "de-vigged price unchanged" in note


def test_the_serving_note_stays_quiet_when_the_term_carries_weight():
    assert _f0_serving_note({"bA": 0.4136}) is None


def test_a_missing_coefficient_is_read_as_zero_not_a_crash():
    assert _f0_serving_note({}) is not None
    assert "b_A" in _f0_fold_evidence({}, {})
