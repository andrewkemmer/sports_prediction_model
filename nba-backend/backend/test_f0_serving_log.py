"""What the NBA run log says about the clean-F0 coefficient that serves.

The served coefficient is one pooled fit over the whole decided history; the
mean is an unweighted average over expanding windows whose earliest members
train on few rows. This pins the sentence that keeps the two apart, and the
one that says the obvious consequence: with the term pinned, the published
card is the de-vigged price.
"""
from __future__ import annotations


try:  # run from nba-backend/backend, as the pipeline's own docstring says
    from master_pipeline import _f0_fold_evidence, _f0_serving_note
except ImportError:  # run from nba-backend
    from backend.master_pipeline import _f0_fold_evidence, _f0_serving_note


def _diag(**over):
    base = {
        "folds_scored": 87,
        "a_pinned_folds": 78,
        "bA_mean": 0.0019,
        "bA_row_weighted": 0.0,
        "bA_last_fold": 0.0,
    }
    base.update(over)
    return base


def test_the_evidence_line_separates_the_fold_mean_from_the_served_fit():
    line = _f0_fold_evidence({"bA": 0.0}, _diag())
    assert "b_A +0.0000 served" in line
    assert "pinned in 78/87 fold(s)" in line


def test_the_serving_note_says_the_card_is_the_price_when_pinned():
    note = _f0_serving_note({"bA": 0.0})
    assert note is not None
    assert "de-vigged price unchanged" in note
    assert "no model weight" in note


def test_the_serving_note_stays_quiet_when_the_term_carries_weight():
    assert _f0_serving_note({"bA": 0.41}) is None


def test_a_missing_coefficient_is_read_as_zero_not_a_crash():
    # An older artifact or a price-only run may not carry the keys at all.
    assert _f0_serving_note({}) is not None
    assert "b_A" in _f0_fold_evidence({}, {})
