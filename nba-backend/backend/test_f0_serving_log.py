"""What the NBA run log says about the clean-F0 coefficients that serve.

The 2026-12-06 run shipped a log line reading

    b_A +0.0000 pinned at 0 (incumbent disagreement anti-predicts),
    b_SI +0.0000 pinned at 0 (vendor disagreement anti-predicts)

while the same run's monitor artifact recorded ``bSI_mean`` +0.1409 and only
2 of 87 folds pinned. Both statements were true of different fits: the
served coefficient is one pooled fit over 4,006 games, the mean is an
unweighted average over expanding windows whose earliest members train on
~950 rows. A reviewer reading "anti-predicts" would conclude the vendor had
been tested and rejected, which is not what 85 positive folds say.

These pin the two sentences that keep that apart, and the one that says the
obvious consequence: with every term pinned, the published card is the
de-vigged price.
"""
from __future__ import annotations

import pytest

try:  # run from nba-backend/backend, as the pipeline's own docstring says
    from master_pipeline import _f0_fold_evidence, _f0_serving_note
except ImportError:  # run from nba-backend
    from backend.master_pipeline import _f0_fold_evidence, _f0_serving_note


def _diag(**over):
    base = {
        "folds_scored": 87,
        "a_pinned_folds": 78,
        "si_pinned_folds": 2,
        "bA_mean": 0.0019,
        "bA_row_weighted": 0.0,
        "bA_last_fold": 0.0,
        "bSI_mean": 0.1409,
        "bSI_row_weighted": 0.0999,
        "bSI_last_fold": 0.0,
    }
    base.update(over)
    return base


def test_the_evidence_line_separates_the_fold_mean_from_the_served_fit():
    line = _f0_fold_evidence({"bA": 0.0, "bSI": 0.0, "si_used": True}, _diag())
    # The served value, the unweighted mean, the row-weighted mean and the
    # last fold all appear, so +0.1409 cannot be read as the weight served.
    assert "b_SI +0.0000 served" in line
    assert "+0.1409 mean" in line
    assert "+0.0999 row-weighted" in line
    assert "+0.0000 last fold" in line
    assert "2/87 fold(s)" in line
    assert "78/87 fold(s)" in line


def test_the_evidence_line_reports_the_incumbent_pin_count():
    line = _f0_fold_evidence({"bA": 0.41, "bSI": 0.0, "si_used": True}, _diag())
    assert "b_A +0.4100 served" in line
    assert "pinned in 78/87 fold(s)" in line


def test_the_evidence_line_says_when_no_vendor_term_exists():
    line = _f0_fold_evidence({"bA": 0.41, "bSI": 0.0, "si_used": False}, _diag())
    assert "no vendor term identified" in line
    assert "b_SI" not in line


def test_the_serving_note_says_the_card_is_the_price_when_everything_is_pinned():
    note = _f0_serving_note({"bA": 0.0, "bSI": 0.0, "si_used": True})
    assert note is not None
    assert "de-vigged price unchanged" in note
    assert "no model or vendor weight" in note


def test_the_serving_note_stays_quiet_when_a_term_carries_weight():
    assert _f0_serving_note({"bA": 0.41, "bSI": 0.0, "si_used": True}) is None
    assert _f0_serving_note({"bA": 0.0, "bSI": 0.12, "si_used": True}) is None


def test_the_serving_note_names_the_missing_vendor_column():
    note = _f0_serving_note({"bA": 0.0, "bSI": 0.0, "si_used": False})
    assert note is not None
    assert "no vendor term was identified" in note


def test_a_missing_coefficient_is_read_as_zero_not_a_crash():
    # An older artifact or a price-only run may not carry the keys at all.
    assert _f0_serving_note({"si_used": False}) is not None
    assert "b_A" in _f0_fold_evidence({}, {})
