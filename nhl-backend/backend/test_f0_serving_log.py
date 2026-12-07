"""What the NHL run log says about the clean-F0 coefficients that serve.

The 2026-12-06 run shipped a log line reading

    b_A +0.4136, b_SI +0.0000 pinned at 0 (vendor disagreement anti-predicts)

while 40 of the run's 97 scored folds put positive weight on the vendor and
the fold mean was +0.0411. Both statements were true of different fits: the
served coefficient is one pooled fit over 4,471 games, the mean is an
unweighted average over expanding windows whose earliest members train on a
few hundred rows. A reviewer reading "anti-predicts" would conclude the
vendor had been tested and rejected, which is not what 40 positive folds say.

These pin the two sentences that keep that apart, and the one that says the
obvious consequence: with every term pinned, the published card is the
de-vigged price.
"""
from __future__ import annotations

try:  # run from nhl-backend/backend, as the pipeline's own docstring says
    from master_pipeline import _f0_fold_evidence, _f0_serving_note
except ImportError:  # run from nhl-backend
    from backend.master_pipeline import _f0_fold_evidence, _f0_serving_note


def _diag(**over):
    base = {
        "folds_scored": 97,
        "a_pinned_folds": 0,
        "si_pinned_folds": 57,
        "bA_mean": 0.1572,
        "bA_row_weighted": 0.1551,
        "bA_last_fold": 0.4059,
        "bSI_mean": 0.0411,
        "bSI_row_weighted": 0.0401,
        "bSI_last_fold": 0.0,
    }
    base.update(over)
    return base


def test_the_evidence_line_separates_the_fold_mean_from_the_served_fit():
    line = _f0_fold_evidence({"bA": 0.0, "bSI": 0.0, "si_used": True}, _diag())
    # The served value, the unweighted mean, the row-weighted mean and the
    # last fold all appear, so +0.0411 cannot be read as the weight served.
    assert "b_SI +0.0000 served" in line
    assert "+0.0411 mean" in line
    assert "+0.0401 row-weighted" in line
    assert "+0.0000 last fold" in line
    assert "57/97 fold(s)" in line


def test_the_evidence_line_reports_the_incumbent_mean_and_pin_count():
    line = _f0_fold_evidence(
        {"bA": 0.4136, "bSI": 0.0, "si_used": True}, _diag())
    assert "b_A +0.4136 served" in line
    assert "+0.1572 mean" in line
    assert "pinned in 0/97 fold(s)" in line


def test_the_evidence_line_says_when_no_vendor_term_exists():
    line = _f0_fold_evidence(
        {"bA": 0.4136, "bSI": 0.0, "si_used": False}, _diag())
    assert "no vendor term identified" in line
    assert "b_SI" not in line


def test_the_serving_note_says_the_card_is_the_price_when_everything_is_pinned():
    note = _f0_serving_note({"bA": 0.0, "bSI": 0.0, "si_used": True})
    assert note is not None
    assert "de-vigged price unchanged" in note
    assert "no model or vendor weight" in note


def test_the_serving_note_stays_quiet_when_a_term_carries_weight():
    assert _f0_serving_note({"bA": 0.4136, "bSI": 0.0, "si_used": True}) is None
    assert _f0_serving_note({"bA": 0.0, "bSI": 0.12, "si_used": True}) is None


def test_the_serving_note_names_the_missing_vendor_column():
    note = _f0_serving_note({"bA": 0.0, "bSI": 0.0, "si_used": False})
    assert note is not None
    assert "no vendor term was identified" in note


def test_a_missing_coefficient_is_read_as_zero_not_a_crash():
    # An older artifact or a price-only run may not carry the keys at all.
    assert _f0_serving_note({"si_used": False}) is not None
    assert "b_A" in _f0_fold_evidence({}, {})
