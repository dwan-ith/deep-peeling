"""Evaluation integrity: missing data must never become a matched baseline."""
import json

import numpy as np
import pytest

from experiments import realbench as rb


def test_missing_matched_rows_fail(tmp_path):
    with pytest.raises(ValueError, match="Matched deep rows missing"):
        rb.load_matched_rows(tmp_path / "missing.npz", {})


def test_cache_checks_budget_and_revision(tmp_path):
    p = tmp_path / "rows.npz"
    meta = {"source_sha256": "abc", "limit_s": 60}
    X = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    np.savez_compressed(p, X=X, metadata=json.dumps(meta))
    assert np.array_equal(rb.load_matched_rows(p, meta), X)
    for changed in ({**meta, "limit_s": 1800}, {**meta, "source_sha256": "def"}):
        with pytest.raises(ValueError, match="provenance mismatch"):
            rb.load_matched_rows(p, changed)


def test_report_excludes_stale_rows_and_deduplicates_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "OUT", str(tmp_path))
    monkeypatch.setattr(rb, "provenance", lambda *args: {"limit_s": 60, "source_sha256": "current"})
    row = {"bench": "iscas85", "circuit": "c17", "variant": "split_terms", "seed": 0,
           "limit_s": 60, "source_sha256": "current", "proven_nontrivial": 2,
           "nontrivial_outputs": 2, "proven_nontrivial_not_full": 0, "seconds": 1,
           "membership_queries": 4}
    rows = [row, row, {**row, "source_sha256": "old", "variant": "stale"},
            {**row, "limit_s": 1800, "variant": "wrong_budget"}]
    with open(rb.jsonl("iscas85"), "w") as fh:
        fh.write("\n".join(json.dumps(r) for r in rows))
    rb.report("iscas85")
    text = (tmp_path / f"ISCAS85_{rb.RUN_TAG.upper()}.md").read_text(encoding="utf-8")
    assert text.count("| c17 | split_terms |") == 1
    assert "stale" not in text and "wrong_budget" not in text


def test_unknown_variant_is_rejected_before_loading():
    with pytest.raises(ValueError, match="Unknown variant"):
        rb.one("iscas85", "c17", "typo", 0)
