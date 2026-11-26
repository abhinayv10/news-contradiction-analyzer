import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import labels as L  # noqa: E402

TEXT_A = "Acme Corp reported revenue of $4.2 billion for the third quarter.\nShares rose 3%."
TEXT_B = "Acme's third-quarter revenue came in at $4.1 billion, the company said."


# --- spans ------------------------------------------------------------------
def test_find_span_tolerates_whitespace_differences():
    start, end = L.find_span("revenue of $4.2   billion\nfor the", TEXT_A)
    assert TEXT_A[start:end].split() == "revenue of $4.2 billion for the".split()


def test_find_span_is_literal_not_regex():
    assert L.find_span("$4.2", TEXT_A) is not None
    assert L.find_span("4x2", TEXT_A) is None          # '.' must not match any char


def test_find_span_missing_or_empty():
    assert L.find_span("revenue of $5 billion", TEXT_A) is None
    assert L.find_span("   ", TEXT_A) is None


# --- records ----------------------------------------------------------------
def test_make_record_valid():
    r = L.make_record("acme-q3", "revenue of $4.2 billion", "revenue came in at $4.1 billion",
                      "conflict", "metric", "me", TEXT_A, TEXT_B)
    assert r["label"] == "conflict" and r["offsets_a"] and r["offsets_b"]


@pytest.mark.parametrize("label,ctype,span_a,annot,msg", [
    (None, "metric", "revenue of $4.2 billion", "me", "label"),
    ("maybe", "metric", "revenue of $4.2 billion", "me", "label"),
    ("agree", None, "revenue of $4.2 billion", "me", "claim_type"),
    ("agree", "metric", "revenue of $9 billion", "me", "not found"),
    ("agree", "metric", "revenue of $4.2 billion", "", "annotator"),
])
def test_make_record_rejects_bad_input(label, ctype, span_a, annot, msg):
    with pytest.raises(ValueError, match=msg):
        L.make_record("acme-q3", span_a, "revenue came in at $4.1 billion", label, ctype, annot,
                      TEXT_A, TEXT_B)


def test_no_default_label():
    """The tool must never pre-fill a label: a record without one is invalid."""
    rec = {"pair_id": "acme-q3", "span_a": "x", "span_b": "y", "label": None,
           "claim_type": "metric", "annotator": "me"}
    assert any("label" in e for e in L.validate_record(rec, None, None))


def test_records_roundtrip_and_delete(tmp_path):
    r1 = L.make_record("acme-q3", "Shares rose 3%", "the company said", "unverifiable", "event", "me",
                       TEXT_A, TEXT_B)
    r2 = L.make_record("acme-q3", "revenue of $4.2 billion", "$4.1 billion", "conflict", "metric", "me",
                       TEXT_A, TEXT_B)
    L.append_record(r1, L.PRIMARY_FILE, tmp_path)
    L.append_record(r2, L.PRIMARY_FILE, tmp_path)
    assert [r["id"] for r in L.load_records(L.PRIMARY_FILE, tmp_path)] == [r1["id"], r2["id"]]
    assert L.delete_record(r1["id"], L.PRIMARY_FILE, tmp_path)
    assert [r["id"] for r in L.load_records(L.PRIMARY_FILE, tmp_path)] == [r2["id"]]
    assert not L.delete_record("nope", L.PRIMARY_FILE, tmp_path)


def test_article_pair_roundtrip_and_no_overwrite(tmp_path):
    L.save_article_pair("acme-q3", TEXT_A, TEXT_B, {"url_a": "u1"}, base=tmp_path)
    ta, tb, meta = L.load_article_pair("acme-q3", base=tmp_path)
    assert (ta, tb, meta["url_a"]) == (TEXT_A, TEXT_B, "u1")
    assert L.list_article_pairs(tmp_path) == ["acme-q3"]
    with pytest.raises(FileExistsError):
        L.save_article_pair("acme-q3", TEXT_A, TEXT_B, {}, base=tmp_path)
    with pytest.raises(ValueError):
        L.save_article_pair("Bad ID!", TEXT_A, TEXT_B, {}, base=tmp_path)


def test_missing_texts_load_as_none(tmp_path):
    """A fresh clone has meta.json but no article texts (they are not committed)."""
    d = L.save_article_pair("acme-q3", TEXT_A, TEXT_B, {}, base=tmp_path)
    (d / "a.txt").unlink()
    (d / "b.txt").unlink()
    ta, tb, _ = L.load_article_pair("acme-q3", base=tmp_path)
    assert ta is None and tb is None


# --- agreement ----------------------------------------------------------------
def test_kappa_textbook_example():
    # 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> p_o 0.7, p_e 0.5, kappa 0.4
    a = ["agree"] * 25 + ["conflict"] * 25
    b = ["agree"] * 20 + ["conflict"] * 5 + ["agree"] * 10 + ["conflict"] * 15
    assert L.cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_perfect_and_chance():
    a = ["agree", "conflict", "unverifiable"] * 4
    assert L.cohen_kappa(a, a) == pytest.approx(1.0)
    # annotator b always says the same thing: no agreement beyond chance
    assert L.cohen_kappa(a, ["agree"] * len(a)) == pytest.approx(0.0)


def test_kappa_errors():
    with pytest.raises(ValueError):
        L.cohen_kappa(["agree"], ["agree", "conflict"])
    with pytest.raises(ValueError):
        L.cohen_kappa([], [])


def test_paired_labels_joins_by_id():
    primary = [{"id": "x1", "label": "agree"}, {"id": "x2", "label": "conflict"},
               {"id": "x3", "label": "agree"}]
    second = [{"ref_id": "x3", "label": "conflict"}, {"ref_id": "x1", "label": "agree"}]
    assert L.paired_labels(primary, second) == (["agree", "agree"], ["agree", "conflict"])


# --- split ------------------------------------------------------------------
def test_split_is_deterministic_disjoint_and_complete():
    ids = [f"p{i:02d}" for i in range(35)]
    s1, s2 = L.make_split(ids, seed=0), L.make_split(list(reversed(ids)), seed=0)
    assert s1["test"] == s2["test"] and s1["dev"] == s2["dev"]
    assert not set(s1["test"]) & set(s1["dev"])
    assert set(s1["test"]) | set(s1["dev"]) == set(ids)
    assert len(s1["test"]) == 14


def test_split_cannot_be_overwritten(tmp_path):
    L.write_split(L.make_split(["a1", "b2", "c3"]), tmp_path)
    with pytest.raises(FileExistsError):
        L.write_split(L.make_split(["a1", "b2", "c3"], seed=1), tmp_path)


def test_check_all_and_stats(tmp_path):
    L.save_article_pair("acme-q3", TEXT_A, TEXT_B, {}, base=tmp_path)
    r = L.make_record("acme-q3", "revenue of $4.2 billion", "$4.1 billion", "conflict", "metric", "me",
                      TEXT_A, TEXT_B)
    L.append_record(r, L.PRIMARY_FILE, tmp_path)
    L.append_record(L.make_second_record(r, "conflict", "friend"), L.SECOND_FILE, tmp_path)
    assert L.check_all(tmp_path) == []
    s = L.stats(tmp_path)
    assert s["claim_pairs"] == 1 and s["by_label"] == {"conflict": 1} and s["agreement_items"] == 1
    # a record whose span no longer matches the stored text is reported
    bad = dict(r, id="bad", span_a="not in the text")
    L.append_record(bad, L.PRIMARY_FILE, tmp_path)
    assert any("bad" in p for p in L.check_all(tmp_path))
