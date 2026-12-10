import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import evaluate_synthetic as E  # noqa: E402
import labels as L  # noqa: E402
import synth as S  # noqa: E402
from classifier import _parse_metric  # noqa: E402

ARTICLE = (
    "Acme Corp reported revenue of $4.2 billion for the third quarter, up 12% from a year ago.\n"
    "Gross margin was 61.4% in the period, the company said in a statement.\n"
    "The board will pay a dividend on October 25, 2026 to shareholders of record.\n"
    "“Demand is strong and our pipeline will keep growing,” chief executive Jane Roe said.\n"
    "Operating profit rose 8% to $910 million while costs fell 3% to $2.1 billion.\n"
    "Analysts had expected revenue of $4.0 billion according to a poll of brokers.\n"
)


def rng():
    return random.Random(0)


def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b))


# --- operators: each edit must land clearly on its side of the analyzer's tolerance ---
@pytest.mark.parametrize("seed", range(20))
def test_amount_change_is_beyond_tolerance(seed):
    s = "Revenue was $4.2 billion in the quarter."
    new, ctype, ta, tb = S.amount_change(s, random.Random(seed))
    a, b = _parse_metric(ta), _parse_metric(tb)
    assert ctype == "metric" and a.kind == b.kind == "amount"
    assert _rel(a.low, b.low) > 2 * config.AMOUNT_REL_TOLERANCE
    assert new.replace(tb, ta) == s


@pytest.mark.parametrize("seed", range(20))
def test_percent_change_is_beyond_tolerance(seed):
    s = "Gross margin was 61.4% in the period."
    _, _, ta, tb = S.percent_change(s, random.Random(seed))
    assert abs(_parse_metric(ta).low - _parse_metric(tb).low) > 2 * config.PERCENT_ABS_TOLERANCE
    assert _parse_metric(tb).low <= 100


@pytest.mark.parametrize("seed", range(10))
def test_amount_reformat_keeps_value(seed):
    s = "Revenue was $4.2 billion in the quarter."
    _, _, ta, tb = S.amount_reformat(s, random.Random(seed))
    assert _rel(_parse_metric(ta).low, _parse_metric(tb).low) <= S.AMOUNT_MAX_AGREE


def test_amount_reformat_unit_conversion():
    assert S.amount_reformat("Sales hit $115.8 billion.", random.Random(1))[3] in (
        "$115,800 million", "about $116 billion")


def test_amount_reformat_no_double_hedge():
    for seed in range(10):
        new = S.amount_reformat("They booked around $18.1 million so far.", random.Random(seed))[0]
        assert "around about" not in new


def test_percent_reformat_keeps_value():
    for seed in range(10):
        _, _, ta, tb = S.percent_reformat("Margin was 61.2% this year.", random.Random(seed))
        assert abs(float(ta.rstrip("%").split()[0]) - float(tb.replace("about ", "").rstrip("%").split()[0])) < 0.3


def test_direction_flip_only_before_figures():
    assert S.direction_flip("Profit rose 8% to $910 million.", rng())[0] == "Profit fell 8% to $910 million."
    assert S.direction_flip("Revenue was up 12% from a year ago.", rng())[0] == "Revenue was down 12% from a year ago."
    assert S.direction_flip("A deal worth up to $120 billion.", rng()) is None
    assert S.direction_flip("Shares were up about 79% on the year.", rng()) is None


def test_date_change_moves_month_and_reformat_keeps_it():
    s = "Payment on October 25, 2026 to holders."
    new, ctype, ta, tb = S.date_change(s, rng())
    assert ctype == "date" and "October" not in tb and "2026" in tb
    assert S.date_reformat(s, rng())[3] == "25 October 2026"
    assert S.date_reformat("Paid on 5 March 2026.", rng())[3] == "March 5, 2026"


def test_quote_change_flips_meaning_once():
    new = S.quote_change("“Demand is strong and our pipeline will keep growing,” she said.", rng())[0]
    assert "weak" in new
    new = S.quote_change("“The second half will be impacted by wage hikes and pricing,” he said.", rng())[0]
    assert "will not be impacted" in new
    # already negative: a second negation would be unclear, so skip
    assert S.quote_change("“We don’t have to bet the ranch and pay a huge multiple,” he said.", rng()) is None


def test_unverifiable_edits():
    s = "Revenue was $4.2 billion for the third quarter."
    assert S.period_change(s, rng())[3] == "first nine months"
    assert S.period_change("The third quarter was busy.", rng()) is None  # no figure nearby
    new = S.vague_figure(s, rng())[0]
    assert "$4.2" not in new


# --- whole articles ------------------------------------------------------------
def test_edit_article_only_changes_edited_sentences():
    edited, edits = S.edit_article(ARTICLE, random.Random(3), max_edits=10)
    assert edits
    restored = edited
    for e in edits:
        assert edited.count(e["span_b"]) == 1
        restored = restored.replace(e["span_b"], e["span_a"], 1)
    assert restored == ARTICLE
    assert {e["label"] for e in edits} <= set(L.LABELS)


def test_edit_article_is_deterministic():
    assert S.edit_article(ARTICLE, random.Random("x"))[0] == S.edit_article(ARTICLE, random.Random("x"))[0]


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "labels"
    for ev in ("acme-q3", "beta-q3"):
        L.save_article_pair(ev, ARTICLE, ARTICLE.replace("Acme", "Beta"), {"url_a": "u", "url_b": "v"}, base=src)
    return src


def test_generate_writes_valid_records_and_refuses_overwrite(source, tmp_path):
    out = tmp_path / "synthetic"
    res = S.generate(source, out, seed=0, max_edits=10)
    assert res["records"] > 0
    assert L.check_all(out) == []
    recs = L.load_records(L.PRIMARY_FILE, out)
    assert all(r["annotator"] == "synthetic" and r["source"] == "synthetic" for r in recs)
    with pytest.raises(FileExistsError):
        S.generate(source, out)
    S.generate(source, out, force=True)  # allowed until the split is made


def test_split_keeps_both_sides_of_an_event_together(source, tmp_path, monkeypatch):
    out = tmp_path / "synthetic"
    S.generate(source, out, max_edits=10)
    split = S.make_event_split(out, test_fraction=0.5)
    for side in ("dev", "test"):
        events = {p.split("--")[0] for p in split[side]}
        assert events == set(split[f"{side}_events"])
    assert not set(split["dev_events"]) & set(split["test_events"])
    with pytest.raises(FileExistsError):
        S.generate(source, out, force=True)  # frozen once split


# --- scoring --------------------------------------------------------------------
def test_prf():
    assert E.prf(3, 1, 2) == {"precision": 0.75, "recall": 0.6, "f1": 0.667, "tp": 3, "fp": 1, "fn": 2}
    assert E.prf(0, 0, 0)["precision"] is None


def test_summarise_counts_false_alarms_and_misses():
    outs = [
        {"id": "1", "pair_id": "p", "edit": "x", "gold": "conflict", "pred": "conflict", "extracted_a": True, "extracted_b": True, "aligned": True},
        {"id": "2", "pair_id": "p", "edit": "x", "gold": "conflict", "pred": "missed", "extracted_a": False, "extracted_b": True, "aligned": False},
        {"id": "3", "pair_id": "p", "edit": "y", "gold": "agree", "pred": "conflict", "extracted_a": True, "extracted_b": True, "aligned": True},
        {"id": "4", "pair_id": "p", "edit": "y", "gold": "agree", "pred": "agree", "extracted_a": True, "extracted_b": True, "aligned": True},
    ]
    s = E.summarise(outs, false_alarms=2)
    assert s["conflict_end_to_end"] == E.prf(1, 3, 1)
    assert s["conflict_given_alignment"] == E.prf(1, 1, 0)
    assert s["baseline_any_difference_given_alignment"] == E.prf(1, 2, 0)
    assert s["extraction_recall"] == 0.875 and s["alignment_accuracy"] == 1.0


def test_match_edits_finds_the_aligned_pair():
    ta = "Revenue was $4.2 billion. The sky is blue today."
    tb = "Revenue was $5.0 billion. The sky is blue today."
    edit = {"id": "e1", "pair_id": "p", "edit": "amount_change", "label": "conflict",
            "offsets_a": list(L.find_span("Revenue was $4.2 billion.", ta)),
            "offsets_b": list(L.find_span("Revenue was $5.0 billion.", tb)), "target_b": "$5.0 billion"}
    ca = [{"source_quote": "Revenue was $4.2 billion."}, {"source_quote": "The sky is blue today."}]
    cb = [{"source_quote": "Revenue was $5.0 billion.", "value": "$5.0 billion"}, {"source_quote": "The sky is blue today."}]
    cl = [{"index_a": 0, "index_b": 0, "label": "conflict", "claim_a": ca[0], "claim_b": cb[0]},
          {"index_a": 1, "index_b": 1, "label": "conflict", "claim_a": ca[1], "claim_b": cb[1]}]
    outs, others = E.match_edits([edit], ta, tb, ca, cb, cl)
    assert outs[0]["pred"] == "conflict" and outs[0]["aligned"]
    assert [o["label"] for o in others] == ["conflict"]  # the unedited sentence: a false alarm


def test_rules_mode_runs_offline_end_to_end(source, tmp_path):
    out = tmp_path / "synthetic"
    S.generate(source, out, max_edits=10)
    res = E.run("rules", "all", base=out)
    assert res["summary"]["edits"] == len(L.load_records(L.PRIMARY_FILE, out))
    assert res["summary"]["llm_calls"] == 0
