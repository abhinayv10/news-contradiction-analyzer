""""per cent" (two words, common in Indian and British outlets) must be read
like "%" and "percent". Found by the synthetic stress test (synth.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from claim_extractor import _extract_metric_expressions_from_source  # noqa: E402
from classifier import _parse_metric, _try_classify_pair_rules  # noqa: E402


@pytest.mark.parametrize("text", ["10.7%", "10.7 percent", "10.7 per cent", "10.7 Per Cent"])
def test_percent_spellings_parse_the_same(text):
    m = _parse_metric(text)
    assert m is not None and m.kind == "percent" and m.low == m.high == 10.7


def test_per_cent_range():
    m = _parse_metric("6.5-7 per cent")
    assert (m.kind, m.low, m.high) == ("percent", 6.5, 7.0)


def test_extractor_finds_per_cent():
    s = "Revenue rose 10.7 per cent YoY to Rs 49,244 crore during the quarter."
    assert _extract_metric_expressions_from_source(s) == ["10.7 per cent"]


def _metric(v):
    return {"claim_type": "metric", "value": v, "source_quote": v}


def test_per_cent_and_percent_sign_agree():
    assert _try_classify_pair_rules(_metric("10.7%"), _metric("10.7 per cent"))["label"] == "agree"


def test_per_cent_conflict():
    assert _try_classify_pair_rules(_metric("29 per cent"), _metric("35%"))["label"] == "conflict"
