"""End-to-end check of the labelling tool through Streamlit's test harness:
add an article pair, label a claim pair, relabel it as a second annotator."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TEXT_A = "Acme Corp reported revenue of $4.2 billion for the third quarter."
TEXT_B = "Acme's third-quarter revenue came in at $4.1 billion, the company said."


def widget(widgets, label):
    return next(w for w in widgets if w.label == label)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("LABELS_DIR", str(tmp_path))
    sys.modules.pop("labels", None)          # re-read LABELS_DIR
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(os.path.join(ROOT, "label_app.py"), default_timeout=60)


def fill_pair(at, label):
    widget(at.text_area, "Span from article A").set_value("revenue of $4.2 billion")
    widget(at.text_area, "Span from article B").set_value("revenue came in at $4.1 billion")
    widget(at.radio, "Claim type").set_value("metric")
    if label:
        widget(at.radio, "Label").set_value(label)
    widget(at.button, "Save claim pair").click().run()


def test_full_labelling_flow(app, tmp_path):
    import labels as L
    at = app.run()

    # 1. add an article pair (text pasted, no fetching)
    widget(at.text_input, "Pair id (short, lowercase, e.g. `nvidia-q3-2026-earnings`)").set_value("acme-q3")
    at.text_area(key="new_text_a").set_value(TEXT_A)
    at.text_area(key="new_text_b").set_value(TEXT_B)
    widget(at.button, "Save article pair").click().run()
    assert not at.exception
    assert L.list_article_pairs(tmp_path) == ["acme-q3"]

    # 2. label: the label radio starts empty, and saving without a label fails
    at.sidebar.radio[0].set_value("Label claim pairs").run()
    at.sidebar.text_input[0].set_value("me").run()
    assert widget(at.radio, "Label").value is None
    fill_pair(at, label=None)
    assert L.load_records(L.PRIMARY_FILE, tmp_path) == []
    assert any("label must be" in e.value for e in at.error)

    fill_pair(at, label="conflict")
    recs = L.load_records(L.PRIMARY_FILE, tmp_path)
    assert len(recs) == 1
    assert (recs[0]["label"], recs[0]["annotator"]) == ("conflict", "me")

    # 3. second annotator: label starts empty and the first label is not shown anywhere
    at.sidebar.radio[0].set_value("Second annotator").run()
    at.sidebar.text_input[0].set_value("friend").run()
    shown = [m.value for m in at.markdown] + [i.value for i in at.info] + [c.value for c in at.caption]
    assert not any("conflict" in s.lower() for s in shown)
    assert widget(at.radio, "Label").value is None
    widget(at.radio, "Label").set_value("agree")
    widget(at.button, "Save and next").click().run()
    second = L.load_records(L.SECOND_FILE, tmp_path)
    assert len(second) == 1
    assert (second[0]["ref_id"], second[0]["label"]) == (recs[0]["id"], "agree")
    assert L.check_all(tmp_path) == []
