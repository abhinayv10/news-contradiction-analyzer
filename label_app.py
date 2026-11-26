"""
Labelling tool for the ground-truth claim pairs (see labels.py for the format).

    streamlit run label_app.py

Three modes:
  1. Add article pair   fetch two URLs (or paste text), check and clean the text, save
  2. Label claim pairs  copy a span from each article and choose agree / conflict / unverifiable
  3. Second annotator   relabel existing claim pairs blind, for Cohen's kappa

The tool never runs or shows the analyzer's own output, and no label is
pre-selected, so nothing nudges the annotator towards an answer.
"""

from __future__ import annotations

import random

import streamlit as st

import labels as L

TARGET_CLAIM_PAIRS = 200
TARGET_ARTICLE_PAIRS = (30, 40)
SECOND_ANNOTATOR_TARGET = 50
LABEL_HELP = {
    "agree": "Both articles state the same thing.",
    "conflict": "Both make a claim about the same thing, and the claims are incompatible.",
    "unverifiable": "Same topic, but the two cannot be compared (different scope, period or detail).",
}

st.set_page_config(page_title="Claim-pair labelling", layout="wide")


def annotator_box(key: str) -> str:
    name = st.sidebar.text_input("Your name (stored with each label)", key=key).strip()
    if not name:
        st.sidebar.warning("Enter your name to start labelling.")
    return name


def article_columns(text_a: str, text_b: str, meta: dict, height: int = 420) -> None:
    ca, cb = st.columns(2)
    for col, side, text in ((ca, "a", text_a), (cb, "b", text_b)):
        with col:
            st.markdown(f"**Article {side.upper()}**  {meta.get(f'outlet_{side}', '')}  "
                        f"{meta.get(f'date_{side}', '')}")
            if meta.get(f"url_{side}"):
                st.caption(meta[f"url_{side}"])
            st.text_area(f"Article {side.upper()} text (select and copy spans from here)", text,
                         height=height, disabled=True, key=f"view_{side}_{meta.get('pair_id')}")


# ---------------------------------------------------------------------------
# 1. Add article pair
# ---------------------------------------------------------------------------
def page_add_pair() -> None:
    st.header("Add an article pair")
    st.write("Two articles about the **same** financial event from different outlets. The text is saved "
             "locally and is not committed to git; only the URLs and details in meta.json are.")
    pair_id = st.text_input("Pair id (short, lowercase, e.g. `nvidia-q3-2026-earnings`)").strip()
    event = st.text_input("One-line description of the event")
    c1, c2 = st.columns(2)
    with c1:
        url_a = st.text_input("URL of article A")
        outlet_a = st.text_input("Outlet A")
        date_a = st.text_input("Publication date A (YYYY-MM-DD)")
    with c2:
        url_b = st.text_input("URL of article B")
        outlet_b = st.text_input("Outlet B")
        date_b = st.text_input("Publication date B (YYYY-MM-DD)")

    if st.button("Fetch article text from the URLs"):
        from ingestion import fetch_article_from_url
        for side, url in (("a", url_a), ("b", url_b)):
            if not url:
                continue
            try:
                st.session_state[f"new_text_{side}"] = fetch_article_from_url(url)
            except Exception as exc:  # paywalls, timeouts: paste the text instead
                st.error(f"Could not fetch article {side.upper()}: {exc}. Paste its text below instead.")

    st.write("Check both texts: remove captions, ads and related-article links, keep the article body.")
    text_a = st.text_area("Article A text", key="new_text_a", height=300)
    text_b = st.text_area("Article B text", key="new_text_b", height=300)

    if st.button("Save article pair", type="primary"):
        if not L.valid_pair_id(pair_id):
            st.error("Pair id: 2-61 characters of a-z, 0-9, '-' or '_', starting with a letter or digit.")
            return
        meta = {"event": event, "url_a": url_a, "url_b": url_b, "outlet_a": outlet_a,
                "outlet_b": outlet_b, "date_a": date_a, "date_b": date_b}
        try:
            L.save_article_pair(pair_id, text_a, text_b, meta)
            st.success(f"Saved '{pair_id}'. Switch to 'Label claim pairs' to label it.")
        except (ValueError, FileExistsError) as exc:
            st.error(str(exc))


# ---------------------------------------------------------------------------
# 2. Label claim pairs
# ---------------------------------------------------------------------------
def page_label() -> None:
    st.header("Label claim pairs")
    annotator = annotator_box("annotator_primary")
    pairs = L.list_article_pairs()
    primary = L.load_records(L.PRIMARY_FILE)
    st.sidebar.metric("Claim pairs labelled", f"{len(primary)} / {TARGET_CLAIM_PAIRS}")
    st.sidebar.metric("Article pairs", f"{len(pairs)} / {TARGET_ARTICLE_PAIRS[0]}-{TARGET_ARTICLE_PAIRS[1]}")
    if not pairs:
        st.info("No article pairs yet. Add one first.")
        return
    counts = {p: sum(r["pair_id"] == p for r in primary) for p in pairs}
    pair_id = st.selectbox("Article pair", pairs, format_func=lambda p: f"{p}  ({counts[p]} labelled)")
    text_a, text_b, meta = L.load_article_pair(pair_id)
    if text_a is None or text_b is None:
        st.error("The article text for this pair is missing on this computer.")
        return
    st.caption(meta.get("event", ""))
    article_columns(text_a, text_b, meta)

    st.subheader("New claim pair")
    st.write("Copy one span from each article that states the **same fact** (a number, a date, a quote "
             "or an event). A span can be part of a sentence. Whitespace differences are fine.")
    with st.form("new_pair", clear_on_submit=True):
        c1, c2 = st.columns(2)
        span_a = c1.text_area("Span from article A", height=90)
        span_b = c2.text_area("Span from article B", height=90)
        claim_type = st.radio("Claim type", L.CLAIM_TYPES, index=None, horizontal=True)
        label = st.radio("Label", L.LABELS, index=None, horizontal=True,
                         captions=[LABEL_HELP[x] for x in L.LABELS])
        note = st.text_input("Note (optional: why, or anything unusual)")
        submitted = st.form_submit_button("Save claim pair", type="primary")
    if submitted:
        try:
            rec = L.make_record(pair_id, span_a, span_b, label, claim_type, annotator, text_a, text_b, note)
            L.append_record(rec, L.PRIMARY_FILE)
            st.success(f"Saved ({rec['label']}).")
            st.rerun()
        except ValueError as exc:
            st.error(f"Not saved: {exc}")

    mine = [r for r in primary if r["pair_id"] == pair_id]
    if mine:
        st.subheader(f"Labelled in this article pair ({len(mine)})")
        for r in mine:
            c1, c2 = st.columns([10, 1])
            c1.markdown(f"**{r['label']}** · {r['claim_type']} · A: “{r['span_a']}” · B: “{r['span_b']}”"
                        + (f" · _{r['note']}_" if r.get("note") else ""))
            if c2.button("Delete", key=f"del_{r['id']}"):
                L.delete_record(r["id"], L.PRIMARY_FILE)
                st.rerun()


# ---------------------------------------------------------------------------
# 3. Second annotator
# ---------------------------------------------------------------------------
def page_second() -> None:
    st.header("Second annotator")
    st.write("You will see pairs of text spans that the first annotator matched. Read them in the context "
             "of both articles and choose a label. The first annotator's label is hidden.")
    annotator = annotator_box("annotator_second")
    primary = L.load_records(L.PRIMARY_FILE)
    done = {r["ref_id"] for r in L.load_records(L.SECOND_FILE)}
    st.sidebar.metric("Relabelled", f"{len(done)} / {SECOND_ANNOTATOR_TARGET}")
    if not primary:
        st.info("No claim pairs to relabel yet.")
        return
    # Fixed random order, so the 50 items are a random sample, not the first pairs labelled.
    order = sorted(primary, key=lambda r: r["id"])
    random.Random(0).shuffle(order)
    todo = [r for r in order if r["id"] not in done]
    if not todo or len(done) >= SECOND_ANNOTATOR_TARGET:
        st.success("Done. Thank you!")
        return
    ref = todo[0]
    text_a, text_b, meta = L.load_article_pair(ref["pair_id"])
    if text_a is None or text_b is None:
        st.error("The article text for this pair is missing on this computer.")
        return
    st.caption(meta.get("event", ""))
    c1, c2 = st.columns(2)
    c1.info(f"**Span A:** {ref['span_a']}")
    c2.info(f"**Span B:** {ref['span_b']}")
    with st.expander("Show both articles for context", expanded=False):
        article_columns(text_a, text_b, meta, height=300)
    with st.form(f"second_{ref['id']}"):
        label = st.radio("Label", L.LABELS, index=None, horizontal=True,
                         captions=[LABEL_HELP[x] for x in L.LABELS])
        submitted = st.form_submit_button("Save and next", type="primary")
    if submitted:
        try:
            L.append_record(L.make_second_record(ref, label, annotator), L.SECOND_FILE)
            st.rerun()
        except ValueError as exc:
            st.error(f"Not saved: {exc}")


PAGES = {"Add article pair": page_add_pair, "Label claim pairs": page_label,
         "Second annotator": page_second}
choice = st.sidebar.radio("Mode", list(PAGES))
PAGES[choice]()
