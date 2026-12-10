"""
Hand-labelled ground truth for evaluating the analyzer.

Layout (under labels/ by default):

    articles/<pair_id>/a.txt, b.txt   frozen article text (NOT committed: copyrighted)
    articles/<pair_id>/meta.json      URLs, outlets, dates, one-line event description
    pairs.jsonl                       claim pairs labelled by the main annotator
    pairs_second_annotator.jsonl      the same claim pairs, relabelled blind by a second person
    split.json                        development / test split BY ARTICLE PAIR, made once

A claim pair is one span of text from article A and one from article B that the
annotator judged to state the same fact, with a label:

    agree         both articles state the same thing
    conflict      both make a claim about the same thing and the claims are incompatible
    unverifiable  same topic, but the two texts cannot be compared (different
                  scope, period, or not enough detail)

Spans are copied by hand from the article text. Every span must appear in its
article (whitespace may differ), so extraction and alignment can be scored by
checking whether the system's claims cover the annotated spans.

Command line:
    python labels.py check      validate every record against the article texts
    python labels.py stats      counts, progress and (if available) Cohen's kappa
    python labels.py split      create split.json once (refuses to overwrite)
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import random
import re
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

LABELS = ("agree", "conflict", "unverifiable")
CLAIM_TYPES = ("metric", "date", "quote", "event")
PAIR_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,60}$")

# LABELS_DIR overrides the location (used by the tests).
DEFAULT_DIR = Path(os.environ.get("LABELS_DIR") or Path(__file__).resolve().parent / "labels")
PRIMARY_FILE = "pairs.jsonl"
SECOND_FILE = "pairs_second_annotator.jsonl"
SPLIT_FILE = "split.json"


# ---------------------------------------------------------------------------
# Article pairs
# ---------------------------------------------------------------------------
def articles_dir(base: Path = DEFAULT_DIR) -> Path:
    return Path(base) / "articles"


def valid_pair_id(pair_id: str) -> bool:
    return bool(PAIR_ID_RE.match(pair_id or ""))


def save_article_pair(pair_id: str, text_a: str, text_b: str, meta: dict[str, Any],
                      base: Path = DEFAULT_DIR, overwrite: bool = False) -> Path:
    """Write a.txt, b.txt and meta.json for one article pair."""
    if not valid_pair_id(pair_id):
        raise ValueError(f"pair_id '{pair_id}' must be 2-61 chars of a-z, 0-9, '-' or '_'")
    if not text_a.strip() or not text_b.strip():
        raise ValueError("both article texts must be non-empty")
    d = articles_dir(base) / pair_id
    if d.exists() and not overwrite:
        raise FileExistsError(f"article pair '{pair_id}' already exists")
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.txt").write_text(text_a, encoding="utf-8")
    (d / "b.txt").write_text(text_b, encoding="utf-8")
    meta = {**meta, "pair_id": pair_id, "saved": _now()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return d


def list_article_pairs(base: Path = DEFAULT_DIR) -> list[str]:
    d = articles_dir(base)
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir() if (p / "meta.json").is_file())


def load_article_pair(pair_id: str, base: Path = DEFAULT_DIR) -> tuple[str | None, str | None, dict]:
    """(text_a, text_b, meta). Texts are None when only meta.json is present
    (e.g. a fresh clone: texts are not committed)."""
    d = articles_dir(base) / pair_id
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    ta = (d / "a.txt").read_text(encoding="utf-8") if (d / "a.txt").is_file() else None
    tb = (d / "b.txt").read_text(encoding="utf-8") if (d / "b.txt").is_file() else None
    return ta, tb, meta


# ---------------------------------------------------------------------------
# Spans
# ---------------------------------------------------------------------------
def find_span(span: str, text: str) -> tuple[int, int] | None:
    """Character offsets of the first occurrence of span in text, treating any
    run of whitespace as equal (copying from a web page changes line breaks).
    None if the span is empty or not found."""
    tokens = (span or "").split()
    if not tokens or not text:
        return None
    pattern = r"\s+".join(re.escape(t) for t in tokens)
    m = re.search(pattern, text)
    return (m.start(), m.end()) if m else None


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
def make_record(pair_id: str, span_a: str, span_b: str, label: str | None, claim_type: str | None,
                annotator: str, text_a: str, text_b: str, note: str = "") -> dict[str, Any]:
    """Build a primary claim-pair record. Raises ValueError listing every problem."""
    rec = {
        "id": uuid.uuid4().hex[:12],
        "pair_id": pair_id,
        "span_a": " ".join((span_a or "").split()),
        "span_b": " ".join((span_b or "").split()),
        "label": label,
        "claim_type": claim_type,
        "note": (note or "").strip(),
        "annotator": (annotator or "").strip(),
        "created": _now(),
    }
    loc_a, loc_b = find_span(span_a, text_a), find_span(span_b, text_b)
    rec["offsets_a"] = list(loc_a) if loc_a else None
    rec["offsets_b"] = list(loc_b) if loc_b else None
    errors = validate_record(rec, text_a, text_b)
    if errors:
        raise ValueError("; ".join(errors))
    return rec


def validate_record(rec: dict[str, Any], text_a: str | None, text_b: str | None) -> list[str]:
    """Problems with one primary record (empty list = valid). Text checks are
    skipped when the article text is not available."""
    errors = []
    if not valid_pair_id(rec.get("pair_id", "")):
        errors.append("invalid pair_id")
    if rec.get("label") not in LABELS:
        errors.append(f"label must be one of {LABELS}")
    if rec.get("claim_type") not in CLAIM_TYPES:
        errors.append(f"claim_type must be one of {CLAIM_TYPES}")
    if not rec.get("annotator"):
        errors.append("annotator name is required")
    for side, text in (("a", text_a), ("b", text_b)):
        span = rec.get(f"span_{side}", "")
        if not span.strip():
            errors.append(f"span_{side} is empty")
        elif text is not None and find_span(span, text) is None:
            errors.append(f"span_{side} not found in article {side.upper()} text")
    return errors


def make_second_record(ref: dict[str, Any], label: str | None, annotator: str) -> dict[str, Any]:
    """A blind relabel of an existing primary record (label only)."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if not (annotator or "").strip():
        raise ValueError("annotator name is required")
    return {"ref_id": ref["id"], "pair_id": ref["pair_id"], "label": label,
            "annotator": annotator.strip(), "created": _now()}


def append_record(rec: dict[str, Any], filename: str, base: Path = DEFAULT_DIR) -> None:
    Path(base).mkdir(parents=True, exist_ok=True)
    with open(Path(base) / filename, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_records(filename: str, base: Path = DEFAULT_DIR) -> list[dict[str, Any]]:
    p = Path(base) / filename
    if not p.is_file():
        return []
    with open(p, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def delete_record(rec_id: str, filename: str, base: Path = DEFAULT_DIR) -> bool:
    """Remove one record by id (primary) or ref_id (second annotator)."""
    recs = load_records(filename, base)
    keep = [r for r in recs if r.get("id", r.get("ref_id")) != rec_id]
    if len(keep) == len(recs):
        return False
    with open(Path(base) / filename, "w", encoding="utf-8") as fh:
        for r in keep:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return True


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------
def cohen_kappa(a: list[str], b: list[str], categories: tuple[str, ...] = LABELS) -> float:
    """Cohen's kappa for two annotators' labels on the same items.

    kappa = (p_o - p_e) / (1 - p_e), p_o = observed agreement,
    p_e = agreement expected by chance from each annotator's label frequencies.
    If p_e == 1 (both annotators used one single, identical label throughout)
    kappa is undefined; this returns 1.0 when they agree on every item.
    """
    if len(a) != len(b):
        raise ValueError("label lists must have the same length")
    if not a:
        raise ValueError("no items")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in set(categories) | set(ca) | set(cb))
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def paired_labels(primary: list[dict], second: list[dict]) -> tuple[list[str], list[str]]:
    """Labels of items both annotators labelled, in primary-record order."""
    by_ref = {r["ref_id"]: r["label"] for r in second}
    a, b = [], []
    for r in primary:
        if r["id"] in by_ref:
            a.append(r["label"])
            b.append(by_ref[r["id"]])
    return a, b


# ---------------------------------------------------------------------------
# Development / test split (by article pair)
# ---------------------------------------------------------------------------
def make_split(pair_ids: list[str], test_fraction: float = 0.4, seed: int = 0) -> dict[str, Any]:
    """Deterministic split of article pairs into dev and test. Splitting by
    article pair keeps every claim from one story on the same side."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    ids = sorted(set(pair_ids))
    if len(ids) < 2:
        raise ValueError("need at least 2 article pairs to split")
    random.Random(seed).shuffle(ids)
    n_test = max(1, round(len(ids) * test_fraction))
    return {"seed": seed, "test_fraction": test_fraction, "created": _now(),
            "test": sorted(ids[:n_test]), "dev": sorted(ids[n_test:])}


def write_split(split: dict[str, Any], base: Path = DEFAULT_DIR) -> Path:
    """Write split.json once. Refuses to overwrite, so the split cannot be
    reshuffled after results on it have been seen."""
    p = Path(base) / SPLIT_FILE
    if p.exists():
        raise FileExistsError(f"{p} already exists; the split is fixed once made")
    p.write_text(json.dumps(split, indent=1), encoding="utf-8")
    return p


def load_split(base: Path = DEFAULT_DIR) -> dict[str, Any] | None:
    p = Path(base) / SPLIT_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def check_all(base: Path = DEFAULT_DIR) -> list[str]:
    problems = []
    texts = {}
    for r in load_records(PRIMARY_FILE, base):
        pid = r.get("pair_id", "")
        if pid not in texts:
            try:
                ta, tb, _ = load_article_pair(pid, base)
            except (FileNotFoundError, json.JSONDecodeError):
                problems.append(f"{r.get('id')}: article pair '{pid}' not found")
                continue
            texts[pid] = (ta, tb)
        problems += [f"{r.get('id')}: {e}" for e in validate_record(r, *texts[pid])]
    ids = {r["id"] for r in load_records(PRIMARY_FILE, base)}
    for r in load_records(SECOND_FILE, base):
        if r.get("ref_id") not in ids:
            problems.append(f"second annotator: ref_id {r.get('ref_id')} has no primary record")
        if r.get("label") not in LABELS:
            problems.append(f"second annotator {r.get('ref_id')}: bad label {r.get('label')}")
    return problems


def stats(base: Path = DEFAULT_DIR) -> dict[str, Any]:
    primary, second = load_records(PRIMARY_FILE, base), load_records(SECOND_FILE, base)
    out: dict[str, Any] = {
        "article_pairs": len(list_article_pairs(base)),
        "article_pairs_with_labels": len({r["pair_id"] for r in primary}),
        "claim_pairs": len(primary),
        "by_label": dict(Counter(r["label"] for r in primary)),
        "by_claim_type": dict(Counter(r["claim_type"] for r in primary)),
        "second_annotator_items": len(second),
    }
    a, b = paired_labels(primary, second)
    if a:
        out["agreement_items"] = len(a)
        out["raw_agreement"] = round(sum(x == y for x, y in zip(a, b)) / len(a), 3)
        out["cohen_kappa"] = round(cohen_kappa(a, b), 3)
    split = load_split(base)
    if split:
        labelled = {r["pair_id"] for r in primary}
        out["split"] = {"dev": len(split["dev"]), "test": len(split["test"]),
                        "labelled_but_not_in_split": sorted(labelled - set(split["dev"]) - set(split["test"]))}
    return out


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "stats"
    if cmd == "check":
        problems = check_all()
        print("\n".join(problems) if problems else "all records valid")
        return 1 if problems else 0
    if cmd == "stats":
        print(json.dumps(stats(), indent=1))
        return 0
    if cmd == "split":
        ids = sorted({r["pair_id"] for r in load_records(PRIMARY_FILE)})
        print(f"written {write_split(make_split(ids))}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
