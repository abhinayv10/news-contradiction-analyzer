"""
Synthetic claim pairs with labels known by construction.

Hand labels (labels/pairs.jsonl) measure real-world accuracy but take hours to
write. This module makes a second, separate test set automatically: it takes a
real article, copies it, and makes small rule-based edits to chosen sentences
of the copy. Because the script made each edit, the correct label is known
exactly and no person or model has to judge it:

    conflict      a figure changed beyond the analyzer's tolerance, a
                  percentage shifted, a direction word flipped (rose -> fell),
                  a month moved, a quote negated
    agree         the same fact written differently: unit conversion
                  ($115.8 billion -> $115,800 million), "per cent" for "%",
                  another date format, small rounding inside tolerance,
                  another reporting verb
    unverifiable  the period or detail changed so the two cannot be compared
                  ("third quarter" -> "first nine months", a figure replaced
                  by a vague word)

Every sentence that is not edited is identical in both copies, so any
conflict the analyzer reports outside the edited sentences is a false alarm.

Results on this set are a synthetic stress test, not real-world accuracy:
script edits are cleaner than the differences between two real outlets.

Output (under labels/synthetic/ by default, same format as labels.py):

    articles/<id>/a.txt, b.txt, meta.json   original and edited copy (texts not committed)
    pairs.jsonl                             one record per edit, annotator "synthetic"
    split.json                              dev/test split by news event, made once

Command line:
    python synth.py generate [--max-edits 30] [--seed 0] [--force]
    python synth.py stats
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import labels as L

SYNTH_DIR = L.DEFAULT_DIR / "synthetic"
TARGET_SHARE = {"conflict": 0.45, "agree": 0.30, "unverifiable": 0.25}

# Amount and percent tolerances the edits must clear (kept well away from the
# analyzer's own thresholds in config.py, so a label never sits on a boundary).
AMOUNT_MIN_CONFLICT = 0.08   # relative change for an amount conflict (config: 3%)
AMOUNT_MAX_AGREE = 0.01      # relative rounding error allowed for an agree edit
PERCENT_MIN_CONFLICT = 2.5   # percentage points (config: 1.0)
PERCENT_MAX_AGREE = 0.3

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
_MONTH_ALT = "|".join(MONTHS)

AMOUNT_RE = re.compile(
    r"(?P<cur>\$|US\$|Rs\.?\s?|₹|INR\s?)?(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?"
    r"\s?(?P<unit>trillion|billion|million)\b")
PERCENT_RE = re.compile(r"(?<![\d.])(?P<num>\d+(?:\.\d+)?)\s?(?P<sym>%|per cent\b|percent\b)")
DATE_MDY_RE = re.compile(rf"\b(?P<m>{_MONTH_ALT})\s(?P<d>\d{{1,2}}),\s(?P<y>(?:19|20)\d\d)\b")
DATE_DMY_RE = re.compile(rf"\b(?P<d>\d{{1,2}})\s(?P<m>{_MONTH_ALT})\s?,?\s(?P<y>(?:19|20)\d\d)\b")
DIRECTION_RE = re.compile(  # a direction verb or "up/down" directly before a figure
    r"\b(?P<w>rose|fell|increased|decreased|grew|declined|gained|lost)\b(?=\s+(?:by\s+)?[$₹]?\d)"
    r"|\b(?P<w2>up|down)\b(?=\s+\d+(?:\.\d+)?\s?(?:%|per cent|percent))", re.I)
DIRECTION_FLIP = {"up": "down", "down": "up", "rose": "fell", "fell": "rose",
                  "increased": "decreased", "decreased": "increased", "grew": "declined",
                  "declined": "grew", "gained": "lost", "lost": "gained"}
QUOTE_RE = re.compile(r"[\"“](?P<q>[^\"“”]{30,}?)[\"”]")
QUOTE_NEGATE_RE = re.compile(r"\b(?P<v>is|are|was|were|will|can|should)\b(?!\s+not\b)", re.I)
ALREADY_NEGATIVE_RE = re.compile(r"\b(not|never|no)\b|n[’']t\b", re.I)
QUOTE_ANTONYMS = {"strong": "weak", "weak": "strong", "confident": "cautious",
                  "positive": "negative", "negative": "positive", "growth": "decline",
                  "increase": "decrease", "decrease": "increase", "optimistic": "pessimistic",
                  "record": "disappointing", "accelerate": "slow", "robust": "fragile"}
SAID_RE = re.compile(r"\bsaid\b")
SAID_ALT = ["stated", "added", "noted"]
PERIODS = [  # (pattern, replacement): a different reporting period, so not comparable
    (r"\bthird quarter\b", "first nine months"), (r"\bsecond quarter\b", "first half"),
    (r"\bfourth quarter\b", "full year"), (r"\bfirst quarter\b", "first half"),
    (r"\bQ([1-4])\b", "the nine-month period"), (r"\bfrom a year ago\b", "from the previous quarter"),
    (r"\byear-on-year\b", "quarter-on-quarter"), (r"\byear-over-year\b", "quarter-over-quarter"),
    (r"\bquarterly\b", "annual"), (r"\bthe quarter\b", "the fiscal year"),
]


# ---------------------------------------------------------------------------
# Number helpers
# ---------------------------------------------------------------------------
def _decimals(dec: str | None) -> int:
    return len(dec) - 1 if dec else 0


def _value(m: re.Match) -> float:
    return float(m.group("num").replace(",", "") + (m.group("dec") or ""))


def _fmt(x: float, decimals: int, commas: bool) -> str:
    s = f"{x:,.{decimals}f}" if commas else f"{x:.{decimals}f}"
    return s


def _sub(sentence: str, m: re.Match, new: str) -> str:
    return sentence[:m.start()] + new + sentence[m.end():]


# ---------------------------------------------------------------------------
# Edit operators. Each returns (new_sentence, claim_type, target_a, target_b)
# or None when it does not apply to the sentence.
# ---------------------------------------------------------------------------
Edit = tuple[str, str, str, str]


def amount_change(s: str, rng: random.Random) -> Edit | None:
    for m in AMOUNT_RE.finditer(s):
        v = _value(m)
        if v <= 0:
            continue
        d = _decimals(m.group("dec"))
        sign = rng.choice((-1, 1))
        new_v = v * (1 + sign * rng.uniform(0.10, 0.30))
        step = 10 ** -d
        while abs(round(new_v, d) - v) / v < AMOUNT_MIN_CONFLICT:
            new_v += sign * step
        new_v = round(new_v, d)
        if new_v <= 0:
            continue
        new = (m.group("cur") or "") + _fmt(new_v, d, "," in m.group("num")) + " " + m.group("unit")
        return _sub(s, m, new), "metric", m.group(0), new
    return None


def percent_change(s: str, rng: random.Random) -> Edit | None:
    for m in PERCENT_RE.finditer(s):
        v = float(m.group("num"))
        d = len(m.group("num").split(".")[1]) if "." in m.group("num") else 0
        delta = rng.uniform(3.0, 8.0) * rng.choice((-1, 1))
        if v + delta < 0 or (v <= 100 < v + delta):
            delta = -delta
        new_v = round(v + delta, d)
        if abs(new_v - v) < PERCENT_MIN_CONFLICT:
            continue
        sym = m.group("sym")
        new = _fmt(new_v, d, False) + ("" if sym == "%" else " ") + sym
        return _sub(s, m, new), "metric", m.group(0), new
    return None


def direction_flip(s: str, rng: random.Random) -> Edit | None:
    m = DIRECTION_RE.search(s)
    if not m:
        return None
    w = m.group("w") or m.group("w2")
    new = DIRECTION_FLIP[w.lower()]
    new = new.capitalize() if w[0].isupper() else new
    return s[:m.start()] + new + s[m.start() + len(w):], "metric", w, new


def date_change(s: str, rng: random.Random) -> Edit | None:
    m = DATE_MDY_RE.search(s) or DATE_DMY_RE.search(s)
    if not m:
        return None
    i = MONTHS.index(m.group("m"))
    j = (i + rng.choice((-3, -2, -1, 1, 2, 3))) % 12
    day = min(int(m.group("d")), 28)
    if m.re is DATE_MDY_RE:
        new = f"{MONTHS[j]} {day}, {m.group('y')}"
    else:
        new = f"{day} {MONTHS[j]} {m.group('y')}"
    return _sub(s, m, new), "date", m.group(0), new


def quote_change(s: str, rng: random.Random) -> Edit | None:
    m = QUOTE_RE.search(s)
    if not m:
        return None
    q = m.group("q")
    for w, alt in QUOTE_ANTONYMS.items():
        mm = re.search(rf"\b{w}\b", q)
        if mm:
            new_q = q[:mm.start()] + alt + q[mm.end():]
            break
    else:
        if ALREADY_NEGATIVE_RE.search(q):
            return None  # a second negation would make the meaning unclear
        mm = QUOTE_NEGATE_RE.search(q)
        if not mm:
            return None
        new_q = q[:mm.end()] + " not" + q[mm.end():]
    start = m.start("q")
    return s[:start] + new_q + s[m.end("q"):], "quote", q, new_q


def amount_reformat(s: str, rng: random.Random) -> Edit | None:
    for m in AMOUNT_RE.finditer(s):
        v, unit, cur = _value(m), m.group("unit"), m.group("cur") or ""
        d = _decimals(m.group("dec"))
        options = []
        if unit == "billion":
            options.append(_fmt(v * 1000, max(0, d - 3), True) + " million")
        if unit == "trillion":
            options.append(_fmt(v * 1000, max(0, d - 3), True) + " billion")
        if unit == "million" and v >= 1000:
            options.append(_fmt(v / 1000, d + 3, False).rstrip("0").rstrip(".") + " billion")
        if d >= 1:  # rounding well inside tolerance
            r = round(v)
            if r > 0 and abs(r - v) / v <= AMOUNT_MAX_AGREE:
                hedged = re.search(r"(?i)\b(about|around|approximately|nearly|roughly|some)\s*$", s[:m.start()])
                options.append(("" if hedged else "about ") + f"{cur}{_fmt(r, 0, ',' in m.group('num'))} {unit}")
        if not options:
            continue
        new = rng.choice(options)
        if not new.startswith(("about", cur or "\0")):
            new = cur + new
        return _sub(s, m, new), "metric", m.group(0), new
    return None


def percent_reformat(s: str, rng: random.Random) -> Edit | None:
    for m in PERCENT_RE.finditer(s):
        num, sym = m.group("num"), m.group("sym")
        options = []
        if sym == "%":
            options += [f"{num} per cent", f"{num} percent"]
        else:
            options.append(f"{num}%")
        if "." in num:
            r = round(float(num))
            if abs(r - float(num)) < PERCENT_MAX_AGREE:
                options.append(f"about {r}%")
        new = rng.choice(options)
        return _sub(s, m, new), "metric", m.group(0), new
    return None


def date_reformat(s: str, rng: random.Random) -> Edit | None:
    m = DATE_MDY_RE.search(s)
    if m:
        new = f"{int(m.group('d'))} {m.group('m')} {m.group('y')}"
        return _sub(s, m, new), "date", m.group(0), new
    m = DATE_DMY_RE.search(s)
    if m:
        new = f"{m.group('m')} {int(m.group('d'))}, {m.group('y')}"
        return _sub(s, m, new), "date", m.group(0), new
    return None


def verb_swap(s: str, rng: random.Random) -> Edit | None:
    m = SAID_RE.search(s)
    if not m or not QUOTE_RE.search(s):
        return None
    new = rng.choice(SAID_ALT)
    return _sub(s, m, new), "quote", "said", new


def period_change(s: str, rng: random.Random) -> Edit | None:
    if not (AMOUNT_RE.search(s) or PERCENT_RE.search(s)):
        return None  # only meaningful next to a figure
    for pat, rep in PERIODS:
        m = re.search(pat, s)
        if m:
            return _sub(s, m, rep), "metric", m.group(0), rep
    return None


def vague_figure(s: str, rng: random.Random) -> Edit | None:
    m = AMOUNT_RE.search(s)
    if m:
        new = rng.choice(("a significant amount", "a large sum", "an undisclosed amount"))
        return _sub(s, m, new), "metric", m.group(0), new
    m = PERCENT_RE.search(s)
    if m:
        new = rng.choice(("a significant margin", "a notable rate"))
        return _sub(s, m, new), "metric", m.group(0), new
    return None


OPERATORS: dict[str, list[tuple[str, Callable[[str, random.Random], Edit | None]]]] = {
    "conflict": [("amount_change", amount_change), ("percent_change", percent_change),
                 ("direction_flip", direction_flip), ("date_change", date_change),
                 ("quote_change", quote_change)],
    "agree": [("amount_reformat", amount_reformat), ("percent_reformat", percent_reformat),
              ("date_reformat", date_reformat), ("verb_swap", verb_swap)],
    "unverifiable": [("period_change", period_change), ("vague_figure", vague_figure)],
}


# ---------------------------------------------------------------------------
# Building one edited copy
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    """Same splitting rule as the analyzer's heuristic extractor, plus line breaks."""
    out = []
    for line in text.splitlines():
        out += [p.strip() for p in re.split(r'(?<=[.!?])["”’\']?\s+', line) if p.strip()]
    return out


def edit_article(text: str, rng: random.Random, max_edits: int = 20) -> tuple[str, list[dict[str, Any]]]:
    """Return (edited_text, edits). At most one edit per sentence; labels are
    balanced towards TARGET_SHARE by always filling the label furthest behind."""
    sentences = [s for s in split_sentences(text) if 25 <= len(s) <= 400]
    sentences = [s for s in dict.fromkeys(sentences) if text.count(s) == 1]
    rng.shuffle(sentences)
    counts: Counter = Counter()
    edited = text
    edits: list[dict[str, Any]] = []
    for s in sentences:
        if len(edits) >= max_edits:
            break
        total = max(1, len(edits))
        order = sorted(TARGET_SHARE, key=lambda lab: counts[lab] / total - TARGET_SHARE[lab])
        for label in order:
            ops = OPERATORS[label][:]
            rng.shuffle(ops)
            result = None
            for name, op in ops:
                result = op(s, rng)
                if result and result[0] != s and edited.count(s) == 1:
                    break
                result = None
            if result:
                new_s, claim_type, ta, tb = result
                edited = edited.replace(s, new_s, 1)
                edits.append({"span_a": s, "span_b": new_s, "label": label, "edit": name,
                              "claim_type": claim_type, "target_a": ta, "target_b": tb})
                counts[label] += 1
                break
    # Each edited sentence must still be findable exactly once in the edited copy.
    edits = [e for e in edits if edited.count(e["span_b"]) == 1]
    return edited, edits


# ---------------------------------------------------------------------------
# Generating the whole set
# ---------------------------------------------------------------------------
def generate(source_base: Path = L.DEFAULT_DIR, out_base: Path = SYNTH_DIR, seed: int = 0,
             max_edits: int = 30, force: bool = False) -> dict[str, Any]:
    out_base = Path(out_base)
    if (out_base / L.PRIMARY_FILE).exists():
        if not force:
            raise FileExistsError(f"{out_base / L.PRIMARY_FILE} exists; use --force to regenerate")
        if (out_base / L.SPLIT_FILE).exists():
            raise FileExistsError("split.json exists: the set is frozen. Delete it by hand to regenerate.")
        shutil.rmtree(out_base / "articles", ignore_errors=True)
        (out_base / L.PRIMARY_FILE).unlink()
    events = []
    n = 0
    for event in L.list_article_pairs(source_base):
        ta, tb, meta = L.load_article_pair(event, source_base)
        for side, text in (("a", ta), ("b", tb)):
            if not text:
                continue
            rng = random.Random(f"{seed}:{event}:{side}")
            edited, edits = edit_article(text, rng, max_edits)
            if not edits:
                continue
            pid = f"{event}--{side}"
            L.save_article_pair(pid, text, edited, {
                "source": "synthetic", "event": event, "source_side": side,
                "source_url": meta.get(f"url_{side}", ""), "seed": seed, "max_edits": max_edits,
            }, base=out_base, overwrite=True)
            for e in edits:
                rec = L.make_record(pid, e["span_a"], e["span_b"], e["label"], e["claim_type"],
                                    "synthetic", text, edited, note=e["edit"])
                rec.update({"source": "synthetic", "edit": e["edit"], "event": event,
                            "target_a": e["target_a"], "target_b": e["target_b"]})
                L.append_record(rec, L.PRIMARY_FILE, out_base)
                n += 1
        events.append(event)
    return {"records": n, "events": events}


def make_event_split(base: Path = SYNTH_DIR, test_fraction: float = 0.4, seed: int = 0) -> dict:
    """Split by news event, so the a- and b-side copies of one story never sit on
    both sides (they share facts). Written once, like labels.py split."""
    recs = L.load_records(L.PRIMARY_FILE, base)
    ev = L.make_split(sorted({r["event"] for r in recs}), test_fraction, seed)
    pids = sorted({r["pair_id"] for r in recs})
    split = {**ev, "unit": "event",
             "dev": [p for p in pids if p.split("--")[0] in ev["dev"]],
             "test": [p for p in pids if p.split("--")[0] in ev["test"]],
             "dev_events": ev["dev"], "test_events": ev["test"]}
    L.write_split(split, base)
    return split


def stats(base: Path = SYNTH_DIR) -> dict[str, Any]:
    recs = L.load_records(L.PRIMARY_FILE, base)
    return {"claim_pairs": len(recs), "article_copies": len({r["pair_id"] for r in recs}),
            "events": len({r["event"] for r in recs}),
            "by_label": dict(Counter(r["label"] for r in recs)),
            "by_edit": dict(Counter(r["edit"] for r in recs)),
            "check_problems": len(L.check_all(base)),
            "split": bool(L.load_split(base))}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    g = sub.add_parser("generate")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--max-edits", type=int, default=30)
    g.add_argument("--force", action="store_true")
    sub.add_parser("split")
    sub.add_parser("stats")
    args = ap.parse_args(argv[1:])
    if args.cmd == "generate":
        out = generate(seed=args.seed, max_edits=args.max_edits, force=args.force)
        print(f"{out['records']} claim pairs from {len(out['events'])} events")
        print(json.dumps(stats(), indent=1))
        return 0
    if args.cmd == "split":
        s = make_event_split()
        print(f"dev events {s['dev_events']}\ntest events {s['test_events']}")
        return 0
    if args.cmd == "stats":
        print(json.dumps(stats(), indent=1))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
