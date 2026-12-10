"""
Score the analyzer on the synthetic set made by synth.py.

For each article copy pair (original A, edited B) the full pipeline runs:
claim extraction -> alignment -> classification. Each edit in pairs.jsonl is
then looked up in the output:

    extraction   did some extracted claim's source_quote overlap the edited
                 sentence, in A and in B?
    alignment    of edits extracted on both sides, did the aligner pair a claim
                 from the A sentence with a claim from the B sentence?
    label        the label of that aligned pair ("missed" if none)

Conflict precision / recall / F1 are reported two ways:
    end_to_end       every edit counts; a missed edit is a missed conflict.
                     False alarms include conflicts reported on unedited text,
                     which is identical in A and B by construction.
    given_alignment  only edits the aligner paired, so labelling is scored alone.

Baseline (CLAUDE.md asks for one): "any wording difference = conflict" on the
aligned edited sentences, i.e. a string-diff tool with no understanding.

Modes:
    rules    heuristic extraction + rule classifier (DEMO_MODE). Offline, free.
    hybrid   LLM extraction + rules with LLM fallback (the app's normal path).
    llm      LLM extraction + LLM classification for every pair.

The llm and hybrid modes call the API configured in .env and cost money, so they
need --yes. Results go to results/synthetic/<mode>_<split>_<timestamp>.json with
the config, the split and the git commit.

    python evaluate_synthetic.py --mode rules --split dev
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import config
import labels as L
from synth import SYNTH_DIR

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "synthetic"


# ---------------------------------------------------------------------------
# Matching system output to the edits
# ---------------------------------------------------------------------------
def _overlaps(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    return bool(a and b and a[0] < b[1] and b[0] < a[1])


def claim_offsets(claim: dict[str, Any], text: str) -> tuple[int, int] | None:
    for key in ("source_quote", "context"):
        loc = L.find_span(claim.get(key) or "", text)
        if loc:
            return loc
    return None


def match_edits(edits: list[dict], text_a: str, text_b: str, claims_a: list[dict],
                claims_b: list[dict], classified: list[dict]) -> tuple[list[dict], list[dict]]:
    """Returns (per-edit outcomes, system pairs that touch no edit)."""
    loc_a = [claim_offsets(c, text_a) for c in claims_a]
    loc_b = [claim_offsets(c, text_b) for c in claims_b]
    used = set()
    outcomes = []
    for e in edits:
        ga, gb = tuple(e["offsets_a"]), tuple(e["offsets_b"])
        in_a = {i for i, loc in enumerate(loc_a) if _overlaps(loc, ga)}
        in_b = {i for i, loc in enumerate(loc_b) if _overlaps(loc, gb)}
        hits = [k for k, p in enumerate(classified) if p["index_a"] in in_a and p["index_b"] in in_b]

        # Prefer the pair whose values mention the edited expression.
        def _score(k: int) -> int:
            p = classified[k]
            txt = " ".join(str(p["claim_b"].get(f, "")) for f in ("value", "date", "source_quote"))
            return int(e.get("target_b", "") in txt and e.get("target_b", "") in str(p["claim_b"].get("value", "")))

        hits.sort(key=lambda k: -_score(k))
        pred = classified[hits[0]]["label"] if hits else "missed"
        used.update(hits)
        for k, p in enumerate(classified):  # pairs touching the edit on either side
            if p["index_a"] in in_a or p["index_b"] in in_b:
                used.add(k)
        outcomes.append({"id": e["id"], "pair_id": e["pair_id"], "edit": e["edit"], "gold": e["label"],
                         "extracted_a": bool(in_a), "extracted_b": bool(in_b),
                         "aligned": bool(hits), "pred": pred})
    others = [{"label": p["label"], "a": p["claim_a"].get("source_quote", "")[:160],
               "b": p["claim_b"].get("source_quote", "")[:160]}
              for k, p in enumerate(classified) if k not in used]
    return outcomes, others


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def prf(tp: int, fp: int, fn: int) -> dict[str, float | int | None]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": _r(p), "recall": _r(r), "f1": _r(f), "tp": tp, "fp": fp, "fn": fn}


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def summarise(outcomes: list[dict], false_alarms: int) -> dict[str, Any]:
    n = len(outcomes)
    both = [o for o in outcomes if o["extracted_a"] and o["extracted_b"]]
    aligned = [o for o in outcomes if o["aligned"]]
    tp = sum(o["gold"] == "conflict" and o["pred"] == "conflict" for o in outcomes)
    fp_edit = sum(o["gold"] != "conflict" and o["pred"] == "conflict" for o in outcomes)
    fn = sum(o["gold"] == "conflict" and o["pred"] != "conflict" for o in outcomes)
    tp2 = sum(o["gold"] == "conflict" and o["pred"] == "conflict" for o in aligned)
    fp2 = sum(o["gold"] != "conflict" and o["pred"] == "conflict" for o in aligned)
    fn2 = sum(o["gold"] == "conflict" and o["pred"] != "conflict" for o in aligned)
    # Baseline: every aligned edited sentence differs in wording, so it is called conflict.
    base_tp = sum(o["gold"] == "conflict" for o in aligned)
    base_fp = len(aligned) - base_tp
    confusion: dict[str, Counter] = defaultdict(Counter)
    by_edit: dict[str, Counter] = defaultdict(Counter)
    for o in outcomes:
        confusion[o["gold"]][o["pred"]] += 1
        by_edit[o["edit"]]["n"] += 1
        by_edit[o["edit"]]["correct"] += o["pred"] == o["gold"]
    return {
        "edits": n,
        "extraction_recall": _r(sum(o["extracted_a"] + o["extracted_b"] for o in outcomes) / (2 * n)) if n else None,
        "alignment_accuracy": _r(len([o for o in both if o["aligned"]]) / len(both)) if both else None,
        "label_accuracy_end_to_end": _r(sum(o["pred"] == o["gold"] for o in outcomes) / n) if n else None,
        "label_accuracy_given_alignment": _r(sum(o["pred"] == o["gold"] for o in aligned) / len(aligned)) if aligned else None,
        "conflict_end_to_end": prf(tp, fp_edit + false_alarms, fn),
        "conflict_given_alignment": prf(tp2, fp2, fn2),
        "baseline_any_difference_given_alignment": prf(base_tp, base_fp, 0),
        "false_conflicts_on_unedited_text": false_alarms,
        "confusion_gold_to_pred": {g: dict(c) for g, c in confusion.items()},
        "accuracy_by_edit": {k: {"n": v["n"], "accuracy": _r(v["correct"] / v["n"])} for k, v in sorted(by_edit.items())},
    }


# ---------------------------------------------------------------------------
# Running the pipeline
# ---------------------------------------------------------------------------
class CallCounter:
    """Counts API calls (cache hits are not API calls) by wrapping the client factory."""

    def __init__(self) -> None:
        self.calls = 0

    def install(self) -> None:
        import llm_client
        original = llm_client.get_client

        def counting_client():
            client = original()
            create = client.chat.completions.create

            def counted(*a, **k):
                self.calls += 1
                return create(*a, **k)
            client.chat.completions.create = counted
            return client
        llm_client.get_client = counting_client


def run(mode: str, split: str, base: Path = SYNTH_DIR, limit: int | None = None) -> dict[str, Any]:
    previous = config.DEMO_MODE
    config.DEMO_MODE = mode == "rules"
    try:
        return _run(mode, split, base, limit)
    finally:
        config.DEMO_MODE = previous


def _run(mode: str, split: str, base: Path, limit: int | None) -> dict[str, Any]:
    import claim_extractor
    import classifier
    from aligner import align_claims

    if mode == "llm":
        classifier.classify_pair = classifier._classify_pair_llm  # every pair goes to the LLM
    counter = CallCounter()
    counter.install()

    records = L.load_records(L.PRIMARY_FILE, base)
    sp = L.load_split(base)
    if split != "all":
        if not sp:
            raise SystemExit("no split.json yet: run `python synth.py split` first, or use --split all")
        keep = set(sp[split])
        records = [r for r in records if r["pair_id"] in keep]
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_pair[r["pair_id"]].append(r)
    pair_ids = sorted(by_pair)[:limit] if limit else sorted(by_pair)

    outcomes, alarms, per_pair = [], [], []
    for pid in pair_ids:
        ta, tb, _ = L.load_article_pair(pid, base)
        if ta is None or tb is None:
            raise SystemExit(f"{pid}: article texts missing; run `python synth.py generate` first")
        calls0, t0 = counter.calls, time.perf_counter()
        ca = claim_extractor.extract_claims_from_article(ta, "a")
        cb = claim_extractor.extract_claims_from_article(tb, "b")
        al = align_claims(ca, cb)
        cl = classifier.classify_pairs(ca, cb, al)
        secs = time.perf_counter() - t0
        o, others = match_edits(by_pair[pid], ta, tb, ca, cb, cl)
        fa = [x for x in others if x["label"] == "conflict"]
        outcomes += o
        alarms += [{"pair_id": pid, **x} for x in fa]
        per_pair.append({"pair_id": pid, "seconds": round(secs, 2), "llm_calls": counter.calls - calls0,
                         "claims_a": len(ca), "claims_b": len(cb), "aligned_pairs": len(al),
                         "edits": len(o), "false_conflicts_on_unedited_text": len(fa)})
        print(f"{pid}: {len(o)} edits, {len(ca)}/{len(cb)} claims, {secs:.1f}s, {counter.calls - calls0} LLM calls",
              file=sys.stderr)

    summary = summarise(outcomes, len(alarms))
    summary["llm_calls"] = counter.calls
    summary["seconds_per_article_pair"] = _r(sum(p["seconds"] for p in per_pair) / len(per_pair)) if per_pair else None
    return {"mode": mode, "split": split, "run_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(), "split_file": sp,
            "config": {k: getattr(config, k) for k in ("LLM_MODEL", "LLM_BASE_URL", "LLM_TEMPERATURE",
                       "ALIGNMENT_MIN_SCORE", "AMOUNT_REL_TOLERANCE", "PERCENT_ABS_TOLERANCE",
                       "QUOTE_AGREE_THRESHOLD", "QUOTE_CONFLICT_THRESHOLD", "DEMO_MODE")}
            if mode != "rules" else {k: getattr(config, k) for k in ("ALIGNMENT_MIN_SCORE", "AMOUNT_REL_TOLERANCE",
                       "PERCENT_ABS_TOLERANCE", "QUOTE_AGREE_THRESHOLD", "QUOTE_CONFLICT_THRESHOLD", "DEMO_MODE")},
            "summary": summary, "per_pair": per_pair, "outcomes": outcomes,
            "false_conflicts_on_unedited_text": alarms}


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               cwd=Path(__file__).resolve().parent, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Score the analyzer on the synthetic set.")
    ap.add_argument("--mode", choices=("rules", "hybrid", "llm"), default="rules")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--limit", type=int, help="only the first N article copies (smoke test)")
    ap.add_argument("--yes", action="store_true", help="confirm API calls (cost money) for hybrid/llm")
    args = ap.parse_args(argv[1:])
    if args.mode != "rules" and not args.yes:
        print(f"--mode {args.mode} calls {config.LLM_MODEL} at {config.LLM_BASE_URL} and may cost money. "
              "Re-run with --yes to go ahead.")
        return 2
    if args.split == "test":
        print("Scoring the TEST split. Do this once, after all tuning on dev is finished.", file=sys.stderr)
    res = run(args.mode, args.split, limit=args.limit)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{args.mode}_{args.split}_{stamp}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
