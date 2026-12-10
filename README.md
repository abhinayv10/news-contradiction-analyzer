# Financial News Contradiction Analyzer

An end-to-end Streamlit application that detects, explains, and scores factual inconsistencies between two financial news articles.

## Overview

The Financial News Contradiction Analyzer helps analysts, researchers, and compliance teams compare multiple reports of the same financial event and systematically identify where they diverge.

Rather than asking “Which article is correct?”, the system focuses on:

> Where do two credible sources disagree, and by how much?

It extracts structured claims from each article, aligns related claims, and highlights contradictions with confidence scores and concise explanations.

## Key Features

- **Flexible input options**
  - Article URLs via `newspaper3k`
  - PDF uploads via `pdfplumber`
- **LLM-driven claim extraction**
  - Extracts structured claims including:
    - Entity
    - Value
    - Date
    - Claim type (metric, date, quote)
    - Source quote (exact supporting text)
- **Intelligent claim alignment**
  - Uses `rapidfuzz` and optional embeddings to match related claims
- **Hybrid contradiction detection**
  - Rule-based logic for numeric, date, and quote comparisons
  - LLM fallback for ambiguous cases
- **Interactive Streamlit dashboard**
  - Side-by-side comparison of claims
  - Classification: agree, conflict, unverifiable
  - Confidence scores and explanations
  - Overall reporting alignment score
- **Export capabilities**
  - JSON output
  - PDF reports via `reportlab`

## System Architecture

```text
Input Layer
├── URL ingestion (newspaper3k)
└── PDF ingestion (pdfplumber)

↓
Text Processing

↓
Claim Extraction (LLM)
└── {entity, value, date, claim_type, source_quote}

↓
Claim Alignment
└── rapidfuzz similarity matching

↓
Contradiction Detection (Hybrid)
├── Rule-based engine
│   ├── Numeric comparison
│   ├── Date parsing
│   └── Quote similarity
└── LLM fallback

↓
Visualization (Streamlit)

↓
Export (JSON, PDF)
```

## Core Insight

In financial and legal journalism, truth is often distributed across multiple credible accounts rather than contained within a single source.

Different reports may present:
- Slightly different numerical values
- Varying timelines
- Selective or paraphrased quotes

This system quantifies and surfaces these differences to support better decision-making.

## Hybrid Detection Strategy

### Rule-Based Detection (Primary)

Applied when structured comparison is feasible.

1. **Numeric Claims**
   - Extract values from `source_quote`
   - Normalize units (million, billion, percentages, ranges)
   - Compare using tolerance thresholds
2. **Date Claims**
   - Parse and standardize dates
   - Compare exact matches or equivalent periods
3. **Quote Claims**
   - Use fuzzy matching (`rapidfuzz`, `difflib`)
   - Classify as:
     - Matching (agree)
     - Distinct (conflict)
     - Ambiguous (unverifiable)

### LLM Fallback

Used only when:
- Numeric parsing fails
- Claims lack sufficient structure
- The comparison remains ambiguous after rule-based checks

This hybrid approach improves accuracy while reducing unnecessary LLM usage.

## Tech Stack

- **Frontend:** Streamlit
- **Scraping:** `newspaper3k`
- **PDF Parsing:** `pdfplumber`
- **Claim Extraction:** any OpenAI-compatible chat API (`gpt-4o-mini` on OpenAI by default; a local Ollama model works through `.env`, see `.env.example`)
- **Matching:** `rapidfuzz`
- **Reporting:** `reportlab`
- **Backend:** Python

## Installation

Tested with Python 3.13.9 on Windows 11. Versions are pinned in `requirements.txt`.

```powershell
git clone https://github.com/abhinayv10/news-contradiction-analyzer.git
cd news-contradiction-analyzer
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # then set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
.venv\Scripts\python -m pytest -q
```

## Usage

```bash
streamlit run app.py
```

Steps:
1. Provide two article URLs or upload PDF files
2. Run the analysis
3. Review aligned claims, contradictions, and the overall alignment score

## Evaluation data (in progress)

There are no accuracy results yet. The analyzer is being evaluated against claim pairs labelled by hand:

- **Article pairs:** 30–40 pairs of articles about the same financial event from different outlets.
- **Claim pairs:** for each article pair, the annotator copies one span of text from each article that states the same fact, and labels it `agree`, `conflict` or `unverifiable`. The spans make it possible to score claim extraction, claim alignment and labelling separately.
- **Agreement:** a second person relabels 50 claim pairs without seeing the first labels. Cohen's kappa between the two is reported.
- **Split:** article pairs are split once into development and test sets (`labels/split.json`, fixed seed). Thresholds and prompts are tuned on development pairs only.

```powershell
.venv\Scripts\streamlit run label_app.py   # add article pairs, label, second-annotator mode
.venv\Scripts\python labels.py check       # every span must appear in its article
.venv\Scripts\python labels.py stats       # progress, label counts, Cohen's kappa
.venv\Scripts\python labels.py split       # make the dev/test split (once)
```

Article texts are copyrighted, so only `labels/articles/*/meta.json` (URLs, outlets, dates), `labels/pairs*.jsonl` and `labels/split.json` are committed. The labelling tool never runs or shows the analyzer's output, and no label is pre-selected.

### Synthetic stress test (automatic labels)

Hand labels take hours, so there is also a second, separate test set whose labels are known by construction. `synth.py` copies each saved article and makes small scripted edits to chosen sentences of the copy, so the right answer is certain without anyone judging it:

- **conflict:** a figure changed by 10–30% (well past the 3% tolerance), a percentage moved 3–8 points, "rose" flipped to "fell", a month moved, a quote negated
- **agree:** the same fact written differently: $115.8 billion as $115,800 million, "%" as "per cent", another date format, rounding inside tolerance, "said" as "noted"
- **unverifiable:** the period or detail changed so the two can't be compared: "third quarter" as "first nine months", a figure replaced with "a significant amount"

Every other sentence is identical in both copies, so any conflict reported there is a false alarm. `evaluate_synthetic.py` runs the full pipeline (extraction, alignment, classification) on each original/edited pair and scores each stage. It also scores a simple baseline that calls every changed sentence a conflict.

These are **not** real-world accuracy numbers. Scripted edits are cleaner than the differences between two real outlets, so this set finds bugs and compares methods. The hand labels above remain the real measure. Synthetic records live in `labels/synthetic/` and never mix with the hand labels in `labels/pairs.jsonl`.

```powershell
.venv\Scripts\python synth.py generate                      # make the set from labels/articles (refuses to overwrite)
.venv\Scripts\python synth.py split                         # dev/test split by news event, once
.venv\Scripts\python evaluate_synthetic.py --mode rules     # offline, free; dev split by default
.venv\Scripts\python evaluate_synthetic.py --mode hybrid --yes   # calls the LLM in .env (costs money)
```

Results are saved to `results/synthetic/` with the config, split and git commit.

## Project Structure

```text
app.py              # Streamlit dashboard (entry point)
ingestion.py        # URL (newspaper3k) + PDF (pdfplumber/PyMuPDF) text extraction
claim_extractor.py  # LLM + heuristic structured claim extraction
aligner.py          # rapidfuzz (+ optional embedding) claim alignment
classifier.py       # hybrid rule-based / LLM contradiction classification
scoring.py          # aggregate metrics and alignment score
report.py           # reportlab PDF export
diff_utils.py       # difflib value-diff helpers for the UI
llm_client.py       # OpenAI-compatible chat/embedding client with disk cache
prompts.py          # LLM prompt templates
config.py           # environment-driven configuration
labels.py           # ground-truth format: validation, Cohen's kappa, dev/test split
synth.py            # synthetic claim pairs with labels known by construction
evaluate_synthetic.py # scores extraction, alignment and labels on the synthetic set
label_app.py        # Streamlit labelling tool
tests/              # pytest suite
requirements.txt
```

---
Contributions are welcome. Please open an issue or submit a pull request.
