#!/usr/bin/env python3
"""
fetch_bib.py — Batch-fetch BibTeX for academic papers by title
               via the SerpAPI Google Scholar API.

Source priority (highest → lowest):
  1. Formal publication  (PMLR, NeurIPS, ACM DL, IEEE Xplore, ACL Anthology, …)
  2. OpenReview          (openreview.net)
  3. arXiv               (arxiv.org)
  4. Other               (personal pages, ResearchGate, …)

Title matching is EXACT (after normalization).  Fuzzy matches are rejected.
Each BibTeX entry is followed by the paper abstract written as BibTeX comments.
Output is saved as  reference_<CST-timestamp>.bib  (UTC+8 / China Standard Time).

Quick start
-----------
  pip install -r requirements.txt
  cp .env.example .env          # fill in your SERPAPI_KEY
  python fetch_bib.py example/titles.txt
"""

__version__ = "0.2.0"

import argparse
import json
import os
import re
import sys
import textwrap
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests

# Load .env automatically if present (requires python-dotenv)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ──────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────

SERPAPI_KEY: str = os.environ.get("SERPAPI_KEY", "")
BASE_URL = "https://serpapi.com/search"

CST = timezone(timedelta(hours=8))  # China Standard Time (UTC+8)

FORMAL_DOMAINS = [
    "proceedings.mlr.press",
    "proceedings.neurips.cc",
    "papers.nips.cc",
    "dl.acm.org",
    "ieeexplore.ieee.org",
    "aclanthology.org",
    "ojs.aaai.org",
    "ijcai.org/proceedings",
    "openaccess.thecvf.com",
    "ecva.net",
    "jmlr.org",
    "jair.org",
    "transacl.org",
    "direct.mit.edu",
    "mitpressjournals.org",
    "nature.com",
    "sciencedirect.com",
    "link.springer.com",
    "onlinelibrary.wiley.com",
    "tandfonline.com",
    "pubs.acs.org",
    "rlj.metadynamics.ai",
]

FORMAL_VENUE_KEYWORDS = [
    "proceedings", "journal", "conference", "workshop",
    "transactions", "letters", "magazine",
    "neurips", "nips", "icml", "iclr", "aaai", "ijcai",
    "acl", "emnlp", "naacl", "coling", "eacl",
    "cvpr", "iccv", "eccv", "bmvc",
    "sigkdd", "kdd", "www ", "icde", "vldb", "sigmod",
    "uai", "aistats", "colt", "rlc",
    "ieee", "acm",
]

SOURCE_PRIORITY: dict[str, int] = {
    "formal":     0,
    "openreview": 1,
    "arxiv":      2,
    "other":      3,
}


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────

def classify_source(link: str, pub_info: Optional[dict]) -> str:
    """Return 'formal' | 'openreview' | 'arxiv' | 'other'."""
    link = (link or "").lower()
    if "arxiv.org" in link:
        return "arxiv"
    if "openreview.net" in link:
        return "openreview"
    for domain in FORMAL_DOMAINS:
        if domain in link:
            return "formal"
    summary = ((pub_info or {}).get("summary") or "").lower()
    for kw in FORMAL_VENUE_KEYWORDS:
        if kw in summary:
            return "formal"
    return "other"


def normalize_title(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def wrap_as_bib_comment(text: str, width: int = 78) -> str:
    """Wrap text into BibTeX comment lines prefixed with '% '."""
    lines = textwrap.wrap(text, width=width - 3)   # 3 = len("% ")
    return "\n".join("% " + ln for ln in lines)


def cst_timestamp() -> str:
    """Return current time in CST as  YYYYMMDD_HHMMSS."""
    return datetime.now(tz=CST).strftime("%Y%m%d_%H%M%S")


# ──────────────────────────────────────────────────────────────────
# SerpAPI calls
# ──────────────────────────────────────────────────────────────────

def _call(params: dict) -> dict:
    if not SERPAPI_KEY:
        raise RuntimeError(
            "SERPAPI_KEY is not set.\n"
            "  cp .env.example .env  # then fill in your key"
        )
    r = requests.get(BASE_URL, params={**params, "api_key": SERPAPI_KEY}, timeout=30)
    r.raise_for_status()
    return r.json()


def _search_scholar(query: str, num: int = 10) -> list[dict]:
    return _call({"engine": "google_scholar", "q": query, "num": num}).get(
        "organic_results", []
    )


def _get_all_versions(cluster_id: str) -> list[dict]:
    return _call(
        {"engine": "google_scholar", "cluster": cluster_id, "num": 20}
    ).get("organic_results", [])


def _get_bibtex_url(result_id: str) -> Optional[str]:
    data = _call({"engine": "google_scholar_cite", "q": result_id})
    for obj in data.get("links", []):
        if obj.get("name") == "BibTeX":
            return obj.get("link")
    return None


def _download_bibtex(url: str) -> Optional[str]:
    r = requests.get(url, timeout=15)
    return r.text.strip() if r.ok else None


# ──────────────────────────────────────────────────────────────────
# Core: fetch BibTeX + abstract snippet for one title
# ──────────────────────────────────────────────────────────────────

def fetch_bib_for_title(
    title: str,
    delay: float = 1.0,
) -> tuple[Optional[str], Optional[str], str]:
    """
    Returns ``(bibtex, abstract_snippet, source_type)``.

    ``source_type``: 'formal' | 'openreview' | 'arxiv' | 'other' | 'not_found'
    ``abstract_snippet``: the snippet text from Google Scholar (may be partial).
    """
    target_norm = normalize_title(title)

    # 1. Exact-quoted search ─────────────────────────────────────
    results = _search_scholar(f'"{title}"', num=10)
    time.sleep(delay)

    # 2. Find exact-title match ──────────────────────────────────
    matched: Optional[dict] = None
    for r in results:
        if normalize_title(r.get("title", "")) == target_norm:
            matched = r
            break

    if matched is None:
        return None, None, "not_found"

    # Keep the snippet from the primary matched result
    snippet: str = matched.get("snippet") or ""

    # 3. Collect all versions ────────────────────────────────────
    inline = matched.get("inline_links") or {}
    cluster_id: Optional[str] = (inline.get("versions") or {}).get("cluster_id")

    candidates: list[dict] = [matched]
    if cluster_id:
        try:
            candidates.extend(_get_all_versions(cluster_id))
            time.sleep(delay)
        except Exception:
            pass

    # 4. Pick best-source version ────────────────────────────────
    best: Optional[dict] = None
    best_p = 999
    for c in candidates:
        src = classify_source(c.get("link", ""), c.get("publication_info"))
        p = SOURCE_PRIORITY[src]
        if p < best_p:
            best_p = p
            best = c

    if best is None:
        return None, None, "not_found"

    source_label = ("formal", "openreview", "arxiv", "other")[best_p]

    # 5. Download BibTeX ─────────────────────────────────────────
    result_id = best.get("result_id")
    if not result_id:
        return None, None, "not_found"

    bib_url = _get_bibtex_url(result_id)
    time.sleep(delay)
    if not bib_url:
        return None, None, "not_found"

    bib = _download_bibtex(bib_url)
    if not bib:
        return None, None, "not_found"

    return bib, snippet or None, source_label


# ──────────────────────────────────────────────────────────────────
# Format one BibTeX block with inline abstract comment
# ──────────────────────────────────────────────────────────────────

def format_entry(
    bib: str,
    snippet: Optional[str],
    source: str,
    key_hint: Optional[str] = None,
    no_comment: bool = False,
) -> str:
    """
    Build the final text block for one paper:

        % [source: formal]  cite-key hint: vaswani2017attention
        @inproceedings{...}
        % abstract: Attention mechanisms have become ...
        %            without regard to their distance ...
    """
    parts: list[str] = []

    # Header comment
    if not no_comment:
        header = f"% [source: {source}]"
        if key_hint:
            header += f"  cite-key hint: {key_hint}"
        parts.append(header)

    # BibTeX body
    parts.append(bib)

    # Abstract as trailing comment
    if snippet and not no_comment:
        clean = re.sub(r"\s+", " ", snippet).strip()
        parts.append(wrap_as_bib_comment(f"abstract: {clean}"))

    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────
# Input loading
# ──────────────────────────────────────────────────────────────────

def load_entries(args: argparse.Namespace) -> list[tuple[Optional[str], str]]:
    entries: list[tuple[Optional[str], str]] = []

    def _from_json(raw: list) -> None:
        for item in raw:
            if isinstance(item, dict):
                entries.append((item.get("key"), item["title"]))
            else:
                entries.append((None, str(item)))

    if args.json_input:
        with open(args.json_input) as f:
            _from_json(json.load(f))
        return entries

    if args.input:
        if len(args.input) == 1 and os.path.isfile(args.input[0]):
            path = args.input[0]
            if path.lower().endswith(".json"):
                with open(path) as f:
                    _from_json(json.load(f))
            else:
                with open(path) as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            entries.append((None, line))
        else:
            for t in args.input:
                entries.append((None, t))
        return entries

    for line in sys.stdin:
        line = line.strip()
        if line and not line.startswith("#"):
            entries.append((None, line))
    return entries


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fetch_bib",
        description=(
            "Batch-fetch BibTeX from Google Scholar by exact paper title.\n"
            "Abstract snippets are embedded as BibTeX comments.\n"
            "Output: reference_<CST-timestamp>.bib"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python fetch_bib.py example/titles.txt\n"
            "  python fetch_bib.py --json-input example/papers.json\n"
            '  python fetch_bib.py "Attention Is All You Need"\n'
            "  python fetch_bib.py example/titles.txt -o custom_name.bib\n"
        ),
    )
    p.add_argument(
        "input", nargs="*",
        help="Paper title(s), or path to a .txt / .json file.",
    )
    p.add_argument(
        "--json-input", metavar="FILE",
        help='JSON file: [{"key": "...", "title": "..."}, ...]',
    )
    p.add_argument(
        "--output", "-o", metavar="FILE",
        help=(
            "Output filename (default: reference_<CST-timestamp>.bib "
            "in current directory)."
        ),
    )
    p.add_argument(
        "--delay", "-d", type=float, default=1.0, metavar="SEC",
        help="Pause between SerpAPI calls in seconds (default: 1.0).",
    )
    p.add_argument(
        "--no-comment", action="store_true",
        help="Suppress source/abstract comment lines.",
    )
    p.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    if not SERPAPI_KEY:
        sys.exit(
            "Error: SERPAPI_KEY is not set.\n"
            "  cp .env.example .env  # then paste your key\n"
            "  — or —\n"
            "  export SERPAPI_KEY=your_key_here"
        )

    entries = load_entries(args)
    if not entries:
        sys.exit("No titles provided.  Use -h for help.")

    found:     list[tuple[Optional[str], str, str, str, Optional[str]]] = []
    not_found: list[tuple[str, str]] = []
    total = len(entries)

    for idx, (key, title) in enumerate(entries, 1):
        label = f"{title[:65]}…" if len(title) > 65 else title
        print(f"[{idx:>3}/{total}] {label}", file=sys.stderr, end="  ")
        sys.stderr.flush()
        try:
            bib, snippet, status = fetch_bib_for_title(title, delay=args.delay)
        except requests.HTTPError as e:
            bib, snippet, status = None, None, f"http_{e.response.status_code}"
        except Exception as e:
            bib, snippet, status = None, None, "error"
            print(f"\n         ↳ {e}", file=sys.stderr)

        if bib:
            found.append((key, title, bib, status, snippet))
            print(f"→ {status.upper()}", file=sys.stderr)
        else:
            not_found.append((title, status))
            print(f"→ NOT FOUND  [{status}]", file=sys.stderr)

    # ── Determine output path ─────────────────────────────────────
    out_path = args.output or f"reference_{cst_timestamp()}.bib"

    # ── Write .bib ────────────────────────────────────────────────
    with open(out_path, "w", encoding="utf-8") as f:
        # File header comment
        f.write(f"% Generated by gs_batch_download v{__version__}\n")
        f.write(f"% Timestamp (CST/UTC+8): {datetime.now(tz=CST).isoformat()}\n")
        f.write(f"% Total fetched: {len(found)}/{total}\n\n")

        for key, title, bib, source, snippet in found:
            block = format_entry(
                bib,
                snippet,
                source,
                key_hint=key,
                no_comment=args.no_comment,
            )
            f.write(block + "\n\n")

    # ── Summary ───────────────────────────────────────────────────
    sep = "─" * 60
    print(f"\n{sep}", file=sys.stderr)
    print(f"Found : {len(found)}/{total}", file=sys.stderr)
    print(f"Output: {out_path}", file=sys.stderr)
    if not_found:
        print(f"\nNOT FOUND ({len(not_found)}):", file=sys.stderr)
        for t, reason in not_found:
            print(f"  ✗  {t}  [{reason}]", file=sys.stderr)


if __name__ == "__main__":
    main()
