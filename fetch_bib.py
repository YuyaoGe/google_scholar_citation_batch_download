#!/usr/bin/env python3
"""
fetch_bib.py — Batch-fetch BibTeX for academic papers by title.

Backend (no paid API key required):
  1. dblp           — CS/AI papers; returns **native** BibTeX directly from
                      https://dblp.org/rec/{key}.bib
  2. Semantic Scholar — broader coverage; structured metadata with full author
                      names, DOI, arXiv ID, and abstract.
                      If S2 returns a DBLP key, native dblp BibTeX is fetched
                      automatically. Otherwise BibTeX is constructed from S2 data.

Lookup flow per paper
---------------------
  Step 1  Search Semantic Scholar (exact title match).
            → gets: authors, year, venue, abstract, externalIds
  Step 2a If externalIds contains a DBLP key
            → download native dblp BibTeX (full author names, proper venue)
  Step 2b No DBLP key from S2 → try direct dblp title search
            → if found, download native dblp BibTeX
  Step 2c Neither dblp source → construct BibTeX from S2 structured data
  Step 3  NOT FOUND if S2 and dblp both return no exact match.

Source labels
-------------
  dblp      — native BibTeX from dblp.org (highest quality)
  formal    — constructed from S2 with a recognised conference/journal venue
  openreview — constructed from S2, venue is OpenReview
  arxiv     — constructed from S2, only an arXiv ID available
  other     — constructed from S2, venue unknown

Rate limits (no API key)
------------------------
  Semantic Scholar : ~100 req / 5 min  → use --delay 3 (default) or get a free key
  dblp             : no enforced limit for reasonable use

API keys (optional, both free)
-------------------------------
  S2_API_KEY  → https://www.semanticscholar.org/product/api#api-key-form
                Raises limit to 1000 req/min.  Set in .env or environment.

Quick start
-----------
  pip install -r requirements.txt
  cp .env.example .env      # optionally add S2_API_KEY
  python fetch_bib.py example/titles.txt
"""

__version__ = "0.4.0"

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

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ──────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────

S2_API_KEY: str = os.environ.get("S2_API_KEY", "")
CST = timezone(timedelta(hours=8))

DBLP_SEARCH = "https://dblp.org/search/publ/api"
DBLP_BIB    = "https://dblp.org/rec/{key}.bib"
S2_SEARCH   = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_LOOKUP   = "https://api.semanticscholar.org/graph/v1/paper/{id}"
S2_FIELDS   = (
    "title,authors,year,venue,externalIds,"
    "publicationVenue,journal,abstract,publicationTypes"
)

FORMAL_VENUE_KW = [
    "proceedings", "conference", "workshop", "transactions", "journal",
    "neurips", "nips", "icml", "iclr", "aaai", "ijcai",
    "acl", "emnlp", "naacl", "coling", "eacl",
    "cvpr", "iccv", "eccv", "bmvc",
    "sigkdd", "kdd", "uai", "aistats", "colt", "rlc",
    "ieee", "acm",
]


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────

def normalize_title(t: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    t = t.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def wrap_comment(text: str, width: int = 78) -> str:
    lines = textwrap.wrap(text, width - 3)
    return "\n".join("% " + ln for ln in lines)


def cst_timestamp() -> str:
    return datetime.now(tz=CST).strftime("%Y%m%d_%H%M%S")


def _replace_cite_key(bib: str, new_key: str) -> str:
    """Replace the cite key in the first line of a BibTeX entry."""
    return re.sub(r"(@\w+\s*\{)[^,]+,", rf"\g<1>{new_key},", bib, count=1)


# ──────────────────────────────────────────────────────────────────
# dblp
# ──────────────────────────────────────────────────────────────────

def _dblp_search_key(title: str) -> Optional[str]:
    """
    Search dblp for an exact title match.
    Returns the dblp record key (e.g. 'conf/iclr/YaoZYDSN023') or None.
    """
    try:
        r = requests.get(
            DBLP_SEARCH,
            params={"q": f'"{title}"', "h": 5, "format": "json"},
            timeout=15,
        )
        r.raise_for_status()
    except requests.RequestException:
        return None

    target = normalize_title(title)
    hits = r.json().get("result", {}).get("hits", {}).get("hit", [])
    if not isinstance(hits, list):
        hits = [hits]           # single hit comes as dict, not list

    for hit in hits:
        info = hit.get("info", {})
        if normalize_title(info.get("title", "")) == target:
            return info.get("key")
    return None


def _dblp_fetch_bib(dblp_key: str, key_hint: Optional[str] = None) -> Optional[str]:
    """
    Download native BibTeX from dblp.  param=1 gives a clean condensed format.
    Returns the BibTeX string or None.
    """
    url = DBLP_BIB.format(key=dblp_key) + "?param=1"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
    except requests.RequestException:
        return None

    bib = r.text.strip()
    if not bib.startswith("@"):
        return None

    if key_hint:
        bib = _replace_cite_key(bib, key_hint)
    return bib


# ──────────────────────────────────────────────────────────────────
# Semantic Scholar
# ──────────────────────────────────────────────────────────────────

def _s2_headers() -> dict:
    h = {"User-Agent": f"gs_batch_download/{__version__}"}
    if S2_API_KEY:
        h["x-api-key"] = S2_API_KEY
    return h


def _s2_get(url: str, params: dict, retries: int = 3, backoff: float = 10.0) -> Optional[dict]:
    """GET a Semantic Scholar endpoint with retry on 429."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=_s2_headers(), timeout=30)
        except requests.RequestException:
            return None

        if r.status_code == 429:
            wait = backoff * (2 ** attempt)
            print(f"\n         ↳ S2 rate-limited, waiting {wait:.0f}s …",
                  file=sys.stderr, end="")
            time.sleep(wait)
            continue
        if not r.ok:
            return None
        return r.json()

    return None          # all retries exhausted


def _s2_search(title: str) -> Optional[dict]:
    """Search S2 and return the exact-matching paper dict, or None."""
    data = _s2_get(S2_SEARCH, {"query": title, "fields": S2_FIELDS, "limit": 5})
    if not data:
        return None

    target = normalize_title(title)
    for p in data.get("data", []):
        if normalize_title(p.get("title", "")) == target:
            return p
    return None


def _s2_lookup_by_id(paper_id: str) -> Optional[dict]:
    """Fetch a single S2 paper by its ID (S2 paperId or DBLP:... etc.)."""
    url = S2_LOOKUP.format(id=requests.utils.quote(paper_id, safe=":/"))
    return _s2_get(url, {"fields": S2_FIELDS})


# ──────────────────────────────────────────────────────────────────
# BibTeX construction from S2 data
# ──────────────────────────────────────────────────────────────────

def _classify_s2(paper: dict) -> str:
    ext        = paper.get("externalIds") or {}
    pub_types  = paper.get("publicationTypes") or []
    venue      = (paper.get("venue") or "").lower()
    pub_venue  = (paper.get("publicationVenue") or {})
    venue_type = pub_venue.get("type", "").lower()

    if ("JournalArticle" in pub_types or "Conference" in pub_types
            or venue_type in ("conference", "journal")
            or any(kw in venue for kw in FORMAL_VENUE_KW)):
        return "formal"
    if "openreview" in venue:
        return "openreview"
    if "ArXiv" in ext and not ext.get("DOI") and not ext.get("DBLP"):
        return "arxiv"
    return "other"


def _s2_to_bibtex(paper: dict, original_title: str, key_hint: Optional[str]) -> str:
    """Construct a BibTeX entry from Semantic Scholar paper metadata."""
    authors   = paper.get("authors") or []
    author_str = " and ".join(a.get("name", "") for a in authors)
    year       = str(paper.get("year") or "")
    ext        = paper.get("externalIds") or {}
    pub_types  = paper.get("publicationTypes") or []
    venue      = (paper.get("venue")
                  or (paper.get("publicationVenue") or {}).get("name")
                  or "")
    journal    = paper.get("journal") or {}

    # ── Entry type ────────────────────────────────────────────────
    if "JournalArticle" in pub_types:
        entry_type, venue_field = "article", "journal"
    elif ("Conference" in pub_types
          or any(kw in venue.lower() for kw in FORMAL_VENUE_KW)):
        entry_type, venue_field = "inproceedings", "booktitle"
    elif ext.get("ArXiv"):
        entry_type, venue_field = "misc", "howpublished"
        venue = f"arXiv preprint arXiv:{ext['ArXiv']}"
    else:
        entry_type, venue_field = "misc", "howpublished"

    # ── Cite key ──────────────────────────────────────────────────
    if key_hint:
        key = key_hint
    else:
        last = (authors[0].get("name", "unknown").split()[-1]
                if authors else "unknown")
        key = re.sub(r"[^\w]", "", last.lower()) + year

    # ── Optional fields ───────────────────────────────────────────
    volume = journal.get("volume", "")
    pages  = (journal.get("pages") or "").replace("–", "--")

    lines = [f"@{entry_type}{{{key},"]
    lines.append(f"  title        = {{{{{original_title}}}}},")
    if author_str:
        lines.append(f"  author       = {{{author_str}}},")
    if year:
        lines.append(f"  year         = {{{year}}},")
    if venue:
        lines.append(f"  {venue_field:<12} = {{{venue}}},")
    if volume:
        lines.append(f"  volume       = {{{volume}}},")
    if pages:
        lines.append(f"  pages        = {{{pages}}},")
    if ext.get("DOI"):
        lines.append(f"  doi          = {{{ext['DOI']}}},")
    if ext.get("ArXiv") and entry_type == "misc":
        lines.append(f"  eprint       = {{{ext['ArXiv']}}},")
        lines.append( "  archivePrefix= {arXiv},")
    lines.append("}")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────
# Core fetch function
# ──────────────────────────────────────────────────────────────────

def fetch_bib_for_title(
    title: str,
    key_hint: Optional[str] = None,
    delay: float = 3.0,
) -> tuple[Optional[str], Optional[str], str]:
    """
    Returns (bibtex_string, abstract_or_None, source_label).

    source_label: 'dblp' | 'formal' | 'openreview' | 'arxiv' | 'other' | 'not_found'
    """

    # ── Step 1: Search Semantic Scholar ───────────────────────────
    s2_paper = _s2_search(title)
    time.sleep(delay)

    # ── Step 2a: S2 returned a DBLP key → native dblp BibTeX ──────
    if s2_paper:
        dblp_key = (s2_paper.get("externalIds") or {}).get("DBLP")
        if dblp_key:
            bib = _dblp_fetch_bib(dblp_key, key_hint)
            if bib:
                return bib, s2_paper.get("abstract"), "dblp"

    # ── Step 2b: Direct dblp search ───────────────────────────────
    dblp_key = _dblp_search_key(title)
    time.sleep(1.0)           # dblp is more lenient; 1 s is enough
    if dblp_key:
        bib = _dblp_fetch_bib(dblp_key, key_hint)
        if bib:
            abstract = s2_paper.get("abstract") if s2_paper else None
            return bib, abstract, "dblp"

    # ── Step 2c: Construct BibTeX from S2 data ────────────────────
    if s2_paper:
        bib    = _s2_to_bibtex(s2_paper, title, key_hint)
        source = _classify_s2(s2_paper)
        return bib, s2_paper.get("abstract"), source

    return None, None, "not_found"


# ──────────────────────────────────────────────────────────────────
# Output formatting
# ──────────────────────────────────────────────────────────────────

def format_entry(
    bib: str,
    abstract: Optional[str],
    source: str,
    key_hint: Optional[str],
    no_comment: bool = False,
) -> str:
    parts: list[str] = []
    if not no_comment:
        header = f"% [source: {source}]"
        if key_hint:
            header += f"  cite-key: {key_hint}"
        parts.append(header)
    parts.append(bib)
    if abstract and not no_comment:
        clean = re.sub(r"\s+", " ", abstract).strip()
        parts.append(wrap_comment(f"abstract: {clean}"))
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
            "Batch-fetch BibTeX via dblp + Semantic Scholar (no paid API key).\n"
            "Native dblp BibTeX is used whenever possible.\n"
            "Output: reference_<CST-timestamp>.bib"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python fetch_bib.py example/titles.txt\n"
            "  python fetch_bib.py --json-input example/papers.json\n"
            '  python fetch_bib.py "Attention Is All You Need"\n'
            "\n"
            "Set S2_API_KEY in .env for higher Semantic Scholar rate limits.\n"
            "  Free key: https://www.semanticscholar.org/product/api\n"
        ),
    )
    p.add_argument("input", nargs="*",
                   help="Title(s) or path to .txt / .json file.")
    p.add_argument("--json-input", metavar="FILE",
                   help='JSON: [{"key": "...", "title": "..."}, ...]')
    p.add_argument("--output", "-o", metavar="FILE",
                   help="Output file (default: reference_<CST>.bib).")
    p.add_argument("--delay", "-d", type=float, default=3.0, metavar="SEC",
                   help=(
                       "Pause between S2 calls in seconds "
                       "(default: 3.0; use 1.0 if you have S2_API_KEY)."
                   ))
    p.add_argument("--no-comment", action="store_true",
                   help="Suppress %% source/abstract comment lines.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main() -> None:
    args = build_parser().parse_args()

    entries = load_entries(args)
    if not entries:
        sys.exit("No titles provided.  Use -h for help.")

    if S2_API_KEY:
        print("S2 API key detected — using higher rate limits.", file=sys.stderr)

    found:     list[tuple] = []   # (key, title, bib, source, abstract)
    not_found: list[tuple] = []   # (title, reason)
    total = len(entries)

    for idx, (key, title) in enumerate(entries, 1):
        label = f"{title[:65]}…" if len(title) > 65 else title
        print(f"[{idx:>3}/{total}] {label}", file=sys.stderr, end="  ")
        sys.stderr.flush()

        try:
            bib, abstract, status = fetch_bib_for_title(
                title, key_hint=key, delay=args.delay
            )
        except Exception as e:
            bib, abstract, status = None, None, "error"
            print(f"\n         ↳ {e}", file=sys.stderr)

        if bib:
            found.append((key, title, bib, status, abstract))
            print(f"→ {status.upper()}", file=sys.stderr)
        else:
            not_found.append((title, status))
            print(f"→ NOT FOUND  [{status}]", file=sys.stderr)

    # ── Write .bib file ───────────────────────────────────────────
    out_path = args.output or f"reference_{cst_timestamp()}.bib"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"% Generated by gs_batch_download v{__version__}\n")
        f.write(f"% Timestamp (CST/UTC+8): {datetime.now(tz=CST).isoformat()}\n")
        f.write(f"% Total fetched: {len(found)}/{total}\n\n")
        for key, title, bib, source, abstract in found:
            block = format_entry(bib, abstract, source, key, args.no_comment)
            f.write(block + "\n\n")

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{'─'*60}", file=sys.stderr)
    print(f"Found : {len(found)}/{total}", file=sys.stderr)
    if not_found:
        print(f"\nNOT FOUND ({len(not_found)}):", file=sys.stderr)
        for t, reason in not_found:
            print(f"  ✗  {t}  [{reason}]", file=sys.stderr)
    print(f"Output: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
