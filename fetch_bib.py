#!/usr/bin/env python3
"""
fetch_bib.py — Batch-fetch BibTeX for academic papers by title
               via the SerpAPI Google Scholar API.

How it works
------------
1. Search Google Scholar with the exact quoted title.
2. Find the result whose title matches EXACTLY (after normalization).
3. Collect all known versions via cluster_id; pick the best source:
     formal publication > OpenReview > arXiv > other
4. Call the google_scholar_cite engine to get structured citation data
   (APA / MLA / ISO 690 text — returned inline in JSON, no download needed).
5. Parse the APA string to extract authors, year, and venue; construct BibTeX.
6. Embed the abstract snippet as BibTeX comments.
7. Save to  reference_<CST-timestamp>.bib  (UTC+8 / China Standard Time).

Quick start
-----------
  pip install -r requirements.txt
  cp .env.example .env      # fill in your SERPAPI_KEY
  python fetch_bib.py example/titles.txt
"""

__version__ = "0.3.0"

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

SERPAPI_KEY: str = os.environ.get("SERPAPI_KEY", "")
BASE_URL = "https://serpapi.com/search"
CST = timezone(timedelta(hours=8))

FORMAL_DOMAINS = [
    "proceedings.mlr.press", "proceedings.neurips.cc", "papers.nips.cc",
    "dl.acm.org", "ieeexplore.ieee.org", "aclanthology.org",
    "ojs.aaai.org", "ijcai.org/proceedings", "openaccess.thecvf.com",
    "ecva.net", "jmlr.org", "jair.org", "transacl.org",
    "direct.mit.edu", "mitpressjournals.org", "nature.com",
    "sciencedirect.com", "link.springer.com", "onlinelibrary.wiley.com",
    "tandfonline.com", "pubs.acs.org", "rlj.metadynamics.ai",
]

FORMAL_VENUE_KW = [
    "proceedings", "journal", "conference", "workshop", "transactions",
    "neurips", "nips", "icml", "iclr", "aaai", "ijcai",
    "acl", "emnlp", "naacl", "coling", "eacl",
    "cvpr", "iccv", "eccv", "bmvc",
    "sigkdd", "kdd", "uai", "aistats", "colt", "rlc",
    "ieee", "acm",
]

SOURCE_PRIORITY = {"formal": 0, "openreview": 1, "arxiv": 2, "other": 3}


# ──────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────

def classify_source(link: str, pub_info: Optional[dict]) -> str:
    link = (link or "").lower()
    if "arxiv.org" in link:
        return "arxiv"
    if "openreview.net" in link:
        return "openreview"
    for d in FORMAL_DOMAINS:
        if d in link:
            return "formal"
    summary = ((pub_info or {}).get("summary") or "").lower()
    for kw in FORMAL_VENUE_KW:
        if kw in summary:
            return "formal"
    return "other"


def normalize_title(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def wrap_comment(text: str, width: int = 78) -> str:
    """Wrap text as BibTeX comment lines (prefixed with '% ')."""
    lines = textwrap.wrap(text, width - 3)
    return "\n".join("% " + ln for ln in lines)


def cst_timestamp() -> str:
    return datetime.now(tz=CST).strftime("%Y%m%d_%H%M%S")


# ──────────────────────────────────────────────────────────────────
# SerpAPI
# ──────────────────────────────────────────────────────────────────

def _call(params: dict) -> dict:
    if not SERPAPI_KEY:
        raise RuntimeError(
            "SERPAPI_KEY not set.\n"
            "  cp .env.example .env  # then fill in your key"
        )
    r = requests.get(BASE_URL, params={**params, "api_key": SERPAPI_KEY}, timeout=30)
    r.raise_for_status()
    return r.json()


def _search(query: str, num: int = 10) -> list[dict]:
    return _call({"engine": "google_scholar", "q": query, "num": num}).get(
        "organic_results", []
    )


def _versions(cluster_id: str) -> list[dict]:
    return _call(
        {"engine": "google_scholar", "cluster": cluster_id, "num": 20}
    ).get("organic_results", [])


def _cite(result_id: str) -> dict:
    """Return the google_scholar_cite response (citations + links)."""
    return _call({"engine": "google_scholar_cite", "q": result_id})


# ──────────────────────────────────────────────────────────────────
# APA → BibTeX parser
# ──────────────────────────────────────────────────────────────────

def _parse_apa(apa: str, original_title: str) -> dict:
    """
    Extract structured fields from an APA citation string.

    Returns a dict with keys:
      authors, year, venue, entry_type, volume, pages, number, arxiv_id, doi
    """
    result = {
        "authors": "", "year": "", "venue": "", "entry_type": "misc",
        "volume": "", "pages": "", "number": "", "arxiv_id": "", "doi": "",
    }

    # ── 1. Year ──────────────────────────────────────────────────
    year_m = re.search(r"\((\d{4})(?:,\s*[A-Za-z]+(?:\s+\d+)?)?\)", apa)
    if not year_m:
        return result
    result["year"] = year_m.group(1)

    # ── 2. Authors (before year parenthesis) ─────────────────────
    authors_raw = apa[: year_m.start()].strip().rstrip("., ")
    result["authors"] = re.sub(r"\s*&\s*", " and ", authors_raw).strip()

    # ── 3. Content after "(Year)." ────────────────────────────────
    rest = apa[year_m.end():].lstrip(" .)").strip()

    # ── 4. Locate title end in 'rest' ────────────────────────────
    # We know the original title; find where it ends in rest (case-insensitive).
    # Use first 6 words as a safe anchor.
    title_words = re.sub(r"[^\w\s]", " ", original_title).split()[:6]
    anchor = r"\s+".join(re.escape(w) for w in title_words)
    title_m = re.search(anchor, rest, re.IGNORECASE)

    if title_m:
        # Find end of title: the ". " that follows it
        after_title_start = title_m.start() + len(re.sub(r"\s+", " ", original_title))
        # Advance to next ". " boundary
        period_m = re.search(r"\.\s+", rest[after_title_start:])
        if period_m:
            venue_raw = rest[after_title_start + period_m.end():].strip()
        else:
            venue_raw = ""
    else:
        # Fallback: split on ". " and take the second part
        parts = re.split(r"\.\s+", rest, maxsplit=1)
        venue_raw = parts[1].strip() if len(parts) > 1 else ""

    # ── 5. Classify venue ─────────────────────────────────────────
    venue_raw = venue_raw.rstrip(".")

    # arXiv
    arxiv_m = re.search(r"arXiv:(\d{4}\.\d{4,5})", venue_raw, re.IGNORECASE)
    if arxiv_m or re.search(r"arXiv", venue_raw, re.IGNORECASE):
        result["entry_type"] = "misc"
        if arxiv_m:
            result["arxiv_id"] = arxiv_m.group(1)
        result["venue"] = venue_raw
        return result

    # Conference: starts with "In " (APA) or contains "proceedings/conference"
    in_m = re.match(r"In\s+(.+)", venue_raw, re.IGNORECASE)
    if in_m:
        result["entry_type"] = "inproceedings"
        result["venue"] = in_m.group(1).strip().rstrip(".")
        return result
    if re.search(r"proceedings|conference|symposium|workshop", venue_raw, re.I):
        result["entry_type"] = "inproceedings"
        result["venue"] = venue_raw
        return result

    # Journal: "Journal Name, vol(issue), pages"
    journal_m = re.match(
        r"(.+?),\s*(\d+)(?:\((\d+)\))?,?\s*([\d\-–]+)?", venue_raw
    )
    if journal_m:
        result["entry_type"] = "article"
        result["venue"] = journal_m.group(1).strip()
        result["volume"] = journal_m.group(2) or ""
        result["number"] = journal_m.group(3) or ""
        result["pages"] = (journal_m.group(4) or "").replace("–", "--")
        # DOI
        doi_m = re.search(r"https?://doi\.org/(\S+)", venue_raw)
        if doi_m:
            result["doi"] = doi_m.group(1).rstrip(".")
        return result

    # Fallback
    if venue_raw:
        result["venue"] = venue_raw
    return result


def build_bibtex(
    parsed: dict,
    original_title: str,
    key_hint: Optional[str] = None,
) -> str:
    """
    Assemble a BibTeX entry string from parsed APA fields.
    Double-braces the title to preserve capitalisation.
    """
    entry_type = parsed["entry_type"]
    year = parsed["year"]
    authors = parsed["authors"]
    venue = parsed["venue"]

    # Cite key
    if key_hint:
        key = key_hint
    else:
        first_last = re.sub(r"[^\w]", "", authors.split(",")[0].strip().lower())
        key = f"{first_last}{year}"

    venue_field = {
        "inproceedings": "booktitle",
        "article":       "journal",
    }.get(entry_type, "howpublished")

    lines = [f"@{entry_type}{{{key},"]
    lines.append(f"  title        = {{{{{original_title}}}}},")
    if authors:
        lines.append(f"  author       = {{{authors}}},")
    if year:
        lines.append(f"  year         = {{{year}}},")
    if venue:
        lines.append(f"  {venue_field:<12} = {{{venue}}},")
    if parsed["volume"]:
        lines.append(f"  volume       = {{{parsed['volume']}}},")
    if parsed["number"]:
        lines.append(f"  number       = {{{parsed['number']}}},")
    if parsed["pages"]:
        lines.append(f"  pages        = {{{parsed['pages']}}},")
    if parsed["arxiv_id"]:
        lines.append(f"  eprint       = {{{parsed['arxiv_id']}}},")
        lines.append( "  archivePrefix= {arXiv},")
    if parsed["doi"]:
        lines.append(f"  doi          = {{{parsed['doi']}}},")
    lines.append("}")
    return "\n".join(lines)


def citations_to_bibtex(
    cite_data: dict,
    original_title: str,
    key_hint: Optional[str] = None,
) -> Optional[str]:
    """
    Given the google_scholar_cite JSON response, build a BibTeX string.
    Tries APA first; falls back to minimal entry if parsing fails.
    """
    snippets = {c["title"]: c["snippet"] for c in cite_data.get("citations", [])}
    apa = snippets.get("APA", "")
    if not apa:
        return None

    parsed = _parse_apa(apa, original_title)
    if not parsed.get("authors") and not parsed.get("year"):
        return None

    return build_bibtex(parsed, original_title, key_hint)


# ──────────────────────────────────────────────────────────────────
# Core fetch function
# ──────────────────────────────────────────────────────────────────

def fetch_bib_for_title(
    title: str,
    key_hint: Optional[str] = None,
    delay: float = 1.0,
) -> tuple[Optional[str], Optional[str], str]:
    """
    Returns ``(bibtex, abstract_snippet, source_type)``.
    source_type: 'formal' | 'openreview' | 'arxiv' | 'other' | 'not_found'
    """
    target_norm = normalize_title(title)

    # 1. Search ───────────────────────────────────────────────────
    results = _search(f'"{title}"', num=10)
    time.sleep(delay)

    # 2. Exact-title match ────────────────────────────────────────
    matched: Optional[dict] = None
    for r in results:
        if normalize_title(r.get("title", "")) == target_norm:
            matched = r
            break
    if matched is None:
        return None, None, "not_found"

    snippet: str = matched.get("snippet") or ""

    # 3. All versions → pick best source ──────────────────────────
    inline = matched.get("inline_links") or {}
    cluster_id: Optional[str] = (inline.get("versions") or {}).get("cluster_id")

    candidates = [matched]
    if cluster_id:
        try:
            candidates.extend(_versions(cluster_id))
            time.sleep(delay)
        except Exception:
            pass

    best: Optional[dict] = None
    best_p = 999
    for c in candidates:
        p = SOURCE_PRIORITY[classify_source(c.get("link", ""), c.get("publication_info"))]
        if p < best_p:
            best_p, best = p, c

    if best is None:
        return None, None, "not_found"

    source_label = ("formal", "openreview", "arxiv", "other")[best_p]

    # 4. Cite API → parse APA → BibTeX ────────────────────────────
    result_id = best.get("result_id")
    if not result_id:
        return None, None, "not_found"

    cite_data = _cite(result_id)
    time.sleep(delay)

    bib = citations_to_bibtex(cite_data, title, key_hint)
    if not bib:
        return None, None, "not_found"

    return bib, snippet or None, source_label


# ──────────────────────────────────────────────────────────────────
# Output formatting
# ──────────────────────────────────────────────────────────────────

def format_entry(
    bib: str,
    snippet: Optional[str],
    source: str,
    key_hint: Optional[str] = None,
    no_comment: bool = False,
) -> str:
    parts: list[str] = []
    if not no_comment:
        header = f"% [source: {source}]"
        if key_hint:
            header += f"  cite-key: {key_hint}"
        parts.append(header)
    parts.append(bib)
    if snippet and not no_comment:
        clean = re.sub(r"\s+", " ", snippet).strip()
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
            "Batch-fetch BibTeX from Google Scholar by exact paper title.\n"
            "BibTeX is constructed from APA citation data (no direct download).\n"
            "Output: reference_<CST-timestamp>.bib"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python fetch_bib.py example/titles.txt\n"
            "  python fetch_bib.py --json-input example/papers.json\n"
            '  python fetch_bib.py "Attention Is All You Need"\n'
        ),
    )
    p.add_argument("input", nargs="*",
                   help="Title(s) or path to .txt / .json file.")
    p.add_argument("--json-input", metavar="FILE",
                   help='JSON: [{"key": "...", "title": "..."}, ...]')
    p.add_argument("--output", "-o", metavar="FILE",
                   help="Output file (default: reference_<CST>.bib).")
    p.add_argument("--delay", "-d", type=float, default=1.0, metavar="SEC",
                   help="Pause between API calls in seconds (default: 1.0).")
    p.add_argument("--no-comment", action="store_true",
                   help="Suppress %% source/abstract comment lines.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main() -> None:
    args = build_parser().parse_args()

    if not SERPAPI_KEY:
        sys.exit(
            "Error: SERPAPI_KEY is not set.\n"
            "  cp .env.example .env  # then paste your key\n"
            "  — or —  export SERPAPI_KEY=your_key_here"
        )

    entries = load_entries(args)
    if not entries:
        sys.exit("No titles provided.  Use -h for help.")

    found:     list[tuple] = []   # (key, title, bib, source, snippet)
    not_found: list[tuple] = []   # (title, reason)
    total = len(entries)

    for idx, (key, title) in enumerate(entries, 1):
        label = f"{title[:65]}…" if len(title) > 65 else title
        print(f"[{idx:>3}/{total}] {label}", file=sys.stderr, end="  ")
        sys.stderr.flush()
        try:
            bib, snippet, status = fetch_bib_for_title(
                title, key_hint=key, delay=args.delay
            )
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

    # ── Write output ──────────────────────────────────────────────
    out_path = args.output or f"reference_{cst_timestamp()}.bib"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"% Generated by gs_batch_download v{__version__}\n")
        f.write(f"% Timestamp (CST/UTC+8): {datetime.now(tz=CST).isoformat()}\n")
        f.write(f"% Total fetched: {len(found)}/{total}\n\n")
        for key, title, bib, source, snippet in found:
            block = format_entry(bib, snippet, source, key, args.no_comment)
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
