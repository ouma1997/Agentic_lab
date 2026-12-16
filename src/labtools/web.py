"""Read the web and documents as text: pages (fetch_url), and papers, PDFs and files (read_document).

Web search is the `web` source in labtools.sources. read_document reads the full text that the
literature-review skill grades and keeps: open-access articles from Europe PMC, PDFs, local files.
"""

from __future__ import annotations

import html
import io
import os
import re
import time
from pathlib import Path

import requests

from labtools.literature import EUROPEPMC, _get, _record, fetch_pubmed_abstracts


def fetch_url(url: str, max_chars: int = 12000) -> str:
    """Fetch a web page and return its readable text.

    Args:
        url: http(s) address.
        max_chars: maximum characters returned.
    """
    if not url.startswith(("http://", "https://")):
        return "Error: only http(s) URLs can be fetched."
    try:
        response = requests.get(url, timeout=30, headers={"User-Agent": "AgenticLab/1.0"})
        response.raise_for_status()
    except Exception as exc:
        return f"Error: could not fetch {url} ({exc})."
    text = response.text
    if "html" in response.headers.get("content-type", ""):
        text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", text)
        text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max(500, min(max_chars, 50000))]


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)


def _jats_text(xml: str) -> str:
    """The abstract and body of a JATS article (Europe PMC full text), as plain text."""
    parts = re.findall(r"(?s)<abstract[^>]*>.*?</abstract>|<body>.*?</body>", xml)
    text = re.sub(r"</(title|p|sec)>", "\n", "".join(parts) or xml)
    return html.unescape(re.sub(r"(?s)<[^>]+>", "", text))


def _europepmc_full_text(pmcid: str) -> str:
    response = _get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML", {})
    return _jats_text(response.text)


PART_CHARS = 6000   # below the desk's tool-result pruner (8,192 chars): what was read stays in view
QUERIES_PER_SOURCE, QUERY_WINDOW_S = 2, 900
_queries: dict[str, list[float]] = {}  # source -> times it was queried (a model hunting for a value it lacks)


PROTOCOLS_IO = re.compile(r"protocols\.io/view/([\w.-]+(?:/v\d+)?)|(10\.17504/protocols\.io\.[\w.]+(?:/v\d+)?)", re.I)


def _protocols_io_text(identifier: str) -> str:
    """A protocols.io protocol (its URI or DOI) through the API: the web page is drawn by JavaScript."""
    if not os.getenv("PROTOCOLS_IO_TOKEN"):
        return "Error: reading protocols.io needs PROTOCOLS_IO_TOKEN (free, at protocols.io/developers)."
    response = requests.get(f"https://www.protocols.io/api/v4/protocols/{identifier}",
                            params={"content_format": "markdown"}, timeout=60,
                            headers={"Authorization": f"Bearer {os.getenv('PROTOCOLS_IO_TOKEN')}"})
    response.raise_for_status()
    protocol = response.json().get("payload") or {}
    lines = [f"# {protocol.get('title', '').strip()}", f"DOI {protocol.get('doi') or '-'} | {protocol.get('url', '')}"]
    for key, heading in (("description", "Abstract"), ("guidelines", "Guidelines"), ("before_start", "Before start"),
                         ("materials_text", "Materials"), ("warning", "Safety warnings")):
        if (protocol.get(key) or "").strip():
            lines += [f"## {heading}", protocol[key].strip()]
    section = None
    for number, step in enumerate(protocol.get("steps") or [], 1):
        if step.get("section") and step["section"] != section:
            section = step["section"]
            lines.append(f"## {re.sub(r'<[^>]+>', '', section).strip()}")   # section titles come as HTML
        lines.append(f"{number}. {(step.get('step') or '').strip()}")
    return "\n\n".join(lines)


def _document_text(source: str) -> str:
    """The whole text of a source, or a string starting with "Error:" / "No open-access"."""
    if re.fullmatch(r"PMC\d+", source, re.I):
        return _europepmc_full_text(source.upper())
    if match := re.fullmatch(r"(?:PMID[:\s]*)?(\d{6,9})", source, re.I):
        pmid = match.group(1)
        hits = _get(EUROPEPMC, {"query": f"EXT_ID:{pmid} AND SRC:MED", "format": "json",
                                "resultType": "core"}).json()["resultList"]["result"]
        pmcid = next((h.get("pmcid") for h in hits if h.get("isOpenAccess") == "Y" and h.get("pmcid")), None)
        if not pmcid:
            return f"No open-access full text for PMID {pmid}; its abstract:\n" + fetch_pubmed_abstracts(pmid)
        _record("literature_ids", [pmid])
        _record("literature_read", [pmid])               # its full text was read: it may be cited
        return f"PMID {pmid} ({pmcid}), open-access full text:\n" + _europepmc_full_text(pmcid)
    if match := PROTOCOLS_IO.search(source):
        return _protocols_io_text(match.group(1) or match.group(2))
    if source.startswith(("http://", "https://")):
        response = requests.get(source, timeout=60, headers={"User-Agent": "AgenticLab/1.0"})
        response.raise_for_status()
        if "pdf" in response.headers.get("content-type", "") or source.lower().endswith(".pdf"):
            return _pdf_text(response.content)
        return fetch_url(source, 100000)
    from labtools.execution import real_path

    path = Path(real_path(source))
    if not path.is_file():
        return f"Error: no file {source}."
    return _pdf_text(path.read_bytes()) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8", errors="replace")


def _paragraphs(text: str) -> list[str]:
    """Paragraphs, none longer than PART_CHARS. Text from a PDF breaks at every printed line, so lines
    are grouped (keeping their breaks) until a blank line, or a sentence's end once there are 300
    characters."""
    paragraphs, lines = [], []
    for line in (raw.strip() for raw in text.split("\n")):
        lines += [line] if line else []
        if lines and (not line or sum(map(len, lines)) >= 300 and line.endswith((".", "!", "?", ":"))):
            paragraphs.append("\n".join(lines))
            lines = []
    paragraphs += ["\n".join(lines)] if lines else []
    return [p[i:i + PART_CHARS] for p in paragraphs for i in range(0, len(p), PART_CHARS)]


def _parts(paragraphs: list[str]) -> list[str]:
    """Consecutive paragraphs packed into parts of at most PART_CHARS."""
    parts, current = [], ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 1 > PART_CHARS:
            parts.append(current)
            current = ""
        current = f"{current}\n{paragraph}" if current else paragraph
    return parts + ([current] if current else [])


def read_document(source: str, query: str = "", part: int = 1) -> str:
    """Read a paper or document: an open-access article, a PDF, a web page or a lab file. A long one
    comes in parts of about 6,000 characters; with `query`, you get only the passages about it (a
    short one comes whole). Never read the same part twice: what you read stays in the conversation.

    Args:
        source: "PMC1234567" or "PMID 12345678" (open-access full text from Europe PMC, else the
            abstract), a protocols.io link or DOI (its steps), an http(s) URL (HTML or PDF), or a
            file path (PDF or text: .md, .txt, .csv, .json, .xml, .html; /output/... paths work).
        query: the terms you need, e.g. "T cell to organoid ratio, killing assay": returns the
            passages that mention them, best first, instead of the parts in order.
        part: which part to read (1, 2, ...) when there is no query.
    """
    source = source.strip()
    if query.strip():
        now = time.monotonic()
        recent = [at for at in _queries.get(source, []) if now - at < QUERY_WINDOW_S]
        if len(recent) >= QUERIES_PER_SOURCE:
            return (f"Note: {source} was already queried {len(recent)} times (by you or a subagent). A value "
                    "not in those passages is not reported by this paper: say so and move on.")
        _queries[source] = [*recent, now]
    try:
        text = _document_text(source)
    except Exception as exc:
        return f"Error: could not read {source} ({type(exc).__name__}: {exc})."
    if text.startswith(("Error:", "No open-access")):
        return text
    paragraphs = _paragraphs(re.sub(r"[ \t]+", " ", text))
    if not paragraphs:
        return f"Error: {source} has no extractable text (a scanned PDF needs OCR)."
    parts = _parts(paragraphs)
    if query.strip() and len(parts) > 1:
        words = {w for w in re.findall(r"\w{3,}", query.lower())}
        # Rank real paragraphs (not headings) by how many of the terms they contain, then how often.
        # A protocol's numbered steps are short ("1. Plate 100K cells per well") but are what is asked for.
        scored = sorted(((sum(w in p.lower() for w in words), sum(p.lower().count(w) for w in words), i)
                         for i, p in enumerate(paragraphs) if len(p) >= 150 or re.match(r"\d+\.\s", p)),
                        reverse=True)
        chosen, size = [], 0
        for score, _, i in scored:
            if score == 0 or size + len(paragraphs[i]) > PART_CHARS:
                continue
            chosen.append(i)
            size += len(paragraphs[i])
        if not chosen:
            return f"No passage of {source} mentions {query!r}. It has {len(parts)} parts; read part=1 for the start."
        return (f"Passages of {source} about {query!r} ({len(chosen)} of {len(paragraphs)} paragraphs; the document "
                f"has {len(parts)} parts):\n\n" + "\n[...]\n".join(paragraphs[i] for i in sorted(chosen)))
    if len(parts) == 1:
        return parts[0]
    if not 1 <= part <= len(parts):
        return f"Error: {source} has parts 1 to {len(parts)}."
    more = f"\n\n[part {part} of {len(parts)}; next: part={part + 1}]" if part < len(parts) else f"\n\n[part {part} of {len(parts)}, the last]"
    return f"Part {part} of {len(parts)} of {source}:\n\n{parts[part - 1]}{more}"
