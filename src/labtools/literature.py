"""Literature access shared by the search sources: NCBI/EBI client, citation registry, abstracts.

Requests are spaced to stay under NCBI's limit of 3 requests per second without an API key
(NCBI_API_KEY raises it to 10) and retried on throttling, so parallel tool calls do not fail.

Every identifier a tool returns is recorded in the session (`literature_ids`), and every PMID whose
abstract was fetched is recorded as read (`literature_read`). The agent runtime's citation guard
checks answers against these records: a citation must come from a tool, and from an abstract
that was actually read.
"""

from __future__ import annotations

import os
import threading
import time

import requests

from core.session import app_session

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_lock = threading.Lock()
_last_call = [0.0]


def _record(key: str, ids) -> None:
    seen = app_session.get(key)
    if not isinstance(seen, set):
        seen = set()
        app_session[key] = seen
    seen.update(str(i) for i in ids if i)


def cited_sources() -> tuple[set[str], set[str]]:
    """(identifiers returned by literature tools, PMIDs whose abstracts were read) in this session."""
    returned, read = app_session.get("literature_ids"), app_session.get("literature_read")
    return (returned if isinstance(returned, set) else set()), (read if isinstance(read, set) else set())


def _get(url: str, params: dict, *, attempts: int = 3) -> requests.Response:
    key = os.getenv("NCBI_API_KEY")
    gap = 0.11 if key else 0.35
    if key and url.startswith(EUTILS):
        params = {**params, "api_key": key}
    for attempt in range(attempts):
        with _lock:
            wait = _last_call[0] + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_call[0] = time.monotonic()
        response = requests.get(url, params={**params, "tool": "agentic_lab"}, timeout=30)
        if response.status_code == 429 or (response.status_code >= 500 and attempt < attempts - 1):
            time.sleep(1.0 + attempt)
            continue
        response.raise_for_status()
        return response
    response.raise_for_status()
    return response


def fetch_pubmed_abstracts(pmids: str) -> str:
    """Fetch the abstracts of PubMed articles before citing them.

    Args:
        pmids: comma-separated PMIDs, at most 8.
    """
    ids = [p.strip() for p in pmids.replace(" ", ",").split(",") if p.strip().isdigit()][:8]
    if not ids:
        return "Error: give comma-separated numeric PMIDs."
    try:
        text = _get(f"{EUTILS}/efetch.fcgi", {
            "db": "pubmed", "id": ",".join(ids), "rettype": "abstract", "retmode": "text"}).text
    except Exception as exc:
        return f"Error: PubMed fetch failed ({exc})."
    _record("literature_ids", ids)
    _record("literature_read", ids)
    return text[:15000]
