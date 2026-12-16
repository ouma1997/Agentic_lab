"""Search sources: one tool over the lab's information sources; the agent picks the ones that fit.

    search_sources(query, sources="pubmed,europepmc", max_results=8)

A source is a function (query, n) -> list of result lines, registered in SOURCES with what it
covers and the environment variable it needs, if any. The tool's description lists SOURCES, so
adding a source means writing its function and adding one Source(...) line.

Literature identifiers (PMIDs, DOIs) that a source returns are recorded for the citation guard
(labtools.literature). NCBI and Europe PMC calls share literature's rate-limited client.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable

import requests

import config.settings  # noqa: F401  (loads src/utils/.env, where the keys live)
from labtools.literature import EUROPEPMC, EUTILS, _get, _record

AGENT = {"User-Agent": "AgenticLab/1.0 (research lab agent)"}


@dataclass(frozen=True)
class Source:
    about: str                                  # what it covers, shown to the agent
    search: Callable[[str, int], list[str]]     # (query, n) -> one line or block per result
    keys: tuple[str, ...] = ()                  # environment variables; any one of them suffices


def _json(method: str, url: str, **kwargs) -> dict:
    response = requests.request(method, url, timeout=30, headers={**AGENT, **kwargs.pop("headers", {})}, **kwargs)
    response.raise_for_status()
    return response.json()


def _clip(text, n: int = 300) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n] + "..."


# --- web ------------------------------------------------------------------------------------------

def _web(query: str, n: int) -> list[str]:
    if os.getenv("SERP_API_KEY"):
        data = _json("GET", "https://serpapi.com/search", params={
            "engine": "google", "q": query, "num": n, "api_key": os.getenv("SERP_API_KEY")})
        rows = [(r.get("title"), r.get("link"), r.get("snippet")) for r in data.get("organic_results", [])]
    else:
        data = _json("POST", "https://api.tavily.com/search", json={
            "api_key": os.getenv("TAVILY_API_KEY"), "query": query, "max_results": n})
        rows = [(r.get("title"), r.get("url"), r.get("content")) for r in data.get("results", [])]
    return [f"{title}\n  {url}\n  {_clip(snippet)}" for title, url, snippet in rows[:n]]


def _deepseek_web(query: str, n: int) -> list[str]:
    data = _json("POST", "https://api.deepseek.com/v1/tools/search",
                 headers={"Authorization": f"Bearer {os.getenv('DEEPSEEK_API_KEY')}"},
                 json={"query": query, "count": n, "need_content": False})
    return [f"{r.get('title')}\n  {r.get('url')}\n  {_clip(r.get('snippet'))}" for r in data.get("results", [])[:n]]


# --- literature -----------------------------------------------------------------------------------

def _pubmed(query: str, n: int) -> list[str]:
    ids = _get(f"{EUTILS}/esearch.fcgi", {"db": "pubmed", "term": query, "retmax": n, "sort": "relevance",
                                         "retmode": "json"}).json()["esearchresult"]["idlist"]
    if not ids:
        return []
    docs = _get(f"{EUTILS}/esummary.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "json"}).json()["result"]
    _record("literature_ids", ids)
    return [f"PMID {i} | {str(docs.get(i, {}).get('pubdate', ''))[:4]} | {docs.get(i, {}).get('source', '')} | "
            f"{docs.get(i, {}).get('title', '')}" for i in ids]


def _europepmc(query: str, n: int) -> list[str]:
    rows = _get(EUROPEPMC, {"query": query, "format": "json", "resultType": "lite",
                            "pageSize": n}).json().get("resultList", {}).get("result", [])
    _record("literature_ids", [r.get("pmid") or r.get("doi") for r in rows])
    return [f"{'PMID ' + r['pmid'] if r.get('pmid') else 'DOI ' + str(r.get('doi', r.get('id')))} | "
            f"{r.get('pubYear', '')} | {'preprint' if r.get('source') == 'PPR' else r.get('journalTitle', '')} | "
            f"{r.get('title', '')}" for r in rows]


def _openalex(query: str, n: int) -> list[str]:
    params = {"search": query, "per_page": n,
              "select": "doi,ids,title,publication_year,cited_by_count,primary_location"}
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.getenv("OPENALEX_API_KEY")
    works = _json("GET", "https://api.openalex.org/works", params=params).get("results", [])
    lines = []
    for w in works:
        pmid = str((w.get("ids") or {}).get("pmid") or "").rsplit("/", 1)[-1]
        venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
        ident = f"PMID {pmid}" if pmid else f"DOI {str(w.get('doi') or '').removeprefix('https://doi.org/')}"
        _record("literature_ids", [pmid or w.get("doi")])
        lines.append(f"{ident} | {w.get('publication_year', '')} | {venue} | {w.get('title', '')} "
                     f"(cited {w.get('cited_by_count', 0)}x)")
    return lines


# --- protocols ------------------------------------------------------------------------------------

def _protocols_io(query: str, n: int) -> list[str]:
    """protocols.io matches the query as a phrase, in order ("iPSC passaging" finds nothing,
    "passaging iPSC" finds three). A query that finds nothing is searched again as its word pairs
    (both orders for two words), then as its single words, names first (capitals or digits:
    products, genes), until something is found. (Its order_field=relevance fails on their server, so results come in its default
    order.)"""
    def search(key: str) -> list[dict]:
        return _json("GET", "https://www.protocols.io/api/v3/protocols",
                     headers={"Authorization": f"Bearer {os.getenv('PROTOCOLS_IO_TOKEN')}"},
                     params={"filter": "public", "key": key, "page_size": n}).get("items", [])

    items, words = search(query), query.split()
    pairs = [" ".join(words[i:i + 2]) for i in range(len(words) - 1)] if len(words) > 2 else [" ".join(words[::-1])]
    singles = sorted(words, key=lambda w: (not re.search(r"[A-Z0-9]", w), -len(w)))
    for tries in (pairs, singles) if not items and len(words) > 1 else ():
        found = {}
        for key in tries:
            for p in search(key):
                found.setdefault(p.get("uri"), p)
        items = list(found.values())
        if items:
            break
    return [f"{p.get('title')} | DOI {p.get('doi') or '-'}\n  https://www.protocols.io/view/{p.get('uri')}"
            for p in items[:n]]


# --- molecular and biological databases -----------------------------------------------------------

def _fpbase(query: str, n: int) -> list[str]:
    proteins = _json("GET", "https://www.fpbase.org/api/proteins/", params={"name__icontains": query, "format": "json"})
    lines = []
    for p in proteins[:n]:
        s = (p.get("states") or [{}])[0]
        lines.append(f"{p.get('name')} | ex {s.get('ex_max')} nm, em {s.get('em_max')} nm | brightness {s.get('brightness')}"
                     f" | QY {s.get('qy')} | pKa {s.get('pka')} | maturation {s.get('maturation')} min"
                     f" | oligomer {p.get('agg')} | DOI {p.get('doi')}\n  https://www.fpbase.org/protein/{p.get('slug')}/")
    return lines


def _ncbi(db: str, line: Callable[[str, dict], str]) -> Callable[[str, int], list[str]]:
    """An NCBI E-utilities database: esearch for ids, esummary for one line per record."""
    def search(query: str, n: int) -> list[str]:
        ids = _get(f"{EUTILS}/esearch.fcgi", {"db": db, "term": query, "retmax": n,
                                             "retmode": "json"}).json()["esearchresult"]["idlist"]
        if not ids:
            return []
        docs = _get(f"{EUTILS}/esummary.fcgi", {"db": db, "id": ",".join(ids), "retmode": "json"}).json()["result"]
        return [line(i, docs.get(i, {})) for i in ids]
    return search


def _gene_line(uid: str, d: dict) -> str:
    organism = (d.get("organism") or {}).get("scientificname", "")
    return (f"Gene {uid} | {d.get('name')} | {organism} | {d.get('description')}\n"
            f"  {_clip(d.get('summary'), 400)}")


def _geo_line(uid: str, d: dict) -> str:
    return (f"{d.get('accession')} | {d.get('gdstype')} | {d.get('taxon')} | {d.get('n_samples')} samples | "
            f"{d.get('title')}\n  {_clip(d.get('summary'), 300)}")


def _cellosaurus(query: str, n: int) -> list[str]:
    data = _json("GET", "https://api.cellosaurus.org/search/cell-line",
                 params={"q": query, "format": "json", "rows": n, "fields": "id,ac,ox,ca,di,cc"})
    lines = []
    for c in data.get("Cellosaurus", {}).get("cell-line-list", []):
        accession = next((a["value"] for a in c.get("accession-list", []) if a.get("type") == "primary"), "")
        name = next((x["value"] for x in c.get("name-list", []) if x.get("type") == "identifier"), "")
        species = ", ".join(s.get("label", "") for s in c.get("species-list", []))
        diseases = ", ".join(d.get("label", "") for d in c.get("disease-list", []))
        lines.append(f"{accession} | {name} | {c.get('category', '')} | {species}"
                     + (f" | {diseases}" if diseases else "") + f"\n  https://www.cellosaurus.org/{accession}")
    return lines


def _uniprot(query: str, n: int) -> list[str]:
    data = _json("GET", "https://rest.uniprot.org/uniprotkb/search", params={
        "query": query, "size": n, "format": "json",
        "fields": "accession,protein_name,gene_names,organism_name,cc_function"})
    lines = []
    for e in data.get("results", []):
        name = ((e.get("proteinDescription") or {}).get("recommendedName") or {}).get("fullName", {}).get("value", "")
        genes = ", ".join(g.get("geneName", {}).get("value", "") for g in e.get("genes", []))
        function = next((t.get("value") for c in e.get("comments", []) if c.get("commentType") == "FUNCTION"
                         for t in c.get("texts", [])), "")
        organism = (e.get("organism") or {}).get("scientificName", "")
        lines.append(f"{e.get('primaryAccession')} | {genes} | {name} | {organism}\n  {_clip(function, 300)}")
    return lines


def _clinicaltrials(query: str, n: int) -> list[str]:
    data = _json("GET", "https://clinicaltrials.gov/api/v2/studies", params={
        "query.term": query, "pageSize": n,
        "fields": "NCTId,BriefTitle,OverallStatus,Phase,Condition,StartDate"})
    lines = []
    for study in data.get("studies", []):
        s = study.get("protocolSection", {})
        ident, status = s.get("identificationModule", {}), s.get("statusModule", {})
        phases = ", ".join(s.get("designModule", {}).get("phases", []))
        lines.append(f"{ident.get('nctId')} | {status.get('overallStatus')} | {phases or '-'} | "
                     f"{(status.get('startDateStruct') or {}).get('date', '')} | {ident.get('briefTitle')}")
    return lines


SOURCES: dict[str, Source] = {
    "pubmed": Source("biomedical literature (NCBI PubMed); returns PMIDs", _pubmed),
    "europepmc": Source("literature with preprints (bioRxiv, medRxiv) and open full text; add "
                        "'AND SRC:PPR' for preprints only", _europepmc),
    "openalex": Source("all scholarly works across fields, with citation counts", _openalex),
    "protocols_io": Source("published, step-by-step lab protocols (protocols.io); it matches short "
                           "phrases, so use 1-3 words, e.g. 'cerebral organoids'", _protocols_io,
                           ("PROTOCOLS_IO_TOKEN",)),
    "ncbi_gene": Source("gene records: symbol, organism, function summary (NCBI Gene); e.g. "
                        "'PDX1[sym] AND human[orgn]'", _ncbi("gene", _gene_line)),
    "geo": Source("gene expression datasets and series (NCBI GEO)", _ncbi("gds", _geo_line)),
    "cellosaurus": Source("cell lines: identity, species, disease, problems such as "
                          "contamination or misidentification", _cellosaurus),
    "uniprot": Source("proteins: names, genes, organism, function (UniProtKB)", _uniprot),
    "fpbase": Source("fluorescent proteins by name: spectra, brightness, pKa, maturation (FPbase)", _fpbase),
    "clinicaltrials": Source("clinical studies (ClinicalTrials.gov)", _clinicaltrials),
    "web": Source("the general web via Google (SerpAPI) or Tavily: vendors, prices, product pages, news",
                  _web, ("SERP_API_KEY", "TAVILY_API_KEY")),
    "deepseek_web": Source("the general web via DeepSeek's search API", _deepseek_web, ("DEEPSEEK_API_KEY",)),
}


def search_sources(query: str, sources: str = "pubmed", max_results: int = 8) -> str:
    n = min(max(int(max_results), 1), 20)
    names = [s.strip().lower() for s in sources.replace(";", ",").split(",") if s.strip()] or ["pubmed"]
    blocks = []
    for name in names:
        source = SOURCES.get(name)
        if source is None:
            blocks.append(f"## {name}\nError: unknown source. Choose from: {', '.join(SOURCES)}.")
        elif source.keys and not any(os.getenv(k) for k in source.keys):
            blocks.append(f"## {name}\nError: not configured; it needs {' or '.join(source.keys)} "
                          "(src/utils/.env). Use another source.")
        else:
            try:
                lines = source.search(query, n)
                blocks.append(f"## {name}\n" + ("\n".join(lines) if lines else f"No results for: {query}. "
                                                          "Fewer, broader terms find more (2-4 key terms)."))
            except Exception as exc:
                blocks.append(f"## {name}\nError: search failed ({type(exc).__name__}: {_clip(exc, 200)}). "
                              "Try again, simplify the query, or use another source.")
    return "\n\n".join(blocks)


# The tool's description is generated, so every registered source is listed for the agent.
search_sources.__doc__ = (
    "Search the lab's information sources and return one line per result with its identifier.\n\n"
    "Pick the sources that fit the question; several can be searched at once (\"pubmed,europepmc\").\n"
    "Sources:\n"
    + "\n".join(f"- {name}: {s.about}" + (f" [needs {' or '.join(s.keys)}]" if s.keys else "")
                for name, s in SOURCES.items())
    + "\n\nArgs:\n"
      "    query: the search query, in the syntax of the source (PubMed field tags work for pubmed).\n"
      "    sources: comma-separated source names from the list above.\n"
      "    max_results: results per source, at most 20.\n"
)
