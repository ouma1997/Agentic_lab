---
name: literature-review
description: Find, grade and synthesize published evidence (PubMed, Europe PMC incl. preprints, OpenAlex, protocols.io, FPbase) into a knowledge report with a citation for every claim; reads the top-ranked papers in full. Use when the user asks what the literature says, wants papers or references, or needs evidence for a protocol choice or a biological explanation.
---

# Literature review

## Steps

1. Restate the question as the claims that need evidence (e.g. "aggregate size affects the
   survival of hPSC-derived pancreatic progenitors").
2. Plan two to four queries per claim: one specific, one broader with synonyms
   (organoid / spheroid / aggregate / cluster; hPSC / hiPSC / hESC). Field tags (`[tiab]`) and
   date ranges (`2018:2026[dp]`) help.
3. Search with `search_sources`. Pick the sources per claim:
   - `pubmed` first for biomedical evidence;
   - `europepmc` for preprints (add `AND SRC:PPR`) and open full text, when the field moves fast;
   - `openalex` for work outside biomedicine or to see how often a paper is cited;
   - `protocols_io` when the question is how a method is done step by step;
   - `fpbase` for fluorescent proteins (spectra, brightness, maturation).
   Several sources go in one call (`sources="pubmed,europepmc"`) and count as one search;
   searches for different claims go together in one turn. Budget: a request gets a fixed
   number of searches and of reads (full texts and web pages), shared with any subagent (8 and
   6 unless the lab set others); once one is used up, its tools are gone. Spend them on the
   claims that matter most first. Never repeat a query you already ran; change it or stop.
4. **Grade, then read the best.** Before reading, score each candidate 0-2 on four criteria:
   - relevance to the claim;
   - reliability: primary research in a peer-reviewed journal over a preprint, and a review
     only for consensus;
   - recency;
   - match of the system: species, cell source, 2D or 3D, stage.

   Keep the top N (N is what the researcher asks for; 5 if they do not say) and say which ones
   you kept and why. Read them with `read_document("PMID ...")`: the open-access full text, or
   the abstract when there is none. Pass `query` with the claim's terms to get the passages
   that matter (one call per paper is usually enough); read further `part`s only when you need
   the whole paper, and never read the same part twice. Query one paper at most twice: when a
   value (a density, a ratio) is not in the passages, say the paper does not report it and move
   on. Read the rest of the cited
   articles' abstracts with `fetch_pubmed_abstracts` (up to 8 PMIDs per call). Do not cite
   from a title alone.
5. **Write the knowledge report.** For a short question, answer in the chat. For a review or
   a protocol's evidence base, also save the report as `/output/literature/<topic>.md` so
   protocol design and later sessions can use it. Either way, include:
   - a short direct answer;
   - the evidence, one bullet per claim, each ending with its PMIDs (or DOIs for preprints);
   - what the evidence does not cover, and how close each study's system is to the user's
     (species, cell source, 2D vs 3D, stage).

## Source rules

- Cite only identifiers that a tool returned in this conversation.
- Primary research supports a mechanistic claim; a review supports a statement of consensus.
  Say which one you cite. Mark preprints as not peer reviewed.
- Prefer human stem-cell-derived systems over primary rodent tissue when both exist, and say
  so when only the less matched system has data.
- If the searches find nothing relevant, say so plainly instead of stretching weaker papers.
