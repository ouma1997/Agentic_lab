# Protocol review rubric

The agent-as-judge review of a protocol draft or revision. The judge is not the protocol's author:
it reads the protocol fresh, checks claims against sources, and scores four criteria from 1 (major
problems) to 5 (no problems found).

| Criterion | What to check |
|---|---|
| Technical accuracy and scientific rigor | Concentrations, volumes, times, temperatures and densities are plausible and internally consistent (units, dilutions, totals); controls and replicates fit the readouts; the order of steps works; QC checkpoints have pass criteria |
| Consistency with current literature | Key parameters agree with recent primary literature or the lab's own validated protocols; departures are justified; outdated reagents or methods are flagged |
| Experimental feasibility | The schedule fits real days (feeding, weekends, overnight steps); hands-on time, equipment and reagents are realistic; safety is addressed |
| Cross-validation with online sources | The parameters that matter most (critical concentrations, timings) are checked with `search_sources` and `read_document`; each check names its source |

Check at most the five parameters that matter most, with at most six look-ups in all
(`search_sources` and `read_document` calls); a parameter the sources do not settle is a question,
not a reason to keep searching.

Return:

1. The four scores, each with one sentence.
2. Flaws, most serious first: step number, the problem, the evidence (source, PMID, file or the
   lab's memory), and the fix.
3. Questions only the researcher can answer (constraints, reagents in stock, equipment), if any.
4. Verdict: ready, ready after the listed fixes, or needs rework.

Use only what sources returned; label anything else as judgment.
