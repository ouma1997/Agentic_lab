---
name: lab-memory
description: How to use and grow the lab's memory - what to look up before a task, what is worth storing after it, how findings are confirmed or contested, and how confirmed findings become skill rules. Use when starting work in a project or on a protocol, after an analysis produces a result, when the user asks what the lab learned, or when asked to consolidate the memory.
metadata:
  include_tools: sync_lab_memory capture_ar_session
---

# Lab memory

The memory holds what the lab's work found; skills hold how the lab works. In a research project,
the memory belongs to the project and evolves:

- storing a finding the memory already has **confirms** it; a confirmation from a new source (another
  session) on new data (another file, sample, batch or donor) makes it stronger. Re-analysing the
  same data is not a new confirmation;
- two findings that cannot both be true are **contested** and shown to the researcher;
- a finding confirmed by several sources is **distilled** into a proposed rule for the project's
  skill, with what PubMed says about it, and a researcher approves or rejects it (skill-evolution).

The project's strongest findings are in your prompt ("What this project has learned"), so you
start every session knowing them.

## Before a task

Call `search_lab_memory` with the task's key terms: the protocol step, stage, cell line, failure
mode. Use relevant findings in the plan, with their finding number, and say how often each was
confirmed. Treat a contested finding as open.

## After a task

Store a finding with `store_lab_memory` when it would change a later decision:

- a measured result with its context, e.g. "end of stage 2, 12 clusters: compact median
  eq_diameter 235 µm";
- a failure and its cause, if known;
- a parameter that worked or failed (segmentation settings, seeding density);
- a decision the researcher made, and why.

Write each finding with:
- `title`: the claim in a few words;
- `description`: one or two sentences with the numbers and conditions;
- `evidence`: semicolon-separated, the source first (the session, run or sample, e.g.
  `run S2-0426; /output/morph/morphometrics.csv`), then files, sample ids, PMIDs;
- `data`: semicolon-separated, the data it was measured on (data files, sample, batch or donor
  ids, e.g. `morphometrics_S2-0426.csv; batch 7`), so the memory can tell a new experiment from a
  re-analysis;
- `confidence`: high when measured and checked, medium when measured once, low when inferred.

Do not store chat, plans, or anything already in a skill or protocol.

## From the bench

What happened during an AR session (how long each step took, deviations ObserverVision flagged,
adaptations, key frames) can become findings too. When the researcher asks to add a bench session
to a project's memory, call `capture_ar_session()` to list the recorded sessions, then
`capture_ar_session(stream_dir, project)`. Report the findings it added or confirmed.

## Consolidating

The desk consolidates each project's memory by itself every few minutes. When the researcher asks
to consolidate now, or before a project review, call `sync_lab_memory(project=...)`, then report
what it merged, which findings it flagged as contested, and which skill rules it proposed.

## From memory to skill

`sync_lab_memory` proposes rules from findings with at least two independent observations. You can also
propose one yourself with `skill-evolution` when a researcher verified a fix; cite the finding
numbers and sessions as evidence.
