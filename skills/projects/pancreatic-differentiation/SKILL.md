---
name: pancreatic-differentiation
description: The lab's know-how for differentiating hPSCs into pancreatic endocrine organoids in suspension bioreactors (6 stages, about 25 days) - stage media, quality-control checkpoints, expected morphology and failure modes. Use for any question about this differentiation, its stages, cluster or EB quality, or troubleshooting it.
---

# Pancreatic differentiation (project)

The protocol is `protocols/pancreatic_organoid_differentiation_bioreactor_20250924_154339.md`.
This skill holds what the lab checks at each stage and what it has learned.

## Conditions

- Suspension bioreactor, 60-80 rpm (tune per cell line to keep EBs intact).
- 37 °C, 5 % CO2, 5 % O2.
- Start at 1-2 × 10^6 cells/mL.
- Medium change: 50-70 % per day; every 2-3 days in stage 6.

## Stages and checkpoints

| Stage | Days | Key factors | Checkpoint before moving on |
|---|---|---|---|
| 1 Definitive endoderm | 0-5 | Activin A, BMP4, bFGF, CHIR99021 (d0-2); Activin A, low BMP4 (d2-5) | Flow: > 90 % CXCR4+CD117+, > 70 % SOX17+ |
| 2 Primitive gut tube | 5-8 | KGF (± dorsomorphin, line dependent) | Clusters compact and intact; size distribution recorded |
| 3 Pancreatic specification | 8-11 | KGF, retinoic acid, Sant-1, Noggin | PDX1+ progenitor clusters (IF) |
| 4 Early endocrine commitment | 11-13 | Noggin, SB431542 | NKX6.1 and NEUROG3 rising |
| 5 Endocrine maturation | 13-17 | Noggin, SB431542, 40 mM glucose | First endocrine cells (day 15-17) |
| 6 Final maturation | 17-25 | none | C-peptide+ cells (target up to 25 %); GSIS response |

## Morphology checks (with `organoid-morphometrics`)

- EB size target: 100-200 µm in diameter early in the protocol. Record the distribution at
  the end of every stage.
- Record the fraction of non-compact clusters (cystic, folded or elongated) at the end of
  stage 2, and their circularity, solidity and S/V ratio. Compare with earlier runs
  (`search_lab_memory`).
- To judge clusters in the protocol's own terms (flowering, over- and under-flowering) and to
  follow batches from one stage to the next, use `concept-space`.

## Failure modes

| Problem | Check first |
|---|---|
| Poor EB formation | starting density; agitation speed |
| Low endoderm efficiency | Activin A activity and timing (limit high Activin to 2 days) |
| Inconsistent differentiation | O2 at 5 %; factor stability; cell line (some need dorsomorphin in stage 2) |
| Poor survival at start | ROCK inhibitor (Y-27632, 10 µM) for the first 24 h |

## Lab findings

<!-- Approved skill-evolution proposals add dated, evidence-backed rules here. -->
