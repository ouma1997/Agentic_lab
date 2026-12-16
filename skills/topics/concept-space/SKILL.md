---
name: concept-space
description: Turn a protocol's own words into a measurable space for its cell clusters or organoids. Write a vocabulary of visual concepts from the protocol, have the vision model score every object 0-3 on each concept, find the subtypes at each step, judge them against the protocol's expected and failed outcomes, and follow each batch from one step to the next by optimal transport (which early subtypes lead to which later ones). Use when the user asks which morphological states a protocol produces, whether objects look as the protocol expects at a step, or how the morphology at one step predicts the next.
metadata:
  include_tools: run_skill_script
---

# Concept space

Scripts: `concept-space/scripts/concept_space.py` (this skill) and
`organoid-morphometrics/scripts/describe_objects.py`; run them with `run_skill_script`. Put each analysis in its own
folder, e.g. `/output/concepts/<name>/`. Every dimension of the space is a concept written from the protocol, so the
subtypes, fates and predictions read in the protocol's words, and a researcher can check each one.

## Steps

1. **Objects.** Segment and measure every image with `organoid-morphometrics` (its steps 1-4: segment, check,
   choose, measure), whole objects above the minimum size only. Write the sample sheet `META.csv` with `run_python`:
   one row per object with `object` (and `image`), the group (the protocol step, day or condition), the batch (the
   culture followed from step to step), the measurements and, to keep a test set apart, `half` (discovery or
   confirmation, by batch).
2. **Outcomes and vocabulary from the protocol.** Read the protocol (`read_protocol` or `read_document`), above all
   what objects should and should not look like at these steps: the expected outcomes, the legends of figures of good
   and poor morphology, the troubleshooting. First write down, for each step, the outcomes it names in its own words
   (for example "flowering", "over-flowering", "under-flowering"): steps 4 and 5 need them. Then write 6-12 visual
   concepts that together capture that morphology, for example
   outline and shape, size in the frame, edges, interior, folding or lobes, budding and detached pieces. Each must be
   judgeable from one object's image alone. For each, give a one-sentence definition and what a 0 and a 3 look like.
   The model that scores them stays blind, so name no step, stage, day, condition, cell type or lineage. Save one
   markdown table, `concept | definition | 0 | 3`, as `VOCABULARY.md`, and check it:
   `concept_space.py vocabulary VOCABULARY.md --forbid <word> <word> ...`, giving every word that would tell the
   model an object's group: stage and step names, days, conditions, cell types, lineages. Do not forbid the visual
   words the protocol uses for shapes (flower, fluffy, round): the concepts are made of them.
   Fix every problem it prints. Note, for each concept, the protocol sentence it comes from.
3. **Score every object** on the vocabulary with the vision model:
   `describe_objects.py <segmentation folder> --concepts VOCABULARY.md --context "<system, imaging>" --context-file <protocol excerpt> --frame-um <one frame for all> --seed 1`
   writes `concept_scores.csv`. Give every group the same context, and never the group. For marker words, also
   describe the objects (the same command without `--concepts`; organoid-morphometrics step 6).
4. **Subtypes per group:**
   `concept_space.py subtypes concept_scores.csv --meta META.csv --out <dir> --group <column> --batch <column> --min-subtypes <group>=<n> ... --measure eq_diameter_um solidity [--descriptions descriptions.csv] [--um-per-px <scale>]`.
   n is the number of outcomes, good and poor, the protocol names for that step (step 2; 2 when it names none);
   `--min-subtypes` is required. The script chooses the clustering resolution (rules C1-C3 in its help). Read `resolution_grid.csv` and
   `subtypes.md`, and open every `sheet_<subtype>.png` of the step you will judge with `read_file`, before naming.
5. **Name the subtypes against the protocol, three times independently.** One judgement varies from session to
   session, so the verdicts come from three independent namings and their majority. For each step judged, delegate
   the naming to the `subtype-namer` subagent three times (`task`), each with the same brief and nothing of your own
   reading: the group; the subtypes folder (`subtypes.md`, `subtypes.csv`, the sheets); the protocol and its images
   of good and poor objects; the step's outcomes from step 2; and its own output file,
   `<dir>/subtypes_named_r<k>.csv` (k = 1, 2, 3). Each returns a table: subtype, name, description, verdict (one of
   the outcomes, `artifact` or `none`) and reasons. Combine them:
   `concept_space.py names <dir>/subtypes_named_r1.csv <dir>/subtypes_named_r2.csv <dir>/subtypes_named_r3.csv --subtypes <dir>/subtypes.csv --outcomes <the step's outcomes> --out <dir>/subtypes_named.csv`.
   It gives each subtype the majority verdict and its votes (k/3).
   - A namer's file is missing or malformed: ask that namer again.
   - A subtype has no majority: report it as undecided, with the three verdicts; do not decide it yourself.
   - An outcome the protocol names at the step, good or poor, has no subtype: `names` says whether to rerun step 4
     with `--min-subtypes <group>=<n>` (fewer subtypes than outcomes) or to report it as not found.

   After the namings, open the sheets yourself, to describe the subtypes in your answer.
6. **Link one step to the next:**
   `concept_space.py link concept_scores.csv --labels <dir>/labels.csv --source <earlier group> --target <later group> --out <dir2> --favourable <the subtype whose majority verdict is the expected outcome>`.
   Read:
   - `fate_matrix.csv`: P(later subtype | earlier subtype), and the row over all source objects. An earlier subtype
     whose P(favourable) is well above that row is where the good outcomes come from. `flows.csv` and `flows.png` add
     the share of each later subtype that comes from each earlier one.
   - `neighbours.csv`: a later subtype whose objects' nearest neighbours are mostly earlier objects (close to the
     random-mixing row), and whose exact score vectors occur earlier, did not change between the steps.
   - `streams.png`: the transport drawn on the UMAP, for every batch and for the batches richest and poorest in the
     favourable subtype. The direction of the streams comes from the method (each batch's earlier objects are paired
     with its later ones), so state findings from the tables, not from the picture.
7. **Predict and interpret.** Does a batch's earlier composition predict its later outcome? `link` wrote
   `batches.csv`: one row per batch with its source subtype shares (`source_share_*`), source concept means
   (`source_mean_*`), target subtype shares and `favourable_share`. With `data-analysis`: rank correlations with
   n = batches, a rule built on the discovery half and tested on the other. Interpret against
   the protocol: which earlier morphology its checkpoint should select, in its own words. Answer with:
   - the vocabulary;
   - the subtypes, with names, majority verdicts and votes, shares and sheets;
   - the fate matrix and its key numbers;
   - what predicts the later outcome, and how well on the test half;
   - figure paths;
   - limitations.
8. **Store** the vocabulary, the subtype names and verdicts, and the findings with `store_lab_memory`.

## Rules

- The vision model sees the pixels and one fixed context, never the group: put every group name in `--forbid` and
  none in the context.
- Keep the vocabulary fixed once scoring has started; a changed vocabulary means scoring every object again.
- Quote the tables' numbers. n is objects for subtype sizes and batches for anything about batches.
- Many images go to the `morphology-analyst` subagent for steps 1 and 3.
