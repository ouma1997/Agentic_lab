---
name: data-analysis
description: Analyze experimental data (tables such as flow cytometry, qPCR, GSIS or perifusion exports; images; text records) by writing and running Python, and interpret the results against the protocol. Use when the user provides data files or asks for statistics, plots or an interpretation of results.
metadata:
  include_tools: run_skill_script compare_to_lab
---

# Data analysis

## Steps

1. **Inventory and classify the data.** List the files, and say for each whether it is a table,
   an image or text (protocol notes, lab records); each kind is analyzed by its own step below.
   Ask what question they should answer, if it is not clear. Read the active protocol: the
   analysis must match its design (groups, replicates, time points, controls).
2. **First look at each table** with
   `run_skill_script(script="data-analysis/scripts/summarize_table.py", arguments=["<file>"])`:
   shape, columns, types, missing values and per-column summaries.
3. **Analyze with `run_python`**, one focused script at a time:
   - load the data and state its structure: n per group, replicate type (technical or
     biological);
   - apply the method that fits the assay (below);
   - save figures (PNG, 150 dpi) and result tables (CSV) in the working folder and print
     their paths;
   - print every number you will quote.
4. **Images:** look at them with `read_file` to judge content and quality. For object-level
   measurements (organoids, clusters, colonies) use `organoid-morphometrics`. A large image
   set goes to the `morphology-analyst` subagent.
5. **Text records** (notes, deviations, earlier reports): extract the conditions, events and
   numbers that bear on the question.
6. **Interpret across the data.** Relate each result to the protocol's expected outcomes and
   checkpoints (see the project skill under `projects/`), then synthesize across tables,
   images and text: what agrees, what contradicts, and what supports, contradicts or cannot
   decide the hypothesis. Give each conclusion a confidence (high, medium or low) and the
   reason for it.
7. **Record and answer.** Write `analysis_summary.md` in the working folder (date, files,
   per-file findings, interpretation, confidence, figure paths), then answer with:
   - the key numbers, with n and the statistic used;
   - the figure and table paths;
   - the interpretation, with its confidence;
   - the recommended next steps;
   - the limits (sample size, missing controls, batch effects).

   Store durable findings with `store_lab_memory`.

## Methods by assay

- **Flow cytometry percentages:** report the % positive per marker and condition, as mean ±
  SD over biological replicates. Compare the protocol's pass criteria, e.g. SOX17 > 70%.
- **qPCR:** ΔΔCt against the stated reference gene and control group; report fold change,
  with the spread over replicates.
- **GSIS / perifusion:**
  - stimulation index = insulin at high glucose / insulin at low glucose, per replicate;
  - for perifusion, measure with
    `run_skill_script(script="data-analysis/scripts/perifusion_metrics.py", arguments=["<trace.csv>",
    "--phases", "baseline=...,<phase>=<start>-<end>,...", "--sample", "<id>"])`: the windows
    (minutes) from the protocol, with `--columns` (which value columns), `--analyte` (e.g.
    insulin) and `--ratios` (e.g. `si=g16/g3`; scale-free, so they compare preparations of
    different size) as the project's protocol states them, the same for every sample; plot the
    trace;
  - in a project, add `"--record", "--project", "<id>"` (and `"--labels", "status=...;..."` for
    what is known about the sample) so the lab's ledger keeps every sample's numbers;
  - to judge a sample against the lab's own earlier samples (is this normal for us? does it pass
    QC?), call `compare_to_lab(sample="<id>")` after recording it: percentiles within the lab's
    history and the most similar earlier samples. Base the judgement on it, not on textbook
    values, which do not share the lab's assay scale;
  - if the project's protocol has no standard analysis yet and earlier samples are given, set
    one up and build the ledger first ("Building the lab's ledger", below).
- **Group comparisons:**
  - two groups: Welch's t-test, or Mann-Whitney U when n is small or the data are skewed;
  - more than two groups: ANOVA with post-hoc tests;
  - always report effect sizes.
- **Time courses:** plot per replicate before averaging.

## Building the lab's ledger

When the researcher gives earlier samples of one assay together with what the lab knows about
them (a sample sheet or metadata table: diagnosis, outcome, QC result), so that later samples can
be judged against them:

1. **Set the standard measurement once**, from the project's protocol and two or three of the
   files. For a perifusion:
   - `--phases`: the protocol's stimulus schedule in minutes, inclusive. `baseline` is the
     unstimulated window the protocol names as baseline (else the last 10 min before the first
     stimulus); one phase per stimulus, named by it (`aam`, `g3`, `g16` for 16.7 mM glucose,
     `ibmx`, `kcl`); leave out washout periods without a stimulus;
   - `--columns` and `--analyte`: the column(s) of the analyte that answers the question (e.g.
     insulin; replicate columns are averaged);
   - `--ratios`: scale-free ratios of phase means, named after the protocol's own phases: the
     stimulation index, high over low glucose (`si=g16/g3`); the potentiation by an amplifier
     over high glucose (`ibmx_fold=ibmx/g16`); the glucose response as a fraction of the
     depolarization response (`g16_of_kcl=g16+/kcl+`);
   - measure two or three files with these arguments (no `--record`) and plot their traces with
     the windows, to check that every window holds its stimulus.
2. **Write it into the project's protocol** with `update_project_protocol`: a "Standard
   analysis" section with the exact `run_skill_script` call, so that every later session
   measures new samples the same way.
3. **Write a sample sheet** (CSV, in the working folder) with the columns `sample`, `file` and
   one column per label taken from the researcher's metadata (e.g. `status`). Use as labels only
   what the lab compares by. Leave a cell empty when it is not known; never infer a label from
   the data.
4. **Record them all** with
   `run_skill_script(script="data-analysis/scripts/build_ledger.py", arguments=["<sheet.csv>",
   "--project", "<id>", "--label-columns", "status", "--phases", "...", "--columns", "...",
   "--analyte", "...", "--ratios", "..."])`, with the arguments of the standard. It measures every
   file with `perifusion_metrics.py`, records each sample with its labels, and refreshes the
   project's MEMORY.md with the lab's reference per label.
5. **Check and report**: samples recorded against rows of the sheet, each failure and why, n per
   label, the assay, and the reference it printed.

Only samples whose answer the lab knows are recorded this way. A new sample is recorded when it is
analysed (above), without the label it is being judged for; its label is added when it is learned.

## Rules

- Never run statistics on technical replicates as if they were biological ones.
- Do not drop outliers silently; report and justify any exclusion.
- Quote only numbers your code printed.
