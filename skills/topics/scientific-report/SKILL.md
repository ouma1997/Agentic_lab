---
name: scientific-report
description: Write a scientific report of a session or project from its real evidence (protocol, analyses, figures, measurements, literature, memory), with every claim traceable to a file or a citation. Use when the user asks for a report, summary, write-up, lab notebook entry or figure legends.
metadata:
  include_tools: run_skill_script generate_figure
---

# Scientific report

## Steps

1. **Collect the evidence.**
   - `run_skill_script(script="scientific-report/scripts/collect_session.py", arguments=["--hours", "24"])`
     lists recent figures, tables and results. Widen `--hours` for a longer project.
   - Read the active protocol (`read_protocol()`), the result tables and summaries you will
     cite, and the relevant memories (`search_lab_memory`).
   - Look at each figure you plan to include with `read_file`.
2. **Outline from the evidence.** Map each finding to its source file before writing. A
   finding without a source is not reported. A long report from many artifacts goes to the
   `report-writer` subagent; give it the inventory path and the outline.
3. **Write the report** in Markdown at `/output/reports/<short_title>_<YYYYMMDD>.md`:
   - **Title and date.**
   - **Summary:** three to five sentences with the main result and its numbers.
   - **Background and aim:** why the experiment was done. Cite literature only from tool
     results (PMIDs).
   - **Methods:** the protocol (file name), the cell line and stage, and each analysis with
     its parameters (segmentation settings, statistics used).
   - **Results:** one subsection per finding, with figures embedded as
     `![legend](relative/path.png)` and full legends, and the numbers with n.
   - **Discussion:** what the results mean for the project, alternatives, and limitations.
   - **Next steps:** concrete experiments or protocol changes. Proposed skill changes go
     through `skill-evolution`.
   - **Sources:** files used, then references.
4. **A schematic, if it helps** (a graphical abstract of the workflow or a mechanism diagram):
   `generate_figure(prompt, filename)` draws it with the image model. Describe the parts, their
   arrangement and the labels in the prompt. Embed it with the legend "AI-generated schematic";
   it illustrates, it is never evidence. Skip this step when no image model is configured.
5. Tell the user the report path and its main points.

## Rules

- The length follows the evidence. A one-analysis session gets a one-page report.
- Never invent results, figures or references. Say "not measured" where the evidence ends.
  Data figures come only from the analyses; a generated schematic never shows data.
- Keep raw values and processed values apart; state units.
