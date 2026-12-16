# Agentic Lab manual

Installation: [INSTALL.md](INSTALL.md). Commands below run from `src/` unless stated otherwise.

## 1. Architecture

```text
                  researcher (terminal, or any agent harness over MCP)
                                      │
             ┌────────────────────────▼────────────────────────┐
             │ MolAgent                                         │
             │ persona: the project's lab protocol + its memory │
             │ skills (read on demand) + lab tools + guards     │
             └────────────────────────┬────────────────────────┘
                                      │ task(...): isolated context, same guards
   ┌────────────┬────────────┬────────┴───┬────────────┬────────────┬────────────┐
   ▼            ▼            ▼            ▼            ▼            ▼            ▼
 literature-  protocol-   morphology-  data-       report-      subtype-     general-
 researcher   reviewer    analyst      analyst     writer       namer        purpose
```

| Part | What it is | Where |
|---|---|---|
| MolAgent | One agent built with deepagents on LangGraph. Reads skills, uses the lab tools, delegates to subagents | `src/runtime/agent.py` |
| Subagents | Specialists with their own prompt, tools and context, defined as Markdown files | `subagents/*.md` |
| Skills | The lab's know-how in the open Agent Skills format: **topics** (methods) and **projects** (research systems) | `skills/topics/`, `skills/projects/` |
| Projects | One folder per research project: its lab protocol (the agent's persona for the project, every version kept) and its memory | `projects/<id>/` (created at run time), `src/labtools/projects.py` |
| Lab tools | Plain Python functions: protocols, projects, memory, search sources, document reading, code execution, skill scripts, skill evolution | `src/labtools/` |
| Search sources | One search tool over PubMed, Europe PMC, OpenAlex, protocols.io, FPbase, NCBI Gene, GEO, Cellosaurus, UniProt, ClinicalTrials.gov and the web | `src/labtools/sources.py` |
| Memory | Per project: findings with evidence and support that evolve (confirm, merge, contest, distill into skill rules) | `src/memory/`, `src/labtools/memory.py` |
| Guards | Every tool call gets a result; exact repeats are refused; each request has a tool budget; cited PMIDs must have been returned and read by a literature tool | `src/runtime/guards.py` |
| MCP server | The same lab tools for any agent harness | `src/labtools/mcp_server.py` |
| Models | One file: which model each role uses and how each provider is reached. Default: Qwen3.8-27B served locally | `models.yaml`, `src/runtime/providers.py` |

**Progressive disclosure.** At any moment the agent sees only each skill's name and description.
It reads a full `SKILL.md` when a task matches, and the tools that skill lists
(`metadata.include_tools`) appear only after it has been read. Hard rules (units, totals,
measurements, statistics) are deterministic scripts inside the skills, because a model does not
reliably follow a rule written only in prose.

## 2. Models and settings

`models.yaml` (repository root):

```yaml
use:                                # which model each role uses ("provider:model")
  agent: local:qwen3.8-27b          # MolAgent; subagents inherit it
  memory: local:qwen3.8-27b         # memory extraction and consolidation
  vision: local:qwen3.8-27b         # describing objects in images (organoid-morphometrics, concept-space)
  image: openai:gpt-image-1         # optional schematics in reports
providers:                          # local (vLLM), openai, anthropic, google, deepseek
```

Change a role's line to switch models. Keys never go in this file: `api_key` names an environment
variable, set in `src/utils/.env` (copy `.env.example`). `python -m runtime.providers` shows the
roles and which providers are ready. (The `desk` role belongs to a web front end that is not part
of this package.)

Settings in `src/utils/.env`, all optional:

| Variable | Use |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY` | Cloud models |
| `LOCAL_LLM_BASE_URL` | The model server, if not `http://127.0.0.1:8000/v1` |
| `SERP_API_KEY` or `TAVILY_API_KEY` | The `web` search source (vendor pages, prices) |
| `PROTOCOLS_IO_TOKEN` | The `protocols_io` search source (free token, protocols.io/developers) |
| `NCBI_API_KEY`, `OPENALEX_API_KEY` | Faster PubMed; OpenAlex's own daily budget |
| `AGENTIC_LAB_PYTHON` | The interpreter for analysis code and skill scripts (default: the running one) |
| `AGENTIC_LAB_MAX_TOOL_CALLS` / `AGENTIC_LAB_MAX_MODEL_CALLS` | Per-request limits (40 / 60) |
| `AGENTIC_LAB_MAX_SEARCHES` / `AGENTIC_LAB_MAX_READS` | Literature look-ups per request, shared with the subagents (8 searches / 6 full-text reads) |
| `AGENTIC_LAB_DATA_ROOT` | Where `output/`, `protocols/`, `projects/` and the memory live (default: the repository root) |

## 3. Running

### 3.1 MolAgent in a terminal

```bash
cd src
uv run python -m runtime.cli                                   # interactive; an empty line quits
uv run python -m runtime.cli "What does the literature say about X?"
uv run python -m runtime.cli --protocol ipsc_culture_protocol.md "Make a schedule for this protocol"
uv run python -m runtime.cli --project ipsc-expansion          # work inside a project
uv run python -m runtime.cli --model qwen3.8-27b-thinking      # the same model with thinking on
```

Tool calls, including the subagents', are printed as they happen. The agent sees the data root
(the repository root) as its file system: put input data in a folder there, for example
`data/run1/`, and name it as `/data/run1/` in the request. The agent writes only under
`/output/` (and saves protocols and projects through its tools).

### 3.2 Other harnesses (MCP)

`uv run python -m labtools.mcp_server` serves the lab tools over stdio to any MCP client (with the
`skills/` folder, which any harness that reads Agent Skills can load).

### 3.3 The lab's command line

```bash
python -m labtools projects list | show <id> | create "<name>" --protocol <file> [--skill <project skill>]
python -m labtools memory sync <project> | show <project>
python -m labtools proposals list | review <id> approve|reject [--note "..."]
python -m labtools usage [--days 7] [--by model|role|project|day]
```

## 4. Tasks

Ask in plain language: MolAgent picks the skill, reads it and follows it. Results go to `output/`
(inside a project, to the project folder).

### 4.0 Projects: the protocol is the persona

A research project is a folder, `projects/<id>/`, with its lab protocol (every version kept), its
memory and its outputs.

- **Start one**: "create a project for iPSC expansion from ipsc_culture_protocol.md", or
  `python -m labtools projects create "iPSC expansion" --protocol ipsc_culture_protocol.md --skill ipsc-culture`.
- **Work in it**: `python -m runtime.cli --project ipsc-expansion`. Every session has the
  project's protocol in its system prompt, with what the project has learned.
- **Change the protocol**: ask for the change. `update_project_protocol` saves a new version with a
  note; the next step of every session in the project uses it.

### 4.1 Knowledge retrieval and protocol design (Fig. 2)

| You ask | What happens |
|---|---|
| "What does the literature say about X?" | `literature-review` plans a few searches with `search_sources`, grades the candidates (relevance, reliability, recency, system match), keeps the top N asked for (default 5) and reads them in full with `read_document`. Every claim cites an identifier a tool returned; the citation guard sends back answers citing PMIDs that were not returned and read. Large reviews go to the `literature-researcher` subagent |
| "Look up gene X / cell line Y / protein Z / trials on W" | `search_sources` with `ncbi_gene`, `cellosaurus`, `uniprot`, `geo` or `clinicaltrials` |
| "Write a protocol for Y" | `protocol-design` collects the lab's related protocols, memory and project skill, fills the gaps from the literature and writes a structured protocol, marking each parameter as sourced or assumed. Before saving, the `protocol-reviewer` subagent, an independent judge, scores the draft (technical accuracy and rigor, consistency with current literature, feasibility, cross-validation with online sources; `protocol-optimization/references/review_rubric.md`); the flaws are fixed. It is saved to `protocols/` (in a project, as the next protocol version) |
| "Review / improve this protocol" | `protocol-optimization`: the reviewer's scores, 5-7 ranked changes, and a revised version with a change log after you agree |
| "Make a schedule / Gantt chart" | `protocol-scheduling`: a timed JSON schedule, drawn by `gantt.py` with hands-on and waiting time separated |
| "What will this experiment cost?" | `experiment-budgeting`: each material priced from the `web` source with a source URL or an explicit estimate; `budget.py` writes the table, totals range and chart |

### 4.2 Data analysis and the lab's measurement ledger (Fig. 3)

- `data-analysis` classifies each file (table, image, text), profiles each table, then writes and
  runs focused Python in a separate process with a timeout. The analysis follows the protocol's
  design (groups, replicates, controls) and reports numbers with n, the test and effect sizes.
  Figures and tables are saved in the session's analysis folder.
- **Perifusion / GSIS**: `perifusion_metrics.py` measures every trace with the project's standard
  windows (a baseline and one phase per stimulus): phase means and peaks, areas above baseline, and
  ratios of phase means such as the stimulation index.
- **The ledger**: given earlier samples with what the lab knows about them (a sample sheet),
  the agent sets the standard measurement once from the protocol and a few files, and
  `build_ledger.py` records every sample with its labels in the project's memory. A new sample is
  then judged against the lab's own history with `compare_to_lab` (percentiles and the most similar
  earlier samples), not against textbook values.
- **The human islet data of Fig. 3** (HPAP perifusions) are not included under the PANC-DB terms;
  README.md, "Data not included", says where to download them and gives the ledger command.

### 4.3 Organoid morphometrics (Fig. 4)

`organoid-morphometrics` (large image sets go to the `morphology-analyst` subagent):

1. **Segment** with Cellpose-SAM (`segment.py`).
2. **Check the segmentation** on the overlays and adjust the parameters, at most three times.
3. **Measure** every object (`measure.py`): equivalent diameter, circularity, solidity, aspect
   ratio, surface-to-volume estimate; objects cut by the image edge are flagged.
4. **Look** at contact sheets of the objects (`crops.py`) and name the morphological classes.
5. **Describe every object** with the vision model (`describe_objects.py`), protocol-aware; debris,
   bubbles, out-of-focus and fused objects are excluded.
6. **Map subpopulations with explainable embeddings** (`embed_joint.py`): each object's image and
   description embedded together (CLIP ViT-g-14 by default; SigLIP or SigLIP 2), then PCA, UMAP and
   clusters, saved as AnnData (`objects.h5ad`); each cluster is labelled by its most typical
   descriptions. (`embed_umap.py` maps shape features alone, without a GPU or a vision model.)
7. **Interpret** against the project skill and earlier sessions.

When automatic segmentation still misses, merges or cuts objects, `manual-segmentation` lets the
researcher outline them by clicking on the image in a local web page (Segment Anything); the label
mask goes back to the measuring step.

### 4.4 Concept space: states and fates in the protocol's own words (Fig. 5)

`concept-space` asks which states a protocol produces at a step, and how one step leads to the next:

1. the agent writes a vocabulary of 6-12 visual concepts from the protocol's descriptions of good
   and poor morphology; `concept_space.py vocabulary` checks it (no stage or condition may be named);
2. the vision model scores every object 0-3 on each concept, blind to its group
   (`describe_objects.py --concepts`);
3. `concept_space.py subtypes` finds the subtypes of each step (kNN graph on the raw scores, Leiden
   at the most stable resolution);
4. three independent `subtype-namer` subagents judge each subtype against the protocol's expected
   and failed outcomes; `concept_space.py names` keeps the majority verdict;
5. `concept_space.py link` follows every batch from one step to the next by optimal transport: the
   fate of each earlier subtype, the flows between subtypes, and streams on a joint UMAP.

### 4.5 Continuous learning: memory and skill evolution

In a project, the memory evolves in three steps (`memory.consolidation`), run by the
`sync_lab_memory` tool or `python -m labtools memory sync <project>`:

1. **Capture.** The agent stores findings with their evidence (`store_lab_memory`) as it works.
   (In the full system the sync also extracts findings from the logs of the web front end's
   sessions.) A finding already held is **confirmed** instead of copied. Its support counts independent observations (a new session on data not seen
   before); re-analysing the same data adds evidence, not support. A recorded bench session can be
   added as a timeline: `python -m labtools memory capture-ar <stream folder> <project>`.
2. **Consolidate.** Similar findings are judged together: repeats merge (keeping each sample's
   numbers), contradictions are **contested** and shown to the researcher.
3. **Distill.** A finding with two or more independent observations is checked against PubMed and
   becomes a **proposed rule** for the project's skill, with its evidence. The agent can also
   propose a skill change itself (`skill-evolution`) with a rationale, evidence and an exact diff.

Every session in the project sees the project's strongest findings (the project's `MEMORY.md`).
`python -m labtools memory show <project>` lists the findings and how they changed.

**Reviewing proposals.**

```bash
python -m labtools proposals list
python -m labtools proposals review <proposal_id> approve --note "checked against run 2"
```

An approved proposal updates the skill, and every decision is appended to
`skills/EVOLUTION_LOG.md`. Keep the package under git to see each skill's history.

### 4.6 Reports

"Write a report of today's session" runs `scientific-report`: it inventories the outputs
(`collect_session.py`), maps every finding to its source file, then writes a Markdown report
(summary, methods, results with figures and legends, discussion, next steps, sources). A schematic
can be drawn by the `image` model and is labelled as an AI-generated schematic, never as data. Long
reports go to the `report-writer` subagent.

### 4.7 Token use

Every model call made through `models.yaml` is written to `output/usage/usage.jsonl` with its role
and project. `python -m labtools usage` reports it by model, role, project or day, with the cost
from the `price` entries in `models.yaml` (the local model costs nothing).

## 5. Extending the system

| To add | Do this |
|---|---|
| A method | `skills/topics/<name>/SKILL.md`: front matter with `name` and a `description` that says when to use it; `scripts/` for anything that must be exact; `metadata.include_tools` for the lab tools it needs |
| A research project's know-how | `skills/projects/<name>/SKILL.md`: checkpoints, failure modes, the lab's rules. Link it to a project (`--skill`) so the project's memory distills into it |
| A tool | A plain function with a docstring in `src/labtools/`, listed in `CORE_TOOLS` (always visible) or `SKILL_TOOLS` (visible through skills). It is served over MCP automatically |
| A search source | A function `(query, n) -> list of lines` and one `Source(...)` line in `SOURCES` (`src/labtools/sources.py`) |
| A subagent | `subagents/<name>.md`: front matter with `name`, `description`, `tools`, an optional `model`, and the system prompt as the body |
| A model or provider | An entry in `models.yaml` |

## 6. Testing

```bash
uv run pytest -q                                              # unit tests, about 2 min, no GPU or network
AGENTIC_LAB_LIVE=1 uv run pytest tests/test_live.py -v -s     # end to end on the local model
```

The unit suite uses scripted models and a temporary data folder, so it never writes into the
package. It covers `models.yaml` and the providers; the lab tools, search sources, document reading,
figures and the MCP server; projects and their protocol versions; the project memory (confirmation
by new sources only, merging, contesting, distillation into skill proposals); every skill's front
matter, tools and scripts (with a stand-in vision model and an untrained embedding model); and the
agent runtime (progressive tool disclosure, guards, file permissions, delegation, limits).

The live suite runs the manuscript's tasks on the real model, on copies of the skills and
protocols: a direct answer, scheduling, grounded literature work through a subagent, the evolution
loop (propose, approve, changed behaviour), morphometrics, memory extraction, protocol design and
optimization, budgeting, data analysis, a report, a project finding confirmed by two runs becoming a
skill proposal, objects described by the vision model and embedded with their words, a protocol
scored by the independent reviewer, and a recorded bench session adding a finding to its project.

## 7. Troubleshooting

| Symptom | Check |
|---|---|
| Connection refused / model server down | `curl http://127.0.0.1:8000/v1/models`; see INSTALL.md, step 2 |
| An agent loops on the same call | Exact repeats are refused after two runs and each request has a tool budget; raise `AGENTIC_LAB_MAX_TOOL_CALLS` only for big jobs |
| A search source says "not configured" | It needs a key in `src/utils/.env`; the agent uses another source meanwhile |
| Segmentation says cellpose is missing | `uv sync` (with the `morphometrics` group), or point `AGENTIC_LAB_PYTHON` at a Python that has it |
| CUDA out of memory in Cellpose | Leave more GPU memory free (`GPU_UTIL` in `serve_model.sh`) or use `segment.py --cpu` |
