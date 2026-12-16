# Agentic Lab (reviewer package)

Agentic Lab is an evolvable AI agent for cell and organoid research. This package is the
minimal, runnable core of the system described in the manuscript:

- **MolAgent**, one agent (deepagents on LangGraph) that reads skills, uses lab tools and
  delegates to subagents: literature evidence, protocol design, review and scheduling, budgets,
  data and image analysis, reports.
- **Skills** (open Agent Skills format) hold the lab's know-how; anything that must be exact
  (measurements, thresholds, totals, statistics) is a deterministic script inside a skill.
- **Projects and memory.** A research project has a versioned lab protocol (the agent's persona)
  and a memory whose findings are confirmed, merged, contested and distilled into proposed skill
  rules. A researcher approves every rule; agents never edit skills themselves.
- **Open-weight by default.** Every role runs on Qwen3.8-27B served locally with vLLM. Cloud models
  are optional and configured in one file (`models.yaml`).

The augmented-reality bench component (ObserverVision and the AR-glasses client) needs dedicated
AR hardware and is not part of this package.

## Quick start

Full instructions, including hardware requirements: **[INSTALL.md](INSTALL.md)**.

```bash
# 1. Python environment (https://docs.astral.sh/uv/)
uv sync                                    # builds .venv from uv.lock
uv run pytest -q                           # unit tests: no GPU, no network, ~2 min

# 2. Local model server (separate environment, needs a GPU; INSTALL.md step 2)
./serve_model.sh                           # OpenAI-compatible API at http://127.0.0.1:8000/v1

# 3. Use the agent
cd src
uv run python -m runtime.cli "Which protocols are in the lab's library?"
uv run python -m runtime.cli --protocol ipsc_culture_protocol.md "Make a schedule for this protocol"
```

Results are written to `output/`. **[MANUAL.md](MANUAL.md)** describes the tasks, projects, memory
evolution, the reviewing of skill proposals and the end-to-end tests on the local model.

## Layout

```
Agentic_lab_public/
├── README.md, INSTALL.md, MANUAL.md
├── serve_model.sh     starts the local model server (vLLM, Qwen3.8-27B)
├── models.yaml        every model: which one each role uses, and how each provider is reached
├── pyproject.toml     dependencies; uv.lock pins every package at the tested versions
├── skills/            the lab's know-how: topics/ (methods), projects/ (research systems)
├── subagents/         subagent definitions (Markdown)
├── protocols/         the protocol library
├── src/
│   ├── runtime/       models (providers.py), MolAgent (agent.py), guards, subagents, terminal (cli.py)
│   ├── labtools/      the lab tools: protocols, projects, memory, search sources, document reading,
│   │                  code execution, figures, skill evolution; MCP server; `python -m labtools`
│   ├── memory/        project memory and its evolution (findings.py, consolidation.py, ledger.py)
│   ├── core/, utils/, config/, molagent/   session state, data paths, settings, entry points
└── tests/             unit tests; test_live.py runs the tasks end to end on the local model
```

## Data not included: human islet perifusions (HPAP)

The islet quality-control benchmark of the manuscript (Fig. 3) uses dynamic insulin perifusion traces of
human donor islets from the Human Pancreas Analysis Program (HPAP). Under the PANC-DB data-use terms,
donor-level files are not redistributed, so this package contains no HPAP data (the unit tests use
synthetic traces and sample names only). To obtain them:

1. Register at PANC-DB, <https://hpap.pmacs.upenn.edu> (free), and accept its data-use terms.
2. Download the islet perifusion data of the donors (one file per donor and run,
   `<donor>_Perifusion_data.csv`, time in minutes in the first column, insulin in the third) and the donor
   metadata table (`PancDB_Donors.xlsx`, with each donor's clinical diabetes status).
3. Keep the perifusions run at the University of Pennsylvania islet physiology core under its standard
   protocol, with a documented diabetes status (ND, T2D or T1D) and a complete trace (at least 100 time
   points). The manuscript's download gave 157 such donors.
4. Write a sample sheet (CSV with the columns `sample`, `file`, `status`) and record the donors in a
   project's ledger with the measurement used in the manuscript:

```bash
uv run python skills/topics/data-analysis/scripts/build_ledger.py history.csv --project islet-perifusion-qc \
    --label-columns status \
    --phases baseline=20-29,aam=30-60,g3=61-80,g16=81-100,ibmx=101-120,kcl=141-160 \
    --columns 3 --analyte insulin --ratios si=g16/g3,ibmx_fold=ibmx/g16,g16_of_kcl=g16+/kcl+
```

A new perifusion is then measured the same way with `perifusion_metrics.py` and placed in the lab's
history with `compare_to_lab` (MANUAL.md, section 4.2).

## License

Apache License 2.0; see [LICENSE](LICENSE).
