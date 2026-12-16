# Skills: the lab's know-how

Each skill is a folder with a `SKILL.md` (open Agent Skills format: YAML front matter with
`name` and `description`, then instructions), plus optional `scripts/` and `references/`.

| Folder | Holds | Examples |
|---|---|---|
| `topics/` | **Methods**: how to do a kind of task, in any project | literature review, protocol design, scheduling, budgeting, data analysis, morphometrics, reporting |
| `projects/` | **Research projects**: what this lab knows about one system | pancreatic differentiation, iPSC culture |

## How agents use them

1. An agent sees only each skill's name and description.
2. When a task matches, it reads the full `SKILL.md`.
3. Scripts and references are opened only when the instructions call for them.

Tools listed under `metadata.include_tools` become available only after the skill has been
read.

The same folders serve MolAgent (`runtime/agent.py`) and any other agent that reads Agent
Skills (the lab tools are also served over MCP: `python -m labtools.mcp_server`).

## How they evolve

Agents never edit skills. When a session shows that a skill is missing or wrong, the agent
writes a proposal with its evidence (`skill-evolution`). A researcher approves or rejects it
with:

```bash
python -m labtools proposals list
python -m labtools proposals review <proposal_id> approve
```

Every decision is appended to `EVOLUTION_LOG.md`, and git keeps the history of each skill.

## Adding a project

Create `projects/<project-name>/SKILL.md`. Its description should say when the project
applies, for example "Use for questions about neural organoid differentiation". Record the
project's checkpoints, known failure modes and decisions. Protocols themselves stay in
`protocols/`; the project skill says how to judge them.
