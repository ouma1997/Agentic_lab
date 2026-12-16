---
name: protocol-optimization
description: Review an existing protocol for technical problems and produce an improved version that keeps everything that already works. Use when the user asks to check, critique, troubleshoot, improve or adapt a protocol.
---

# Protocol optimization

## Steps

1. **Get the protocol.** `read_protocol()` for the active one, or `read_protocol(name)`.
   Stop if there is no complete protocol.
2. **Fix the brief.** What should change (the user's focus), what must not change (cell line,
   readouts, reagents in stock), and why (a failed run, a new scale, a cost limit).
3. **Technical review by an independent judge.** Delegate it to the `protocol-reviewer`
   subagent with the protocol, the goal and the constraints. (Where that subagent does not
   exist, as at the desk, give a subagent the protocol and the rubric in
   `references/review_rubric.md` of this skill.) The review scores technical accuracy
   and rigor, consistency with current literature, feasibility, and cross-validation with
   online sources, and lists flaws with step numbers, evidence and fixes. Add what the project
   skill under `projects/` and `search_lab_memory` say about the lab's own failure modes.
4. **Optimization plan.** Five to seven concrete changes, most important first, each with
   its reason and source, and a confidence level (high / medium / low).
5. **Show the review scores and the plan, and ask** before rewriting (the human half of the
   reflection), unless the user already asked for the revised protocol.
6. **Write the revised protocol** in one go. Same structure as the original. Change only what
   the plan says, and add a "Changes from <original name>" section listing every change.
7. **Save it as a new version.** In a research project, use
   `update_project_protocol(project, content, note)`, with the note summarizing the changes; the
   earlier versions are kept. Otherwise use `save_protocol(content, title="<original title> v2")`:
   it becomes active, or is staged during live AR guidance, and the original file is kept.

## Rules

- Keep unaffected concentrations, volumes, times, temperatures, controls, safety notes,
  vendors and catalog numbers exactly as they were.
- Never claim a change was validated unless the evidence says so.
