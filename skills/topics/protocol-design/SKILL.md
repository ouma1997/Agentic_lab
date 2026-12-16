---
name: protocol-design
description: Write a new experimental protocol from the user's goal, the lab's context files and published evidence, then save it to the protocol library and make it active. Use when the user asks for a protocol, a procedure or "how do we do X" at bench level.
---

# Protocol design

## Steps

1. **Pin down the request.** Goal, cell type or model, scale and format (plate, bioreactor),
   readouts, constraints (reagents in stock, equipment, time). Ask only for what changes the
   protocol; otherwise state your assumptions.
2. **Gather what the lab already has**, calling these together in one turn:
   - `list_protocols` / `read_protocol` for related protocols;
   - `search_lab_memory` for earlier findings;
   - the project skill under `projects/` that matches the system, for its checkpoints and
     known failure modes;
   - files the user named under `/context/`.
3. **Outline the standard method.** From what you know, outline the established method for
   the technique the request names, the one most labs use: its stages, the media sequence,
   the key factors and small molecules, and the timings. Keep its culture format (2D or 3D,
   adherent or suspension) unless the request explicitly asks for another.
4. **Check and source the outline, once.** Delegate it in one `task` to the
   `literature-researcher` subagent. Give it the outline and the cell system, and ask it to
   find the method's original paper and a widely used step-by-step protocol (`protocols_io`;
   `openalex` gives citation counts), to confirm or correct each parameter (concentrations,
   timings, densities, media, readouts), and to return a table: step | parameter | value |
   source. The request has a fixed look-up budget shared with the subagent, so do not search
   again after it reports.
5. **Synthesize before writing.** Keep the outline's structure; where a source gives a
   different value, use the source's. List the steps with every parameter and its source
   (lab protocol, memory, PMID, DOI, or "assumption"); where all sources are silent, keep
   the standard value and mark it as an assumption.
6. **Write the protocol** in Markdown with these sections:
   - `# Title` (the file name is derived from it);
   - Objective;
   - Materials: reagents with vendor and catalog number when a source gave them, e.g.
     `DMEM High Glucose (Gibco, 11965092)` (do not look catalog numbers up one by one);
     consumables; equipment;
   - Parameters & settings: temperature, gas, agitation, densities;
   - Procedure: numbered steps with volumes, times and temperatures, and the observation
     that ends a step; for every supplement, when it is added and when it is withdrawn;
     day-by-day for multi-day protocols;
   - Timeline and workflow: the schedule (day by day or week by week), how the procedures
     depend on each other, which can run in parallel, and the hands-on time;
   - Quality-control checkpoints: what to measure, when, the pass criteria, and the
     decision points: the thresholds that trigger an action (passage, freeze, change the
     medium, discard);
   - Resource use: batch size and seeding densities, how to scale them to the need, and
     choices that save reagents or time without lowering quality;
   - Safety notes;
   - Troubleshooting: symptom, likely cause, action; include contamination (bacteria,
     fungi, mycoplasma): containment, decontamination, and when to discard or rescue;
   - Sources and assumptions.
7. **Reflect before saving.** Have the draft judged by the `protocol-reviewer` subagent (at
   the desk: a subagent given the protocol and
   `../protocol-optimization/references/review_rubric.md`, next to this skill's folder). Fix every flaw it finds that the
   evidence supports, all in one rewrite of the draft (not one edit per fix), and show the researcher the scores, the fixes and the reviewer's open
   questions; their answers (constraints, reagents, equipment) go into the protocol.
8. **Save it**, in the same turn as you write it: the content goes straight into the save
   call.
   - In a research project (your prompt has a Project section), the protocol is the project's:
     save it with `update_project_protocol(project, content, note)`, which keeps every version.
     For a new project, `create_project(name, description, protocol=content, skill=...)`.
   - Otherwise save and activate it with `save_protocol(content)`. During live AR guidance the
     new protocol is staged rather than swapped in; tell the user it waits for confirmation on
     the headset.

## Rules

- Preserve sourced numbers exactly. Never invent precision: a missing value is an
  assumption, labelled as such.
- Do not overwrite or optimize an existing protocol unless asked; that is
  `protocol-optimization`.
- Report what the tool returned: the project's new version, or the saved file name and its
  activation status.
