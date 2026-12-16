---
name: skill-evolution
description: Propose a change to the lab's skills when session evidence shows that a skill is missing a rule or is wrong. Use when the user asks to update lab know-how from results, or when an analysis reveals a reproducible failure mode or a verified fix.
metadata:
  include_tools: propose_skill_update list_skill_proposals
---

# Skill evolution

Skills hold the lab's know-how. You never edit a skill directly; the skills folder is
read-only for you. You write a proposal, and a researcher approves or rejects it in the desk
UI. That human review is what makes the lab's know-how evolve safely.

## When a change is justified

- The evidence is quantitative (measurements, counts, statistics) or experimentally
  verified, and it comes from session records, analysis outputs or stored memories you have
  actually read.
- One observation justifies a rule to *record and watch*. Only a verified intervention
  justifies a rule that tells the researcher to *act* differently.
- If the evidence does not justify a change, say so and propose nothing.

## Steps

1. Read the evidence and the target skill. Project knowledge belongs in `projects/`, methods
   in `topics/`. Check that the skill does not already cover the point or contradict it, and
   look at pending proposals with `list_skill_proposals`.
2. Write the rule so a newcomer can apply it at the bench. It states:
   - where it applies (stage, system, cell line);
   - what to measure, and how;
   - the threshold, with the data it came from;
   - the action to take;
   - its limits (number of sessions, what was not tested).
3. Call `propose_skill_update` once:
   - `old_text` is the exact passage to replace, copied verbatim, or empty to append;
   - `new_text` is the revised passage;
   - `evidence` lists session ids, file paths, figures and PMIDs.
4. Tell the user:
   - the proposal id;
   - the rule in one sentence;
   - what the reviewer should check before approving.

## Rules

- Quote numbers from the evidence; never round them into stronger claims.
- Keep the skill's existing content unless the evidence contradicts it.
- One proposal per rule.
