---
name: protocol-scheduling
description: Turn an experimental protocol into a timed schedule and a Gantt chart that separates hands-on work from waiting. Use when the user asks for a timeline, schedule, calendar, Gantt chart, or when each step happens.
metadata:
  include_tools: run_skill_script
---

# Protocol scheduling

## Steps

1. Read the protocol (`read_protocol()` for the active one).
2. List every step that takes time. For each step decide:
   - `phase`: the protocol section, e.g. "Stage 2: primitive gut tube";
   - `start` and `duration`, in hours from the first hands-on step (t = 0). Multi-day
     protocols still use hours; the script switches the axis to days by itself;
   - `hands_on`: true for bench work (pipetting, passaging, imaging, feeding), false for
     waiting (incubation, coating, culture between feeds).
3. Write the schedule as JSON to `/output/schedules/<short_name>.json`:

   ```json
   {"title": "iPSC passaging", "time_unit": "hour",
    "tasks": [{"name": "Coat plate with Matrigel", "phase": "Coating",
               "start": 0, "duration": 1, "hands_on": false}]}
   ```

4. Draw it:
   `run_skill_script(script="protocol-scheduling/scripts/gantt.py", arguments=["/output/schedules/<short_name>.json"])`.
   The script checks the JSON. If it reports an error, fix the JSON and run it again.
5. Answer with:
   - the figure path;
   - a table of the hands-on steps with day and time;
   - the total span and the total hands-on time;
   - every assumption (durations the protocol leaves open, overlaps).

## Rules

- Take times from the protocol. Where it gives a range, use the midpoint and say so.
- Daily feeds are one task per day, not one long bar.
- Never add a step that is not in the protocol; list unclear steps under "Assumptions".
- Steps that run in parallel overlap; they are not drawn in sequence.
