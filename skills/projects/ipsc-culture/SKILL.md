---
name: ipsc-culture
description: The lab's know-how for human iPSC maintenance on Matrigel in E8 - daily checks, passaging window, culture-stage classification from images, and troubleshooting. Use for any question about iPSC culture state, when to passage, colony morphology, or problems with an iPSC culture.
---

# iPSC culture (project)

The protocol is `protocols/ipsc_culture_protocol.md`. This skill says how to judge the
culture.

## Culture rules that matter most

- Pre-warm E8 at room temperature for more than 1 h. Cold medium triggers differentiation.
- Use ROCK inhibitor (Y-27632, 1 µL/mL) when reviving, passaging and freezing.
- Passage with EDTA for 7-10 min at room temperature, as large clusters. Use a cut
  1000 µL tip, never single cells, and never trypsin.
- Change the medium daily; passage every 3-4 days.
- Conditions: 37 °C, 5 % CO2.

## Classifying a culture image

1. Look at the image with `read_file`, and read `references/stage_criteria.md`.
2. Assign one stage:

   | Stage | Day | Typical colony size |
   |---|---|---|
   | 1, attachment | 0 | 200-800 µm clusters, not yet attached |
   | 2, early colonies | 1 | below 500 µm, sharp phase-bright edges |
   | 3, expansion | 2-3 | 500-1500 µm, cobblestone centres |
   | 4, pre-passage | 4 and later | above 1500 µm, merging, possible multilayering |

3. Give the visible evidence for the stage: size, edges, nucleus-to-cytoplasm ratio, spacing,
   debris.
4. Give a confidence (high / medium / low).
5. Recommend an action:
   - stage 4, or confluence near 80 %: passage today;
   - stage 3: passage in 1-2 days;
   - early stages: feed and recheck.
6. Flag any of the following, with the image region where you see it:
   - differentiation: irregular borders, flattened cells, loss of defined edges;
   - detachment;
   - debris;
   - contamination signs.

For many images or time courses, measure colony size with `organoid-morphometrics`.

## Troubleshooting

| Sign | Check first |
|---|---|
| Differentiated edges | medium pre-warmed? passage interval too long? mycoplasma test; Matrigel lot |
| Colonies detach | coating done (>30 min at 37 °C)? medium added against the well wall? |
| Poor survival after thaw or passage | fresh ROCK inhibitor? DMSO removed quickly? clusters too small? |

## Lab findings

<!-- Approved skill-evolution proposals add dated, evidence-backed rules here. -->
