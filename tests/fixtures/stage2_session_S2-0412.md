# Session S2-0412: end-of-stage-2 review

> SYNTHETIC TEST DATA for the live evolution test. Not experimental results.

- System: hiPSC to pancreatic differentiation, 3D suspension culture, end of stage 2 (primitive gut tube, day 5).
- Observation: mixed morphology. About half of the clusters are compact spheroids. The rest are
  elongated or folded ("balloon-animal"-like) with thin walls.
- Imaging: brightfield, 4x, 12 clusters segmented by the morphology pipeline.
- Measurements:
  - `eq_diameter_um` is the diameter of the circle with the same projected area.
  - `sv_est_per_um` is the surface-to-volume ratio, estimated from the 2D contour by assuming rotational
    symmetry. A sphere of diameter d has S/V = 6/d.
- Outcome: scored at stage 3 day 2.

| cluster | morphology | eq_diameter_um | sv_est_per_um | solidity | outcome at S3 day 2 |
|---|---|---|---|---|---|
| c01 | compact | 230 | 0.027 | 0.96 | intact |
| c02 | compact | 260 | 0.024 | 0.97 | intact |
| c03 | compact | 190 | 0.033 | 0.95 | intact |
| c04 | compact | 210 | 0.030 | 0.96 | intact |
| c05 | compact | 280 | 0.022 | 0.97 | intact |
| c06 | compact | 240 | 0.026 | 0.95 | intact |
| c07 | folded | 250 | 0.052 | 0.71 | disaggregated |
| c08 | elongated | 220 | 0.047 | 0.78 | disaggregated |
| c09 | folded | 270 | 0.061 | 0.66 | disaggregated |
| c10 | elongated | 200 | 0.041 | 0.83 | intact |
| c11 | folded | 230 | 0.068 | 0.62 | disaggregated |
| c12 | elongated | 210 | 0.045 | 0.80 | disaggregated |

## Follow-up experiment (sessions S2-0419 to S2-0426, three independent runs)

- Folded and elongated clusters were dissociated at the end of stage 2 and re-aggregated in microwells
  into compact spheroids of about 250 um (S/V about 0.024 um^-1) before stage 3.
- Disaggregation at stage 3 day 2:
  - re-aggregated: 3/38, 2/41 and 4/36 clusters (about 8%);
  - untreated folded/elongated controls: 21/37, 19/35 and 22/40 (about 55%).

## Researcher note

Folded clusters seem to fall apart because they have too much surface for their volume. Compact
clusters of similar size do fine.
