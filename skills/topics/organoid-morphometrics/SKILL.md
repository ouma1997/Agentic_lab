---
name: organoid-morphometrics
description: Segment organoids, clusters, embryoid bodies or colonies in microscopy images (Cellpose-SAM), measure size and shape per object, describe every object in words with a vision-language model, and map the subpopulations with language-grounded (image + text) embeddings that explain themselves. Use for brightfield or fluorescence images when the user asks about morphology, size, shape, heterogeneity, quality or counts.
metadata:
  include_tools: run_skill_script
---

# Organoid morphometrics

Scripts are in `organoid-morphometrics/scripts/`; run them with `run_skill_script`. Put each
analysis in its own folder, e.g. `/output/morphometrics/<name>/`.

## Steps

1. **Images and scale.** List the images. Get the scale in µm per pixel from the scale bar
   or from the objective and camera; images taken through the same optics show the same field,
   so an image with half the pixels has twice the µm per pixel. Without a scale, report pixels
   and say so. `read_file` cannot open TIFF images: the overlays of step 2 show the whole image.
2. **Segment each image, first with a sweep:**
   `segment.py <image> --out /output/morphometrics/<name> --gray --um-per-px <scale> --to-um-per-px <common> --sweep`.
   `--gray` for brightfield; `--to-um-per-px` brings images of different scales to one, so that
   sizes and shapes compare. `--sweep` runs four attempts with diameters scaled to the image
   (its width over 16, 10, 7 and 4 pixels); `--diameter <px> [<px> ...]` runs the values you give.
   A diameter far too small outlines only the cores of large objects, cuts them up or misses them;
   far too large merges neighbours. Add `--save-flows` for figures.
3. **Check and choose, image by image.** Images can need different settings. Read the numbers
   `segment.py` prints for each attempt and open each attempt's overlay with `read_file`, in the
   folder you gave as `--out` (`/output/morphometrics/<name>/<stem>_overlay_<attempt>.png`). An
   attempt is acceptable when:
   - every whole object you see has its own outline, around the object's outer edge, not only its
     darker core (`coverage`, the share of the foreground inside outlines, is near 1; under 0.9
     means objects or parts of them are missed; on a textured or bright background, such as a
     carpet of single cells, coverage stays low even when every object is outlined: judge from
     the overlay);
   - no outline holds two objects (check each `low_solidity` object);
   - no object is cut into pieces;
   - debris, bubbles and fragments are not outlined, or only a few (`small`).

   Choose the best attempt. If none is acceptable, try diameters around the best one, or:
   - large objects missed, outlined only in part or cut into pieces at every diameter of the
     sweep: larger diameters, up to the width in pixels of the largest object;
   - faint objects missed: `--cellprob-threshold` lower (-2 to 0); debris or halos outlined:
     higher (0.5-2);
   - ragged or implausible shapes: `--flow-threshold` lower (0.2-0.3).

   At most four runs per image after the sweep. `segmentation.json` keeps every attempt, and every
   attempt keeps its own labels (`<stem>_masks_<attempt>.tif`) and overlay. The newest attempt is the
   result until you choose. When you have decided, make the best attempt the result, even when it
   is the last: `segment.py <image> --out <same folder> --choose <attempt>` (no rerun; the record
   then shows your choice). Measure after choosing. If none is
   acceptable, say so for that image and what is wrong; when a researcher is in the conversation,
   offer to fix it by hand with the `manual-segmentation` skill (clicks with Segment Anything,
   starting from your best attempt), which `segment.py --masks` then records as one more attempt.
   Objects cut by the image edge, under a drawn scale bar or text, or small (debris) are measured
   but are not `whole`, and everything after this step uses whole objects only.
4. **Measure:** `measure.py /output/morphometrics/<name> --min-diameter <um>` (the scale comes
   from `segmentation.json`). The minimum is the smallest object that counts; below it are single
   cells, debris and fragments. Find it in this order:
   - `search_lab_memory` for a minimum already agreed for this system and imaging;
   - otherwise, once the whole image set is segmented, propose one: look at the smallest outlined
     objects in the overlays and at the distribution of `eq_diameter` across the set, and give the
     value with your reason. When the researcher agrees, store it with `store_lab_memory` (the
     system, the scale, the minimum and why; confidence high) and measure with it. Until then,
     measure without it and say so.
5. **Look at the objects:**
   `crops.py /output/morphometrics/<name> --sort-by <feature>`.
   Then open the contact sheets with `read_file`. Describe the morphological classes you see,
   such as compact, cystic or hollow, folded or lobed, elongated, dark core, loose or
   disaggregating, and give example object IDs for each.
6. **Describe every object** (the vision-language step):
   `describe_objects.py /output/morphometrics/<name> --context "<system, imaging>" [--context-file <protocol excerpt>] --forbid <group names>`.
   The vision model sees each whole object cut out, at one fixed magnification and enlarged, and
   writes a description (morphology only), keywords, and whether it is intact (not debris, a
   bubble, fused or out of focus); report how many are not intact. It is told nothing about the
   sample: give the system, imaging and protocol as context, never a sample's group (stage,
   condition, or a file name that encodes it), and put the groups' names in `--forbid`, so an
   answer that names one is asked again and, if it still does, flagged. `--reps 2` measures how
   stable the descriptions are. `--concepts VOCABULARY.md` scores every object 0-3 on each concept of
   a vocabulary instead; the `concept-space` skill writes the vocabulary from the protocol and turns
   the scores into subtypes and fates.
7. **Map subpopulations with language-grounded embeddings:**
   `embed_joint.py /output/morphometrics/<name>` (default CLIP ViT-g-14; `--model siglip` or
   `siglip2` for the alternatives). Each object is embedded as the vision model saw it (the same
   two views) together with its description, then PCA, UMAP and clusters; `objects.h5ad`
   (AnnData) holds it all, with the image and text parts in `obsm` (`X_image`, `X_text`). Read
   `cluster_descriptions.md`, then run `crops.py ... --table <dir>/embedding_joint.csv
   --group-by cluster`, view one sheet per cluster, and name each cluster from its descriptions,
   its images and its median features. For a quick map from shape features alone (no GPU or
   vision model), use `embed_umap.py <dir>/morphometrics.csv` instead.
8. **Interpret** against the project skill under `projects/`, for example the expected size
   range at this stage, and against earlier sessions (`search_lab_memory`). Answer with:
   - object counts;
   - size and shape distributions (median and IQR);
   - the clusters, with their descriptions, typical objects and fractions;
   - outliers, with IDs;
   - figure paths;
   - limitations.
9. **Store and evolve.** Store a stable finding with `store_lab_memory`. A pattern that
   recurs across sessions, or one the researcher verified, is a candidate for
   `skill-evolution`.

## Reading the features

- `eq_diameter`: size of a circle with the same area. Compare it with the expected size range
  for the stage.
- `circularity` and `solidity`: low values mean irregular, folded or lobed outlines.
- `sv_est` and `sv_ratio` estimate the surface-to-volume ratio:
  - `sv_ratio` is 1 for a sphere and rises with folds, elongation or thinning;
  - clusters with excess surface for their volume can be unstable;
  - treat it as a 2D-derived estimate, not a 3D measurement.
- `aspect_ratio`: elongation.
- With the image: `core_rim_ratio` under 1 is a darker (denser) core, over 1 a brighter, translucent
  one (hollow, cystic); `texture` is granular or mottled inner detail; `edge_sharpness` is low for
  soft, fluffy edges. They let words such as "dark core", "granular" or "fluffy" be checked against
  numbers.

## Rules

- Never describe objects you have not looked at. Quote measured numbers, not impressions.
- Many images (more than about 10), or one image with hundreds of objects, go to the
  `morphology-analyst` subagent, which returns the summary and paths.
- If `segment.py` reports that cellpose is missing, tell the user to install it in the
  analysis environment (`AGENTIC_LAB_PYTHON`). Do not segment by hand.
