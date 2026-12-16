"""Segment organoids, clusters or colonies with Cellpose-SAM; write masks, an overlay and quality numbers.

Usage: python segment.py IMAGE_OR_DIR [...] --out DIR [--gray] [--um-per-px X [--to-um-per-px Y]]
                         [--diameter PX [PX ...] | --sweep] [--flow-threshold 0.4] [--cellprob-threshold 0.0] [--niter N]
                         [--max-size 512] [--save-flows] [--cpu]
       python segment.py IMAGE --out DIR [--gray] [--um-per-px X [--to-um-per-px Y]] --masks LABELS.tif
       python segment.py IMAGE --out DIR --choose ATTEMPT

Per image, in DIR: <stem>_input.tif, the image as segmented (grey with --gray; resampled from X to Y um per
pixel when both are given), <stem>_masks_<attempt>.tif and <stem>_overlay_<attempt>.png (labels, same size,
and outlines with IDs; one of each per attempt, never overwritten, so every attempt can be viewed and used),
<stem>_masks.tif (a copy of the current result's labels) and, with --save-flows, <stem>_flows.png (Cellpose's
flow field). DIR/segmentation.json lists each image's current result, with its settings, scale and quality
numbers, and keeps every attempt, so tuning stays on record. A new attempt becomes the current result;
--choose ATTEMPT makes an earlier attempt of IMAGE the current result again, without running anything.
Several --diameter values run one attempt each; --sweep runs four scaled to the image (its width over 16,
10, 7 and 4). Quality numbers: objects; whole objects (not cut by the edge: ending more than 3 px from it);
coverage, the fraction of the image's foreground (Otsu threshold; objects brighter or darker
than the background) inside the masks, which is low when objects are missed or only their cores are
outlined; median diameter, in um and in pixels of the segmented image; small objects (under a tenth of the
median area: debris or fragments); objects with solidity under 0.85 (merged neighbours, or folded); and the
objects that touch something drawn on the image (a scale bar or text: pure black in every channel of a
colour image, or a pure white scale bar and its label), listed in `on_annotation`.

--masks records labels made another way (by hand with the manual-segmentation skill, on <stem>_input.tif) as
one more attempt for IMAGE, with the same quality numbers and overlay, instead of running Cellpose; give the
options that made <stem>_input.tif, so the image lines up with the labels.

Cellpose scales the image so that objects are about 30 px (--diameter in px of the segmented image; without
it, images larger than --max-size are scaled down) and resamples its flows back, so masks keep smooth edges
at full size. Needs the cellpose package (the morphometrics dependency group); set AGENTIC_LAB_PYTHON to an
environment that has it.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from skimage import filters, io, measure, segmentation, transform  # noqa: E402

from _common import EDGE_PX, find_images, read_image, read_masks, to_display, to_gray  # noqa: E402


def drawn_marks(image: np.ndarray) -> np.ndarray:
    """What capture software drew on a colour image: anything pure black in every channel, and a pure white scale
    bar (a straight run at least 5% of the width long and at most 2% of the height thick) with its label just above
    it. Other pure white is left alone, since over-exposed tissue is white too."""
    rgb = image[..., :3]
    marks = (rgb == 0).all(axis=-1)
    white = (rgb == (np.iinfo(rgb.dtype).max if np.issubdtype(rgb.dtype, np.integer) else 1.0)).all(axis=-1)
    h, w = white.shape
    for rows, cols in ndimage.find_objects(ndimage.label(white)[0]):
        if cols.stop - cols.start >= 0.05 * w and rows.stop - rows.start <= 0.02 * h:
            band = slice(max(rows.start - int(0.04 * h), 0), rows.stop), slice(max(cols.start - 10, 0), cols.stop + 10)
            marks[band] |= white[band]
    return marks


def prepare(path: Path, args) -> tuple[np.ndarray, float | None, np.ndarray | None]:
    """The image to segment (grey and resampled as asked), its um per pixel, and what is drawn on it."""
    image = read_image(path)
    dtype = image.dtype
    drawn = drawn_marks(image) if image.ndim == 3 else None
    if args.gray:
        image = to_gray(image)
    um = args.um_per_px
    if args.um_per_px and args.to_um_per_px and args.um_per_px != args.to_um_per_px:
        factor = args.um_per_px / args.to_um_per_px
        image = transform.rescale(image, factor, channel_axis=-1 if image.ndim == 3 else None,
                                  anti_aliasing=factor < 1, preserve_range=True)
        um = args.to_um_per_px
        if drawn is not None:
            drawn = transform.resize(drawn, image.shape[:2], order=0) > 0
    return np.round(image).astype(dtype) if np.issubdtype(dtype, np.integer) else image, um, drawn


def quality(masks: np.ndarray, um: float | None, image: np.ndarray) -> dict:
    props = measure.regionprops(masks)
    gray = to_gray(image)
    cut = filters.threshold_otsu(gray)
    inside = masks > 0
    brighter = inside.any() and (~inside).any() and gray[inside].mean() > gray[~inside].mean()
    foreground = gray > cut if brighter else gray < cut             # on the objects' side of the threshold
    h, w = masks.shape
    areas = np.array([p.area for p in props]) if props else np.zeros(1)
    median = float(np.median(areas))
    return {"objects": len(props), "coverage": round(float(inside[foreground].mean()), 3),
            "whole": int(sum(min(p.bbox[:2]) > EDGE_PX and p.bbox[2] < h - EDGE_PX and p.bbox[3] < w - EDGE_PX
                              for p in props)),
            "median_diameter": round(2 * np.sqrt(median / np.pi) * (um or 1), 1), "unit": "um" if um else "px",
            "median_diameter_px": round(2 * np.sqrt(median / np.pi), 1), "size_px": [w, h],
            "small": int((areas < 0.1 * median).sum()) if props else 0,
            "low_solidity": int(sum(p.solidity < 0.85 for p in props))}


def overlay(image: np.ndarray, masks: np.ndarray, path: Path, title: str) -> None:
    shown = segmentation.mark_boundaries(to_display(image), masks, color=(1, 0.2, 0.2), mode="thick")
    fig, ax = plt.subplots(figsize=(8, 8 * image.shape[0] / image.shape[1]))
    ax.imshow(shown)
    for p in measure.regionprops(masks):
        ax.text(p.centroid[1], p.centroid[0], str(p.label), color="yellow", fontsize=7, ha="center", va="center")
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def choose(path: Path, out: Path, attempt: int) -> None:
    """Make attempt ATTEMPT of PATH the image's current result: its entry in segmentation.json and its labels as
    <stem>_masks.tif. Every attempt stays on record; the choice is logged under `choices`."""
    record = out / "segmentation.json"
    if not record.exists():
        raise SystemExit(f"No segmentation.json in {out}: segment the image first.")
    manifest = json.loads(record.read_text())
    source = str(path.resolve())
    mine = [a for a in manifest["attempts"] if a["source"] == source]
    if not 1 <= attempt <= len(mine):
        raise SystemExit(f"{path.name} has attempts 1 to {len(mine)} in {record}; there is no attempt {attempt}.")
    entry = mine[attempt - 1]
    if not Path(entry["masks"]).exists():
        raise SystemExit(f"The labels of attempt {attempt} ({entry['masks']}) are gone; run that setting again.")
    shutil.copyfile(entry["masks"], out / f"{path.stem}_masks.tif")
    manifest["images"] = [e for e in manifest["images"] if e["source"] != source] + [entry]
    manifest.setdefault("choices", []).append({"source": source, "attempt": attempt, "after_attempts": len(mine)})
    record.write_text(json.dumps(manifest, indent=1))
    how = f"labels from {Path(entry['settings']['masks']).name}" if entry["settings"].get("masks") else \
        f"diameter {entry['settings'].get('diameter')}"
    print(f"{path.name}: attempt {attempt} of {len(mine)} ({how}) is now the result: {entry['objects']} objects "
          f"({entry['whole']} whole), coverage {entry['coverage']}. Overlay: {Path(entry['overlay']).name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--gray", action="store_true", help="segment the grey image (mean of the channels)")
    parser.add_argument("--um-per-px", type=float, help="the input images' scale")
    parser.add_argument("--to-um-per-px", type=float, help="resample to this scale before segmenting")
    parser.add_argument("--diameter", type=float, nargs="*",
                        help="expected object diameter in pixels of the segmented image; several values: one attempt each")
    parser.add_argument("--sweep", action="store_true", help="diameters of the image width over 16, 10, 7 and 4")
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--cellprob-threshold", type=float, default=0.0)
    parser.add_argument("--niter", type=int, help="flow iterations (default: Cellpose's, scaled to the size)")
    parser.add_argument("--max-size", type=int, default=512, help="without --diameter, scale larger images to this")
    parser.add_argument("--save-flows", action="store_true", help="also write <stem>_flows.png")
    parser.add_argument("--masks", help="labels to record instead of running Cellpose (the size of the image as "
                                         "segmented)")
    parser.add_argument("--choose", type=int, help="make this attempt of the image its current result (no new run)")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    images = find_images(args.inputs)
    if not images or ((args.masks or args.choose) and len(images) > 1):
        raise SystemExit("No images found." if not images else "--masks and --choose go with one image.")
    if args.choose:
        choose(images[0], Path(args.out), args.choose)
        return
    if args.masks:
        given = read_masks(Path(args.masks))
    else:
        try:
            from cellpose import models
        except ImportError:
            raise SystemExit("cellpose is not installed in this Python. `uv sync` installs it (the morphometrics "
                             "group), or set AGENTIC_LAB_PYTHON to an environment that has it.") from None
        model = models.CellposeModel(gpu=not args.cpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = out / "segmentation.json"
    manifest = json.loads(record.read_text()) if record.exists() else {"images": [], "attempts": []}
    settings = {k: v for k, v in vars(args).items() if k not in ("inputs", "out")}
    for path in images:
        image, um, drawn = prepare(path, args)
        sweep = [round(image.shape[1] / k) for k in (16, 10, 7, 4)] if args.sweep and not args.masks else None
        for diameter in [None] if args.masks else sweep or args.diameter or [None]:
            if args.masks:
                if given.shape != image.shape[:2]:
                    raise SystemExit(f"The labels are {given.shape}, the image as segmented {image.shape[:2]}: "
                                     "give the options that made <stem>_input.tif.")
                masks, flows = given, None
            else:
                rescale = None if diameter else min(1.0, args.max_size / max(image.shape[:2]))
                masks, flows = model.eval(image, diameter=diameter, rescale=rescale, flow_threshold=args.flow_threshold,
                                          cellprob_threshold=args.cellprob_threshold, niter=args.niter)[:2]
                masks = masks.astype(np.int32)
            attempt = 1 + sum(a["source"] == str(path.resolve()) for a in manifest["attempts"])
            files = {k: out / f"{path.stem}{s}" for k, s in
                     (("image", "_input.tif"), ("masks", f"_masks_{attempt}.tif"),
                      ("overlay", f"_overlay_{attempt}.png"))}
            io.imsave(str(files["image"]), image, check_contrast=False)
            io.imsave(str(files["masks"]), masks.astype(np.uint16), check_contrast=False)
            shutil.copyfile(files["masks"], out / f"{path.stem}_masks.tif")
            if args.save_flows and flows is not None:
                io.imsave(str(out / f"{path.stem}_flows.png"), np.asarray(flows[0], dtype=np.uint8),
                          check_contrast=False)
            q = quality(masks, um, image)
            near = ndimage.binary_dilation(drawn, iterations=3) if drawn is not None and drawn.any() else None
            q["on_annotation"] = [] if near is None else sorted(int(x) for x in set(np.unique(masks[near])) - {0})
            how = f"labels from {Path(args.masks).name}" if args.masks else f"diameter {diameter}"
            overlay(image, masks, files["overlay"],
                    f"{path.name}, attempt {attempt} ({how}): {q['objects']} objects, {q['whole']} whole")
            entry = {"source": str(path.resolve()), "attempt": attempt,
                     **{k: str(v.resolve()) for k, v in files.items()},
                     "um_per_px": um, "settings": {**settings, "diameter": diameter}, **q}
            manifest["images"] = [e for e in manifest["images"] if e["source"] != entry["source"]] + [entry]
            manifest["attempts"].append(entry)
            print(f"{path.name}, attempt {attempt} ({how}), segmented at {q['size_px'][0]} x "
                  f"{q['size_px'][1]} px: {q['objects']} objects ({q['whole']} whole), coverage {q['coverage']}, "
                  f"median diameter {q['median_diameter']} {q['unit']} ({q['median_diameter_px']} px), {q['small']} "
                  f"small, {q['low_solidity']} with solidity < 0.85, {len(q['on_annotation'])} on a drawn annotation. "
                  f"Overlay: {files['overlay'].name} in the --out folder")
    record.write_text(json.dumps(manifest, indent=1))
    print(f"Saved {record} ({len(manifest['attempts'])} attempts so far)")


if __name__ == "__main__":
    main()
