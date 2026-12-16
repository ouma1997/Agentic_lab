"""Measure every segmented object: size, shape and an estimate of surface-to-volume ratio.

Usage: python measure.py SEGMENTATION_DIR [--um-per-px X] [--min-area-px 50] [--min-diameter D]   (scale from
       segmentation.json)
       python measure.py --masks M.tif [--image I.png] --out DIR [--um-per-px X]

Writes DIR/morphometrics.csv (one row per object) and prints a summary. Columns:
- eq_diameter: diameter of the circle with the object's area;
- circularity: 4*pi*area / perimeter^2 (1 = circle);
- solidity: area / convex hull area (low = folded or lobed);
- sv_est: surface-to-volume estimate, 1.5 * perimeter / area. Exact for a sphere (= 6 / d);
  folds and protrusions raise it;
- sv_ratio: sv_est / (6 / eq_diameter), i.e. how much more surface the object has than a
  sphere of the same size;
- touches_border: True when the object is cut by the image edge (ends within 3 px of it);
- on_annotation: True when it touches a scale bar or text drawn on the image (segment.py finds them);
- small: under a tenth of the image's median object area, or under --min-diameter (debris, single cells or
  fragments; the smallest size that counts is agreed with the researcher, see SKILL.md);
- whole: none of these, so a fully visible object. Summaries, crops, descriptions and embeddings use whole
  objects only.
With the image (grey levels), also:
- mean_intensity;
- core_rim_ratio: mean grey level of the core (distance to the outline at least half the largest) over that of
  the rim (under a quarter of it): < 1 a darker core, > 1 a brighter, translucent one;
- texture: standard deviation of the grey level minus its Gaussian blur (sigma 4 um), inside the object eroded
  by 3 px, over the object's mean grey level;
- edge_sharpness: mean gradient magnitude (Sobel after a 1 px Gaussian) within 2 px of the outline, over the
  contrast between the object and a ring 4-12 px outside it (other objects excluded): low = a soft, fluffy edge.
Lengths are in um when the scale is known (segment.py --um-per-px, or --um-per-px here), otherwise in pixels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import measure

from _common import EDGE_PX, read_image, read_masks, to_gray

PROPS = ("label", "area", "perimeter", "equivalent_diameter_area", "major_axis_length",
         "minor_axis_length", "eccentricity", "solidity", "bbox", "centroid")


def measure_one(masks: np.ndarray, image: np.ndarray | None, scale: float, min_area: int, name: str,
                drawn: list | None = None) -> pd.DataFrame:
    intensity = to_gray(image) if image is not None else None
    props = PROPS + (("intensity_mean",) if intensity is not None else ())
    table = pd.DataFrame(measure.regionprops_table(masks, intensity_image=intensity, properties=props))
    table = table[table["area"] >= min_area].copy()
    h, w = masks.shape
    table["touches_border"] = ((table[["bbox-0", "bbox-1"]].min(axis=1) <= EDGE_PX) |
                               (table["bbox-2"] >= h - EDGE_PX) | (table["bbox-3"] >= w - EDGE_PX))
    perimeter = table["perimeter"].clip(lower=1e-6)
    out = pd.DataFrame({
        "image": name, "object": table["label"].astype(int),
        "area": table["area"] * scale ** 2,
        "perimeter": perimeter * scale,
        "eq_diameter": table["equivalent_diameter_area"] * scale,
        "major_axis": table["major_axis_length"] * scale,
        "minor_axis": table["minor_axis_length"] * scale,
        "aspect_ratio": table["major_axis_length"] / table["minor_axis_length"].clip(lower=1e-6),
        "eccentricity": table["eccentricity"],
        "circularity": (4 * np.pi * table["area"] / perimeter ** 2).clip(upper=1.0),
        "solidity": table["solidity"],
        "sv_est": 1.5 * perimeter / table["area"] / scale,
        "touches_border": table["touches_border"],
        "on_annotation": table["label"].isin(drawn or []),
        "centroid_y": table["centroid-0"], "centroid_x": table["centroid-1"],
    })
    out["sv_ratio"] = out["sv_est"] / (6 / out["eq_diameter"])
    out["small"] = table["area"].to_numpy() < 0.1 * table["area"].median()
    out["whole"] = ~out["touches_border"] & ~out["on_annotation"] & ~out["small"]
    if intensity is not None:
        out["mean_intensity"] = table["intensity_mean"].to_numpy()
        out = out.merge(intensity_features(intensity, masks, scale), on="object", how="left")
    return out


def intensity_features(gray: np.ndarray, masks: np.ndarray, scale: float = 1.0) -> pd.DataFrame:
    """core_rim_ratio, texture and edge_sharpness of every object (see the module docstring); scale in um per px."""
    from scipy import ndimage
    from skimage import filters

    rows = []
    for label, box in enumerate(ndimage.find_objects(masks), 1):
        if box is None:
            continue
        y, x = (slice(max(s.start - 14, 0), s.stop + 14) for s in box)
        m, g = masks[y, x] == label, gray[y, x].astype(float)
        others = (masks[y, x] > 0) & ~m
        inside, outside = ndimage.distance_transform_edt(m), ndimage.distance_transform_edt(~m)
        mean_in = g[m].mean()
        core, rim = inside >= 0.5 * inside.max(), m & (inside < 0.25 * inside.max())
        inner = inside > 3
        high = g - filters.gaussian(g, 4 / scale)
        grad = filters.sobel(filters.gaussian(g, 1))
        band = ((inside > 0) & (inside <= 2)) | ((outside > 0) & (outside <= 2) & ~others)
        ring = (outside >= 4) & (outside <= 12) & ~others
        contrast = abs(mean_in - g[ring].mean()) if ring.any() else 0.0
        rows.append({"object": label,
                     "core_rim_ratio": g[core].mean() / g[rim].mean() if rim.any() and g[rim].mean() > 0 else np.nan,
                     "texture": high[inner].std() / mean_in if inner.sum() > 10 and mean_in > 0 else np.nan,
                     "edge_sharpness": grad[band].mean() / contrast if contrast > 0 else np.nan})
    return pd.DataFrame(rows, columns=["object", "core_rim_ratio", "texture", "edge_sharpness"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("segmentation_dir", nargs="?")
    parser.add_argument("--masks")
    parser.add_argument("--image")
    parser.add_argument("--out")
    parser.add_argument("--um-per-px", type=float)
    parser.add_argument("--min-area-px", type=int, default=50)
    parser.add_argument("--min-diameter", type=float, help="objects with a smaller eq_diameter (in the table's "
                                                           "unit) are small")
    args = parser.parse_args()
    if args.segmentation_dir:
        root = Path(args.segmentation_dir)
        pairs = [(Path(i["masks"]), Path(i["image"]), i.get("um_per_px"), i.get("on_annotation"))
                 for i in json.loads((root / "segmentation.json").read_text())["images"]]
        out = Path(args.out or root)
    elif args.masks:
        pairs = [(Path(args.masks), Path(args.image) if args.image else None, None, None)]
        out = Path(args.out or Path(args.masks).parent)
    else:
        raise SystemExit("Give a segmentation folder or --masks.")
    unit = "um" if args.um_per_px or all(s for _, _, s, _ in pairs) else "px"
    tables = [measure_one(read_masks(m), read_image(i) if i and i.exists() else None, args.um_per_px or s or 1.0,
                          args.min_area_px, (i or m).name, d) for m, i, s, d in pairs]
    table = pd.concat(tables, ignore_index=True)
    if args.min_diameter:
        table["small"] |= table["eq_diameter"] < args.min_diameter
        table["whole"] = ~table["touches_border"] & ~table["on_annotation"] & ~table["small"]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "morphometrics.csv", index=False)

    whole = table[table["whole"]]
    print(f"{len(table)} objects in {len(pairs)} images ({int(table['touches_border'].sum())} cut by the image edge, "
          f"{int(table['on_annotation'].sum())} on a drawn annotation, {int(table['small'].sum())} small; all excluded "
          f"below). Lengths in {unit}.")
    if len(whole):
        cols = ["eq_diameter", "circularity", "solidity", "aspect_ratio", "sv_est", "sv_ratio"]
        q = whole[cols].quantile([0.25, 0.5, 0.75]).T
        for col in cols:
            print(f"- {col}: median {q.loc[col, 0.5]:.4g} (IQR {q.loc[col, 0.25]:.4g}-{q.loc[col, 0.75]:.4g})")
    print(f"Saved {out / 'morphometrics.csv'}")


if __name__ == "__main__":
    main()
