"""Cut out each object and tile the crops into numbered contact sheets for visual review.

Usage: python crops.py SEGMENTATION_DIR [--table morphometrics.csv] [--sort-by sv_ratio]
                       [--group-by cluster] [--max 96] [--per-sheet 24] [--pad 12]

Each tile shows the object with its outline, labelled "<image> #<object>" and the sort value.
Only whole objects are shown (not cut by the edge, not under a drawn annotation). Prints the contact-sheet paths.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from skimage import segmentation  # noqa: E402

from _common import read_image, read_masks, to_display  # noqa: E402


def crop(display, masks, label, pad):
    ys, xs = (masks == label).nonzero()
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, masks.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, masks.shape[1])
    region = (masks[y0:y1, x0:x1] == label).astype(int)
    return segmentation.mark_boundaries(display[y0:y1, x0:x1], region, color=(1, 0.2, 0.2))


def sheet(rows, cache, pad, path, title):
    cols = min(6, len(rows))
    fig, axes = plt.subplots(math.ceil(len(rows) / cols), cols, figsize=(2.2 * cols, 2.4 * math.ceil(len(rows) / cols)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, rows.iterrows(), strict=False):
        display, masks = cache[row["image"]]
        ax.imshow(crop(display, masks, int(row["object"]), pad))
        ax.set_title(f"{Path(row['image']).stem[:14]} #{int(row['object'])}\n{row['_label']}", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("segmentation_dir")
    parser.add_argument("--table")
    parser.add_argument("--sort-by", default="eq_diameter")
    parser.add_argument("--group-by")
    parser.add_argument("--max", type=int, default=96)
    parser.add_argument("--per-sheet", type=int, default=24)
    parser.add_argument("--pad", type=int, default=12)
    args = parser.parse_args()
    root = Path(args.segmentation_dir)
    items = json.loads((root / "segmentation.json").read_text())["images"]
    table = pd.read_csv(args.table or root / "morphometrics.csv")
    table = table[table["whole"].astype(bool)]
    if args.sort_by not in table:
        raise SystemExit(f"No column {args.sort_by}; choose from {list(table.columns)}")
    cache = {Path(i["image"]).name: (to_display(read_image(Path(i["image"]))), read_masks(Path(i["masks"])))
             for i in items}
    out = root / "contact_sheets"
    out.mkdir(exist_ok=True)
    groups = table.groupby(args.group_by) if args.group_by else [("all", table)]
    for key, group in groups:
        group = group.sort_values(args.sort_by, ascending=False).head(args.max).copy()
        group["_label"] = [f"{args.sort_by}={v:.3g}" for v in group[args.sort_by]]
        for start in range(0, len(group), args.per_sheet):
            name = f"{args.group_by or 'objects'}_{key}_{start // args.per_sheet + 1}.png"
            sheet(group.iloc[start:start + args.per_sheet], cache, args.pad, out / name,
                  f"{args.group_by or 'objects'} {key}: sorted by {args.sort_by}")
            print(f"Saved {out / name} ({min(args.per_sheet, len(group) - start)} objects)")


if __name__ == "__main__":
    main()
