"""Language-grounded embedding: each object's image and description embedded together, reduced with
PCA and UMAP, clustered, and saved as AnnData. Every point carries the words that describe it, so
the clusters explain themselves.

Usage: python embed_joint.py DESCRIPTIONS_DIR [--model clip|siglip|siglip2|ARCH/PRETRAINED] [--rep 1]
                             [--um-per-px UM] [--out DIR] [--clusters auto|K] [--device auto|cpu|cuda]

DESCRIPTIONS_DIR holds descriptions.csv and prompt.txt (describe_objects.py: the segmentation folder, or its
--out); a morphometrics.csv there is joined. Keeps the unflagged objects of description --rep that are intact
(all of them with --keep-not-intact). Each
object is encoded by one multimodal model (default CLIP ViT-g-14; also SigLIP, SigLIP 2 or any open_clip
model) exactly as the vision model saw it: the two views of describe_objects.py (the fixed frame, whose width
is read from prompt.txt, and the enlarged view; give --um-per-px for a folder of cut-out objects), each
embedded and L2-normalized, concatenated and normalized again; and its description. Joint = image + text.
Writes to --out (default DESCRIPTIONS_DIR):
    objects.h5ad              AnnData: X = joint; obsm X_image, X_text, X_pca, X_umap; obs = description,
                              keywords, measurements, cluster; uns embedding_model
    embedding_joint.png       UMAP by cluster, each cluster labelled with its most typical description
    embedding_joint.csv       the table with umap_x, umap_y, cluster (for crops.py --group-by cluster)
    cluster_descriptions.md   per cluster: size, median features, its three most typical descriptions
Needs open_clip_torch and anndata (the morphometrics dependency group); weights download on first use.
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from embed_umap import cluster, embed  # noqa: E402  (the same UMAP and k-means as the shape map)

MODELS = {"clip": "ViT-g-14/laion2b_s34b_b88k", "siglip": "ViT-B-16-SigLIP/webli",
          "siglip2": "ViT-B-16-SigLIP2/webli"}
FEATURES = ["eq_diameter", "circularity", "solidity", "aspect_ratio", "sv_ratio"]


def pick_device(choice: str) -> str:
    import torch

    if choice != "auto":
        return choice
    if not torch.cuda.is_available():
        return "cpu"
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    best = int(np.argmax(free))                         # a GPU shared with the model server: the freest
    return f"cuda:{best}" if free[best] > 3.5e9 else "cpu"


def encode(spec: str, views: list[list], texts: list[str], device: str) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalized image embeddings (the views of each object, concatenated) and text embeddings."""
    import open_clip
    import torch

    arch, tag = spec.split("/", 1)
    model, _, preprocess = open_clip.create_model_and_transforms(       # "ARCH/none": untrained (tests)
        arch, pretrained=None if tag == "none" else tag, device=device,
        precision="fp16" if device.startswith("cuda") else "fp32")
    tokenizer = open_clip.get_tokenizer(arch)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32    # open_clip keeps some parameters fp32
    norm = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731
    images, words = [], []
    with torch.no_grad():
        for start in range(0, len(views), 32):
            chunk = views[start:start + 32]
            per_view = [norm(model.encode_image(torch.stack([preprocess(v[k]) for v in chunk]).to(device, dtype))
                             .float().cpu()) for k in range(len(chunk[0]))]
            images.append(norm(torch.cat(per_view, dim=1)))
            words.append(norm(model.encode_text(tokenizer(texts[start:start + 32]).to(device)).float().cpu()))
    return torch.cat(images).numpy(), torch.cat(words).numpy()


def object_views(root: Path, table: pd.DataFrame, um_per_px: float | None) -> list[list]:
    """The two views each object was described from (describe_objects.py), rebuilt from prompt.txt's frame."""
    import json
    import re

    from PIL import Image

    from describe_objects import default_frame, views

    record = root / "segmentation.json"
    um = {Path(i["image"]).name: i.get("um_per_px")
          for i in json.loads(record.read_text())["images"]} if record.exists() else {}
    scale = [um.get(i) or um_per_px for i in table["image"].fillna("")]
    found = re.search(r"the frame is ([\d.]+) µm wide", (root / "prompt.txt").read_text())
    if found and not all(scale):
        raise SystemExit("The objects were described on a frame in µm: give --um-per-px.")
    frame = float(found.group(1)) if found else default_frame([max(Image.open(c).size) for c in table["crop"]])
    return [views(Path(c), round(frame / (s if found else 1))) for c, s in zip(table["crop"], scale, strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("descriptions_dir")
    parser.add_argument("--model", default="clip", help=f"{', '.join(MODELS)} or ARCH/PRETRAINED (open_clip)")
    parser.add_argument("--rep", type=int, default=1, help="which description of each object")
    parser.add_argument("--um-per-px", type=float, help="a folder of cut-out objects: their scale")
    parser.add_argument("--keep-not-intact", action="store_true", help="also the objects judged not intact")
    parser.add_argument("--out")
    parser.add_argument("--clusters", default="auto")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = Path(args.descriptions_dir)
    out = Path(args.out or root)
    out.mkdir(parents=True, exist_ok=True)
    notes = pd.read_csv(root / "descriptions.csv", keep_default_na=False)
    keep = (notes["rep"] == args.rep) & ~notes["flagged"].astype(bool)
    notes = notes[keep & (notes["intact"].astype(bool) | args.keep_not_intact)]
    table = notes.drop(columns=["rep", "seed", "tries", "flagged", "prompt_sha256"]).reset_index(drop=True)
    if (root / "morphometrics.csv").exists():
        table = table.merge(pd.read_csv(root / "morphometrics.csv"), on=["image", "object"], how="left")
    if len(table) < 3:
        raise SystemExit("Need at least 3 intact described objects; run describe_objects.py first.")
    spec = MODELS.get(args.model, args.model)
    device = pick_device(args.device)
    image_emb, text_emb = encode(spec, object_views(root, table, args.um_per_px),
                                 table["description"].astype(str).tolist(), device)
    joint = np.hstack([image_emb, text_emb])

    pcs = PCA(n_components=min(50, len(table) - 1, joint.shape[1]), random_state=0).fit_transform(joint)
    coords, method = embed(pcs)
    table["umap_x"], table["umap_y"], table["cluster"] = coords[:, 0], coords[:, 1], cluster(pcs, args.clusters)

    # The most typical object of a cluster is the one nearest its centre in PCA space.
    typical = {}
    for c, idx in table.groupby("cluster").groups.items():
        centre = pcs[idx].mean(axis=0)
        typical[c] = sorted(idx, key=lambda i: np.linalg.norm(pcs[i] - centre))[:3]

    import anndata

    obs = table.drop(columns=["umap_x", "umap_y"]).copy()
    obs.index = [f"{Path(i).stem}_{o}" if i else str(o) for i, o in zip(obs["image"], obs["object"], strict=True)]
    for column in obs.columns:
        if obs[column].dtype == object:
            obs[column] = obs[column].astype(str)
    adata = anndata.AnnData(X=joint.astype(np.float32), obs=obs,
                            obsm={"X_image": image_emb.astype(np.float32), "X_text": text_emb.astype(np.float32),
                                  "X_pca": pcs.astype(np.float32), "X_umap": coords.astype(np.float32)},
                            uns={"embedding_model": spec, "joint": "image embedding + text embedding"})
    adata.write_h5ad(out / "objects.h5ad")
    table.to_csv(out / "embedding_joint.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    for c, group in table.groupby("cluster"):
        ax.scatter(group["umap_x"], group["umap_y"], s=16, label=f"cluster {c} (n={len(group)})")
        x, y = group["umap_x"].median(), group["umap_y"].median()
        label = textwrap.fill(table.loc[typical[c][0], "description"].split(". ")[0][:120], 34)   # first sentence
        ax.annotate(label, (x, y), fontsize=6, ha="center", bbox={"boxstyle": "round", "fc": "white", "alpha": 0.8})
    ax.set_title(f"{method} of {len(table)} objects: image + description ({spec})", fontsize=8)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out / "embedding_joint.png", dpi=150)

    features = [f for f in FEATURES if f in table]
    lines = [f"# Clusters of the language-grounded embedding ({spec}, {method}, k-means)\n"]
    for c, group in table.groupby("cluster"):
        medians = ", ".join(f"{f} {group[f].median():.3g}" for f in features)
        lines.append(f"## Cluster {c}: {len(group)} objects ({len(group) / len(table):.0%})\n\nMedian: {medians}\n")
        lines += [f"- {table.loc[i, 'image']} #{table.loc[i, 'object']}: {table.loc[i, 'description']}" for i in typical[c]]
        lines.append("")
    (out / "cluster_descriptions.md").write_text("\n".join(lines))
    print(f"{spec} on {device}: {len(table)} objects, joint embedding of {joint.shape[1]} dimensions, "
          f"{table['cluster'].nunique()} clusters.")
    print("\n".join(lines[1:]))
    print(f"Saved {out / 'objects.h5ad'}, {out / 'embedding_joint.png'}, {out / 'embedding_joint.csv'}, "
          f"{out / 'cluster_descriptions.md'}")


if __name__ == "__main__":
    main()
