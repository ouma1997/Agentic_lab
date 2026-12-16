"""Concept space: objects scored on a vocabulary of visual concepts (organoid-morphometrics, describe_objects.py
--concepts), their subtypes within each group (a protocol step, a day, a condition), and how the objects of one group
lead to those of a later one (optimal transport within each batch). Every dimension is a concept, so every subtype,
fate and flow reads in the protocol's own words.

Usage:
  python concept_space.py vocabulary VOCABULARY.md [--forbid WORD ...] [--min 6] [--max 12]
  python concept_space.py names NAMED.csv [NAMED.csv ...] --subtypes DIR/subtypes.csv --outcomes OUTCOME ... [--out F]
  python concept_space.py subtypes SCORES.csv --meta META.csv --out DIR --min-subtypes GROUP=N ... [--group stage]
                         [--batch batch_id] [--k 30] [--max-subtypes 6] [--measure COL ...]
                         [--descriptions descriptions.csv] [--um-per-px U] [--frame-um 500] [--subsamples 20]
  python concept_space.py link SCORES.csv --labels DIR/labels.csv --source GROUP --target GROUP --out DIR2
                         [--favourable SUBTYPE] [--fraction 0.25] [--k 30] [--min-dist 0.5] [--min-objects 5]

vocabulary: checks the table the vision model will score (the first markdown table with the columns
  concept | definition | 0 | 3): between --min and --max distinct concepts, every cell filled, and no word of --forbid
  (the names of the groups, stages or conditions the model must stay blind to; separated by spaces or commas; numbers
  and words under 3 letters are not checked). Exit code 1 on any problem.
names: checks the agent's naming of the subtypes (subtype, name, description, verdict, reasons): every subtype of the
  groups named appears once, every cell is filled, every verdict is one of --outcomes (the protocol's outcomes for
  the step, in its words), "artifact" or "none". Several tables (independent namings, e.g. three subtype-namer
  subagents) are combined: each subtype gets the majority verdict and its votes (k/n), or "undecided" without a
  majority, written to --out. It lists the subtypes given each outcome and exits 1 when a subtype is undecided or an
  outcome has none: if the protocol expects it at that step, rerun subtypes with --min-subtypes GROUP=<n outcomes>.

SCORES is concept_scores.csv (object, image, crop, ..., one 0-3 column per concept); with several replicates (--reps)
the first is used. META has one row per object: `object` (and `image` when object numbers repeat across images, as in
a segmentation folder), the group column, the batch column (the unit followed from one group to the next, such as a
culture), and any measurement to summarise (--measure). A column `half` (discovery / confirmation) makes the
resolution be chosen on the discovery half only, then applied to every object.

subtypes (per group): a kNN graph (--k neighbours) on the raw 0-3 scores (one scale for every concept) and Leiden
  clustering at resolutions 0.1-1.0 (scanpy, igraph flavour, seed 0). The resolution kept passes C1 (stability: mean
  adjusted Rand index >= 0.6 over --subsamples random 80 % subsamples), C2 (every subtype in >= 2 batches) and C3
  (between --min-subtypes and --max-subtypes subtypes; --min-subtypes is the number of outcomes, good and poor, the
  protocol names for the step), and is the most stable of those; ties go to fewer subtypes.
  Out: labels.csv (object, group, batch, subtype, per-group UMAP), subtypes.csv (size, batches, largest one-batch
  share, mean score per concept, the three concepts that set the subtype apart from the group's other subtypes,
  median measurements, marker words), subtypes.md (the same for naming, with random descriptions),
  resolution_grid.csv, shares_by_batch.csv, sheet_<subtype>.png (12 random objects at one scale), umap.png.
link (source group -> target group): one kNN graph and UMAP of both groups (joint_umap.csv); per batch with at least
  --min-objects objects in each group, the exact optimal transport (uniform weights, squared Euclidean distance on the
  raw scores) from its source to its target objects, the couplings summed by subtype over batches (each batch carries
  mass 1). Out: fate_matrix.csv (P(target subtype | source subtype), and the row over every source object),
  flows.csv and flows.png (the same as flows between subtypes), neighbours.csv (per target subtype: the share of
  source objects among each object's 30 nearest neighbours, the share whose exact score vector occurs in the source
  group, and the distance of its mean profile to each source subtype's), batches.csv (one row per batch: its source
  subtype shares and concept means, its target subtype shares, the favourable share), batch_paths.csv and streams.png (the
  transport drawn on the UMAP; with --favourable, the batches with the highest and the lowest --fraction of target
  objects in that subtype, each group's streams starting at its own source objects).
"""

import argparse
import re
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)          # scanpy's notices about future defaults
warnings.filterwarnings("ignore", message=".*[Ss]parse.*")         # scipy's sparse-efficiency notes in scanpy

NOT_CONCEPTS = {"object", "image", "crop", "rep", "seed", "tries", "flagged", "intact", "keywords", "description",
                "prompt_sha256"}
RESOLUTIONS = [round(r, 1) for r in np.arange(0.1, 1.01, 0.1)]
STOP = set("""a an and are as at be been but by for from has have in into is it its of on or that the their there these
this those to was were which with within without very more most less some each other than then also only both""".split())


# --- the vocabulary ------------------------------------------------------------------------------------------------

def read_table(path: Path) -> pd.DataFrame:
    """The first markdown table whose header has the columns concept, definition, 0 and 3."""
    header, rows = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.strip().startswith("|") else None
        if cells is None:
            if header and rows:
                break
            header = None if not rows else header
            continue
        low = [c.lower() for c in cells]
        if header is None:
            if {"concept", "definition", "0", "3"} <= set(low):
                header = low
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        rows.append(dict(zip(header, cells)))
    return pd.DataFrame(rows, columns=header or ["concept", "definition", "0", "3"])


def vocabulary(a) -> int:
    table = read_table(Path(a.vocabulary))
    problems = []
    words = [w.strip() for item in a.forbid for w in item.split(",") if w.strip()]
    skipped = [w for w in words if len(w) < 3 or w.isdigit()]
    a.forbid = [w for w in words if w not in skipped]
    if skipped:
        print(f"Not checked (numbers or under 3 letters): {', '.join(skipped)}")
    if table.empty:
        problems.append("no table with the columns concept | definition | 0 | 3")
    keys = [re.sub(r"\W+", "_", str(c).lower()).strip("_") for c in table.get("concept", [])]
    if not a.min <= len(keys) <= a.max:
        problems.append(f"{len(keys)} concepts; write {a.min} to {a.max}")
    if len(set(keys)) != len(keys):
        problems.append("concept names repeat: " + ", ".join(sorted({k for k in keys if keys.count(k) > 1})))
    for _, r in table.iterrows():
        empty = [c for c in ("concept", "definition", "0", "3") if not str(r.get(c, "")).strip()]
        if empty:
            problems.append(f"{r.get('concept', '?')}: empty {', '.join(empty)}")
        for w in a.forbid:
            for c in ("concept", "definition", "0", "3"):
                if re.search(rf"\b{re.escape(w.lower())}", str(r.get(c, "")).lower()):
                    problems.append(f"{r.get('concept', '?')}: the {c!r} cell names {w!r}, which the model must not see")
    print(table.to_string(index=False))
    if problems:
        print("\nPROBLEMS:\n- " + "\n- ".join(problems))
        return 1
    print(f"\nOK: {len(keys)} concepts ({', '.join(keys)}); none names {', '.join(a.forbid) or '(no word given)'}")
    return 0


COLUMNS = ["subtype", "name", "description", "verdict", "reasons"]


def check_named(named: pd.DataFrame, sub: pd.DataFrame, allowed: set, label: str) -> list[str]:
    """Format problems of one naming table: columns, every subtype of its groups named once, cells, verdicts."""
    missing = [c for c in COLUMNS if c not in named]
    if missing:
        return [f"{label}: columns missing: {', '.join(missing)} (need {' | '.join(COLUMNS)})"]
    problems = []
    groups = sub.loc[sub.subtype.isin(named.subtype), "group"].unique()
    if not len(groups):
        problems.append(f"{label}: no subtype of subtypes.csv is named")
    for s in sorted(set(sub.loc[sub.group.isin(groups), "subtype"]) - set(named.subtype)):
        problems.append(f"{label}: {s} is not named")
    for s in named.subtype[named.subtype.duplicated()].unique():
        problems.append(f"{label}: {s} is named twice")
    for s in sorted(set(named.subtype) - set(sub.subtype)):
        problems.append(f"{label}: {s} is not a subtype of subtypes.csv")
    for r in named.itertuples():
        empty = [c for c in COLUMNS if not str(getattr(r, c)).strip()]
        if empty:
            problems.append(f"{label}: {r.subtype}: empty {', '.join(empty)}")
        if str(r.verdict).strip().lower() not in allowed:
            problems.append(f"{label}: {r.subtype}: verdict {r.verdict!r} is not one of {', '.join(sorted(allowed))}")
    return problems


def names(a) -> int:
    sub = pd.read_csv(a.subtypes)
    outcomes = [o.strip() for item in a.outcomes for o in re.split(r"[,;]", item) if o.strip()]
    outcomes = [o for o in outcomes if o.lower() not in ("artifact", "none")]   # always allowed, never required
    allowed = {o.lower() for o in outcomes} | {"artifact", "none"}
    tables = [pd.read_csv(f, keep_default_na=False) for f in a.named]
    problems = [p for f, t in zip(a.named, tables) for p in check_named(t, sub, allowed, Path(f).name)]
    if problems:
        print("PROBLEMS:\n- " + "\n- ".join(problems))
        return 1
    for t in tables:
        t["verdict"] = t["verdict"].str.strip().str.lower()
    if len(tables) == 1:
        named = tables[0]
    else:                                # independent namings: the majority verdict of each subtype, with its votes
        rows = []
        for s in sorted(set().union(*(t.subtype for t in tables))):
            votes = [t.set_index("subtype").loc[s] for t in tables if s in set(t.subtype)]
            count = pd.Series([v.verdict for v in votes]).value_counts()
            top, k = count.index[0], int(count.iloc[0])
            major = k > len(votes) / 2
            first = next(v for v in votes if v.verdict == top) if major else votes[0]
            rows.append({"subtype": s, "name": first["name"], "description": first["description"],
                         "verdict": top if major else "undecided", "votes": f"{k}/{len(votes)}" if major else "",
                         "verdicts": "; ".join(v.verdict for v in votes),
                         "names": "; ".join(v["name"] for v in votes), "reasons": first["reasons"]})
        named = pd.DataFrame(rows)
        out = Path(a.out or Path(a.named[0]).with_name("subtypes_named.csv"))
        if str(out) in map(str, a.named):
            sys.exit("--out must not be one of the namings.")
        named.to_csv(out, index=False)
        print(named[["subtype", "verdict", "votes", "verdicts"]].to_string(index=False))
        print(f"-> {out}")
        for r in named[named.verdict == "undecided"].itertuples():
            problems.append(f"{r.subtype}: no majority ({r.verdicts}); report it as undecided, with the verdicts")
    groups = sub.loc[sub.subtype.isin(named.subtype), "group"].unique()
    for g in groups:
        print(f"group {g}:")
        in_g = named.subtype.isin(sub.loc[sub.group == g, "subtype"])
        for o in outcomes:
            got = named.subtype[in_g & (named.verdict == o.lower())].tolist()
            print(f"  {o}: {', '.join(got) if got else 'NO SUBTYPE'}")
            n_sub = int((sub.group == g).sum())
            if not got and n_sub < len(outcomes):
                problems.append(f"group {g} has no subtype judged {o!r}, an outcome the protocol names at this step "
                                f"(good or poor), and only {n_sub} subtypes for {len(outcomes)} outcomes. Rerun "
                                f"subtypes with --min-subtypes {g}={len(outcomes)} and name the subtypes again")
            elif not got:
                problems.append(f"group {g} has no subtype judged {o!r}, with {n_sub} subtypes for {len(outcomes)} "
                                f"outcomes: report that {o!r} was not found at this step")
        for o in ("artifact", "none", "undecided"):
            got = named.subtype[in_g & (named.verdict == o)].tolist()
            if got:
                print(f"  {o}: {', '.join(got)}")
    if problems:
        print("\nPROBLEMS:\n- " + "\n- ".join(problems))
        return 1
    print("\nOK: every subtype named" + (" with a majority" if len(tables) > 1 else "") + ", every outcome has a subtype")
    return 0


# --- inputs ----------------------------------------------------------------------------------------------------------

def keyed(table: pd.DataFrame, by_image: bool) -> pd.Series:
    obj = table["object"].astype(str)
    return table["image"].astype(str) + ":" + obj if by_image else obj


def load_scores(path: str) -> tuple[pd.DataFrame, list[str], bool]:
    s = pd.read_csv(path, keep_default_na=False)
    if "rep" in s and s["rep"].nunique() > 1:
        s = s[s["rep"] == s["rep"].min()]
        print(f"scores: replicate {s['rep'].min()} of several used")
    by_image = bool(s["object"].astype(str).duplicated().any())
    if by_image and "image" not in s:
        sys.exit("Object names repeat and there is no image column: cannot tell the objects apart.")
    s.index = keyed(s, by_image)
    if s.index.duplicated().any():
        sys.exit("The same object is scored twice.")
    concepts = [c for c in s.columns if c not in NOT_CONCEPTS]
    s[concepts] = s[concepts].apply(pd.to_numeric, errors="coerce")
    s = s.dropna(subset=concepts)
    return s, concepts, by_image


def varying(x: pd.DataFrame) -> list[str]:
    return [c for c in x.columns if x[c].std() > 0]


def prefix(group) -> str:
    return f"S{group}" if re.fullmatch(r"\d+", str(group)) else str(group)


# --- graph and clustering (scanpy, as Figures 4 and 5) -------------------------------------------------------------

def graph(x: np.ndarray, k: int, seed: int = 0):
    import anndata as ad
    import scanpy as sc

    b = ad.AnnData(np.zeros((len(x), 0), np.float32))
    b.obsm["X_pca"] = np.asarray(x, np.float32)          # the raw scores: few dimensions, one scale
    sc.pp.neighbors(b, n_neighbors=k, use_rep="X_pca", random_state=seed)
    return b


def leiden(b, resolution: float, seed: int = 0) -> np.ndarray:
    import scanpy as sc

    sc.tl.leiden(b, resolution=resolution, key_added="_leiden", flavor="igraph", n_iterations=2, directed=False,
                 random_state=seed)
    return b.obs["_leiden"].astype(str).to_numpy()


def stability(b, k: int, n: int) -> dict:
    """resolution -> (mean ARI over n random 80 % subsamples, labels of the full graph)."""
    import anndata as ad
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score

    full = {r: leiden(b, r) for r in RESOLUTIONS}
    rng, scores = np.random.default_rng(0), {r: [] for r in RESOLUTIONS}
    for i in range(n):
        idx = np.sort(rng.choice(b.n_obs, int(0.8 * b.n_obs), replace=False))
        sub = ad.AnnData(np.zeros((len(idx), 0), np.float32), obsm={"X_pca": b.obsm["X_pca"][idx]})
        sc.pp.neighbors(sub, n_neighbors=k, use_rep="X_pca", random_state=i)
        for r in RESOLUTIONS:
            scores[r].append(adjusted_rand_score(full[r][idx], leiden(sub, r, i)))
    return {r: (float(np.mean(scores[r])), full[r]) for r in RESOLUTIONS}


def log_odds_z(counts: pd.DataFrame, labels: np.ndarray) -> dict:
    """Monroe et al. 2008: each label's terms against the rest, informative Dirichlet prior, z-scored."""
    prior = counts.sum() / max(counts.values.sum(), 1) * 500
    out = {}
    for s in sorted(set(labels)):
        a, b = counts[labels == s].sum(), counts[labels != s].sum()
        delta = (np.log((a + prior) / (a.sum() + prior.sum() - a - prior))
                 - np.log((b + prior) / (b.sum() + prior.sum() - b - prior)))
        out[s] = (delta / np.sqrt(1 / (a + prior) + 1 / (b + prior))).sort_values(ascending=False)
    return out


def word_use(texts: pd.Series, min_share: float = 0.005) -> pd.DataFrame:
    """objects x words: 1 if the object's description uses the word."""
    sets = texts.fillna("").str.lower().map(lambda t: {w for w in re.findall(r"[a-z]+(?:-[a-z]+)?", t)
                                                       if len(w) > 2 and w not in STOP})
    vocab = pd.Series([w for s in sets for w in s]).value_counts()
    vocab = vocab[vocab >= max(5, min_share * len(sets))].index
    return pd.DataFrame([[w in s for w in vocab] for s in sets], index=texts.index, columns=vocab, dtype=int)


def resolve(crop: str, base: Path) -> Path | None:
    """A crop path as written by describe_objects.py: absolute, or relative to the working folder or to SCORES."""
    for p in (Path(crop), base / crop):
        if str(crop) and p.is_file():
            return p
    return None


def contact_sheet(rows: pd.DataFrame, base: Path, title: str, path: Path, um_per_px: float | None,
                  frame_um: float) -> bool:
    from PIL import Image

    found = [(key, resolve(str(c), base)) for key, c in rows.get("crop", pd.Series(dtype=str)).items()]
    found = [(key, p) for key, p in found if p is not None]
    if not found:
        return False
    fig, axs = plt.subplots(3, 4, figsize=(9, 7))
    side = int(round(frame_um / um_per_px)) if um_per_px else None
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (key, crop) in zip(axs.ravel(), found):
        im = np.asarray(Image.open(crop).convert("L"))
        if side:
            frame = np.zeros((side, side), np.uint8)
            h, w = min(im.shape[0], side), min(im.shape[1], side)
            y0, x0 = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2
            frame[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = im[y0:y0 + h, x0:x0 + w]
            im = frame
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(str(key), fontsize=7)
    if side:
        n = side
        axs.ravel()[-1].plot([n * 0.65, n * 0.65 + 100 / um_per_px], [n * 0.92] * 2, color="white", lw=2)
    fig.suptitle(title + (f" (frame {frame_um:g} um, bar 100 um)" if side else " (each crop at its own scale)"),
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def subtypes(a) -> int:
    import scanpy as sc

    scores, concepts, by_image = load_scores(a.scores)
    meta = pd.read_csv(a.meta)
    for col in ("object", a.group, a.batch):
        if col not in meta:
            sys.exit(f"META has no column {col!r}.")
    meta.index = keyed(meta, by_image)
    meta = meta[meta.index.isin(scores.index)]
    if meta.empty:
        sys.exit("No object of META is in SCORES (keys: object, or image:object when object numbers repeat).")
    print(f"{len(meta)} objects with scores and metadata; {len(concepts)} concepts")
    words = None
    if a.descriptions:
        d = pd.read_csv(a.descriptions, keep_default_na=False)
        if "rep" in d and d["rep"].nunique() > 1:
            d = d[d["rep"] == d["rep"].min()]
        d.index = keyed(d, by_image)
        meta["description"] = d["description"].reindex(meta.index)
        words = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = varying(scores.loc[meta.index, concepts])
    mins = {}
    for m in a.min_subtypes:
        g, _, n = m.rpartition("=")
        mins[g] = int(n)
    grids, tables, labels, mds = [], [], [], []
    for g, o in meta.groupby(a.group, sort=True):
        o = o.copy()
        x = scores.loc[o.index, keys].to_numpy(float)
        lo = mins.get(str(g), mins.get("", 2))
        if len(o) < max(5 * a.k, 50):
            print(f"group {g}: {len(o)} objects, too few to cluster (need {max(5 * a.k, 50)})")
            continue
        disc = (o["half"] == "discovery").to_numpy() if "half" in o else np.ones(len(o), bool)
        stab = stability(graph(x[disc], a.k), a.k, a.subsamples)
        grid = []
        for r, (c1, lab) in stab.items():
            batches = pd.Series(o[a.batch].to_numpy()[disc]).groupby(lab).nunique()
            grid.append({"group": g, "resolution": r, "subtypes": int(batches.size), "C1": c1,
                         "C2": bool((batches >= 2).all()), "C3": lo <= batches.size <= a.max_subtypes})
        grid = pd.DataFrame(grid)
        ok = grid[(grid.C1 >= 0.6) & grid.C2 & grid.C3].sort_values(["C1", "subtypes"], ascending=[False, True])
        grid["chosen"] = False
        if ok.empty:
            print(f"group {g}: no resolution passes C1-C3 (see resolution_grid.csv)")
            grids.append(grid)
            continue
        res = float(ok.iloc[0].resolution)
        grid.loc[grid.resolution == res, "chosen"] = True
        grids.append(grid)
        b = graph(x, a.k)
        sc.tl.umap(b, random_state=0)
        o["subtype"] = [f"{prefix(g)}.{v}" for v in leiden(b, res)]
        o["umap1"], o["umap2"] = b.obsm["X_umap"][:, 0], b.obsm["X_umap"][:, 1]
        prof = scores.loc[o.index, concepts].groupby(o["subtype"]).mean()
        z = log_odds_z(word_use(o["description"]), o["subtype"].to_numpy()) if words else {}
        rng = np.random.default_rng(0)
        for s, oo in o.groupby("subtype"):
            others = prof.drop(index=s).mean() if len(prof) > 1 else prof.loc[s] * 0
            diff = (prof.loc[s] - others).sort_values(key=np.abs, ascending=False).head(3)
            row = {"subtype": s, "group": g, "resolution": res, "objects": len(oo), "share": round(len(oo) / len(o), 4),
                   "batches": oo[a.batch].nunique(),
                   "largest_one_batch_share": round(float(oo[a.batch].value_counts(normalize=True).iloc[0]), 3),
                   "sets_apart": "; ".join(f"{c} {v:+.2f}" for c, v in diff.items()),
                   **{f"concept:{c}": round(v, 3) for c, v in prof.loc[s].items()},
                   **{f"median_{m}": oo[m].median() for m in a.measure if m in oo}}
            if s in z:
                row["marker_words"] = ", ".join(f"{w} ({v:.1f})" for w, v in z[s].head(8).items())
            tables.append(row)
            pick = rng.choice(oo.index.to_numpy(), min(12, len(oo)), replace=False)
            drew = contact_sheet(scores.loc[pick], Path(a.scores).parent, f"{s}: {len(oo)} objects, 12 at random",
                                 out / f"sheet_{s}.png", a.um_per_px, a.frame_um)
            md = [f"## {s}: {len(oo)} objects ({len(oo) / len(o):.0%} of group {g}), in {row['batches']} batches", "",
                  "Mean concept scores (0-3): " + ", ".join(f"{c} {v:.2f}" for c, v in prof.loc[s].items()), "",
                  f"Sets it apart from the other subtypes of group {g}: {row['sets_apart']}"]
            if row.get("marker_words"):
                md += ["", f"Marker words (log-odds z): {row['marker_words']}"]
            if a.measure:
                md += ["", "Median measurements: " + ", ".join(f"{m} {oo[m].median():.3g}" for m in a.measure if m in oo)]
            if words:
                md += ["", "Random descriptions:", *[f"- {t}" for t in oo.loc[rng.choice(oo.index.to_numpy(),
                                                                                    min(10, len(oo)), replace=False),
                                                                         "description"] if t]]
            md += ["", f"Images: {out / f'sheet_{s}.png'}" if drew else "Images: none (no crop files found)", ""]
            mds += md
        labels.append(o)
        print(f"group {g}: resolution {res} -> {o.subtype.nunique()} subtypes "
              f"({', '.join(f'{s} {n}' for s, n in o.subtype.value_counts().sort_index().items())})")
    pd.concat(grids).round({"C1": 4}).to_csv(out / "resolution_grid.csv", index=False)
    if not labels:
        print("No group was clustered.")
        return 1
    lab = pd.concat(labels)
    cols = ["object", *(["image"] if "image" in lab else []), a.group, a.batch, *(["half"] if "half" in lab else []),
            "subtype", "umap1", "umap2", *[m for m in a.measure if m in lab]]
    lab[cols].rename(columns={a.group: "group", a.batch: "batch"}).to_csv(out / "labels.csv", index_label="key")
    pd.DataFrame(tables).to_csv(out / "subtypes.csv", index=False)
    sh = lab.groupby([a.group, a.batch, "subtype"]).size().unstack(fill_value=0)
    sh.div(sh.sum(axis=1), axis=0).round(4).assign(objects=sh.sum(axis=1)).to_csv(out / "shares_by_batch.csv")
    (out / "subtypes.md").write_text("# Subtypes, from the concept scores\n\n" + "\n".join(mds), encoding="utf-8")
    groups = list(lab[a.group].unique())
    fig, axs = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.6), squeeze=False)
    for ax, g in zip(axs[0], groups):
        m = lab[lab[a.group] == g]
        for s in sorted(m.subtype.unique()):
            k = m.subtype == s
            ax.scatter(m.umap1[k], m.umap2[k], s=3, label=f"{s} (n = {k.sum()})")
        ax.legend(fontsize=7, markerscale=3, frameon=False)
        ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2", title=f"group {g}")
    fig.tight_layout()
    fig.savefig(out / "umap.png", dpi=150)
    plt.close(fig)
    print(f"-> {out}: labels.csv, subtypes.csv, subtypes.md, resolution_grid.csv, shares_by_batch.csv, sheets, umap.png")
    print("Next: have three subtype-namer subagents name the subtypes of the step independently, then combine their "
          "tables with `names r1.csv r2.csv r3.csv --outcomes <the protocol's outcomes for the step>`. A group with "
          "fewer subtypes than the outcomes its protocol names needs --min-subtypes GROUP=<number of outcomes>.")
    return 0


# --- linking two groups ----------------------------------------------------------------------------------------------

def stream_field(xy: np.ndarray, pairs: list, ids, gx, gy, h):
    """Gaussian-kernel average of the displacement of the transport pairs of the given batches on the grid; grid
    points with < 8 % of the peak weight left empty. Returns u, v and the weight / its maximum."""
    pts = np.concatenate([pairs[i][0] for i in ids])
    vel = np.concatenate([pairs[i][1] for i in ids])
    g = np.c_[gx.ravel(), gy.ravel()]
    w = np.exp(-((g[:, None, :] - pts[None, :, :]) ** 2).sum(-1) / (2 * h ** 2))
    sw = w.sum(axis=1)
    u = (w @ vel) / np.maximum(sw, 1e-12)[:, None]
    u[sw < 0.08 * sw.max()] = np.nan
    return u[:, 0].reshape(gx.shape), u[:, 1].reshape(gx.shape), (sw / sw.max()).reshape(gx.shape)


def draw_flows(flows: pd.DataFrame, src: list, tgt: list, colors: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    top, span, gap, xl, xr, bw = 1.0, 0.9, 0.02, 0.0, 1.0, 0.04
    scale = span - gap * (max(len(src), len(tgt)) - 1)

    def place(names, shares):
        y, out = top, {}
        for s in names:
            out[s] = (y - shares[s] * scale, y)
            y -= shares[s] * scale + gap
        return out
    ssh = flows.groupby("source")["flow"].sum()
    tsh = flows.groupby("target")["flow"].sum()
    L, R = place(src, ssh), place(tgt, tsh)
    lc, rc = {s: L[s][1] for s in src}, {t: R[t][1] for t in tgt}
    t = np.linspace(0, 1, 60)
    sm = 3 * t ** 2 - 2 * t ** 3
    xs = xl + bw + (xr - xl - bw) * t
    for s in src:
        for tt in tgt:
            v = float(flows[(flows.source == s) & (flows.target == tt)]["flow"].sum()) * scale
            if v > 0:
                ya, yz = lc[s], rc[tt]
                ax.fill_between(xs, ya + (yz - ya) * sm, ya - v + (yz - ya) * sm, color=colors[tt], alpha=0.45, lw=0)
                lc[s] -= v
                rc[tt] -= v
    for names, pos, x, ha, dx in ((src, L, xl, "right", -0.02), (tgt, R, xr, "left", bw + 0.02)):
        for s in names:
            y0, y1 = pos[s]
            ax.add_patch(plt.Rectangle((x, y0), bw, y1 - y0, color=colors[s]))
            ax.text(x + dx, (y0 + y1) / 2, s, ha=ha, va="center", fontsize=9)
    ax.set_xlim(-0.25, 1.3)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def link(a) -> int:
    import ot
    import scanpy as sc
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors

    scores, concepts, _ = load_scores(a.scores)
    lab = pd.read_csv(a.labels, index_col="key", keep_default_na=False)
    lab["group"] = lab["group"].astype(str)
    src_g, tgt_g = str(a.source), str(a.target)
    lab = lab[lab.group.isin([src_g, tgt_g]) & lab.index.isin(scores.index)]
    if lab.group.nunique() < 2:
        sys.exit(f"labels.csv needs objects of both groups {src_g} and {tgt_g}.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = varying(scores.loc[lab.index, concepts])
    X = scores.loc[lab.index, keys].astype(float)
    b = graph(X.to_numpy(), a.k)
    sc.tl.umap(b, min_dist=a.min_dist, random_state=0)
    lab["umap1"], lab["umap2"] = b.obsm["X_umap"][:, 0], b.obsm["X_umap"][:, 1]
    lab[["object", "group", "batch", "subtype", "umap1", "umap2"]].to_csv(out / "joint_umap.csv")
    is_src = (lab.group == src_g).to_numpy()
    src, tgt = sorted(lab.subtype[is_src].unique()), sorted(lab.subtype[~is_src].unique())
    # fates: exact optimal transport in the raw concept space, within each batch
    n = lab.groupby(["batch", "group"]).size().unstack(fill_value=0)
    used = n.index[(n.get(src_g, 0) >= a.min_objects) & (n.get(tgt_g, 0) >= a.min_objects)]
    if not len(used):
        sys.exit(f"No batch has >= {a.min_objects} objects in both groups.")
    M = pd.DataFrame(0.0, index=src, columns=tgt)
    for bid in used:
        o = lab[lab.batch == bid]
        s_, t_ = o[o.group == src_g], o[o.group == tgt_g]
        P = ot.emd(np.full(len(s_), 1 / len(s_)), np.full(len(t_), 1 / len(t_)),
                   ot.dist(X.loc[s_.index].to_numpy(), X.loc[t_.index].to_numpy()))
        M += pd.DataFrame(P, index=s_.subtype.to_numpy(), columns=t_.subtype.to_numpy()).T.groupby(level=0).sum() \
            .T.groupby(level=0).sum().reindex(index=src, columns=tgt, fill_value=0)
    fate = M.div(M.sum(axis=1), axis=0)
    fate.loc["all source objects"] = M.sum() / M.values.sum()
    fate.round(4).to_csv(out / "fate_matrix.csv", index_label="source")
    flows = M.stack().reset_index()
    flows.columns = ["source", "target", "mass"]
    flows["flow"] = flows["mass"] / len(used)
    flows["P(target | source)"] = flows.apply(lambda r: fate.loc[r.source, r.target], axis=1)
    flows["share of the target subtype"] = flows["flow"] / flows.groupby("target")["flow"].transform("sum")
    flows.drop(columns="mass").round(4).to_csv(out / "flows.csv", index=False)
    cmap_s, cmap_t = plt.get_cmap("Blues"), plt.get_cmap("tab10")
    colors = {s: cmap_s(0.85 - 0.55 * i / max(len(src) - 1, 1)) for i, s in enumerate(src)}
    colors.update({t: cmap_t([2, 1, 3, 4, 5, 6, 7, 8, 9][i % 9]) for i, t in enumerate(tgt)})   # no blue: the source's
    draw_flows(flows, src, tgt, colors, out / "flows.png",
               f"{src_g} -> {tgt_g}: optimal transport within {len(used)} batches")
    # neighbourhoods in the raw concept space
    x = X.to_numpy() + np.random.default_rng(0).uniform(-1e-6, 1e-6, X.shape)
    _, idx = NearestNeighbors(n_neighbors=31).fit(x).kneighbors(x)
    frac = pd.Series(is_src[idx[:, 1:]].mean(axis=1), index=lab.index)
    vec = X.round().astype(int).astype(str).agg("".join, axis=1)
    seen = set(vec[is_src])
    prof = X.groupby(lab.subtype).mean()
    t = lab[~is_src]
    nb = pd.DataFrame({"objects": t.subtype.value_counts(),
                       f"share of {src_g} objects among 30 nearest neighbours": frac[~is_src].groupby(t.subtype).mean(),
                       f"share whose score vector occurs in {src_g}": vec[~is_src].isin(seen).groupby(t.subtype).mean()})
    for s in src:
        nb[f"profile distance to {s}"] = [float(np.linalg.norm(prof.loc[g] - prof.loc[s])) for g in nb.index]
    nb.loc["(random mixing)", f"share of {src_g} objects among 30 nearest neighbours"] = is_src.mean()
    nb.round(3).to_csv(out / "neighbours.csv", index_label="target subtype")
    # streams on the UMAP: transport in the UMAP, per batch, kernel-averaged
    xy = lab[["umap1", "umap2"]].to_numpy(np.float64)       # float32 grids fail streamplot's spacing check
    lo_, hi_ = xy.min(axis=0), xy.max(axis=0)
    pad = 0.04 * (hi_ - lo_)
    gx, gy = np.meshgrid(np.linspace(lo_[0] - pad[0], hi_[0] + pad[0], 60), np.linspace(lo_[1] - pad[1], hi_[1] + pad[1], 60))
    h = 0.04 * (hi_ - lo_).max()
    pairs, rows = {}, []
    for bid in used:
        o = lab[lab.batch == bid]
        p_ = o.loc[o.group == src_g, ["umap1", "umap2"]].to_numpy(np.float64)
        q_ = o.loc[o.group == tgt_g, ["umap1", "umap2"]].to_numpy(np.float64)
        P = ot.emd(np.full(len(p_), 1 / len(p_)), np.full(len(q_), 1 / len(q_)), ot.dist(p_, q_))
        v = (P @ q_) / P.sum(axis=1, keepdims=True) - p_
        pairs[bid] = (np.concatenate([p_ + f * v for f in (0, 0.2, 0.4, 0.6, 0.8)]), np.tile(v, (5, 1)))
        row = {"batch": bid, "source_x": p_[:, 0].mean(), "source_y": p_[:, 1].mean(), "target_x": q_[:, 0].mean(),
               "target_y": q_[:, 1].mean(), "n_source": len(p_), "n_target": len(q_)}
        if a.favourable:
            row["favourable_share"] = float((o.loc[o.group == tgt_g, "subtype"] == a.favourable).mean())
        rows.append(row)
    paths = pd.DataFrame(rows).set_index("batch")
    panels = [("every batch", list(used), "0.15", None)]
    if a.favourable:
        q = paths.favourable_share.quantile([a.fraction, 1 - a.fraction])
        top = list(paths.index[paths.favourable_share >= q.iloc[1]])
        bottom = list(paths.index[paths.favourable_share <= q.iloc[0]])
        paths["set"] = np.where(paths.index.isin(top), "top", np.where(paths.index.isin(bottom), "bottom", "middle"))
        panels.append((f"top {len(top)} (green) and bottom {len(bottom)} (red) batches by {a.favourable} share",
                       None, None, [(top, "#2e8b3a"), (bottom, "#c0392b")]))
    paths.round(4).to_csv(out / "batch_paths.csv")
    # one row per batch, ready for the prediction step (code-friendly column names)
    o = lab.loc[lab.batch.isin(used)]
    tab = pd.DataFrame(index=pd.Index(used, name="batch"))
    if "half" in o:
        tab["half"] = o.groupby("batch")["half"].first()
    for g_, tag in ((src_g, "source"), (tgt_g, "target")):
        oo = o[o.group == g_]
        tab[f"n_{tag}"] = oo.groupby("batch").size()
        sh = oo.groupby("batch").subtype.value_counts(normalize=True).unstack(fill_value=0)
        for s_ in sh.columns:
            tab[f"{tag}_share_{re.sub(r'\W', '_', s_)}"] = sh[s_]
        if tag == "source":
            for c in keys:
                tab[f"source_mean_{c}"] = X.loc[oo.index, c].groupby(oo.batch).mean()
    if a.favourable:
        tab["favourable_share"] = paths["favourable_share"]
    tab.fillna(0).round(4).to_csv(out / "batches.csv")
    fig, axs = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.2), squeeze=False)
    order = np.random.default_rng(0).permutation(len(lab))
    for ax, (title, ids, col, sets) in zip(axs[0], panels):
        for s in src + tgt:
            m = (lab.subtype == s).to_numpy()[order]
            ax.scatter(xy[order][m, 0], xy[order][m, 1], s=3, color=colors[s], alpha=0.5 if sets is None else 0.25,
                       lw=0, label=s, rasterized=True)
        if sets is None:
            u, v, _ = stream_field(xy, pairs, ids, gx, gy, h)
            ax.streamplot(gx, gy, u, v, density=1.0, color=col, linewidth=0.8, arrowsize=0.8, minlength=0.2)
            ax.legend(markerscale=4, frameon=False, fontsize=7, ncol=2, loc="best")
        else:
            for ids_, c in sets:
                u, v, w = stream_field(xy, pairs, ids_, gx, gy, h)
                seeds = lab[(lab.group == src_g) & lab.batch.isin(ids_)][["umap1", "umap2"]].to_numpy(np.float64)
                seeds = KMeans(min(14, len(seeds)), n_init=10, random_state=0).fit(seeds).cluster_centers_
                ax.streamplot(gx, gy, u, v, density=3, color=c, linewidth=0.35 + 1.3 * w, start_points=seeds,
                              integration_direction="forward", arrowsize=0.8, minlength=0.2)
        ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2", title=f"{src_g} -> {tgt_g}, {title}")
    fig.tight_layout()
    fig.savefig(out / "streams.png", dpi=150)
    plt.close(fig)
    pd.set_option("display.width", 200)
    print(f"{int(is_src.sum())} {src_g} and {int((~is_src).sum())} {tgt_g} objects; {len(keys)} concepts; "
          f"{len(used)} batches with >= {a.min_objects} objects in both")
    print("P(target | source):\n" + fate.round(2).to_string())
    print(nb.round(2).to_string())
    print(f"-> {out}: joint_umap.csv, fate_matrix.csv, flows.csv, flows.png, neighbours.csv, batch_paths.csv, "
          "batches.csv (one row per batch: source shares and concept means, target shares), streams.png")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vocabulary", help="check a vocabulary table")
    v.add_argument("vocabulary")
    v.add_argument("--forbid", nargs="*", default=[], help="words the vision model must not see")
    v.add_argument("--min", type=int, default=6)
    v.add_argument("--max", type=int, default=12)
    nm = sub.add_parser("names", help="check the naming of the subtypes")
    nm.add_argument("named", nargs="+", help="one naming table, or several independent ones to combine")
    nm.add_argument("--subtypes", required=True)
    nm.add_argument("--outcomes", nargs="+", required=True, help="the protocol's outcomes for the step, in its words")
    nm.add_argument("--out", help="with several namings: the combined table (default subtypes_named.csv beside them)")
    s = sub.add_parser("subtypes", help="subtypes per group")
    s.add_argument("scores")
    s.add_argument("--meta", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--group", default="stage")
    s.add_argument("--batch", default="batch_id")
    s.add_argument("--k", type=int, default=30)
    s.add_argument("--min-subtypes", nargs="+", required=True,
                   help="GROUP=N for each group (or N for all): N = the number of outcomes, good and poor, the protocol "
                        "names for that step (2 when it names none)")
    s.add_argument("--max-subtypes", type=int, default=6)
    s.add_argument("--measure", nargs="*", default=[], help="columns of META to summarise (median per subtype)")
    s.add_argument("--descriptions", help="descriptions.csv of describe_objects.py: marker words per subtype")
    s.add_argument("--um-per-px", type=float, help="scale of the crops, for contact sheets at one scale")
    s.add_argument("--frame-um", type=float, default=500)
    s.add_argument("--subsamples", type=int, default=20)
    k = sub.add_parser("link", help="link a source group to a target group")
    k.add_argument("scores")
    k.add_argument("--labels", required=True)
    k.add_argument("--source", required=True)
    k.add_argument("--target", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--favourable", help="the target subtype that is the expected outcome")
    k.add_argument("--fraction", type=float, default=0.25)
    k.add_argument("--k", type=int, default=30)
    k.add_argument("--min-dist", type=float, default=0.5)
    k.add_argument("--min-objects", type=int, default=5)
    a = p.parse_args()
    return {"vocabulary": vocabulary, "names": names, "subtypes": subtypes, "link": link}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
