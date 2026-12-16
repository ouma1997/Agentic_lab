"""Skills: valid Agent Skills front matter, tools that exist, and scripts that run."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from skimage import draw, io

import labtools

SKILLS = Path(__file__).resolve().parents[1] / "skills"
SKILL_FILES = sorted(SKILLS.glob("*/*/SKILL.md"))


def _front_matter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), path
    return yaml.safe_load(text.split("---", 2)[1])


def _run(script: str, *args, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SKILLS / "topics" / script), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd, timeout=300)


# --- the catalog -----------------------------------------------------------------------------------

def test_skills_are_split_into_topics_and_projects():
    groups = {p.parent.parent.name for p in SKILL_FILES}
    assert groups == {"topics", "projects"}
    assert len(SKILL_FILES) >= 12


@pytest.mark.parametrize("path", SKILL_FILES, ids=lambda p: p.parent.name)
def test_front_matter_follows_the_agent_skills_format(path):
    meta = _front_matter(path)
    assert meta["name"] == path.parent.name
    assert re.fullmatch(r"[a-z0-9-]{1,64}", meta["name"])
    assert 40 <= len(meta["description"]) <= 1024
    assert "Use " in meta["description"], "descriptions say when to use the skill"
    include = (meta.get("metadata") or {}).get("include_tools", "")
    assert isinstance(include, str), "include_tools is a space-separated string"


def test_skill_tools_exist_and_every_skill_tool_is_used():
    available = {f.__name__ for f in labtools.SKILL_TOOLS}
    used = set()
    for path in SKILL_FILES:
        names = ((_front_matter(path).get("metadata") or {}).get("include_tools") or "").split()
        assert set(names) <= available, (path, set(names) - available)
        used |= set(names)
    assert used == available


def test_scripts_named_in_skills_exist():
    for path in SKILL_FILES:
        for script in re.findall(r"([a-z-]+/scripts/[a-z_]+\.py)", path.read_text()):
            assert (path.parent.parent / script).is_file(), (path, script)


def test_projects_point_at_protocols_that_exist():
    protocols = Path(__file__).resolve().parents[1] / "protocols"
    for path in (SKILLS / "projects").glob("*/SKILL.md"):
        for name in re.findall(r"protocols/([\w.-]+\.md)", path.read_text()):
            assert (protocols / name).is_file(), (path, name)


# --- scripts ---------------------------------------------------------------------------------------

def test_gantt_draws_and_switches_long_schedules_to_days(tmp_path):
    plan = {"title": "t", "time_unit": "hour", "tasks": [
        {"name": "coat", "phase": "A", "start": 0, "duration": 1, "hands_on": False},
        {"name": "feed", "phase": "B", "start": 96, "duration": 0.25, "hands_on": True}]}
    (tmp_path / "s.json").write_text(json.dumps(plan))
    done = _run("protocol-scheduling/scripts/gantt.py", tmp_path / "s.json")
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "s.png").stat().st_size > 1000
    assert "span 4.0 days" in done.stdout and "hands-on 0.2 h" in done.stdout


def test_gantt_rejects_a_bad_schedule(tmp_path):
    (tmp_path / "bad.json").write_text(json.dumps({"time_unit": "week", "tasks": [{"name": "x"}]}))
    done = _run("protocol-scheduling/scripts/gantt.py", tmp_path / "bad.json")
    assert done.returncode != 0 and "time_unit" in done.stderr and "tasks[0].phase" in done.stderr


def test_budget_totals_packs_times_price(tmp_path):
    budget = {"title": "b", "currency": "USD", "items": [
        {"name": "Matrigel", "category": "reagent", "priority": "essential", "packs": 2,
         "price_low": 400, "price_high": 500, "source": "https://x"},
        {"name": "Tips", "category": "consumable", "priority": "important", "packs": 1,
         "price_low": 50, "price_high": 80, "source": "estimate"}]}
    (tmp_path / "b.json").write_text(json.dumps(budget))
    done = _run("experiment-budgeting/scripts/budget.py", tmp_path / "b.json")
    assert done.returncode == 0, done.stderr
    assert "Total 850-1,080 USD" in done.stdout and "Estimated prices: 1" in done.stdout
    assert "**Total: 850-1,080 USD**" in (tmp_path / "b.md").read_text()
    assert (tmp_path / "b.png").exists()


def test_summarize_table_profiles_a_csv(tmp_path):
    (tmp_path / "t.csv").write_text("group,insulin\nlow,1.0\nhigh,3.5\nhigh,3.1\n")
    done = _run("data-analysis/scripts/summarize_table.py", tmp_path / "t.csv")
    assert done.returncode == 0 and "3 rows x 2 columns" in done.stdout and "insulin" in done.stdout


@pytest.fixture
def segmentation(tmp_path):
    """A 16-bit image with round, elongated and folded objects, one cut by the edge."""
    rng = np.random.default_rng(0)
    image = rng.integers(800, 1200, (400, 600)).astype(np.uint16)
    masks = np.zeros(image.shape, np.int32)
    label = 0
    for i in range(12):
        label += 1
        cy, cx = 60 + (i // 4) * 110, 70 + (i % 4) * 140
        if i % 3 == 0:
            rr, cc = draw.disk((cy, cx), 30, shape=image.shape)
        elif i % 3 == 1:
            rr, cc = draw.ellipse(cy, cx, 18, 45, shape=image.shape)
        else:   # folded: a ring-like outline
            rr, cc = draw.disk((cy, cx), 35, shape=image.shape)
            hole = np.zeros(image.shape, bool)
            hole[draw.ellipse(cy, cx + 15, 22, 12, shape=image.shape)] = True
            keep = ~hole[rr, cc]
            rr, cc = rr[keep], cc[keep]
        masks[rr, cc] = label
        image[rr, cc] = 9000
    rr, cc = draw.disk((390, 300), 25, shape=image.shape)          # cut by the bottom edge
    masks[rr, cc] = label + 1
    io.imsave(tmp_path / "img.tif", image, check_contrast=False)
    io.imsave(tmp_path / "img_masks.tif", masks.astype(np.uint16), check_contrast=False)
    (tmp_path / "segmentation.json").write_text(json.dumps({"images": [
        {"image": str(tmp_path / "img.tif"), "masks": str(tmp_path / "img_masks.tif"), "objects": label + 1}]}))
    return tmp_path


def test_measure_reports_shape_and_surface_to_volume(segmentation):
    done = _run("organoid-morphometrics/scripts/measure.py", segmentation, "--um-per-px", 2.0)
    assert done.returncode == 0, done.stderr
    import pandas as pd
    table = pd.read_csv(segmentation / "morphometrics.csv")
    assert len(table) == 13 and table["touches_border"].sum() == 1
    whole = table[~table["touches_border"]]
    disks = whole[(whole["object"] - 1) % 3 == 0]
    folded = whole[(whole["object"] - 1) % 3 == 2]
    assert disks["eq_diameter"].between(115, 125).all()                    # 2 x 60 px at 2 um/px
    assert disks["sv_ratio"].between(0.9, 1.25).all()
    assert (folded["sv_ratio"] > disks["sv_ratio"].max()).all()
    assert (folded["solidity"] < disks["solidity"].min()).all()
    assert "1 cut by the image edge" in done.stdout


def test_intensity_features_find_the_dark_core_the_soft_edge_and_the_texture(monkeypatch):
    """Three disks on a bright background: 1 has a darker core, 2 a blurred (soft) edge, 3 a speckled inside."""
    monkeypatch.syspath_prepend(str(SKILLS / "topics" / "organoid-morphometrics" / "scripts"))
    from measure import intensity_features
    from skimage import filters

    yy, xx = np.mgrid[:200, :420]
    masks, gray = np.zeros((200, 420), np.int32), np.full((200, 420), 200.0)
    radius = [np.hypot(yy - 100, xx - cx) for cx in (70, 210, 350)]
    for label, r in enumerate(radius, 1):
        masks[r <= 40] = label
    gray[radius[0] <= 40] = 80 + 60 * radius[0][radius[0] <= 40] / 40
    soft = np.where(radius[1] <= 40, 120.0, 200.0)
    gray[radius[1] <= 60] = filters.gaussian(soft, 3)[radius[1] <= 60]
    gray[radius[2] <= 40] = 120 + np.random.default_rng(0).normal(0, 25, (radius[2] <= 40).sum())
    f = intensity_features(gray, masks).set_index("object")
    assert f.loc[1, "core_rim_ratio"] < 0.85 and 0.95 < f.loc[3, "core_rim_ratio"] < 1.05
    assert f.loc[2, "edge_sharpness"] < 0.7 * f.loc[1, "edge_sharpness"]
    assert f.loc[3, "texture"] > 3 * max(f.loc[1, "texture"], f.loc[2, "texture"])


def test_objects_are_scored_on_a_vocabulary_of_concepts(segmentation, monkeypatch, tmp_path):
    """--concepts: the vocabulary's table is read, every concept is in the one prompt, every object gets a 0-3 score
    on every concept (a stand-in reads elongation off the enlarged view)."""
    import base64
    import io as bytes_io

    import pandas as pd
    from PIL import Image

    assert _run("organoid-morphometrics/scripts/measure.py", segmentation).returncode == 0
    monkeypatch.syspath_prepend(str(SKILLS / "topics" / "organoid-morphometrics" / "scripts"))
    import describe_objects

    vocabulary = tmp_path / "SKILL.md"
    vocabulary.write_text("# Project\n\n## Morphology vocabulary\n\n"
                          "| aspect | concept | definition | 0 | 3 | checked by | references (PMIDs) |\n"
                          "|---|---|---|---|---|---|---|\n"
                          "| shape | Round shape | outline close to a circle | angular | a circle | circularity | 1 |\n"
                          "| shape | Elongation | one axis longer | as wide as long | twice as long | aspect_ratio | 2 |\n")
    prompts = []

    def stand_in(spec, schema):
        assert set(schema.model_fields) == {"round_shape", "elongation", "intact"}

        def ask(messages, seed):
            text, _, zoom = messages[0]["content"]
            prompts.append(text["text"])
            h, w = np.asarray(Image.open(bytes_io.BytesIO(base64.b64decode(zoom["image_url"]["url"].split(",")[1])))).shape[:2]
            long = w > 1.5 * h
            return schema(round_shape=0 if long else 3, elongation=3 if long else 0, intact=True)
        return ask
    monkeypatch.setattr(describe_objects, "vision_model", stand_in)
    out = tmp_path / "scores"
    monkeypatch.setattr(sys, "argv", ["describe_objects.py", str(segmentation), "--out", str(out),
                                      "--context", "test clusters", "--concepts", str(vocabulary)])
    describe_objects.main()
    scores = pd.read_csv(out / "concept_scores.csv")
    assert len(scores) == 12 and {"round_shape", "elongation"} <= set(scores.columns)
    assert set(scores["elongation"]) == {0, 3} and (scores["round_shape"] + scores["elongation"] == 3).all()
    assert len(set(prompts)) == 1 and "round_shape: outline close to a circle" in prompts[0]


def test_labels_made_by_hand_are_recorded_and_small_objects_left_out(segmentation):
    out = segmentation / "seg"
    done = _run("organoid-morphometrics/scripts/segment.py", segmentation / "img.tif", "--out", out,
                "--um-per-px", 2.0, "--masks", segmentation / "img_masks.tif")
    assert done.returncode == 0, done.stderr
    entry = json.loads((out / "segmentation.json").read_text())["images"][-1]
    assert entry["settings"]["masks"].endswith("img_masks.tif") and (entry["objects"], entry["whole"]) == (13, 12)
    assert "labels from img_masks.tif" in done.stdout and (out / "img_overlay_1.png").is_file()
    done = _run("organoid-morphometrics/scripts/measure.py", out, "--min-diameter", 117)
    assert done.returncode == 0, done.stderr
    import pandas as pd
    table = pd.read_csv(out / "morphometrics.csv")
    assert set(table.loc[table["small"] & ~table["touches_border"], "object"]) == {2, 5, 8, 11}   # ellipses, 114 um
    assert table["whole"].sum() == 8


def test_every_attempt_keeps_its_labels_and_an_earlier_one_can_be_chosen(segmentation):
    out = segmentation / "seg"
    first = io.imread(segmentation / "img_masks.tif")
    fewer = np.where(first == 1, 0, first).astype(np.uint16)               # attempt 2 misses object 1
    io.imsave(segmentation / "fewer.tif", fewer, check_contrast=False)
    for labels in ("img_masks.tif", "fewer.tif"):
        done = _run("organoid-morphometrics/scripts/segment.py", segmentation / "img.tif", "--out", out,
                    "--um-per-px", 2.0, "--masks", segmentation / labels)
        assert done.returncode == 0, done.stderr
    assert (io.imread(out / "img_masks_1.tif") == first).all() and (io.imread(out / "img_masks_2.tif") == fewer).all()
    assert (io.imread(out / "img_masks.tif") == fewer).all()               # the newest attempt is the result
    done = _run("organoid-morphometrics/scripts/segment.py", segmentation / "img.tif", "--out", out, "--choose", 1)
    assert done.returncode == 0, done.stderr
    assert "attempt 1 of 2" in done.stdout and "13 objects" in done.stdout
    record = json.loads((out / "segmentation.json").read_text())
    assert record["images"][-1]["attempt"] == 1 and record["images"][-1]["masks"].endswith("img_masks_1.tif")
    assert record["choices"] == [{"source": str((segmentation / "img.tif").resolve()), "attempt": 1,
                                  "after_attempts": 2}]
    assert len(record["attempts"]) == 2 and (io.imread(out / "img_masks.tif") == first).all()
    assert _run("organoid-morphometrics/scripts/measure.py", out).returncode == 0
    import pandas as pd
    assert len(pd.read_csv(out / "morphometrics.csv")) == 13                # measured on the chosen attempt
    done = _run("organoid-morphometrics/scripts/segment.py", segmentation / "img.tif", "--out", out, "--choose", 3)
    assert done.returncode != 0 and "no attempt 3" in done.stderr + done.stdout


def test_drawn_scale_bars_are_found_in_black_or_white_but_bright_tissue_is_not(monkeypatch):
    monkeypatch.syspath_prepend(str(SKILLS / "topics" / "organoid-morphometrics" / "scripts"))
    from segment import drawn_marks

    image = np.full((400, 600, 3), 40, np.uint8)
    image[380:384, 450:560] = 255                       # a white scale bar
    image[362:374, 480:500] = 255                       # its label, just above
    image[draw.disk((150, 150), 40)] = 255              # over-exposed tissue: pure white too
    image[20:24, 20:120] = 0                            # a black bar
    marks = drawn_marks(image)
    assert marks[382, 500] and marks[368, 490] and marks[22, 60]
    assert not marks[150, 150]


def test_crops_and_embedding_map_the_subpopulations(segmentation):
    assert _run("organoid-morphometrics/scripts/measure.py", segmentation).returncode == 0
    done = _run("organoid-morphometrics/scripts/embed_umap.py", segmentation / "morphometrics.csv",
                "--clusters", "3")
    assert done.returncode == 0, done.stderr
    import pandas as pd
    embedding = pd.read_csv(segmentation / "embedding.csv")
    assert embedding["cluster"].nunique() == 3 and len(embedding) == 12
    sheets = _run("organoid-morphometrics/scripts/crops.py", segmentation, "--table",
                  segmentation / "embedding.csv", "--group-by", "cluster", "--sort-by", "sv_ratio")
    assert sheets.returncode == 0, sheets.stderr
    assert len(list((segmentation / "contact_sheets").glob("cluster_*.png"))) == 3


def test_objects_are_described_then_embedded_with_their_descriptions(segmentation, monkeypatch):
    """describe_objects.py with a stand-in vision model, then embed_joint.py with an untrained
    open_clip model on the CPU (no network). The live tests use the real models."""
    pytest.importorskip("open_clip")
    pytest.importorskip("anndata")
    import pandas as pd

    assert _run("organoid-morphometrics/scripts/measure.py", segmentation).returncode == 0
    monkeypatch.syspath_prepend(str(SKILLS / "topics" / "organoid-morphometrics" / "scripts"))
    import describe_objects

    import base64
    import io as bytes_io

    from PIL import Image

    prompts = set()

    def ask(messages, seed):
        """Sees only the text and the two views; elongated or folded is read off the enlarged view. The
        folded objects always name a group, so they are asked three times and flagged."""
        text, fixed, zoom = messages[0]["content"]
        prompts.add(text["text"])
        views = [np.asarray(Image.open(bytes_io.BytesIO(base64.b64decode(v["image_url"]["url"].split(",")[1]))))
                 for v in (fixed, zoom)]
        assert views[0].shape[:2] == (describe_objects.VIEW_PX,) * 2
        h, w = views[1].shape[:2]
        words = ("Folded, lobed cluster, typical of day 3." if (views[1].max(axis=-1) == 0).mean() > 0.37 else
                 "Elongated cluster." if w > 1.5 * h else "Compact round cluster.")
        return describe_objects.Note(description=words, keywords=["cluster"], intact=True)
    monkeypatch.setattr(describe_objects, "vision_model", lambda spec, schema=None: ask)
    argv = ["describe_objects.py", str(segmentation), "--context", "test clusters", "--forbid", "stage", "day"]
    monkeypatch.setattr(sys, "argv", argv)
    describe_objects.main()
    notes = pd.read_csv(segmentation / "descriptions.csv")
    assert len(notes) == 12 and notes["crop"].map(lambda p: Path(p).is_file()).all()     # the edge object is skipped
    assert len(prompts) == 1 and "solidity" not in prompts.pop()                         # one text, no measurements
    assert (notes["prompt_sha256"].nunique() == 1) and (segmentation / "prompt.txt").is_file()
    assert notes["flagged"].sum() == 4 and set(notes.loc[notes["flagged"], "tries"]) == {3}
    assert set(notes.loc[~notes["flagged"], "tries"]) == {1}
    describe_objects.main()                                                              # a rerun skips what is done
    assert len(pd.read_csv(segmentation / "descriptions.csv")) == 12

    done = _run("organoid-morphometrics/scripts/embed_joint.py", segmentation, "--model", "ViT-B-32/none",
                "--device", "cpu", "--clusters", "2")
    assert done.returncode == 0, done.stderr
    import anndata

    adata = anndata.read_h5ad(segmentation / "objects.h5ad")
    assert adata.shape == (8, 1536) and {"X_pca", "X_umap"} <= set(adata.obsm)      # flagged left out
    assert adata.obsm["X_image"].shape == (8, 1024) and adata.obsm["X_text"].shape == (8, 512)   # two views + text
    assert set(adata.obs["description"]) == {"Elongated cluster.", "Compact round cluster."}

    out = segmentation / "from_cutouts"                     # a folder of cut-out objects, at a stated scale
    argv = ["describe_objects.py", str(segmentation / "objects"), "--out", str(out), "--um-per-px", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    describe_objects.main()
    assert "µm wide" in (out / "prompt.txt").read_text()
    done = _run("organoid-morphometrics/scripts/embed_joint.py", out, "--model", "ViT-B-32/none", "--device", "cpu",
                "--um-per-px", 2, "--clusters", "2")
    assert done.returncode == 0, done.stderr
    assert anndata.read_h5ad(out / "objects.h5ad").shape == (12, 1536)               # no --forbid: none flagged
    assert (segmentation / "embedding_joint.png").is_file()
    assert "## Cluster 0" in (segmentation / "cluster_descriptions.md").read_text()


def test_segment_explains_a_missing_cellpose(tmp_path):
    import importlib.util

    if importlib.util.find_spec("cellpose"):
        pytest.skip("cellpose is installed; segmentation is covered by the live tests")
    io.imsave(tmp_path / "a.png", np.zeros((32, 32), np.uint8), check_contrast=False)
    done = _run("organoid-morphometrics/scripts/segment.py", tmp_path / "a.png", "--out", tmp_path / "seg")
    assert done.returncode != 0 and "cellpose is not installed" in done.stderr


# --- concept-space ---------------------------------------------------------------------------------------------------

VOCABULARY = """# Vocabulary

| concept | definition | 0 | 3 |
|---|---|---|---|
| roundness | how close the outline is to a circle | angular | a circle |
| size | the object's size in the frame | a speck | fills the frame |
| fluffy edge | soft, feathery edges | sharp edges | feathery all round |
| dark centre | a darker central region | even | a clear dark centre |
| budding | small masses attached by a neck | none | many buds |
| lumpiness | knobs and pits on the surface | smooth | very lumpy |
"""


def test_a_vocabulary_is_checked_for_size_and_blindness(tmp_path):
    good = tmp_path / "VOCABULARY.md"
    good.write_text(VOCABULARY)
    done = _run("concept-space/scripts/concept_space.py", "vocabulary", good, "--forbid", "stage", "endoderm")
    assert done.returncode == 0 and "OK: 6 concepts" in done.stdout
    leaky = tmp_path / "leaky.md"
    leaky.write_text(VOCABULARY.replace("a darker central region", "a darker centre, as in stage 2 endoderm"))
    done = _run("concept-space/scripts/concept_space.py", "vocabulary", leaky, "--forbid", "stage", "endoderm")
    assert done.returncode == 1 and "'stage'" in done.stdout and "'endoderm'" in done.stdout
    done = _run("concept-space/scripts/concept_space.py", "vocabulary", leaky, "--forbid", "stage,1,2,endoderm")
    assert done.returncode == 1 and "'endoderm'" in done.stdout and "Not checked" in done.stdout   # commas, numbers
    short = tmp_path / "short.md"
    short.write_text("\n".join(VOCABULARY.splitlines()[:6]))
    assert "write 6 to 12" in _run("concept-space/scripts/concept_space.py", "vocabulary", short).stdout


def test_subtypes_and_fates_are_found_in_two_steps_of_batches(tmp_path):
    """Two subtypes per step; each later subtype keeps one concept of its earlier one (A -> C, B -> D). Batches b0 and
    b1 are mostly A then C, b2 and b3 mostly B then D: the transport must give P(C | A) and P(D | B) near 1."""
    import pandas as pd

    rng = np.random.default_rng(0)
    states = {"A": {"c1": 3, "c2": 3}, "B": {"c3": 3, "c4": 3}, "C": {"c1": 3, "c5": 3}, "D": {"c3": 3, "c6": 3}}
    rows, n = [], 0
    for batch in range(4):
        for step, (major, minor) in ((1, ("A", "B")), (2, ("C", "D"))):
            for i in range(80):
                state = major if (i < 64) == (batch < 2) else minor
                scores = {f"c{j}": int(rng.random() < 0.05) for j in range(1, 7)} | states[state]
                img = tmp_path / f"o{n}.png"
                io.imsave(img, np.full((20, 20), 60 * (1 + "ABCD".index(state)), np.uint8), check_contrast=False)
                rows.append({"object": f"o{n}", "image": "", "crop": str(img), "rep": 1, "step": step,
                             "culture": f"b{batch}", "state": state, "size_um": 100 + 50 * (state in "AC"),
                             "description": "round smooth cluster" if state in "AC" else "lobed budding cluster",
                             **scores})
                n += 1
    t = pd.DataFrame(rows)
    concepts = [f"c{j}" for j in range(1, 7)]
    t[["object", "image", "crop", "rep", *concepts]].to_csv(tmp_path / "concept_scores.csv", index=False)
    t[["object", "step", "culture", "size_um"]].to_csv(tmp_path / "meta.csv", index=False)
    t[["object", "image", "rep", "description"]].to_csv(tmp_path / "descriptions.csv", index=False)
    out = tmp_path / "space"
    done = _run("concept-space/scripts/concept_space.py", "subtypes", tmp_path / "concept_scores.csv",
                "--meta", tmp_path / "meta.csv", "--out", out, "--group", "step", "--batch", "culture",
                "--k", "15", "--subsamples", "5", "--min-subtypes", "1=2", "2=2", "--measure", "size_um",
                "--descriptions", tmp_path / "descriptions.csv",
                "--um-per-px", "1")
    assert done.returncode == 0, done.stderr
    sub = pd.read_csv(out / "subtypes.csv").set_index("subtype")
    assert (sub.group.value_counts() >= 2).all()
    lab = pd.read_csv(out / "labels.csv", index_col="key").join(t.set_index("object")["state"])
    assert (lab.groupby("subtype").state.nunique() == 1).all()                   # every subtype is one true state
    state = lab.groupby("subtype").state.first()
    name = lab.groupby("state").subtype.agg(lambda v: v.value_counts().index[0])  # the main subtype of each state
    assert sub.loc[name["A"], "concept:c2"] > 2.5 and "c2" in sub.loc[name["A"], "sets_apart"]
    assert "round" in sub.loc[name["C"], "marker_words"] and sub.loc[name["C"], "median_size_um"] == 150
    assert (out / f"sheet_{name['A']}.png").is_file() and f"## {name['D']}:" in (out / "subtypes.md").read_text()
    link = tmp_path / "link"
    done = _run("concept-space/scripts/concept_space.py", "link", tmp_path / "concept_scores.csv",
                "--labels", out / "labels.csv", "--source", "1", "--target", "2", "--out", link, "--k", "15",
                "--favourable", name["C"])
    assert done.returncode == 0, done.stderr
    fate = pd.read_csv(link / "fate_matrix.csv", index_col="source")
    assert np.allclose(fate.sum(axis=1), 1)
    flows = pd.read_csv(link / "flows.csv")
    assert abs(flows["flow"].sum() - 1) < 1e-6
    by_state = flows.assign(a=flows.source.map(state), b=flows.target.map(state)).pivot_table(
        index="a", columns="b", values="flow", aggfunc="sum")
    by_state = by_state.div(by_state.sum(axis=1), axis=0)
    assert by_state.loc["A", "C"] > 0.95 and by_state.loc["B", "D"] > 0.95
    paths = pd.read_csv(link / "batch_paths.csv", index_col="batch")
    assert paths.loc["b0", "favourable_share"] > 0.6 > paths.loc["b3", "favourable_share"]
    assert paths.loc["b3", "set"] == "bottom" and paths.loc["b0", "set"] == "top"
    for f in ("neighbours.csv", "joint_umap.csv", "flows.png", "streams.png"):
        assert (link / f).is_file()
    batches = pd.read_csv(link / "batches.csv", index_col="batch")
    share_a = f"source_share_{name['A'].replace('.', '_')}"
    assert batches.loc["b0", share_a] == 0.8 and batches.loc["b0", "favourable_share"] > 0.6
    assert batches.loc["b0", "source_mean_c1"] > batches.loc["b3", "source_mean_c1"] and batches.n_source.eq(80).all()
    named = tmp_path / "subtypes_named.csv"
    pd.DataFrame([{"subtype": s, "name": f"state {state[s]}", "description": "x", "reasons": "y",
                   "verdict": "good" if state[s] == "C" else "poor"} for s in sub.index[sub.group == 2]]).to_csv(named)
    check = ["concept-space/scripts/concept_space.py", "names", named, "--subtypes", out / "subtypes.csv", "--outcomes"]
    done = _run(*check, "good", "poor")
    assert done.returncode == 0 and f"good: {name['C']}" in done.stdout, done.stdout
    assert _run(*check, "good, poor", "artifact", "none").returncode == 0      # commas; artifact, none optional
    n_sub = int((sub.group == 2).sum())
    more = ["good", "poor", *(f"failure {i}" for i in range(n_sub - 1))]          # more outcomes than subtypes
    done = _run(*check, *more)
    assert done.returncode == 1 and "failure 1: NO SUBTYPE" in done.stdout
    assert f"Rerun subtypes with --min-subtypes 2={len(more)}" in done.stdout   # not left to the agent's reading
    all_good = tmp_path / "all_good.csv"                                         # enough subtypes: not found
    pd.read_csv(named, index_col=0).assign(verdict="good").to_csv(all_good, index=False)
    done = _run(check[0], "names", all_good, *check[3:], "good", "poor")
    assert done.returncode == 1 and "report that 'poor' was not found" in done.stdout
    # three independent namings: the majority verdict with its votes; one subtype without a majority is undecided
    table = pd.read_csv(named, index_col=0)
    for k, flip in ((1, None), (2, None), (3, name["C"])):
        t = table.copy()
        t.loc[t.subtype == flip, "verdict"] = "poor"
        t.to_csv(tmp_path / f"r{k}.csv", index=False)
    done = _run(*check[:2], *(tmp_path / f"r{k}.csv" for k in (1, 2, 3)), *check[3:], "good", "poor")
    combined = pd.read_csv(tmp_path / "subtypes_named.csv").set_index("subtype")
    assert done.returncode == 0, done.stdout
    assert combined.loc[name["C"], "verdict"] == "good" and combined.loc[name["C"], "votes"] == "2/3"
    assert combined.loc[name["D"], "votes"] == "3/3"
    t = table.copy()
    t.loc[t.subtype == name["D"], "verdict"] = "artifact"
    t.to_csv(tmp_path / "r3.csv", index=False)
    t.loc[t.subtype == name["D"], "verdict"] = "none"
    t.to_csv(tmp_path / "r2.csv", index=False)
    done = _run(*check[:2], *(tmp_path / f"r{k}.csv" for k in (1, 2, 3)), *check[3:], "good", "poor")
    assert done.returncode == 1 and f"{name['D']}: no majority" in done.stdout


def test_collect_session_lists_recent_outputs(tmp_path):
    (tmp_path / "output" / "morph").mkdir(parents=True)
    (tmp_path / "output" / "morph" / "fig.png").write_bytes(b"x")
    (tmp_path / "output" / "morph" / "table.csv").write_text("a\n1\n")
    done = _run("scientific-report/scripts/collect_session.py", "--root", tmp_path / "output")
    assert done.returncode == 0 and "fig.png" in done.stdout and "table.csv" in done.stdout
