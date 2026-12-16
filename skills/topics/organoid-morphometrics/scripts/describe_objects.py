"""Describe every object in words, as a vision-language model sees it, and judge whether it is one intact
object. The model is told nothing about the sample (no group, stage or condition, no file name, no
measurement), so the descriptions cannot carry the label. They feed embed_joint.py.

Usage: python describe_objects.py SOURCE [--out DIR] [--context TEXT] [--context-file FILE] [--um-per-px UM]
                                  [--frame-um UM] [--forbid REGEX ...] [--reps N] [--seed N] [--max N]
                                  [--workers 8] [--model provider:model] [--concepts VOCABULARY.md]

SOURCE is a segmentation folder (segment.py and measure.py; its whole objects are cut out into objects/) or a
folder of images that each hold one object already cut out, black outside it (then give --out, and
--um-per-px if known). Each object goes to the model as two views: at a fixed magnification on a frame
--frame-um wide (default: the largest object, rounded up), so that sizes compare between objects, and
enlarged to show detail. Every request carries the same text, saved as prompt.txt; only the images change.
Give the system and the protocol as context, never a sample's group. The model answers with a description
(at most 50 words, morphology only, no numbers), 3-8 keywords, and whether the object is intact (false for
debris, a bubble, fused objects or out of focus). An answer that matches a --forbid regular expression (for
example the groups' names) is asked again with another seed, at most twice, then flagged. Rows are appended
to OUT/descriptions.csv as they come (object, image, crop, rep, seed, tries, flagged, intact, keywords,
description, prompt_sha256), so a rerun skips what is done. The model is models.yaml's "vision" role unless
--model names another; never greedy (each request has its own seed). Needs the lab's src/ on the path,
which run_skill_script provides.

With --concepts (a markdown file holding a table with the columns concept | definition | 0 | 3, such as the
morphology vocabulary of a project skill), the model scores each object 0-3 on every concept instead of
describing it, from the same two views and the same context; rows go to OUT/concept_scores.csv (object, image,
crop, rep, seed, intact, one column per concept, prompt_sha256). The scores are a named representation: every
dimension is a concept.
"""

import argparse
import base64
import csv
import hashlib
import io
import math
import random
import re
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pydantic import BaseModel, Field

from _common import IMAGE_SUFFIXES, read_image, read_masks, to_display

VIEW_PX, ZOOM_PX = 672, 448                     # multiples of the vision encoder's 32 px tokens
COLUMNS = ["object", "image", "crop", "rep", "seed", "tries", "flagged", "intact", "keywords", "description",
           "prompt_sha256"]
VIEWS = """Image 1 shows one object at a fixed magnification: {frame}, so its size can be compared with that of other \
objects. Image 2 shows the same object enlarged. Everything outside the object's outline was removed (black). \
Where the object touched a neighbour, its outline can be cut straight: ignore such cuts and do not mention them."""
PROMPT = """{context}

""" + VIEWS + """

Describe the object's morphology as you see it, in at most 50 words: size, shape, outline and edge, internal \
structure and texture. Describe the features it has, not those it lacks. Use words, not numbers. Do not name \
or guess its stage, day, condition, cell type or lineage. Then give 3 to 8 keywords for the features it has, \
and say whether it is one intact object (false for debris, a bubble, fused objects, or an object out of focus)."""


SCORE_PROMPT = """{context}

""" + VIEWS + """

Score the object on each concept below from 0 to 3, from what you see: 0 as described under "0", 3 as described \
under "3", 1 and 2 in between. Do not guess its stage, day, condition, cell type or lineage. Then say whether it is \
one intact object (false for debris, a bubble, fused objects, or an object out of focus).

{concepts}"""


def read_concepts(path: Path) -> list[dict]:
    """The concepts of the first markdown table whose header has a 'concept' column (with definition, 0 and 3)."""
    rows, header = [], None
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.strip().startswith("|") else None
        if cells is None:
            if header and rows:
                break
            header = None
            continue
        if header is None:
            header = [c.lower() for c in cells] if "concept" in [c.lower() for c in cells] else None
        elif not set("".join(cells)) <= set("-: "):
            rows.append(dict(zip(header, cells, strict=False)))
    concepts = []
    for r in rows:
        key = re.sub(r"\W+", "_", r["concept"].lower()).strip("_")
        concepts.append({"key": key, "name": r["concept"], "definition": r.get("definition", ""),
                         "zero": r.get("0", ""), "three": r.get("3", "")})
    if not concepts or len({c["key"] for c in concepts}) != len(concepts):
        raise SystemExit(f"No table of distinct concepts in {path}.")
    return concepts


def score_model(concepts: list[dict]):
    from pydantic import create_model

    fields = {c["key"]: (int, Field(ge=0, le=3, description=f"{c['name']}: {c['definition']}")) for c in concepts}
    return create_model("Scores", **fields, intact=(bool, Field(description="false for debris, a bubble, fused "
                                                                             "objects or an object out of focus")))


class Note(BaseModel):
    description: str = Field(description="at most 50 words on the object's morphology")
    keywords: list[str] = Field(description="3 to 8 words or short phrases for its morphology")
    intact: bool = Field(description="false for debris, a bubble, fused objects or an object out of focus")


def vision_model(spec: str | None, schema=Note):
    """ask(messages, seed) -> schema (Note), with the vision role's model (or spec)."""
    try:
        from runtime.providers import model_for, model_from_spec
    except ImportError:
        raise SystemExit("The lab's src/ is not on the path: run this script with run_skill_script.") from None
    model = model_from_spec(spec, role="vision") if spec else model_for("vision")
    return lambda messages, seed: (model.model_copy(update={"seed": seed}).with_structured_output(schema)
                                   .invoke(messages))


def cut_out(root: Path, table_path: str | None) -> list[dict]:
    """The whole objects of a segmentation folder, each saved black outside its outline as objects/<image>_<id>.png."""
    import json

    table = pd.read_csv(table_path or root / "morphometrics.csv")
    table = table[table["whole"].astype(bool)]
    items = {Path(i["image"]).name: i for i in json.loads((root / "segmentation.json").read_text())["images"]}
    (root / "objects").mkdir(exist_ok=True)
    objects = []
    for name, group in table.groupby("image", sort=False):
        item = items[name]
        image, masks = to_display(read_image(Path(item["image"]))), read_masks(Path(item["masks"]))
        for label in group["object"].astype(int):
            ys, xs = (masks == label).nonzero()
            y, x = slice(max(ys.min() - 4, 0), ys.max() + 5), slice(max(xs.min() - 4, 0), xs.max() + 5)
            path = root / "objects" / f"{Path(name).stem}_{label}.png"
            Image.fromarray(np.where((masks[y, x] == label)[..., None], image[y, x], 0).astype(np.uint8)).save(path)
            objects.append({"object": label, "image": name, "crop": path, "um": item.get("um_per_px")})
    return objects


def default_frame(sizes: list[float]) -> float:
    """The frame for a set of objects: the largest one, rounded up to 50 (um, or px without a scale)."""
    return math.ceil(max(sizes) * 1.02 / 50) * 50


def views(crop: Path, side_px: int) -> list[Image.Image]:
    """The object centred on a square frame side_px wide (cropped if larger), and enlarged."""
    obj = Image.open(crop).convert("RGB")
    w, h = obj.size
    frame = Image.new("RGB", (side_px, side_px))
    frame.paste(obj, ((side_px - w) // 2, (side_px - h) // 2))
    scale = ZOOM_PX / max(w, h)
    return [frame.resize((VIEW_PX, VIEW_PX), Image.LANCZOS),
            obj.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)]


def png_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="segmentation folder, or folder of cut-out object images")
    parser.add_argument("--out", help="output folder (default: the segmentation folder)")
    parser.add_argument("--context", default="", help="the system, imaging and protocol; never a sample's group")
    parser.add_argument("--context-file", help="more context, e.g. the protocol's morphology sections")
    parser.add_argument("--table", help="segmentation folder: the measurements table (default morphometrics.csv)")
    parser.add_argument("--um-per-px", type=float, help="folder of cut-outs: their scale")
    parser.add_argument("--frame-um", type=float, help="width of the fixed-magnification view")
    parser.add_argument("--forbid", nargs="+", default=[], help="regular expressions the answers must not match")
    parser.add_argument("--reps", type=int, default=1, help="independent descriptions per object")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max", type=int, help="only the first N objects (by name)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", help='"provider:model"; default: the vision role in models.yaml')
    parser.add_argument("--concepts", help="a markdown file whose table lists concepts (concept | definition | 0 | 3): "
                                           "score each object 0-3 on each, into concept_scores.csv")
    args = parser.parse_args()
    source = Path(args.source)
    if (source / "segmentation.json").exists():
        objects, out = cut_out(source, args.table), Path(args.out or source)
    elif args.out:
        objects = [{"object": p.stem, "image": "", "crop": p, "um": args.um_per_px}
                   for p in sorted(source.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]
        out = Path(args.out)
    else:
        raise SystemExit("A folder of cut-out objects needs --out (results never go next to the images).")
    objects = sorted(objects, key=lambda o: f"{o['image']}/{o['object']}")[:args.max]
    if not objects:
        raise SystemExit(f"No whole objects in {source}.")
    out.mkdir(parents=True, exist_ok=True)

    scaled = all(o["um"] for o in objects)
    sizes = [max(Image.open(o["crop"]).size) * (o["um"] if scaled else 1) for o in objects]
    frame = args.frame_um if args.frame_um and scaled else default_frame(sizes)
    context = "\n\n".join(t for t in (args.context.strip(),
                                      Path(args.context_file).read_text().strip() if args.context_file else "") if t)
    concepts = read_concepts(Path(args.concepts)) if args.concepts else []
    listing = "\n".join(f"- {c['key']}: {c['definition']} 0: {c['zero']} 3: {c['three']}" for c in concepts)
    prompt = (SCORE_PROMPT if concepts else PROMPT).format(
        context=context or "Objects in a microscopy image.", concepts=listing,
        frame=f"the frame is {frame:g} µm wide, the same for every object" if scaled
        else "the frame is the same for every object").strip()
    sha = hashlib.sha256(prompt.encode()).hexdigest()
    if (out / "prompt.txt").exists() and (out / "prompt.txt").read_text() != prompt:
        raise SystemExit(f"{out / 'prompt.txt'} holds another prompt: give another --out.")
    (out / "prompt.txt").write_text(prompt)

    table = out / ("concept_scores.csv" if concepts else "descriptions.csv")
    columns = (["object", "image", "crop", "rep", "seed", "intact", *(c["key"] for c in concepts), "prompt_sha256"]
               if concepts else COLUMNS)
    done = set()
    if table.exists():
        old = pd.read_csv(table, dtype=str, keep_default_na=False)
        done = set(zip(old["image"], old["object"], old["rep"].astype(int)))
    jobs = [(o, rep) for rep in range(1, args.reps + 1) for o in objects
            if (o["image"], str(o["object"]), rep) not in done]
    random.Random(args.seed).shuffle(jobs)          # request order carries nothing either
    forbid = re.compile(r"\b(?:" + "|".join(args.forbid) + r")\b", re.I) if args.forbid else None
    ask, lock = vision_model(args.model, score_model(concepts) if concepts else Note), threading.Lock()

    def describe(job) -> int:
        o, rep = job
        side = round(frame / (o["um"] if scaled else 1))
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": png_uri(v)}} for v in views(Path(o["crop"]), side)]
        for tries in range(1, 4):
            seed = zlib.crc32(f"{args.seed}/{rep}/{tries}/{o['image']}/{o['object']}".encode()) & 0x7FFFFFFF
            try:
                note = ask([{"role": "user", "content": content}], seed)
            except Exception as exc:                  # one failed object must not stop the others; a rerun retries it
                print(f"not described: {o['image']} {o['object']} rep {rep} ({type(exc).__name__}: {exc})"[:300])
                return 0
            if concepts:                              # numbers only: nothing to forbid
                break
            flagged = bool(forbid and forbid.search(f"{note.description} {' '.join(note.keywords)}"))
            if not flagged:
                break
        row = {"object": o["object"], "image": o["image"], "crop": str(o["crop"]), "rep": rep, "seed": seed,
               "intact": note.intact, "prompt_sha256": sha}
        if concepts:
            row.update({c["key"]: getattr(note, c["key"]) for c in concepts})
        else:
            row.update(tries=tries, flagged=flagged, keywords="; ".join(note.keywords),
                       description=" ".join(note.description.split()))
        with lock:
            new = not table.exists()
            with table.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, columns)
                if new:
                    writer.writeheader()
                writer.writerow(row)
        return 1

    with ThreadPoolExecutor(args.workers) as pool:
        described = sum(pool.map(describe, jobs))
    notes = pd.read_csv(table, keep_default_na=False)
    if concepts:
        print(f"Scored {described} of {len(jobs)} requested ({len(objects)} objects x {args.reps} reps) on "
              f"{len(concepts)} concepts; {table} now holds {len(notes)}. Prompt {out / 'prompt.txt'} (sha256 {sha[:12]}).")
        print(notes[[c["key"] for c in concepts]].mean().round(2).to_string())
        return
    print(f"Described {described} of {len(jobs)} requested ({len(objects)} objects x {args.reps} reps); "
          f"{table} now holds {len(notes)}: {int((~notes['intact'].astype(bool)).sum())} not intact, "
          f"{int(notes['flagged'].astype(bool).sum())} flagged. Prompt {out / 'prompt.txt'} (sha256 {sha[:12]}).")
    for _, row in notes.head(3).iterrows():
        name = f"{row['image']} {row['object']}".strip()
        print(f"- {name}{'' if row['intact'] else ' [not intact]'}: {row['description']}")


if __name__ == "__main__":
    main()
