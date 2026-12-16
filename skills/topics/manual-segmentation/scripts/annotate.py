"""Label objects by clicking, as in the Segment Anything demo, when automatic segmentation fails.

Usage: python annotate.py IMAGE [IMAGE ...] --out LABELS.tif [LABELS.tif ...] [--masks START.tif|- ...]
                          [--um-per-px X [--min-um 50]] [--model vit_b|vit_l|vit_h] [--host 127.0.0.1]
                          [--port 0] [--hours 4] [--cpu]

Starts one page for the researcher and returns its address at once; the page runs on in the background until
Finish, or for --hours without activity. One --out per image; with --masks, one start per image (- for none).

The page shows one image at a time, with Previous and Next, and opens at the first image whose labels are not
saved yet. An image starts from its saved labels if there are any (so the work can be resumed), otherwise from
its --masks (the best automatic attempt, so only the mistakes need fixing), otherwise blank.

On the page, Segment Anything (SAM) outlines an object from clicks: left click inside the object, right click
(or shift+click) outside it, as often as needed. Enter adds the outline as an object: it takes its pixels from
any object it overlaps and replaces an object it covers more than half of. Z removes the last click, Esc all of
them. D switches to delete mode, where a click removes the object under it. S saves the image's labels; N and
P (Next, Previous) save them too when they changed. Finish saves and closes the page. With --um-per-px, the
page shows how large --min-um is (a circle and a bar in the corner) and the diameter of the outline in um.

A save writes LABELS.tif (one integer per object, the size of IMAGE) and LABELS.json (objects, clicks,
minutes on the image). The SAM weights (Meta, Apache 2.0) download on first use to ~/.cache/agentic_lab/sam/
(vit_b 375 MB, vit_l 1.2 GB, vit_h 2.5 GB; AGENTIC_LAB_SAM_DIR to keep them elsewhere). The page has no
password, so it listens on this computer only (127.0.0.1) unless --host says otherwise; from another computer,
forward the port with ssh.
"""

import argparse
import io as bytes_io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import io, segmentation

WEIGHTS = {"vit_b": "sam_vit_b_01ec64.pth", "vit_l": "sam_vit_l_0b3195.pth", "vit_h": "sam_vit_h_4b8939.pth"}

PAGE = """<!doctype html><meta charset="utf-8"><title>Label objects</title>
<style>body{margin:0;font:14px system-ui;background:#1e1e1e;color:#eee}#bar{position:sticky;top:0;padding:8px;
background:#1e1e1e}button{margin-right:6px}canvas{display:block;cursor:crosshair}</style>
<div id="bar"><button onclick="go(-1)">&#9664; Previous (P)</button><b id="name"></b>
<button onclick="go(1)">Next (N) &#9654;</button> &nbsp; <button onclick="add()">Add object (Enter)</button>
<button onclick="undo()">Undo click (Z)</button><button onclick="clearClicks()">Clear clicks (Esc)</button>
<button id="del" onclick="toggleDelete()">Delete mode (D): off</button><button onclick="save()">Save (S)</button>
<button onclick="finish()">Finish</button> <span id="msg"></span>
<div>Left click inside the object, right click or shift+click outside it; then Enter.</div></div>
<canvas id="c"></canvas><script>
const c = document.getElementById('c'), g = c.getContext('2d'), msg = document.getElementById('msg');
let image, labels, mask = null, clicks = [], deleting = false, seq = 0, busy = false, scale = null, size = '';
const bitmap = async r => createImageBitmap(await r.blob());
const post = (url, body) => fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
                                       body: JSON.stringify(body || {})});
function draw() {
  g.drawImage(image, 0, 0); g.drawImage(labels, 0, 0); if (mask) g.drawImage(mask, 0, 0);
  if (scale) {   // the smallest object that counts, as a circle and a bar
    const d = scale.min_um / scale.um_per_px, k = c.width / 900, x = 12 * k, y = 12 * k;
    g.fillStyle = 'rgba(0,0,0,0.6)'; g.fillRect(x - 6 * k, y - 6 * k, d + 70 * k, d + 34 * k);
    g.strokeStyle = '#ff0'; g.lineWidth = 2; g.beginPath(); g.arc(x + d / 2, y + d / 2, d / 2, 0, 7); g.stroke();
    g.fillStyle = '#ff0'; g.fillRect(x, y + d + 8 * k, d, 3 * k);
    g.font = `${13 * k}px system-ui`; g.fillText(`${scale.min_um} µm`, x + d + 8 * k, y + d / 2 + 5 * k);
  }
  for (const [x, y, inside] of clicks) {
    g.beginPath(); g.arc(x, y, Math.max(4, c.width / 250), 0, 7);
    g.fillStyle = inside ? '#2d7' : '#e33'; g.fill(); g.strokeStyle = '#fff'; g.stroke();
  }
}
async function refresh() {
  const s = await (await fetch('/state', {cache: 'no-store'})).json();
  document.getElementById('name').textContent = ` ${s.name}: image ${s.index + 1} of ${s.total} ` +
    `(${s.saved.filter(x => x).length} saved) `;
  scale = s.um_per_px ? s : null;
  msg.textContent = s.objects + ' objects' + (s.dirty ? ', not saved' : s.saved[s.index] ? ', saved' : '') + size;
  labels = await bitmap(await fetch('/labels.png', {cache: 'no-store'})); draw();
}
function fit() {   // the whole image in the window, as large as it fits
  const top = document.getElementById('bar').offsetHeight + 4;
  const k = Math.min(window.innerWidth / c.width, (window.innerHeight - top) / c.height);
  c.style.width = Math.floor(c.width * k) + 'px'; c.style.height = Math.floor(c.height * k) + 'px';
}
async function show() {
  image = await bitmap(await fetch('/image.png', {cache: 'no-store'}));
  c.width = image.width; c.height = image.height; fit(); clicks = []; mask = null; seq++; await refresh();
}
async function go(step) {
  if (busy) return; busy = true; msg.textContent = 'saving and loading...';
  try { await post('/go', {step}); await show(); } finally { busy = false; }
}
async function predict() {
  const n = ++seq;
  if (!clicks.length) { mask = null; size = ''; draw(); return; }
  const r = await post('/predict', {clicks}), um = r.headers.get('X-Diameter-um'), m = await bitmap(r);
  if (n === seq) {
    mask = m; draw();
    if (um) { size = ` | outline: ${um} µm`; msg.textContent = msg.textContent.split(' | ')[0] + size; }
  }
}
function at(e) {
  const r = c.getBoundingClientRect();
  return [Math.round((e.clientX - r.left) * c.width / r.width), Math.round((e.clientY - r.top) * c.height / r.height)];
}
function click(e, inside) {
  if (busy) return;
  const [x, y] = at(e);
  if (deleting) post('/delete', {x, y}).then(refresh);
  else { clicks.push([x, y, inside]); predict(); }
}
async function add() {
  if (!mask) return;
  await post('/add'); clicks = []; mask = null; size = ''; seq++; await refresh();
}
function undo() { clicks.pop(); predict(); }
function clearClicks() { clicks = []; predict(); }
function toggleDelete() {
  deleting = !deleting; clearClicks();
  document.getElementById('del').textContent = 'Delete mode (D): ' + (deleting ? 'ON' : 'off');
}
async function save() { await post('/save'); await refresh(); }
async function finish() {
  if (!confirm('Save this image and close the page?')) return;
  const r = await (await post('/finish')).json();
  document.body.innerHTML = '<p style="padding:20px">Saved. ' + r.saved + ' of ' + r.total +
                            ' images have labels. You can close this tab and tell the agent.</p>';
}
window.addEventListener('resize', fit);
c.addEventListener('click', e => click(e, e.shiftKey ? 0 : 1));
c.addEventListener('contextmenu', e => { e.preventDefault(); click(e, 0); });
document.addEventListener('keydown', e => ({Enter: add, z: undo, Z: undo, Escape: clearClicks, d: toggleDelete,
  D: toggleDelete, s: save, S: save, n: () => go(1), N: () => go(1), p: () => go(-1), P: () => go(-1)}[e.key]
  || (() => {}))());
show();
</script>"""


def png(array: np.ndarray) -> bytes:
    buffer = bytes_io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def display(image: np.ndarray) -> np.ndarray:
    """uint8 RGB, stretched between the 1st and 99.5th percentiles."""
    data = image[..., :3].astype(float) if image.ndim == 3 else np.stack([image.astype(float)] * 3, axis=-1)
    lo, hi = np.percentile(data, (1, 99.5))
    return (np.clip((data - lo) / (hi - lo if hi > lo else 1), 0, 1) * 255).astype(np.uint8)


def painted(labels: np.ndarray) -> np.ndarray:
    """The objects as an RGBA layer: a light fill and an opaque outline, one colour per object."""
    rgba = np.zeros((*labels.shape, 4), np.uint8)
    colours = np.random.default_rng(0).integers(60, 256, (labels.max() + 1, 3)).astype(np.uint8)
    rgba[..., :3] = colours[labels]
    rgba[..., 3] = np.where(labels > 0, 50, 0)
    rgba[segmentation.find_boundaries(labels, mode="inner"), 3] = 255
    return rgba


def weights(model: str) -> Path:
    path = Path(os.environ.get("AGENTIC_LAB_SAM_DIR", Path.home() / ".cache" / "agentic_lab" / "sam")) / WEIGHTS[model]
    if not path.exists():
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"https://dl.fbaipublicfiles.com/segment_anything/{path.name}", str(path))
    return path


def serve(args) -> None:
    import torch
    import uvicorn
    from segment_anything import SamPredictor, sam_model_registry
    from starlette.applications import Starlette
    from starlette.responses import HTMLResponse, JSONResponse, Response
    from starlette.routing import Route

    images, outs, starts = [Path(p) for p in args.image], [Path(p) for p in args.out], args.masks
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    predictor = SamPredictor(sam_model_registry[args.model](checkpoint=str(weights(args.model))).to(device))
    cache, state = {}, {"index": 0, "mask": None, "since": time.time(), "seen": time.time()}

    def load(index: int) -> None:
        """Make an image the current one: its saved labels, else its start, else none."""
        if index not in cache:
            image = display(io.imread(images[index]))
            start = outs[index] if outs[index].exists() else None if starts[index] == "-" else Path(starts[index])
            labels = io.imread(start).astype(np.int32) if start else np.zeros(image.shape[:2], np.int32)
            if labels.shape != image.shape[:2]:
                raise ValueError(f"{start} is {labels.shape}, {images[index]} {image.shape[:2]}")
            cache[index] = {"image": image, "labels": labels, "clicks": 0, "seconds": 0.0, "dirty": False}
        predictor.set_image(cache[index]["image"])
        state.update(index=index, mask=None, since=time.time())

    def current() -> dict:
        state["seen"] = time.time()
        return cache[state["index"]]

    def save_current() -> None:
        item, index = current(), state["index"]
        item["seconds"] += time.time() - state["since"]
        state["since"] = time.time()
        final = segmentation.relabel_sequential(item["labels"])[0]
        outs[index].parent.mkdir(parents=True, exist_ok=True)
        io.imsave(outs[index], final.astype(np.uint16), check_contrast=False)
        start = None if starts[index] == "-" else str(Path(starts[index]).resolve())
        record = {"image": str(images[index].resolve()), "start": start, "objects": int(final.max()),
                  "clicks": item["clicks"], "model": args.model, "minutes": round(item["seconds"] / 60, 1)}
        outs[index].with_suffix(".json").write_text(json.dumps(record, indent=1))
        item["dirty"] = False

    def count(labels: np.ndarray) -> int:
        return len(np.unique(labels)) - 1

    async def page(request):
        current()
        return HTMLResponse(PAGE)

    async def status(request):
        item = current()
        return JSONResponse({"index": state["index"], "total": len(images), "name": images[state["index"]].name,
                             "objects": count(item["labels"]), "dirty": item["dirty"],
                             "saved": [o.exists() for o in outs], "um_per_px": args.um_per_px,
                             "min_um": args.min_um})

    async def image_png(request):
        return Response(png(current()["image"]), media_type="image/png")

    async def labels_png(request):
        return Response(png(painted(current()["labels"])), media_type="image/png")

    async def predict(request):
        item = current()
        clicks = np.array((await request.json())["clicks"], dtype=float)
        item["clicks"] += 1
        masks, scores, _ = predictor.predict(point_coords=clicks[:, :2], point_labels=clicks[:, 2].astype(int),
                                             multimask_output=len(clicks) == 1)
        state["mask"] = masks[scores.argmax()]
        rgba = np.zeros((*state["mask"].shape, 4), np.uint8)
        rgba[state["mask"]] = (30, 144, 255, 120)
        diameter = 2 * np.sqrt(state["mask"].sum() / np.pi) * (args.um_per_px or 0)
        return Response(png(rgba), media_type="image/png",
                        headers={"X-Diameter-um": f"{diameter:.0f}"} if args.um_per_px else {})

    async def add(request):
        labels, new = current()["labels"], state["mask"]
        state["mask"] = None
        if new is not None and new.any():
            covered = np.bincount(labels[new], minlength=labels.max() + 1)
            area = np.bincount(labels.ravel(), minlength=labels.max() + 1)
            for label in np.nonzero(covered[1:] > 0.5 * area[1:])[0] + 1:
                labels[labels == label] = 0
            labels[new] = labels.max() + 1
            current()["dirty"] = True
        return JSONResponse({"objects": count(labels)})

    async def delete(request):
        labels, point = current()["labels"], await request.json()
        y, x = (min(max(int(point[k]), 0), n - 1) for k, n in zip("yx", labels.shape))
        if labels[y, x]:
            labels[labels == labels[y, x]] = 0
            current()["dirty"] = True
        return JSONResponse({"objects": count(labels)})

    async def save(request):
        save_current()
        return JSONResponse({"objects": count(current()["labels"])})

    async def go(request):
        if current()["dirty"]:
            save_current()
        current()["seconds"] += time.time() - state["since"]
        load(min(max(state["index"] + int((await request.json())["step"]), 0), len(images) - 1))
        return JSONResponse({"index": state["index"]})

    async def finish(request):
        if current()["dirty"]:
            save_current()
        server.should_exit = True
        return JSONResponse({"saved": sum(o.exists() for o in outs), "total": len(images)})

    load(next((i for i, o in enumerate(outs) if not o.exists()), 0))
    routes = [Route("/", page), Route("/state", status), Route("/image.png", image_png),
              Route("/labels.png", labels_png), *[Route(f"/{f.__name__}", f, methods=["POST"]) for f in
                                                  (predict, add, delete, save, go, finish)]]
    server = uvicorn.Server(uvicorn.Config(Starlette(routes=routes), host=args.host, port=args.port,
                                           log_level="warning"))

    def expire():
        while not server.should_exit:
            time.sleep(30)
            if time.time() - state["seen"] > args.hours * 3600:
                print(f"No activity for {args.hours} h: closed (unsaved changes lost).", flush=True)
                server.should_exit = True

    threading.Thread(target=expire, daemon=True).start()
    server.run()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="+")
    parser.add_argument("--out", nargs="+", required=True, help="where to save each image's labels (.tif)")
    parser.add_argument("--masks", nargs="+", help="labels to start each image from (same size; - for none)")
    parser.add_argument("--um-per-px", type=float, help="the images' scale: shows --min-um and outline sizes")
    parser.add_argument("--min-um", type=float, default=50, help="the smallest object that counts, in um")
    parser.add_argument("--model", choices=sorted(WEIGHTS), default="vit_b")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0: a free port")
    parser.add_argument("--hours", type=float, default=4, help="close after this long without activity")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.masks = args.masks or ["-"] * len(args.image)
    if not len(args.image) == len(args.out) == len(args.masks):
        raise SystemExit("Give one --out (and, with --masks, one start or -) per image.")
    if args.serve:
        return serve(args)
    if missing := [p for p in args.image if not Path(p).exists()]:
        raise SystemExit(f"No image {', '.join(missing)}.")
    if not args.port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            args.port = s.getsockname()[1]
    log = Path(args.out[0]).parent / "labelling_page.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as handle:
        child = subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--port", str(args.port), "--serve"],
                                 stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    local = "127.0.0.1" if args.host in ("0.0.0.0", "::", "localhost") else args.host
    for _ in range(900):   # the first start downloads the weights
        if child.poll() is not None:
            raise SystemExit(f"The labelling page did not start:\n{log.read_text()[-2000:]}")
        with socket.socket() as s:
            if s.connect_ex((local, args.port)) == 0:
                break
        time.sleep(1)
    else:
        child.kill()
        raise SystemExit("The labelling page did not start within 15 minutes.")
    host = socket.gethostname() if args.host in ("0.0.0.0", "::") else args.host
    print(f"Labelling page for {len(args.image)} image(s): http://{host}:{args.port}/ (process {child.pid}).\n"
          f"From another computer: ssh -L {args.port}:127.0.0.1:{args.port} {socket.gethostname()}, then open "
          f"http://127.0.0.1:{args.port}/.\nEach image's labels are saved to its --out when the researcher presses "
          f"Save, Next or Previous; Finish closes the page, as do {args.hours:g} h without activity.")


if __name__ == "__main__":
    main()
