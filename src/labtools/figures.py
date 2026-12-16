"""Schematic figures for reports (graphical abstracts, workflow and mechanism diagrams), drawn by an
image model: models.yaml's "image" role, an OpenAI image model or a Google Gemini image model (e.g.
gemini-3-pro-image-preview, "Nano Banana Pro"). They are illustrations, never data: a report labels
them as AI-generated schematics, and plots come from the data.
"""

from __future__ import annotations

import base64
from pathlib import Path

from utils.session_artifacts import data_root


def generate_figure(prompt: str, filename: str = "schematic.png", size: str = "1536x1024") -> str:
    """Draw a schematic for a report: a graphical abstract, a workflow or a mechanism diagram. Never
    use it for data; plots come from the data.

    Args:
        prompt: what the schematic shows: its parts, their arrangement, the labels, and the style.
        filename: PNG file name, saved under /output/figures/.
        size: width x height in pixels, e.g. 1024x1024 or 1536x1024.
    """
    from runtime.providers import load_models, model_params, provider_ready, role_spec

    spec = role_spec("image")
    provider, _, model = spec.partition(":")
    kind = (load_models().get("providers", {}).get(provider) or {}).get("type")
    if kind is None or not model:
        return f"Error: models.yaml has no image model (use: image: provider:model); got {spec}."
    if not provider_ready(provider):
        return f"Error: the image model {spec} needs its API key in src/utils/.env."
    params = model_params(provider, model)
    try:
        if kind in ("openai", "openai_compatible"):
            from openai import OpenAI

            client = OpenAI(api_key=params.get("api_key"), base_url=params.get("base_url"))
            image = base64.b64decode(client.images.generate(model=model, prompt=prompt, size=size, n=1).data[0].b64_json)
        elif kind == "google":
            from google import genai

            response = genai.Client(api_key=params.get("google_api_key")).models.generate_content(
                model=model, contents=prompt)
            image = next(p.inline_data.data for p in response.candidates[0].content.parts if p.inline_data)
        else:
            return f"Error: {kind} providers cannot draw images; use an OpenAI or Google image model."
    except Exception as exc:
        return f"Error: the image model failed ({type(exc).__name__}: {str(exc)[:200]})."
    out = data_root() / "output" / "figures" / Path(filename).with_suffix(".png").name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(image)
    return f"Saved {out} (AI-generated schematic by {spec}). Label it as an AI-generated schematic in the report."
