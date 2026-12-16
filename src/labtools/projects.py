"""Research projects, each with a lab protocol that is the persona of the work done in it.

A project is a folder, projects/<id>/ under the data root:

    project.json        name, description, the linked project skill, the protocol's version history
    LAB_PROTOCOL.md     the project's lab protocol: every session in the project works under it
    protocol_versions/  v1.md, v2.md, ...: every version; project.json notes why each one changed
    MEMORY.md           what the project has learned (written by labtools.memory)

Every front end embeds the protocol in the agent's system prompt (persona()):
- desk sessions opened in the project folder (desk/plugin/index.js renders the same layout);
- MolAgent with `python -m runtime.cli --project <id>`;
- the AR glasses, through load_into_session(), which sets the session keys the AR gateway reads.

The protocol changes only through update_project_protocol, which keeps every version. A hand edit
of LAB_PROTOCOL.md is kept as its own version the next time the project changes.

    python -m labtools projects list
    python -m labtools projects show <id>
    python -m labtools projects create "<name>" --protocol <file in protocols/> [--skill <name>]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from core.session import app_session
from labtools.evolution import skills_root
from labtools.protocols import _path as library_protocol
from labtools.protocols import _title
from utils.session_artifacts import projects_root

META, PROTOCOL, MEMORY, VERSIONS = "project.json", "LAB_PROTOCOL.md", "MEMORY.md", "protocol_versions"
PROTOCOL_CHARS = 12000          # protocol text embedded in the prompt; the rest is read on demand


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def project_dir(project: str) -> Path | None:
    """The folder of a project id, or None."""
    path = projects_root() / Path(project or "").name
    return path if (path / META).is_file() else None


def _meta(path: Path) -> dict:
    return json.loads((path / META).read_text(encoding="utf-8"))


def _save_meta(path: Path, meta: dict) -> None:
    (path / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")


def _protocol(path: Path) -> str:
    file = path / PROTOCOL
    return file.read_text(encoding="utf-8") if file.is_file() else ""


def _add_version(path: Path, meta: dict, text: str, note: str, source: str) -> int:
    version = len(meta["history"]) + 1
    (path / VERSIONS).mkdir(exist_ok=True)
    (path / VERSIONS / f"v{version}.md").write_text(text, encoding="utf-8")
    (path / PROTOCOL).write_text(text, encoding="utf-8")
    meta["history"].append({"version": version, "at": _now(), "note": note, "source": source})
    _save_meta(path, meta)
    return version


def _keep_hand_edits(path: Path, meta: dict) -> None:
    """Record LAB_PROTOCOL.md as a version if it was edited by hand since the last version."""
    current = _protocol(path)
    last = path / VERSIONS / f"v{len(meta['history'])}.md"
    if current.strip() and current != (last.read_text(encoding="utf-8") if last.is_file() else ""):
        _add_version(path, meta, current, "edited by hand", "LAB_PROTOCOL.md")


def _protocol_text(protocol: str) -> tuple[str, str] | str:
    """(text, source) from a library file name or Markdown text, or an error string."""
    if "\n" in protocol or protocol.lstrip().startswith("#"):
        return protocol, "written by the agent"
    path = library_protocol(protocol)
    if not path.is_file():
        return f"Error: no protocol named {protocol} in the library. Use list_protocols, or pass the Markdown text."
    return path.read_text(encoding="utf-8"), f"protocols/{path.name}"


def create_project(name: str, description: str = "", protocol: str = "", skill: str = "") -> str:
    """Create a research project with its own lab protocol, the persona of all work in the project.

    Args:
        name: the project's name, e.g. "Neuron-astrocyte co-culture".
        description: one or two sentences on the project's aim.
        protocol: a protocol file name from list_protocols, or the full protocol in Markdown; empty
            to add it later with update_project_protocol.
        skill: the matching research-project skill (a folder under skills/projects/), if any.
    """
    project = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48]
    if not project:
        return "Error: give the project a name."
    path = projects_root() / project
    if path.exists():
        return f"Error: project {project} already exists. Use read_project or update_project_protocol."
    if skill and not (skills_root() / "projects" / skill / "SKILL.md").is_file():
        return f"Error: no project skill named {skill} under skills/projects/."
    resolved = _protocol_text(protocol) if protocol else ("", "")
    if isinstance(resolved, str):
        return resolved
    path.mkdir(parents=True)
    meta = {"id": project, "name": name, "description": description, "skill": skill, "created": _now(),
            "history": []}
    _save_meta(path, meta)
    if resolved[0]:
        _add_version(path, meta, resolved[0], "first version", resolved[1])
    status = "Its protocol is version 1." if resolved[0] else "Add its protocol with update_project_protocol."
    return (f"Created project {project} at {path}. {status} To work in it at the desk, open that folder as "
            "a workspace; every session there follows the project's protocol.")


def list_projects() -> str:
    """List the research projects with their current protocol version and folder."""
    root = projects_root()
    rows = []
    for path in sorted(root.glob(f"*/{META}")) if root.is_dir() else []:
        meta = _meta(path.parent)
        title = _title(_protocol(path.parent), "no protocol yet")
        rows.append(f"- {meta['id']}: {meta['name']} | protocol v{len(meta['history'])}: {title} | {path.parent}")
    return "\n".join(rows) or "No projects yet. Create one with create_project."


def read_project(project: str) -> str:
    """Read a project: its aim, its current lab protocol and the protocol's version history.

    Args:
        project: project id from list_projects.
    """
    path = project_dir(project)
    if path is None:
        return f"Error: no project {project}. Use list_projects."
    meta = _meta(path)
    history = "\n".join(f"- v{h['version']} ({h['at'][:10]}, {h['source']}): {h['note']}" for h in meta["history"])
    return (f"# Project {meta['name']} ({meta['id']})\n{meta.get('description', '')}\n"
            f"Skill: {meta.get('skill') or 'none'}\nFolder: {path}\n\n## Protocol history\n{history or '- none yet'}"
            f"\n\n## Current protocol\n{_protocol(path) or '(none yet)'}")


def update_project_protocol(project: str, content: str, note: str) -> str:
    """Save a new version of a project's lab protocol. Every version is kept.

    Args:
        project: project id from list_projects.
        content: the complete revised protocol in Markdown (not a diff).
        note: what changed and why, in one or two sentences.
    """
    path = project_dir(project)
    if path is None:
        return f"Error: no project {project}. Use list_projects."
    if not content.strip():
        return "Error: the protocol is empty."
    meta = _meta(path)
    _keep_hand_edits(path, meta)
    if content == _protocol(path):
        return f"Error: this is already version {len(meta['history'])} of the protocol."
    version = _add_version(path, meta, content, note or "revised", "written by the agent")
    if app_session.get("project") == meta["id"]:
        load_into_session(meta["id"])
    return (f"Project {meta['id']}: protocol version {version} saved. "
            "Sessions in the project use it from their next step.")


def persona(project: str) -> str:
    """The project's prompt section: what the project is and its protocol (the agent's persona for
    work in the project), then what the project has learned. desk/plugin/index.js renders the same."""
    path = project_dir(project)
    if path is None:
        return ""
    meta, text = _meta(path), _protocol(path)
    if len(text) > PROTOCOL_CHARS:
        text = text[:PROTOCOL_CHARS] + f"\n[... the rest is in {path / PROTOCOL}]"
    memory = (path / MEMORY).read_text(encoding="utf-8").strip() if (path / MEMORY).is_file() else ""
    return "\n\n".join(part for part in [
        f"# Project: {meta['name']}\n"
        f"This work belongs to the project \"{meta['name']}\" (project id: {meta['id']}). "
        f"{meta.get('description', '')}\n"
        "The project's lab protocol below is your persona for this work: plan, answer and check against it, "
        "and say when a request departs from it. Change it only with update_project_protocol "
        f"(project=\"{meta['id']}\"), which keeps every version.",
        f"## Lab protocol (version {len(meta['history'])})\n\n{text}" if text else "## Lab protocol\n\nNone yet.",
        f"## What this project has learned\n\n{memory}" if memory else "",
    ] if part)


def load_into_session(project: str, session=None) -> str | None:
    """Make a project the session's project: its protocol becomes the active protocol (the keys the
    AR gateway reads). During a live AR session a different protocol is staged, as for
    activate_protocol. Returns an error message, or None."""
    session = app_session if session is None else session
    path = project_dir(project)
    if path is None:
        return f"Error: no project {project}."
    text = _protocol(path)
    session["project"] = path.name
    live = session.get("observer_ws_agent") is not None
    if live and text.strip() != (session.get("current_protocol_text") or "").strip():
        session["staged_protocol_text"] = text
        return None
    session["current_protocol_text"] = text
    session["current_protocol_filename"] = f"projects/{path.name}/{PROTOCOL}"
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m labtools projects")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    show = sub.add_parser("show")
    show.add_argument("project")
    create = sub.add_parser("create")
    create.add_argument("name")
    create.add_argument("--description", default="")
    create.add_argument("--protocol", default="", help="a file in protocols/")
    create.add_argument("--skill", default="")
    args = parser.parse_args(argv)
    if args.command == "list":
        print(list_projects())
    elif args.command == "show":
        print(read_project(args.project))
    else:
        print(create_project(args.name, args.description, args.protocol, args.skill))


if __name__ == "__main__":
    main()
