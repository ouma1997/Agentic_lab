"""Run analysis code out of process, with a timeout, in the session's working folder.

The agent's code never runs inside the server process. Set AGENTIC_LAB_PYTHON to use another
interpreter (e.g. an environment with Cellpose and torch for image analysis). Child processes get
src/ on their path, so skill scripts can use the lab's models (runtime.providers, models.yaml), and
matplotlib's non-interactive backend: run_python saves the figures code draws but does not save.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from labtools.evolution import skills_root
from utils.session_artifacts import data_root, repo_root

_MAX_OUTPUT = 6000


def work_dir() -> Path:
    """Folder where analysis code runs and writes its outputs (one per session)."""
    try:
        from utils.session_artifacts import get_agent_session_dir

        path = Path(get_agent_session_dir("analysis"))
    except Exception:
        path = data_root() / "output" / "analysis"
    path.mkdir(parents=True, exist_ok=True)
    return path


_DATA_DIRS = ("output", "protocols", "context", "saved_chats")


def real_path(path: str) -> str:
    """Map an agent's virtual path (/skills/..., /output/..., /protocols/...) to a real one."""
    parts = path.lstrip("/").split("/", 1)
    if path.startswith("/") and parts[0] == "skills" and len(parts) == 2:
        return str(skills_root() / parts[1])
    if path.startswith("/") and parts[0] in _DATA_DIRS:
        return str(data_root() / path.lstrip("/"))
    return path


def _env() -> dict[str, str]:
    src = str(repo_root() / "src")
    path = os.pathsep.join(p for p in (src, os.getenv("PYTHONPATH", "")) if p)
    return {**os.environ, "PYTHONPATH": path, "MPLBACKEND": "Agg"}


def _run(argv: list[str], timeout: int, cwd: Path, *, watch: bool) -> str:
    """Run argv in cwd. With watch, also report files created in cwd (skill scripts print theirs)."""
    before = {p for p in cwd.rglob("*") if p.is_file()} if watch else set()
    try:
        done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=_env())
    except subprocess.TimeoutExpired:
        return f"Error: timed out after {timeout} s."
    new = sorted(str(p) for p in cwd.rglob("*") if p.is_file() and p not in before) if watch else []
    out = (done.stdout + ("\n[stderr]\n" + done.stderr if done.stderr.strip() else "")).strip()
    if len(out) > _MAX_OUTPUT:
        out = "[... output truncated ...]\n" + out[-_MAX_OUTPUT:]
    status = "ok" if done.returncode == 0 else f"error (exit code {done.returncode})"
    files = ("\nNew files:\n" + "\n".join(new)) if new else ""
    return f"[{status}] working folder: {cwd}\n{out}{files}"


def _python() -> str:
    return os.getenv("AGENTIC_LAB_PYTHON") or sys.executable


# How run_python starts the code: run the script unchanged (tracebacks keep its line numbers), then,
# if it drew matplotlib figures but wrote no image file, save the open figures as figure_<n>.png,
# so a plot is never lost for want of savefig().
_BOOT = """import os, runpy, sys
images = lambda: {f for f in os.listdir('.') if f.lower().endswith(('.png', '.jpg', '.svg', '.pdf'))}
before = images()
runpy.run_path(sys.argv[1], run_name='__main__')
plt = sys.modules.get('matplotlib.pyplot')
if plt is not None and not images() - before:
    for n in plt.get_fignums():
        plt.figure(n).savefig(f'figure_{n}.png', dpi=150, bbox_inches='tight')
        print(f'Saved figure_{n}.png')
"""


def run_python(code: str, timeout: int = 300) -> str:
    """Run Python code in a separate process and return its output and the files it created.

    The working folder is the session's analysis folder: save figures and tables there; figures
    drawn but not saved are saved as figure_<n>.png. Use print() for results you want to see.

    Args:
        code: a complete Python script.
        timeout: seconds before the run is stopped (max 1800).
    """
    cwd = work_dir()
    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix=".run_", delete=False, dir=cwd) as handle:
        handle.write(code)
        script = handle.name
    try:
        return _run([_python(), "-c", _BOOT, script], min(max(timeout, 1), 1800), cwd, watch=True)
    finally:
        Path(script).unlink(missing_ok=True)


def run_skill_script(script: str, arguments: list[str] | None = None, timeout: int = 600, folder: str = "") -> str:
    """Run a script that ships with a skill, e.g. "protocol-scheduling/scripts/gantt.py".

    It runs from the lab's data folder, so paths like output/... or /output/... both work. Given
    a folder, it runs there instead, and output/... and /output/... are inside that folder.

    Args:
        script: path of the script relative to the skills folder; the topics/ or projects/ group
            may be omitted.
        arguments: command-line arguments (file paths, options).
        timeout: seconds before the run is stopped (max 3600).
        folder: absolute path of the folder to run in (at the desk: your working folder).
    """
    cwd = Path(folder) if folder else data_root()
    if not (cwd.is_absolute() and cwd.is_dir()):
        return f"Error: folder must be an existing absolute path, not {folder!r}."
    root = skills_root()
    rel = script.lstrip("/").removeprefix("skills/")
    candidates = [root / rel] + [p / rel for p in root.iterdir() if p.is_dir()]
    path = next((p.resolve() for p in candidates if p.is_file()), None)
    if path is None or path.suffix != ".py" or root.resolve() not in path.parents or path.parent.name != "scripts":
        return f"Error: no skill script {script}. Scripts live in skills/<group>/<skill>/scripts/."
    # The parameter is not called `args`: LangChain renames that one when it builds a tool.
    def resolve(arg: str) -> str:
        return str(cwd / arg.lstrip("/")) if folder and arg.startswith("/output/") else real_path(arg)

    argv = [_python(), str(path), *(resolve(a) for a in (arguments or []))]
    return _run(argv, min(max(timeout, 1), 3600), cwd, watch=False)
