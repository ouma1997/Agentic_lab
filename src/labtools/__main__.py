"""Agentic Lab's command line: python -m labtools <group> ... (run from src/).

    projects    list | show <id> | create "<name>" --protocol <file in protocols/> [--skill <name>]
    memory      sync <project> | sync --all | show <project> | capture-ar <stream_dir> <project>
    proposals   list [--status all] | review <id> approve|reject [--note "..."]
    usage       [--days 7] [--by model|role|project|day] [--project <id>] [--json]   token use and cost
"""

import sys

from labtools import evolution, memory, projects

GROUPS = {"projects": projects.main, "memory": memory.main, "proposals": evolution.main}


def _usage(argv: list[str]) -> None:
    from runtime.usage import main as usage_main      # lazily: it reads models.yaml and the desk's logs

    usage_main(argv)


GROUPS["usage"] = _usage


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in GROUPS:
        sys.exit(__doc__)
    GROUPS[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
