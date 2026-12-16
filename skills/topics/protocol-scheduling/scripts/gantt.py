"""Draw a protocol schedule (JSON) as a Gantt chart PNG.

Usage: python gantt.py schedule.json [out.png]

JSON: {"title": str, "time_unit": "hour" | "day",
       "tasks": [{"name", "phase", "start", "duration", "hands_on"}]}
Spans longer than three days are drawn in days, whatever time_unit says. Hands-on bars are
solid, waiting bars hatched. Prints the output path and a one-line summary.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIELDS = (("name", str), ("phase", str), ("start", (int, float)), ("duration", (int, float)),
          ("hands_on", bool))


def validate(plan: dict) -> list[str]:
    errors = []
    if plan.get("time_unit") not in ("hour", "day"):
        errors.append('time_unit must be "hour" or "day"')
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return errors + ["tasks must be a non-empty list"]
    for i, task in enumerate(tasks):
        for key, kind in FIELDS:
            if not isinstance(task.get(key), kind) or (kind is not bool and isinstance(task.get(key), bool)):
                errors.append(f"tasks[{i}].{key} is missing or has the wrong type")
        if isinstance(task.get("duration"), (int, float)) and task["duration"] <= 0:
            errors.append(f"tasks[{i}].duration must be > 0")
    return errors


def to_hours(plan: dict) -> list[dict]:
    factor = 24 if plan["time_unit"] == "day" else 1
    return [{**t, "start": t["start"] * factor, "duration": t["duration"] * factor} for t in plan["tasks"]]


def main() -> None:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".png")
    plan = json.loads(src.read_text())
    errors = validate(plan)
    if errors:
        sys.exit("Invalid schedule:\n- " + "\n- ".join(errors))

    tasks = to_hours(plan)
    span = max(t["start"] + t["duration"] for t in tasks) - min(t["start"] for t in tasks)
    scale, unit = (24, "days") if span > 72 else (1, "hours")
    phases = list(dict.fromkeys(t["phase"] for t in tasks))
    colors = {p: plt.cm.tab10(i % 10) for i, p in enumerate(phases)}

    fig, ax = plt.subplots(figsize=(11, 0.4 * len(tasks) + 1.6))
    for row, task in enumerate(tasks):
        width = max(task["duration"] / scale, span / scale / 300)    # very short steps stay visible
        ax.barh(row, width, left=task["start"] / scale, color=colors[task["phase"]],
                hatch=None if task["hands_on"] else "//", edgecolor="black", linewidth=0.4)
    ax.set_yticks(range(len(tasks)), [t["name"] for t in tasks], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"Time ({unit})")
    ax.set_title(plan.get("title", "Protocol schedule"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[p]) for p in phases]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black"),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="//")]
    ax.legend(handles, phases + ["hands-on", "waiting"], fontsize=7, loc="upper left",
              bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)

    hands_on = sum(t["duration"] for t in tasks if t["hands_on"])
    print(f"Saved {out}: {len(tasks)} tasks in {len(phases)} phases; span {span / scale:.1f} {unit}; "
          f"hands-on {hands_on:.1f} h")


if __name__ == "__main__":
    main()
