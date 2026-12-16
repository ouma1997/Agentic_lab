"""Inventory the outputs a report can draw on: figures, tables and results written recently.

Usage: python collect_session.py [--root output] [--hours 24]

Prints the files grouped by kind, newest first, with their size and time, and writes the same
inventory as JSON to <root>/reports/inventory_<timestamp>.json.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

KINDS = {
    "figures": {".png", ".jpg", ".jpeg", ".svg", ".pdf"},
    "tables": {".csv", ".tsv", ".xlsx"},
    "results": {".json", ".md", ".txt"},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="output")
    parser.add_argument("--hours", type=float, default=24)
    args = parser.parse_args()
    root = Path(args.root)
    cutoff = time.time() - args.hours * 3600
    inventory = {kind: [] for kind in KINDS}
    for path in root.rglob("*") if root.is_dir() else []:
        if not path.is_file() or path.name.startswith(".") or "inventory_" in path.name:
            continue
        stat = path.stat()
        if stat.st_mtime < cutoff:
            continue
        for kind, suffixes in KINDS.items():
            if path.suffix.lower() in suffixes:
                inventory[kind].append({"path": str(path), "bytes": stat.st_size,
                                        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="minutes")})
    for kind in inventory:
        inventory[kind].sort(key=lambda item: item["modified"], reverse=True)
        print(f"\n{kind} ({len(inventory[kind])}):")
        for item in inventory[kind][:60]:
            print(f"- {item['path']} ({item['modified']}, {item['bytes'] // 1024} kB)")
    out = root / "reports" / f"inventory_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(inventory, indent=1))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
