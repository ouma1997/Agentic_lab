"""Total a materials budget (JSON) and write a Markdown table and a bar chart next to it.

Usage: python budget.py budget.json

JSON: {"title": str, "currency": str,
       "items": [{"name", "category", "priority", "packs", "price_low", "price_high", "source", "catalog"?}]}
Prices are per pack; totals are packs x price. Prints the totals and the output paths.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REQUIRED = ("name", "category", "priority", "packs", "price_low", "price_high", "source")


def validate(budget: dict) -> list[str]:
    items = budget.get("items")
    if not isinstance(items, list) or not items:
        return ["items must be a non-empty list"]
    errors = []
    for i, item in enumerate(items):
        errors += [f"items[{i}].{k} is missing" for k in REQUIRED if k not in item]
        for k in ("packs", "price_low", "price_high"):
            if k in item and not (isinstance(item[k], (int, float)) and item[k] >= 0):
                errors.append(f"items[{i}].{k} must be a number >= 0")
        if all(k in item for k in ("price_low", "price_high")) and item["price_low"] > item["price_high"]:
            errors.append(f"items[{i}] price_low is above price_high")
    return errors


def main() -> None:
    src = Path(sys.argv[1])
    budget = json.loads(src.read_text())
    errors = validate(budget)
    if errors:
        sys.exit("Invalid budget:\n- " + "\n- ".join(errors))
    cur = budget.get("currency", "USD")
    rows = []
    for item in budget["items"]:
        low, high = item["packs"] * item["price_low"], item["packs"] * item["price_high"]
        rows.append({**item, "low": low, "high": high})
    rows.sort(key=lambda r: r["high"], reverse=True)
    total_low, total_high = sum(r["low"] for r in rows), sum(r["high"] for r in rows)
    by_category = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        by_category[r["category"]][0] += r["low"]
        by_category[r["category"]][1] += r["high"]
    estimated = [r["name"] for r in rows if str(r["source"]).strip().lower() == "estimate"]

    table = [f"# {budget.get('title', 'Budget')}", "",
             f"| Item | Category | Priority | Catalog | Packs | Cost ({cur}) | Source |",
             "|---|---|---|---|---|---|---|"]
    table += [f"| {r['name']} | {r['category']} | {r['priority']} | {r.get('catalog', '')} | {r['packs']:g} | "
              f"{r['low']:,.0f}-{r['high']:,.0f} | {r['source']} |" for r in rows]
    table += ["", f"**Total: {total_low:,.0f}-{total_high:,.0f} {cur}**", "",
              "| Category | Cost |", "|---|---|"]
    table += [f"| {c} | {lo:,.0f}-{hi:,.0f} |" for c, (lo, hi) in sorted(by_category.items(), key=lambda x: -x[1][1])]
    if estimated:
        table += ["", f"Priced by estimate (no source): {', '.join(estimated)}"]
    md = src.with_suffix(".md")
    md.write_text("\n".join(table) + "\n")

    cats = sorted(by_category, key=lambda c: by_category[c][1])
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(cats) + 1.5))
    ax.barh(cats, [by_category[c][1] for c in cats], color="#9ecae1", label="high")
    ax.barh(cats, [by_category[c][0] for c in cats], color="#3182bd", label="low")
    ax.set_xlabel(f"Cost ({cur})")
    ax.set_title(f"{budget.get('title', 'Budget')}: {total_low:,.0f}-{total_high:,.0f} {cur}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = src.with_suffix(".png")
    fig.savefig(png, dpi=150)

    top = ", ".join(f"{r['name']} ({r['low']:,.0f}-{r['high']:,.0f})" for r in rows[:3])
    print(f"Total {total_low:,.0f}-{total_high:,.0f} {cur} over {len(rows)} items. Largest: {top}. "
          f"Estimated prices: {len(estimated)}. Saved {md} and {png}")


if __name__ == "__main__":
    main()
