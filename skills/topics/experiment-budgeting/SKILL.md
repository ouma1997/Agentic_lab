---
name: experiment-budgeting
description: Estimate the materials budget of a protocol (reagents, media, consumables, equipment) with sourced or clearly labelled prices, totals and a chart. Use when the user asks what an experiment costs, for a budget, or for a shopping list with prices.
metadata:
  include_tools: run_skill_script
---

# Experiment budgeting

## Steps

1. Read the protocol (`read_protocol()`) and confirm the scale: number of runs, wells or
   bioreactor volume, replicates. Quantities depend on it; state your assumption if the user
   gives none.
2. List the materials. For each one record:
   - `category`: reagent, growth_factor, media, consumable or equipment;
   - `priority`: essential, important or optional;
   - vendor and catalog number when the protocol gives them;
   - the quantity this experiment needs, and the pack size it is sold in.
3. Price each item:
   - use `search_sources` with `sources="web"` and the vendor and catalog number, then
     `fetch_url` for the product page;
   - record a low and a high price per pack, the currency and the source URL;
   - if search is unavailable or finds nothing, give your estimate with `"source": "estimate"`.
4. Write the budget JSON to `/output/budgets/<short_name>.json`:

   ```json
   {"title": "iPSC maintenance, 1 month", "currency": "USD",
    "items": [{"name": "Matrigel", "category": "reagent", "priority": "essential",
               "catalog": "Corning 354277", "packs": 1, "price_low": 400, "price_high": 520,
               "source": "https://..."}]}
   ```

5. Run `run_skill_script(script="experiment-budgeting/scripts/budget.py", arguments=["/output/budgets/<short_name>.json"])`.
   It writes a Markdown table and a chart next to the JSON and prints the totals.
6. Answer with:
   - the total range;
   - the three largest costs;
   - items priced by estimate;
   - the files written;
   - what is excluded (tax, shipping, shared equipment).

## Rules

- Never present an estimate as a quote. Every price has a source or the word "estimate".
- Count packs, not units: a 1 mL vial used at 2 µL per run is still one pack.
- Equipment the lab already owns is excluded unless the user asks.
