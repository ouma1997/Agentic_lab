"""Standard metrics of an islet perifusion trace, optionally recorded in the project's ledger.

    perifusion_metrics.py <trace.csv> --phases baseline=20-29,g3=61-80,g16=81-100,kcl=141-160
        [--columns 3] [--analyte insulin] [--ratios si=g16/g3,g16_of_kcl=g16+/kcl+]
        [--sample R123] [--record --project <id> [--labels "status=T2D;hba1c=6.6"]]

The CSV has the time (min) in its first column. --columns picks the value columns (1-based
positions or exact header names, comma-separated); they are replicates and are averaged. Without
it, every column after the first that holds numbers is a replicate. Rows whose time is not a number
(a units row) and cells that are not numbers ("undetectable") are left out.
The phases are the protocol's windows in minutes, inclusive; take them from the protocol and keep
them, the columns and the analyte the same for every sample of a project: the ledger only compares
samples with the same assay ("perifusion <analyte> [<phases>]"). baseline is required.
Metrics, on the mean of the replicates (baseline = its mean over the baseline window):
    baseline
    <phase>_mean, <phase>_peak    for every other phase
    <phase>_auc                   area above baseline (trapezoid), in units x min of the data
    <ratio>                       each --ratios entry, a ratio of phase means: "g16/g3" is the mean
                                  in g16 over the mean in g3 (a stimulation index); a "+" takes the
                                  mean above baseline: "g16+/kcl+" is the glucose response as a
                                  fraction of the KCl response. Ratios do not depend on the assay's
                                  scale, so they compare preparations of different size or yield.
Prints the metrics (also per replicate) and writes <sample>_perifusion_metrics.json. With --record
the mean's metrics go to the project's ledger (memory.ledger), with --labels if given; the
lab can then place the sample in its history with compare_to_lab.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_phases(text: str) -> dict[str, tuple[float, float]]:
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, span = part.split("=")
        start, end = span.split("-")
        out[name.strip()] = (float(start), float(end))
    if "baseline" not in out:
        raise ValueError("--phases needs a baseline window, e.g. baseline=20-29")
    return out


def parse_ratios(text: str, phases: dict) -> dict[str, tuple[str, str]]:
    out = {}
    for part in filter(None, (p.strip() for p in (text or "").split(","))):
        name, spec = part.split("=")
        num, den = spec.split("/")
        for p in (num, den):
            if p.strip().rstrip("+") not in phases:
                raise ValueError(f"ratio {name}: no phase {p.strip().rstrip('+')!r} in --phases")
        out[name.strip()] = (num.strip(), den.strip())
    return out


def metrics(t: np.ndarray, y: np.ndarray, phases: dict, ratios: dict) -> dict[str, float]:
    ok = ~np.isnan(y)

    def window(name):
        a, b = phases[name]
        m = ok & (t >= a) & (t <= b)
        return t[m], y[m]
    base_values = window("baseline")[1]
    base = float(np.mean(base_values)) if len(base_values) else math.nan
    out = {"baseline": base}
    means = {"baseline": base}
    for name in phases:
        if name == "baseline":
            continue
        x, v = window(name)
        means[name] = float(np.mean(v)) if len(v) else math.nan
        out[f"{name}_mean"] = means[name]
        out[f"{name}_peak"] = float(np.max(v)) if len(v) else math.nan
        out[f"{name}_auc"] = float(np.trapezoid(v - base, x)) if len(x) > 1 else math.nan
    for name, (num, den) in ratios.items():
        def level(p):
            return means[p.rstrip("+")] - (base if p.endswith("+") else 0.0)
        top, bottom = level(num), level(den)
        out[name] = top / bottom if bottom and math.isfinite(bottom) and bottom > 0 else math.nan
    return {k: round(v, 6) for k, v in out.items()}


def columns(table: pd.DataFrame, spec: str) -> pd.DataFrame:
    if not spec:
        values = table.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        return values.loc[:, values.notna().any()]
    picked = []
    for item in (s.strip() for s in spec.split(",")):
        if item.isdigit():
            picked.append(table.columns[int(item) - 1])
        elif item in table.columns:
            picked.append(item)
        else:
            raise ValueError(f"no column {item!r}; the columns are {list(table.columns)}")
    return table[picked].apply(pd.to_numeric, errors="coerce")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trace")
    parser.add_argument("--phases", required=True, help="baseline=20-29,g16=81-100,... (minutes, inclusive)")
    parser.add_argument("--columns", default="", help="value columns: 1-based positions or names (replicates)")
    parser.add_argument("--analyte", default="value", help="what the columns measure, e.g. insulin")
    parser.add_argument("--ratios", default="", help='e.g. "si=g16/g3,g16_of_kcl=g16+/kcl+"')
    parser.add_argument("--sample", default="", help="sample id (default: the file name)")
    parser.add_argument("--record", action="store_true", help="record the metrics in the project's ledger")
    parser.add_argument("--project", default="", help="project id, for --record")
    parser.add_argument("--labels", default="", help='what is known about the sample, "key=value;key=value"')
    args = parser.parse_args()
    try:
        phases = parse_phases(args.phases)
        ratios = parse_ratios(args.ratios, phases)
        table = pd.read_csv(args.trace, encoding="utf-8-sig", encoding_errors="replace")
        values = columns(table, args.columns)
    except (ValueError, OSError) as exc:
        sys.exit(f"Error: {exc}")
    t = pd.to_numeric(table.iloc[:, 0], errors="coerce")
    keep = t.notna()
    t, values = t[keep].to_numpy(float), values[keep]
    values = values.loc[:, values.notna().any()]
    if values.empty:
        sys.exit("Error: no value column with numbers.")
    sample = args.sample or Path(args.trace).stem
    mean = metrics(t, values.mean(axis=1).to_numpy(float), phases, ratios)
    per_rep = {str(c): metrics(t, values[c].to_numpy(float), phases, ratios) for c in values} \
        if len(values.columns) > 1 else {}
    assay = f"perifusion {args.analyte} [" + ",".join(f"{k}={a:g}-{b:g}" for k, (a, b) in phases.items()) + "]"
    print(f"{sample}: {len(values.columns)} column(s) ({', '.join(map(str, values.columns))}); {assay}")
    print(f"{'metric':20s} {'mean of columns':>16s} " + " ".join(f"{c[:14]:>14s}" for c in per_rep))
    for k, v in mean.items():
        print(f"{k:20s} {v:16.4g} " + " ".join(f"{per_rep[c][k]:14.4g}" for c in per_rep))
    out = Path(f"{sample}_perifusion_metrics.json")
    out.write_text(json.dumps({"sample": sample, "assay": assay, "metrics": mean, "columns": per_rep}, indent=1))
    print(f"Wrote {out.resolve()}")
    if args.record:
        if not args.project:
            sys.exit("Error: --record needs --project <id>.")
        try:
            from labtools.projects import project_dir
            from memory.ledger import Ledger
        except ImportError:
            sys.exit("Error: --record runs inside the lab (run_skill_script), where the lab's code is on the path.")
        path = project_dir(args.project)
        if path is None:
            sys.exit(f"Error: no project {args.project}.")
        labels = dict(p.split("=", 1) for p in filter(None, (s.strip() for s in args.labels.split(";"))))
        with Ledger(path) as ledger:
            ledger.record(sample, assay, mean, {k.strip(): v.strip() for k, v in labels.items()},
                          source=str(Path(args.trace).name))
            n = len(ledger.rows(assay))
        print(f"Recorded {sample} in project {args.project}'s ledger ({n} samples of this assay). "
              f"Compare it with the lab's history: compare_to_lab(sample=\"{sample}\").")


if __name__ == "__main__":
    main()
