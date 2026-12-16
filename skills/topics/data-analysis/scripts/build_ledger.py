"""Record a set of earlier samples in the project's ledger with one standard measurement, then refresh the
project's MEMORY.md so that every later session sees the lab's reference.

    build_ledger.py <sheet.csv> --project <id> --label-columns status <measurement arguments>
    e.g. build_ledger.py output/history.csv --project islet-perifusion-qc --label-columns status \
             --phases baseline=20-29,g3=61-80,g16=81-100,kcl=141-160 --columns 3 --analyte insulin \
             --ratios si=g16/g3,g16_of_kcl=g16+/kcl+

The sheet (CSV) has one row per sample: `sample` (its id), `file` (its data file: absolute, or relative to the
sheet's folder) and the label columns named by --label-columns (what the lab knows about the sample, e.g. the
donor's diabetes status; an empty cell is not a label). Label only by what the lab compares by: the ledger
groups the reference by the label most samples carry.

Every file is measured by perifusion_metrics.py with the same measurement arguments (everything after the
options above: --phases, --columns, --analyte, --ratios), so every row of the ledger is measured the same way.
The per-sample JSON files go to ./ledger_build/. Prints one line per sample, the failures, the count per label
value, the assay and the lab's reference.
"""

import argparse
import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

MEASURE = Path(__file__).with_name("perifusion_metrics.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet", help="CSV with the columns sample, file and the label columns")
    parser.add_argument("--project", required=True, help="project id (its ledger receives the samples)")
    parser.add_argument("--label-columns", default="", help="sheet columns recorded as labels, comma-separated")
    args, measurement = parser.parse_known_args()
    if "--phases" not in measurement:
        sys.exit("Error: give the standard measurement (--phases ..., and --columns, --analyte, --ratios as the "
                 "protocol states them) after the options.")
    if any(a in measurement for a in ("--record", "--project", "--labels", "--sample")):
        sys.exit("Error: --record, --project, --labels and --sample are set per sample by this script.")
    sheet = Path(args.sheet)
    with sheet.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    label_columns = [c.strip() for c in args.label_columns.split(",") if c.strip()]
    missing = {"sample", "file", *label_columns} - set(rows[0] if rows else {})
    if missing:
        sys.exit(f"Error: the sheet has no column(s) {sorted(missing)}.")
    if len({r["sample"] for r in rows}) != len(rows):
        sys.exit("Error: sample ids in the sheet are not unique.")

    work = Path("ledger_build")
    work.mkdir(exist_ok=True)
    done, failed, labels_seen = [], [], Counter()
    for r in rows:
        path = Path(r["file"])
        path = path if path.is_absolute() else sheet.parent / path
        labels = {c: r[c].strip() for c in label_columns if r.get(c, "").strip()}
        run = subprocess.run([sys.executable, str(MEASURE), str(path.resolve()), *measurement, "--sample", r["sample"],
                              "--record", "--project", args.project,
                              "--labels", ";".join(f"{k}={v}" for k, v in labels.items())],
                             cwd=work, capture_output=True, text=True)
        last = (run.stdout.strip().splitlines() or [""])[-1]
        if run.returncode or not last.startswith("Recorded"):
            failed.append((r["sample"], (run.stderr.strip() or last)[-200:]))
            print(f"{r['sample']}: FAILED")
            continue
        done.append(r["sample"])
        labels_seen.update(f"{k}={v}" for k, v in labels.items())
        print(f"{r['sample']}: recorded" + (f" ({', '.join(f'{k}={v}' for k, v in labels.items())})" if labels else ""))

    print(f"\n{len(done)} of {len(rows)} samples recorded in project {args.project}'s ledger; {len(failed)} failed.")
    for sample, why in failed:
        print(f"- {sample}: {why}")
    if labels_seen:
        print("Labels: " + ", ".join(f"{k} n={n}" for k, n in sorted(labels_seen.items())))
    if not done:
        sys.exit(1)
    try:
        from labtools.projects import project_dir
        from memory.findings import FindingStore
        from memory.ledger import Ledger
    except ImportError:
        sys.exit("Error: run inside the lab (run_skill_script), where the lab's code is on the path.")
    path = project_dir(args.project)
    with FindingStore(path) as store:
        digest = store.write_digest()
    with Ledger(path) as ledger:
        assay = ledger.get(done[0])["assay"]
        print(f"Assay: {assay} ({len(ledger.rows(assay))} samples in the ledger)\n")
        print(ledger.reference(assay, by=label_columns[0] if label_columns else None))
    print(f"\nThe project's MEMORY.md ({digest}) now holds this reference; every session of the project reads it.")


if __name__ == "__main__":
    main()
