"""Robustness check of the main experiment over many seeds (#31).

Reads the committed runs and broken questions and writes the report table.

Usage:
    python experiments/robustness.py                      # from results/robustness/
    python experiments/robustness.py --runs R --from-data data   # after a new full run
    python experiments/robustness.py --without 1049 1196 1197
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from mapper_rag_audit.experiment import load_runs_csv
from mapper_rag_audit.robustness import (
    COMPARISONS,
    SELECTORS,
    difference_interval,
    format_robustness_table,
    load_detections_csv,
    read_break_events,
    without_questions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results" / "robustness"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=RESULTS / "runs.csv")
    parser.add_argument("--events", type=Path, default=RESULTS / "broken_questions.csv")
    parser.add_argument(
        "--from-data",
        type=Path,
        help="Data directory whose ingestions rewrite the broken questions file",
    )
    parser.add_argument(
        "--table", type=Path, default=REPO_ROOT / "report" / "figures" / "robustness_table.tex"
    )
    parser.add_argument("--detections", type=Path, default=RESULTS / "detections.csv")
    parser.add_argument(
        "--without", nargs="+", help="Print the differences without these questions and stop"
    )
    args = parser.parse_args()

    runs = load_runs_csv(args.runs)
    if args.without:
        detections = load_detections_csv(args.detections)
        kept = without_questions(runs, detections, set(args.without))
        for budget in sorted({run.budget for run in kept}):
            for other, name in COMPARISONS.items():
                diff, low, high = difference_interval(kept, "mapper", other, budget)
                print(f"budget {budget}, Mapper - {name}: {diff:+.1f} [{low:+.1f}, {high:+.1f}]")
        for selector in SELECTORS:
            for budget in sorted({run.budget for run in kept}):
                rows = [r for r in kept if r.selector == selector and r.budget == budget]
                found, broken = sum(r.detected for r in rows), sum(r.broken for r in rows)
                print(f"{selector}, budget {budget}: {found}/{broken}")
        return
    if args.from_data:
        with args.events.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["trap_type", "seed", "question_id"])
            writer.writerows(read_break_events(args.from_data, runs))
    with args.events.open(encoding="utf-8") as f:
        events = [
            (row["trap_type"], int(row["seed"]), row["question_id"]) for row in csv.DictReader(f)
        ]

    table = format_robustness_table(runs, events)
    args.table.write_text(table, encoding="utf-8", newline="\n")
    print(table)


if __name__ == "__main__":
    main()
