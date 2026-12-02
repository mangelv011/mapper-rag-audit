"""Does ranking by cosine similarity inside Mapper's marked regions help? (post hoc)

The Mapper selector ranks its candidates by (affected tier, new chunks in the node), so many
questions tie and a small budget cuts through the tie by question id. This script adds a
similarity key, computed in the original 384-dimensional embedding space, and compares:

- mapper:            current key (tier, -new chunks in node)
- mapper_close:      (tier, -similarity of a correct chunk to the nearest new chunk, -new chunks)
- mapper_close_only: Mapper only filters; candidates ranked by that similarity alone
- mapper_qclose:     (tier, -similarity of the question embedding to the nearest new chunk)
- nearest_neighbours: the baseline from the main experiment, for reference
- question_sim:      every question ranked by question-to-new-chunk similarity, no Mapper
                     (control: does Mapper's filter add anything to the question key?)

Usage:
    python experiments/mapper_closeness.py                    # seeds 0-9
    python experiments/mapper_closeness.py --seeds $(seq 0 99) --workers 8
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main_experiment import ensure_ingestions  # noqa: E402

from mapper_rag_audit.baselines import (  # noqa: E402
    NearestNeighboursSelector,
    _unit_rows,
    candidates,
    new_chunk_rows,
)
from mapper_rag_audit.data import Corpus, load_corpus  # noqa: E402
from mapper_rag_audit.experiment import (  # noqa: E402
    ExperimentRun,
    export_runs_csv,
    load_runs_csv,
    rank_selector_with_scores,
    score_ranking,
)
from mapper_rag_audit.graph_diff import Rules, diff_graphs  # noqa: E402
from mapper_rag_audit.mapper import MapperConfig, build_corpus_graph, fit_corpus  # noqa: E402
from mapper_rag_audit.robustness import difference_interval  # noqa: E402
from mapper_rag_audit.traps import TRAP_TYPES, default_ingestion_dir, load_ingestion  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [15, 30, 60]
SELECTORS = [
    "mapper",
    "mapper_close",
    "mapper_close_only",
    "mapper_qclose",
    "nearest_neighbours",
    "question_sim",
]

_STATE: dict = {}


def _init(data_dir: Path) -> None:
    corpus = load_corpus(data_dir)
    params = fit_corpus(corpus, MapperConfig())
    _STATE.update(
        data_dir=data_dir,
        corpus=corpus,
        params=params,
        graph_before=build_corpus_graph(corpus, params),
    )


def _rankings(before: Corpus, after: Corpus, graph_before, graph_after) -> dict[str, list[str]]:
    questions = [q.question_id for q in before.questions]
    pool = candidates(before, questions)
    new_rows = new_chunk_rows(before, after)
    if not pool or not new_rows:
        return {name: [] for name in SELECTORS}
    new_ids = {after.chunks[i].chunk_id for i in new_rows}

    unit = _unit_rows(after.embeddings)
    new_unit = unit[new_rows]
    chunk_close = dict(zip((c.chunk_id for c in after.chunks), (unit @ new_unit.T).max(axis=1)))
    q_row = {q.question_id: i for i, q in enumerate(before.questions)}
    q_unit = _unit_rows(before.question_embeddings)
    q_close_all = (q_unit @ new_unit.T).max(axis=1)
    q_close = {q: float(q_close_all[q_row[q]]) for q in pool}

    diff = diff_graphs(graph_before, graph_after, new_ids, Rules())
    keys: dict[str, dict[str, tuple]] = {n: {} for n in SELECTORS}
    for q in pool:
        correct = set(before.qrels[q])
        holders = [v for v in diff.marked if graph_after.nodes[v] & correct]
        keys["question_sim"][q] = (-q_close[q], q)
        if not holders:
            continue
        tier = 0 if any(v in diff.affected for v in holders) else 1
        most_new = max(diff.new_chunk_counts[v] for v in holders)
        near = max(float(chunk_close.get(c, -1.0)) for c in correct)
        keys["mapper"][q] = (tier, -most_new, q)
        keys["mapper_close"][q] = (tier, -near, -most_new, q)
        keys["mapper_close_only"][q] = (-near, q)
        keys["mapper_qclose"][q] = (tier, -q_close[q], q)

    out = {n: sorted(k, key=k.__getitem__) for n, k in keys.items() if n != "nearest_neighbours"}
    out["nearest_neighbours"], _ = rank_selector_with_scores(
        NearestNeighboursSelector(m=10, name="nearest_neighbours"), before, after, questions
    )
    return out


def _run_one(job: tuple[str, int, int]) -> list[ExperimentRun]:
    trap_type, seed, n_traps = job
    before = _STATE["corpus"]
    ing = load_ingestion(
        default_ingestion_dir(_STATE["data_dir"], trap_type, n_traps, seed), before=before
    )
    graph_after = build_corpus_graph(ing.after, _STATE["params"])
    rankings = _rankings(before, ing.after, _STATE["graph_before"], graph_after)
    runs = []
    for name, ranked in rankings.items():
        runs.extend(
            score_ranking(
                name,
                trap_type,
                seed,
                ranked,
                list(range(len(ranked))),  # tie sizes are not used here
                ing.broken_questions,
                ing.target_questions,
                BUDGETS,
            )
        )
    return runs


def report(runs: list[ExperimentRun]) -> str:
    seeds = sorted({r.seed for r in runs})
    lines = [f"Seeds: {len(seeds)} ({seeds[0]}-{seeds[-1]}), ingestions: {len(seeds) * 3}", ""]
    lines.append("Break events detected (pooled over all ingestions), and targets selected:")
    lines.append(f"{'selector':<20}" + "".join(f"{'b=' + str(b):>22}" for b in BUDGETS))
    for name in SELECTORS:
        cells = []
        for b in BUDGETS:
            rs = [r for r in runs if r.selector == name and r.budget == b]
            det, brk = sum(r.detected for r in rs), sum(r.broken for r in rs)
            th, tt = sum(r.targets_hit for r in rs), sum(r.targets for r in rs)
            cells.append(f"{det:>3}/{brk:<3} {100 * det / brk:5.1f}% t{100 * th / tt:5.1f}%")
        lines.append(f"{name:<20}" + "".join(f"{c:>22}" for c in cells))
    lines += ["", "Paired difference in detection rate, pp, 95% bootstrap over seeds:"]
    pairs = [
        ("mapper_close", "mapper"),
        ("mapper_qclose", "mapper"),
        ("mapper_close", "nearest_neighbours"),
        ("mapper_qclose", "nearest_neighbours"),
        ("mapper_close_only", "nearest_neighbours"),
        ("mapper_qclose", "question_sim"),
    ]
    for a, b_ in pairs:
        cells = []
        for b in BUDGETS:
            d, lo, hi = difference_interval(runs, a, b_, b)
            cells.append(f"b={b}: {d:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")
        lines.append(f"{a} - {b_}:".ljust(42) + "   ".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument(
        "--results-dir", type=Path, default=REPO_ROOT / "results" / "mapper_closeness"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-traps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    runs_csv = args.results_dir / "runs.csv"

    if not args.report_only:
        t0 = time.perf_counter()
        ensure_ingestions(args.data_dir, list(TRAP_TYPES), args.seeds, n_traps=args.n_traps)
        print(f"Ingestions ready in {time.perf_counter() - t0:.0f}s", flush=True)
        jobs = [(t, s, args.n_traps) for s in args.seeds for t in TRAP_TYPES]
        runs: list[ExperimentRun] = []
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.data_dir,)) as ex:
            for i, rs in enumerate(ex.map(_run_one, jobs), 1):
                runs.extend(rs)
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} ingestions, {time.perf_counter() - t0:.0f}s", flush=True)
        args.results_dir.mkdir(parents=True, exist_ok=True)
        export_runs_csv(runs, runs_csv)
    runs = load_runs_csv(runs_csv)
    text = report(runs)
    (args.results_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
