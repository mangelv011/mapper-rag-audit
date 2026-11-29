"""Measures for the stability study (#8): how much the selection of Mapper depends on its settings.

One run is one Mapper setting applied to one ingestion: the ranked list of questions the selector
returns, plus the ground truth of that ingestion. `compare_to_default` scores every run at each
budget against the run of the default setting on the same ingestion, and `summarize` pools the
scores per setting and budget.

Per run and budget:
- detected: broken questions inside the selection (#3 ground truth, #7 metric).
- targets_hit: target questions inside the selection. Each trap chunk is written against one
  target question, so a target is a question the ingestion was aimed at, broken or not. An
  ingestion of 20 chunks breaks 0 to 2 questions on SciFact, too few to compare settings with
  alone; the 20 targets give a denser signal of whether the selection lands where the ingestion
  did.
- jaccard: Jaccard index between this selection and the selection of the default setting at
  the same budget on the same ingestion. Two empty selections count as equal (1.0).
- region_jaccard: the same index on the whole candidate sets (every question with a correct
  chunk in a marked node), so it does not depend on the budget. The ranking breaks the many
  ties among candidates by question id, so a small change in the candidates can swap which
  tied questions fit in the budget; this index separates that from a change of the marked
  region itself.
- region_jaccard_random: the expected region_jaccard of two uniformly random sets of questions
  with the sizes of the two candidate sets. Larger candidate sets overlap more by chance, so
  region_jaccard is read against this size-matched baseline.

The rankings must therefore be complete (every candidate), not cut at a budget.

`summarize` adds percentile bootstrap intervals over the ingestions for the pooled detection rate,
and, given the default setting, for its paired difference with the default's (the same resampled
ingestions for every setting). Given a `cluster` of each ingestion, it adds the same intervals
resampling whole clusters: the study passes the seed, because the three trap types of a seed are
written against the same target questions and are not independent.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def expected_random_jaccard(a: int, b: int, n: int) -> float:
    """Expected Jaccard index of two independent uniformly random subsets of sizes a and b of n.

    The intersection size is hypergeometric: P(k) = C(a, k) C(n - a, b - k) / C(n, b).
    """
    if not 0 <= a <= n or not 0 <= b <= n:
        raise ValueError(f"sizes {a} and {b} must be between 0 and n = {n}")
    if a == 0 and b == 0:
        return 1.0
    total = math.comb(n, b)
    return sum(
        math.comb(a, k) * math.comb(n - a, b - k) / total * k / (a + b - k)
        for k in range(max(0, a + b - n), min(a, b) + 1)
    )


@dataclass(frozen=True)
class Run:
    setting: Hashable  # e.g. a MapperConfig
    ingestion: Hashable  # e.g. (trap_type, seed)
    ranking: Sequence[str]  # every candidate question id, best first
    broken: frozenset[str]
    targets: frozenset[str]


def compare_to_default(
    runs: Sequence[Run], default: Hashable, budgets: Sequence[int], *, n_questions: int
) -> list[dict]:
    """One row per run and budget, scored against the default setting on the same ingestion.

    n_questions is the number of questions the candidates are drawn from, for the random baseline.
    """
    base = {r.ingestion: r.ranking for r in runs if r.setting == default}
    missing = {r.ingestion for r in runs} - base.keys()
    if missing:
        raise ValueError(
            f"no run of the default setting for ingestions {sorted(map(str, missing))}"
        )
    rows = []
    for run in runs:
        region_random = expected_random_jaccard(
            len(run.ranking), len(base[run.ingestion]), n_questions
        )
        for budget in budgets:
            selected = set(run.ranking[:budget])
            rows.append(
                {
                    "setting": run.setting,
                    "ingestion": run.ingestion,
                    "budget": budget,
                    "candidates": len(run.ranking),
                    "selected": len(selected),
                    "broken": len(run.broken),
                    "detected": len(selected & run.broken),
                    "targets": len(run.targets),
                    "targets_hit": len(selected & run.targets),
                    "jaccard": jaccard(selected, base[run.ingestion][:budget]),
                    "region_jaccard": jaccard(run.ranking, base[run.ingestion]),
                    "region_jaccard_random": region_random,
                }
            )
    return rows


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def _pooled_rates(hits: np.ndarray, totals: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Pooled rate of every bootstrap resample (rows of idx); nan where a resample has no total."""
    h, t = hits[idx].sum(axis=1), totals[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(t > 0, h / t, np.nan)


def _interval(values: np.ndarray, level: float) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return math.nan, math.nan
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def _detection_intervals(
    group: dict[Hashable, dict],
    base: dict[Hashable, dict] | None,
    unit: Callable[[Hashable], Hashable],
    resamples: Callable[[int], np.ndarray],
    level: float,
) -> tuple[float, float, float, float]:
    """Bootstrap intervals of the pooled detection rate and of its paired difference with base.

    The ingestions are summed per unit, and the units are resampled with replacement.
    """
    units = sorted({unit(i) for i in group}, key=repr)
    position = {u: k for k, u in enumerate(units)}

    def per_unit(rows: dict[Hashable, dict]) -> tuple[np.ndarray, np.ndarray]:
        hits, totals = np.zeros(len(units)), np.zeros(len(units))
        for ingestion, row in rows.items():
            hits[position[unit(ingestion)]] += row["detected"]
            totals[position[unit(ingestion)]] += row["broken"]
        return hits, totals

    idx = resamples(len(units))
    rates = _pooled_rates(*per_unit(group), idx)
    ci_low, ci_high = _interval(rates, level)
    diff_low = diff_high = math.nan
    if base is not None:
        diff_low, diff_high = _interval(rates - _pooled_rates(*per_unit(base), idx), level)
    return ci_low, ci_high, diff_low, diff_high


def summarize(
    rows: Sequence[dict],
    default: Hashable | None = None,
    *,
    cluster: Callable[[Hashable], Hashable] | None = None,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> list[dict]:
    """Pool the rows per (setting, budget).

    Detection and target rates are pooled (hits summed over the ingestions, divided by the
    summed totals), because most ingestions break 0 to 2 questions and a per-ingestion rate is
    undefined at 0 and jumps between 0, 0.5 and 1. The Jaccard indices and the number of
    candidates are averaged over the ingestions, with the sample standard deviation.

    detection_ci_low/high is a percentile bootstrap interval of the pooled detection rate,
    resampling the ingestions with replacement. With `default`, detection_diff_low/high is the
    same interval for the setting's rate minus the default's, on the same resamples (paired):
    an interval that excludes 0 means the setting detects more (or fewer) broken questions than
    the default on these ingestions. Every setting must then cover the same ingestions.

    With `cluster` (a function of the ingestion), detection_cluster_ci_low/high and
    detection_cluster_diff_low/high are the same intervals resampling whole clusters of
    ingestions instead, for ingestions that are not independent. Without it they are nan.
    """
    groups: dict[tuple, dict[Hashable, dict]] = {}
    for row in rows:
        group = groups.setdefault((row["setting"], row["budget"]), {})
        if row["ingestion"] in group:
            raise ValueError(f"two rows for ingestion {row['ingestion']!r}")
        group[row["ingestion"]] = row

    cache: dict[int, np.ndarray] = {}

    def resamples(n: int) -> np.ndarray:
        # The same draws for every setting with n units, so the differences are paired.
        if n not in cache:
            cache[n] = np.random.default_rng(seed).integers(0, n, (n_boot, n))
        return cache[n]

    out = []
    for (setting, budget), by_ingestion in groups.items():
        group = [by_ingestion[i] for i in sorted(by_ingestion, key=repr)]
        base = None
        if default is not None:
            base = groups.get((default, budget))
            if base is None or base.keys() != by_ingestion.keys():
                raise ValueError(f"the default and {setting!r} cover different ingestions")
        ci_low, ci_high, diff_low, diff_high = _detection_intervals(
            by_ingestion, base, lambda i: i, resamples, level
        )
        cluster_intervals = (math.nan,) * 4
        if cluster is not None:
            cluster_intervals = _detection_intervals(by_ingestion, base, cluster, resamples, level)

        broken = sum(r["broken"] for r in group)
        detected = sum(r["detected"] for r in group)
        targets = sum(r["targets"] for r in group)
        hit = sum(r["targets_hit"] for r in group)
        mean, std = _mean_std([r["jaccard"] for r in group])
        region_mean, region_std = _mean_std([r["region_jaccard"] for r in group])
        out.append(
            {
                "setting": setting,
                "budget": budget,
                "ingestions": len(group),
                "broken": broken,
                "detected": detected,
                "detection_rate": detected / broken if broken else math.nan,
                "detection_ci_low": ci_low,
                "detection_ci_high": ci_high,
                "detection_diff_low": diff_low,
                "detection_diff_high": diff_high,
                "detection_cluster_ci_low": cluster_intervals[0],
                "detection_cluster_ci_high": cluster_intervals[1],
                "detection_cluster_diff_low": cluster_intervals[2],
                "detection_cluster_diff_high": cluster_intervals[3],
                "targets": targets,
                "targets_hit": hit,
                "target_rate": hit / targets if targets else math.nan,
                "jaccard_mean": mean,
                "jaccard_std": std,
                "region_jaccard_mean": region_mean,
                "region_jaccard_std": region_std,
                "region_jaccard_random_mean": sum(r["region_jaccard_random"] for r in group)
                / len(group),
                "candidates_mean": sum(r["candidates"] for r in group) / len(group),
            }
        )
    return out
