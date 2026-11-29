import math

import pytest

from mapper_rag_audit.stability import (
    Run,
    compare_to_default,
    expected_random_jaccard,
    jaccard,
    summarize,
)


def test_jaccard():
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert jaccard(["a"], ["a"]) == 1.0
    assert jaccard(["a"], []) == 0.0
    assert jaccard([], []) == 1.0, "two empty selections agree"


def run(setting, ingestion, ranking, broken=(), targets=()):
    return Run(setting, ingestion, ranking, frozenset(broken), frozenset(targets))


def test_rows_score_each_budget_prefix_against_the_default_on_the_same_ingestion():
    runs = [
        run("default", 1, ["a", "b", "c", "d"], broken=["c"], targets=["a", "c", "x"]),
        run("other", 1, ["a", "c", "e", "f"], broken=["c"], targets=["a", "c", "x"]),
        run("default", 2, ["p", "q"], broken=[], targets=["q"]),
        run("other", 2, ["q", "p"], broken=[], targets=["q"]),
    ]
    rows = {
        (r["setting"], r["ingestion"], r["budget"]): r
        for r in compare_to_default(runs, "default", [1, 2], n_questions=10)
    }
    assert len(rows) == 8
    assert rows[("default", 1, 2)]["jaccard"] == 1.0
    assert rows[("other", 1, 1)]["jaccard"] == 1.0  # {a} vs {a}
    assert rows[("other", 1, 2)]["jaccard"] == pytest.approx(1 / 3)  # {a,c} vs {a,b}
    assert rows[("other", 1, 2)]["detected"] == 1 and rows[("default", 1, 2)]["detected"] == 0
    assert rows[("other", 1, 2)]["targets_hit"] == 2 and rows[("other", 1, 2)]["targets"] == 3
    assert rows[("other", 2, 1)]["jaccard"] == 0.0  # {q} vs {p}
    assert rows[("other", 2, 2)]["jaccard"] == 1.0  # same set, other order
    assert rows[("other", 1, 1)]["region_jaccard"] == pytest.approx(2 / 6)  # {a,c} of {a..f}
    assert rows[("other", 1, 1)]["candidates"] == 4
    assert rows[("other", 1, 1)]["region_jaccard_random"] == pytest.approx(
        expected_random_jaccard(4, 4, 10)
    )


def test_a_short_ranking_selects_fewer_than_the_budget():
    rows = compare_to_default([run("default", 1, ["a"])], "default", [5], n_questions=5)
    assert rows[0]["selected"] == 1


def test_missing_default_run_raises():
    with pytest.raises(ValueError, match="default"):
        compare_to_default(
            [run("default", 1, ["a"]), run("other", 2, ["a"])], "default", [1], n_questions=5
        )


def test_summary_pools_the_rates_and_averages_the_jaccard():
    rows = [
        {
            "setting": "s",
            "ingestion": 1,
            "budget": 5,
            "broken": 2,
            "detected": 1,
            "targets": 20,
            "targets_hit": 4,
            "jaccard": 0.5,
            "region_jaccard": 0.2,
            "region_jaccard_random": 0.1,
            "candidates": 10,
        },
        {
            "setting": "s",
            "ingestion": 2,
            "budget": 5,
            "broken": 0,
            "detected": 0,
            "targets": 20,
            "targets_hit": 6,
            "jaccard": 1.0,
            "region_jaccard": 0.4,
            "region_jaccard_random": 0.3,
            "candidates": 20,
        },
        {
            "setting": "s",
            "ingestion": 1,
            "budget": 9,
            "broken": 0,
            "detected": 0,
            "targets": 20,
            "targets_hit": 0,
            "jaccard": 1.0,
            "region_jaccard": 1.0,
            "region_jaccard_random": 1.0,
            "candidates": 0,
        },
    ]
    by_budget = {s["budget"]: s for s in summarize(rows)}
    s5 = by_budget[5]
    assert s5["ingestions"] == 2
    assert s5["detection_rate"] == 0.5, (
        "1 of 2 broken, pooled; the ingestion with 0 broken adds nothing"
    )
    assert s5["target_rate"] == pytest.approx(10 / 40)
    assert s5["jaccard_mean"] == 0.75
    assert s5["jaccard_std"] == pytest.approx(math.sqrt(0.125))
    assert s5["region_jaccard_mean"] == pytest.approx(0.3)
    assert s5["region_jaccard_random_mean"] == pytest.approx(0.2)
    assert s5["candidates_mean"] == 15
    assert 0 <= s5["detection_ci_low"] <= 0.5 <= s5["detection_ci_high"] <= 1
    assert math.isnan(s5["detection_diff_low"]), "no default given"
    assert math.isnan(by_budget[9]["detection_rate"]), "no broken question: the rate is undefined"
    assert by_budget[9]["jaccard_std"] == 0.0


def test_expected_random_jaccard():
    assert expected_random_jaccard(0, 0, 5) == 1.0
    assert expected_random_jaccard(5, 5, 5) == 1.0, "both sets are everything"
    assert expected_random_jaccard(0, 3, 5) == 0.0
    # n = 3, a = b = 2: the intersection is 1 (prob 2/3, J = 1/3) or 2 (prob 1/3, J = 1)
    assert expected_random_jaccard(2, 2, 3) == pytest.approx(2 / 3 * 1 / 3 + 1 / 3)
    with pytest.raises(ValueError):
        expected_random_jaccard(4, 1, 3)


def test_expected_random_jaccard_matches_simulation():
    import numpy as np

    rng = np.random.default_rng(0)
    sims = [
        jaccard(rng.choice(300, 190, replace=False), rng.choice(300, 120, replace=False))
        for _ in range(4000)
    ]
    assert expected_random_jaccard(190, 120, 300) == pytest.approx(np.mean(sims), abs=0.005)


def detection_rows(setting, detected_per_ingestion, broken=1):
    return [
        {
            "setting": setting,
            "ingestion": i,
            "budget": 5,
            "broken": broken,
            "detected": d,
            "targets": 1,
            "targets_hit": 0,
            "jaccard": 1.0,
            "region_jaccard": 1.0,
            "region_jaccard_random": 0.5,
            "candidates": 5,
        }
        for i, d in enumerate(detected_per_ingestion)
    ]


def test_paired_difference_with_the_default():
    rows = (
        detection_rows("default", [1] * 20)
        + detection_rows("worse", [0] * 20)
        + detection_rows("same", [1] * 20)
    )
    out = {s["setting"]: s for s in summarize(rows, "default", n_boot=500)}
    assert out["default"]["detection_diff_low"] == out["default"]["detection_diff_high"] == 0
    assert out["worse"]["detection_diff_high"] == -1.0, "fewer detected in every resample"
    assert out["same"]["detection_diff_low"] == 0 and out["same"]["detection_diff_high"] == 0


def test_paired_difference_needs_the_same_ingestions():
    rows = detection_rows("default", [1, 1]) + detection_rows("other", [1])
    with pytest.raises(ValueError, match="different ingestions"):
        summarize(rows, "default")


def test_cluster_bootstrap_resamples_whole_clusters():
    # Two ingestions per cluster: in cluster 0 "other" misses both breaks, in cluster 1 it
    # finds both. Resampling ingestions sees four units; resampling clusters only two.
    rows = detection_rows("default", [1, 1, 1, 1]) + detection_rows("other", [0, 0, 1, 1])
    out = {
        s["setting"]: s for s in summarize(rows, "default", cluster=lambda i: i // 2, n_boot=2000)
    }
    other = out["other"]
    assert other["detection_rate"] == 0.5
    assert other["detection_cluster_ci_low"] == 0.0 and other["detection_cluster_ci_high"] == 1.0
    assert other["detection_cluster_diff_high"] == 0.0
    assert out["default"]["detection_cluster_diff_low"] == 0.0


def test_without_cluster_the_cluster_intervals_are_nan():
    out = summarize(detection_rows("default", [1, 0]), "default")
    assert math.isnan(out[0]["detection_cluster_ci_low"])
    assert math.isnan(out[0]["detection_cluster_diff_high"])
