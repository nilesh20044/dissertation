# tests/test_metrics/test_accuracy.py

import pytest
from gr_benchmark.core.recogniser import RecognitionResult
from gr_benchmark.metrics.accuracy import (
    compute_accuracy, compute_spread, compute_avg_runtime,
    compute_early_recognition, compute_noise_robustness,
    compute_summary_table,
)


def _make_result(correct, observability=1.0, noise_rate=0.0,
                 runtime_ms=1.0, spread_val=1):
    scores = {"g1": 0.8, "g2": 0.2} if correct else {"g1": 0.3, "g2": 0.7}
    return RecognitionResult(
        problem_id     = 0,
        recogniser     = "test",
        domain         = "grid",
        true_goal      = "g1",
        predicted_goal = "g1" if correct else "g2",
        goal_scores    = scores,
        correct        = correct,
        runtime_ms     = runtime_ms,
        observability  = observability,
        noise_rate     = noise_rate,
    )


def test_accuracy_all_correct():
    results = [_make_result(True)] * 10
    assert compute_accuracy(results) == 1.0


def test_accuracy_all_wrong():
    results = [_make_result(False)] * 10
    assert compute_accuracy(results) == 0.0


def test_accuracy_mixed():
    results = [_make_result(True)] * 7 + [_make_result(False)] * 3
    assert abs(compute_accuracy(results) - 0.7) < 1e-9


def test_accuracy_empty():
    assert compute_accuracy([]) == 0.0


def test_avg_runtime():
    results = [_make_result(True, runtime_ms=2.0)] * 5
    assert abs(compute_avg_runtime(results) - 2.0) < 1e-9


def test_early_recognition():
    results = (
        [_make_result(True,  observability=0.5)] * 8 +
        [_make_result(False, observability=0.5)] * 2 +
        [_make_result(True,  observability=1.0)] * 10
    )
    curve = compute_early_recognition(results, [0.5, 1.0])
    assert abs(curve[0.5] - 0.8) < 1e-9
    assert abs(curve[1.0] - 1.0) < 1e-9


def test_noise_robustness():
    results = (
        [_make_result(True,  noise_rate=0.0)] * 9 +
        [_make_result(False, noise_rate=0.0)] * 1 +
        [_make_result(True,  noise_rate=0.1)] * 6 +
        [_make_result(False, noise_rate=0.1)] * 4
    )
    rob = compute_noise_robustness(results, [0.0, 0.1])
    assert abs(rob[0.0] - 0.9) < 1e-9
    assert abs(rob[0.1] - 0.6) < 1e-9


def test_summary_table_keys():
    results = [_make_result(True)] * 5
    summary = compute_summary_table(results)
    assert "accuracy"       in summary
    assert "spread"         in summary
    assert "avg_runtime_ms" in summary
    assert "n_episodes"     in summary
    assert "by_observability" in summary
    assert "by_noise"         in summary