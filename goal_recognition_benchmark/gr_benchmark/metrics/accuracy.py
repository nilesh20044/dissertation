# gr_benchmark/metrics/accuracy.py

import numpy as np
from collections import defaultdict
from gr_benchmark.core.recogniser import RecognitionResult


def compute_accuracy(results: list[RecognitionResult]) -> float:
    """
    Fraction of episodes where the predicted goal matches the true goal.
    Primary metric used in Papers 1, 2, 3, and 4.
    """
    if not results:
        return 0.0
    return sum(r.correct for r in results) / len(results)


def compute_spread(results: list[RecognitionResult]) -> float:
    """
    Average number of goals tied at the top score.
    Lower = more confident predictions.
    From Pereira et al. 2020 evaluation methodology.
    """
    if not results:
        return 0.0
    return sum(r.spread() for r in results) / len(results)


def compute_avg_runtime(results: list[RecognitionResult]) -> float:
    """Average wall-clock recognition time in milliseconds."""
    if not results:
        return 0.0
    return sum(r.runtime_ms for r in results) / len(results)


def compute_early_recognition(
    results: list[RecognitionResult],
    observability_levels: list[float],
) -> dict[float, float]:
    """
    Accuracy at each observability level.
    Shows how quickly a recogniser converges to the correct goal
    as more observations arrive — the 'early recognition curve'
    used in Paper 1 and Paper 2 experiments.

    Args:
        results:              All RecognitionResult objects
        observability_levels: e.g. [0.1, 0.3, 0.5, 0.7, 1.0]

    Returns:
        dict mapping observability -> accuracy
    """
    by_obs = defaultdict(list)
    for r in results:
        by_obs[r.observability].append(r)

    return {
        obs: compute_accuracy(by_obs[obs])
        for obs in observability_levels
        if obs in by_obs
    }


def compute_noise_robustness(
    results: list[RecognitionResult],
    noise_levels: list[float],
) -> dict[float, float]:
    """
    Accuracy at each noise level.
    Shows how robust a recogniser is to spurious observations.
    From Pereira et al. 2020 and Amado et al. 2022 experiments.
    """
    by_noise = defaultdict(list)
    for r in results:
        by_noise[r.noise_rate].append(r)

    return {
        noise: compute_accuracy(by_noise[noise])
        for noise in noise_levels
        if noise in by_noise
    }


def compute_summary_table(results: list[RecognitionResult]) -> dict:
    """
    Compute all metrics in one call.
    Returns a dict suitable for printing or saving to CSV.
    """
    obs_levels   = sorted(set(r.observability for r in results))
    noise_levels = sorted(set(r.noise_rate    for r in results))

    return {
        "accuracy":          compute_accuracy(results),
        "spread":            compute_spread(results),
        "avg_runtime_ms":    compute_avg_runtime(results),
        "n_episodes":        len(results),
        "by_observability":  compute_early_recognition(results, obs_levels),
        "by_noise":          compute_noise_robustness(results, noise_levels),
    }


# ============================================================
# ADD THESE FUNCTIONS to gr_benchmark/metrics/accuracy.py
# Paste at the BOTTOM of the file (after compute_summary_table)
# ============================================================

def compute_precision_recall_fscore(results: list) -> dict:
    """
    Compute Precision, Recall, and F-score per recogniser.

    Paper (Amado et al. AAAI-22) reports all four metrics in Table 1:
    accuracy, precision, recall, F-score.

    Definitions (from paper §Experimental Evaluation):
      Accuracy  = (TP + TN) / total
      Precision = TP / (TP + FP)  — when we predict g, how often correct?
      Recall    = TP / (TP + FN)  — how often is true goal in top prediction?
      F-score   = 2 * P * R / (P + R)

    In goal recognition with 4 candidate goals:
      TP = predicted correctly
      FP = predicted wrong goal (overcommitted)
      FN = true goal not predicted (missed)
      TN = correctly excluded non-true goals

    Returns:
        dict: recogniser_name -> {precision, recall, fscore, accuracy}
    """
    import pandas as pd
    from collections import defaultdict

    # Group by recogniser
    by_rec = defaultdict(list)
    for r in results:
        by_rec[r.recogniser].append(r)

    rows = []
    for rec_name, recs in by_rec.items():
        n_goals  = len(set(str(r.true_goal) for r in recs))
        n_total  = len(recs)
        if n_total == 0:
            continue

        # TP: predicted == true
        tp = sum(1 for r in recs if r.correct)
        # FP: predicted != true (wrong prediction made)
        fp = sum(1 for r in recs if not r.correct)
        # FN: same as FP in single-label setting (missed the true goal)
        fn = fp
        # TN: correctly NOT predicting each wrong goal
        # In n-class setting: TN = (n_goals-1) * tp
        tn = (max(n_goals, 2) - 1) * tp

        precision = tp / (tp + fp)      if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn)      if (tp + fn) > 0 else 0.0
        fscore    = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        accuracy  = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

        rows.append({
            "recogniser": rec_name,
            "accuracy":   round(accuracy,  3),
            "precision":  round(precision, 3),
            "recall":     round(recall,    3),
            "fscore":     round(fscore,    3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n": n_total,
        })

    df = pd.DataFrame(rows).set_index("recogniser")
    return df


def compute_precision_recall_by_obs(results: list) -> dict:
    """
    Precision/Recall/F-score broken down by observability level.
    Replicates Table 1 format from Amado et al. AAAI-22.

    Returns:
        pandas DataFrame with MultiIndex (observability, recogniser)
    """
    import pandas as pd
    from collections import defaultdict

    # Group by (observability, recogniser)
    groups = defaultdict(list)
    for r in results:
        groups[(r.observability, r.recogniser)].append(r)

    rows = []
    for (obs, rec_name), recs in sorted(groups.items()):
        tp = sum(1 for r in recs if r.correct)
        fp = len(recs) - tp
        fn = fp
        n_goals = len(set(str(r.true_goal) for r in recs))
        tn = (max(n_goals, 2) - 1) * tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fscore    = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        accuracy  = tp / len(recs)

        rows.append({
            "observability": f"{obs:.0%}",
            "recogniser":   rec_name,
            "accuracy":     round(accuracy,  3),
            "precision":    round(precision, 3),
            "recall":       round(recall,    3),
            "fscore":       round(fscore,    3),
            "n":            len(recs),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.pivot_table(
            index="observability",
            columns="recogniser",
            values=["accuracy","precision","recall","fscore"],
            aggfunc="mean",
        ).round(3)
    return df


def compute_online_recognition(
    env,
    recogniser,
    start,
    true_goal: any,
    goal_set:  list,
    n_episodes: int = 20,
    seed:       int = 42,
) -> dict[int, float]:
    """
    Online recognition curve: accuracy at each observation step t.

    For each episode, generates the FULL observation sequence,
    then evaluates the recogniser using only the first t observations.
    Plots how accuracy grows as more evidence arrives.

    This replicates the 'online recognition' evaluation from
    Pereira et al. 2020 (Figure 3) and Amado et al. 2022 (Figure 2).

    Returns:
        dict mapping observation_step -> accuracy
        e.g. {1: 0.25, 2: 0.40, 3: 0.55, ..., 8: 0.95}
    """
    from gr_benchmark.environments.obs_generator import ObservationGenerator
    from gr_benchmark.core.observation import ObservationSequence
    from gr_benchmark.core.problem import GRProblem

    # First find max plan length (= max steps in full trajectory)
    full_gen  = ObservationGenerator(env, seed=seed)
    full_prob = full_gen.generate(start, true_goal, goal_set, observability=1.0)
    max_steps = len(full_prob.observations)

    if max_steps == 0:
        return {}

    step_correct = {t: 0 for t in range(1, max_steps + 1)}
    step_counts  = {t: 0 for t in range(1, max_steps + 1)}

    for ep in range(n_episodes):
        gen  = ObservationGenerator(env, seed=seed + ep)
        prob = gen.generate(start, true_goal, goal_set, observability=1.0, noise_rate=0.0)
        all_obs = prob.observations.observations

        for t in range(1, len(all_obs) + 1):
            # Build a truncated problem with only first t observations
            trunc_seq = ObservationSequence(
                observations  = all_obs[:t],
                true_goal     = prob.observations.true_goal,
                observability = t / max_steps,
                noise_rate    = 0.0,
                domain_name   = prob.observations.domain_name,
                episode_id    = prob.observations.episode_id,
            )
            trunc_prob = GRProblem(
                domain_name   = prob.domain_name,
                initial_state = prob.initial_state,
                goal_set      = prob.goal_set,
                true_goal     = prob.true_goal,
                observations  = trunc_seq,
                problem_id    = prob.problem_id,
            )
            result = recogniser.recognise(trunc_prob)
            step_correct[t] += int(result.correct)
            step_counts[t]  += 1

    return {
        t: step_correct[t] / step_counts[t]
        for t in range(1, max_steps + 1)
        if step_counts[t] > 0
    }