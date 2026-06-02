# gr_benchmark/experiments/runner.py

import time
from tqdm import tqdm
from gr_benchmark.core.recogniser import RecognitionResult
from gr_benchmark.environments.obs_generator import ObservationGenerator
from gr_benchmark.metrics.accuracy import compute_summary_table


class ExperimentRunner:
    """
    Runs full benchmark experiments across all combinations of:
      - Recognisers
      - Environments / goal sets
      - Observability levels
      - Noise rates
      - Episodes per setting

    Mirrors the experimental methodology from Papers 1 and 2:
      For each (obs_level, noise_rate):
        For each episode (random seed):
          Generate observation sequence
          Run each recogniser
          Record result
    """

    OBS_LEVELS   = [0.1, 0.3, 0.5, 0.7, 1.0]
    NOISE_RATES  = [0.0, 0.1, 0.15]

    def __init__(self, env, recognisers: list, n_episodes: int = 20, seed: int = 42):
        """
        Args:
            env:          Gymnasium environment (GridNavEnv etc.)
            recognisers:  List of Recogniser instances to compare
            n_episodes:   Episodes per (obs, noise) combination
            seed:         Base RNG seed for reproducibility
        """
        self.env          = env
        self.recognisers  = recognisers
        self.n_episodes   = n_episodes
        self.seed         = seed

    def run(
        self,
        start:     tuple,
        true_goal: tuple,
        goal_set:  list,
        obs_levels:  list[float] = None,
        noise_rates: list[float] = None,
        verbose:   bool = True,
    ) -> list[RecognitionResult]:
        """
        Run full benchmark for one (start, goal) scenario.

        Returns flat list of all RecognitionResult objects.
        Use BenchmarkReporter to analyse and plot results.
        """
        obs_levels  = obs_levels  or self.OBS_LEVELS
        noise_rates = noise_rates or self.NOISE_RATES

        # Train all recognisers that need offline training (e.g. GRAQL)
        if verbose:
            print("=== Training phase ===")
        for rec in self.recognisers:
            rec.train(self.env.__class__.__name__, goal_set, self.env)

        all_results = []
        total       = len(obs_levels) * len(noise_rates) * self.n_episodes
        pbar        = tqdm(total=total, desc="Running experiments", disable=not verbose)

        for obs in obs_levels:
            for noise in noise_rates:
                for episode in range(self.n_episodes):
                    # Each episode gets its own generator with unique seed
                    gen = ObservationGenerator(self.env, seed=self.seed + episode)
                    problem = gen.generate(
                        start         = start,
                        true_goal     = true_goal,
                        goal_set      = goal_set,
                        observability = obs,
                        noise_rate    = noise,
                        episode_id    = episode,
                    )

                    for rec in self.recognisers:
                        result = rec.recognise(problem)
                        all_results.append(result)

                    pbar.update(1)

        pbar.close()
        return all_results

    def run_and_report(
        self,
        start:     tuple,
        true_goal: tuple,
        goal_set:  list,
        verbose:   bool = True,
    ) -> tuple[list[RecognitionResult], dict]:
        """
        Run experiments and print a summary table immediately.
        Returns (results, summary_dict).
        """
        results = self.run(start, true_goal, goal_set, verbose=verbose)

        if verbose:
            print()
            print("=== Results Summary ===")
            for rec in self.recognisers:
                rec_results = [r for r in results if r.recogniser == rec.name]
                summary     = compute_summary_table(rec_results)
                print(f"\n{rec.name}:")
                print(f"  Overall accuracy : {summary['accuracy']:.1%}")
                print(f"  Average spread   : {summary['spread']:.2f}")
                print(f"  Average runtime  : {summary['avg_runtime_ms']:.3f}ms")
                print(f"  By observability:")
                for obs, acc in summary["by_observability"].items():
                    print(f"    {obs:.0%} -> {acc:.1%}")

        summary = {
            rec.name: compute_summary_table([r for r in results if r.recogniser == rec.name])
            for rec in self.recognisers
        }
        return results, summary