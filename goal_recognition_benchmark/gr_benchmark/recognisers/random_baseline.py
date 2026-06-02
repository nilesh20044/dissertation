# gr_benchmark/recognisers/random_baseline.py

import time
import numpy as np
from gr_benchmark.core.recogniser import Recogniser, RecognitionResult
from gr_benchmark.core.problem import GRProblem


class RandomRecogniser(Recogniser):
    """
    Random baseline recogniser.

    Assigns uniform random scores to all candidate goals.
    Expected accuracy = 1/|goal_set|.

    Purpose: establishes a lower bound for all other methods.
    Any recogniser that does not beat this baseline provides
    no useful information over random guessing.

    From benchmarking best practices (Meneguzzi 2021 survey):
    a random baseline should always be included in GR evaluations.
    """

    REQUIRES = None    # Works with any environment

    def __init__(self, seed: int = None):
        super().__init__(name="Random")
        self.rng = np.random.default_rng(seed)

    def recognise(self, problem: GRProblem) -> RecognitionResult:
        start_time = time.time()
        goal_list  = problem.goal_set

        # Uniform random scores — goal objects converted to str keys
        raw = {str(g): float(self.rng.random()) for g in goal_list}

        return self._build_result(problem, raw, start_time=start_time)