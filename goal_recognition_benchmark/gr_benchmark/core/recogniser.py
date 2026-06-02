# gr_benchmark/core/recogniser.py

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
import numpy as np


# ------------------------------------------------------------------ #
#  Plugin registry                                                     #
# ------------------------------------------------------------------ #

_RECOGNISER_REGISTRY: dict[str, type] = {}


def register_recogniser(cls):
    """
    Decorator that registers a Recogniser subclass in the global registry.

    Usage:
        @register_recogniser
        class MyRecogniser(Recogniser):
            ...

    Then retrieve with:
        from gr_benchmark.core.recogniser import get_recogniser
        cls = get_recogniser("MyRecogniser")
    """
    _RECOGNISER_REGISTRY[cls.__name__] = cls
    return cls


def get_recogniser(name: str) -> type:
    """Look up a recogniser class by name."""
    if name not in _RECOGNISER_REGISTRY:
        available = list(_RECOGNISER_REGISTRY.keys())
        raise KeyError(f"Recogniser '{name}' not found. Available: {available}")
    return _RECOGNISER_REGISTRY[name]


def list_recognisers() -> list[str]:
    """Return names of all registered recognisers."""
    return sorted(_RECOGNISER_REGISTRY.keys())


# ------------------------------------------------------------------ #
#  RecognitionResult                                                   #
# ------------------------------------------------------------------ #

@dataclass
class RecognitionResult:
    """
    Output of a single goal recognition episode.

    Stores all information needed to compute metrics and
    reproduce the result. Immutable after creation.
    """
    problem_id:      Any
    recogniser:      str
    domain:          str
    true_goal:       Any
    predicted_goal:  Any
    goal_scores:     dict          # {goal_key: normalised_score}
    correct:         bool
    runtime_ms:      float
    observability:   float
    noise_rate:      float
    score_history:   list = field(default_factory=list)

    def ranked_goals(self) -> list[tuple]:
        """Goals sorted by score descending. Returns [(goal, score), ...]"""
        return sorted(self.goal_scores.items(), key=lambda x: x[1], reverse=True)

    def top_k_goals(self, k: int) -> list:
        """Top-k predicted goals."""
        return [g for g, _ in self.ranked_goals()[:k]]

    def spread(self) -> int:
        """
        Number of goals tied at the top score.
        spread=1 means confident prediction.
        spread=N means completely uncertain (all goals equal).
        """
        if not self.goal_scores:
            return 0
        max_score = max(self.goal_scores.values())
        return sum(1 for s in self.goal_scores.values()
                   if abs(s - max_score) < 1e-6)


# ------------------------------------------------------------------ #
#  Recogniser ABC                                                      #
# ------------------------------------------------------------------ #

class Recogniser(ABC):
    """
    Abstract base class for all Goal Recognition methods.

    To implement a new recogniser:

    1. Subclass Recogniser
    2. Set REQUIRES to the environment interface your method needs:
         REQUIRES = GREnvironment       # model-free (e.g. GRAQL)
         REQUIRES = PlanningEnvironment # needs planner (e.g. Landmark)
         REQUIRES = None                # works with any env
    3. Implement recognise(problem) -> RecognitionResult
    4. Optionally implement train() for offline training
    5. Decorate with @register_recogniser for auto-discovery

    Example:
        @register_recogniser
        class MyRecogniser(Recogniser):
            REQUIRES = GREnvironment

            def __init__(self, env):
                super().__init__(name="MyRecogniser")
                self.env = env

            def recognise(self, problem):
                # ... your algorithm here ...
                return self._build_result(problem, scores)
    """

    # Override in subclass to declare required environment type.
    # Set to None to accept any environment.
    REQUIRES = None

    def __init__(self, name: str):
        self.name = name

    def __init_subclass__(cls, **kwargs):
        """Auto-register all concrete subclasses."""
        super().__init_subclass__(**kwargs)
        if not getattr(cls, '__abstractmethods__', None):
            _RECOGNISER_REGISTRY[cls.__name__] = cls

    def check_env(self, env) -> None:
        """
        Validate that env implements the required interface.
        Called automatically if you use _build_result().
        Raises TypeError with a helpful message if incompatible.
        """
        if self.REQUIRES is None:
            return
        if not isinstance(env, self.REQUIRES):
            raise TypeError(
                f"{self.name} requires an environment that implements "
                f"{self.REQUIRES.__name__}, but got {type(env).__name__}. "
                f"\nEither:\n"
                f"  1. Make {type(env).__name__} extend {self.REQUIRES.__name__}\n"
                f"  2. Change {self.name}.REQUIRES if your method doesn't "
                f"     actually need {self.REQUIRES.__name__}"
            )

    @abstractmethod
    def recognise(self, problem: "GRProblem") -> RecognitionResult:
        """
        Run goal recognition on a single problem instance.

        Args:
            problem: GRProblem containing observations, goal set,
                     initial state, and ground truth (for evaluation).

        Returns:
            RecognitionResult with predicted goal and confidence scores.
        """
        raise NotImplementedError

    def train(self, domain_name: str, goal_set: list, env=None) -> None:
        """
        Optional offline training phase.

        Override for methods that require training before recognition
        (e.g. GRAQL trains Q-functions, deep RL methods train networks).

        Default implementation does nothing — planning-based methods
        (Landmark etc.) don't need training.
        """
        pass  # No-op by default

    def _build_result(
        self,
        problem:    "GRProblem",
        scores:     dict,
        start_time: float = None,
    ) -> RecognitionResult:
        """
        Helper to build a normalised RecognitionResult.

        Handles:
          - Score normalisation to [0,1] via softmax
          - Predicted goal selection (argmax)
          - Runtime measurement
          - Correct/incorrect flag

        Args:
            problem:    The GRProblem being solved
            scores:     Raw scores {goal_key: float} — any range
            start_time: time.time() at start of recognise() call
        """
        if not scores:
            raise ValueError("scores dict must not be empty")

        runtime_ms = (time.time() - start_time) * 1000 if start_time else 0.0

        # Softmax normalisation — preserves relative ordering
        keys  = list(scores.keys())
        vals  = np.array([scores[k] for k in keys], dtype=float)
        vals  = vals - vals.max()    # numerical stability
        exp_v = np.exp(vals)
        soft  = exp_v / exp_v.sum()
        norm  = {k: float(s) for k, s in zip(keys, soft)}

        predicted = keys[int(np.argmax(soft))]

        return RecognitionResult(
            problem_id     = problem.problem_id,
            recogniser     = self.name,
            domain         = problem.domain_name,
            true_goal      = str(problem.true_goal),
            predicted_goal = str(predicted) if not isinstance(predicted, str) else predicted,
            goal_scores    = norm,
            correct        = (str(predicted) == str(problem.true_goal)
                              or predicted == problem.true_goal),
            runtime_ms     = runtime_ms,
            observability  = problem.observability(),
            noise_rate     = problem.noise_rate(),
        )