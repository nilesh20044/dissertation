# gr_benchmark/core/problem.py

from dataclasses import dataclass, field
from typing import Any
from .observation import ObservationSequence


@dataclass
class GRProblem:
    """
    A single Goal Recognition problem instance.

    Unified representation based on Meneguzzi & Pereira (2021):
        P_GR = <M, s0, G, O>
    where M = domain model (optional for model-free), s0 = initial state,
    G = candidate goals, O = observation sequence.
    """

    # Core required fields — NO defaults, must come first
    domain_name:    str
    initial_state:  Any
    goal_set:       list
    true_goal:      Any
    observations:   ObservationSequence

    # Optional fields — have defaults, must come last
    domain_model:   Any   = None
    problem_id:     int   = 0

    def num_goals(self) -> int:
        return len(self.goal_set)

    def observability(self) -> float:
        return self.observations.observability

    def noise_rate(self) -> float:
        return self.observations.noise_rate

    def __repr__(self):
        return (
            f"GRProblem(domain={self.domain_name}, "
            f"goals={self.num_goals()}, "
            f"obs_len={len(self.observations)}, "
            f"observability={self.observability():.0%}, "
            f"noise={self.noise_rate():.0%})"
        )