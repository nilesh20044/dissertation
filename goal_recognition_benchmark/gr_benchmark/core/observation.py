# gr_benchmark/core/observation.py

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import numpy as np


class ObservationType(Enum):
    FULL    = "full"       # 100% of actions observed
    PARTIAL = "partial"    # Random subset observed
    NOISY   = "noisy"      # Subset + spurious fake actions injected


@dataclass
class Observation:
    """
    A single observation step: either an action, a state, or both.
    Mirrors the (s, a, s') tuple used in Papers 1 and 2.
    """
    state:      Any             # World state at this step
    action:     Any             # Action taken (can be None if state-only)
    next_state: Any = None      # Resulting state (can be None if action-only)
    is_noise:   bool = False    # True if this was injected as spurious noise


@dataclass
class ObservationSequence:
    """
    A full sequence of observations for one recognition episode.
    Tracks observability level and noise rate for reproducibility.
    """
    observations:       list[Observation]
    true_goal:          Any               # Ground truth (for evaluation)
    observability:      float = 1.0       # Fraction of steps observed (0.1–1.0)
    noise_rate:         float = 0.0       # Fraction of obs that are spurious
    domain_name:        str   = ""
    episode_id:         int   = 0

    def __len__(self):
        return len(self.observations)

    def actions(self) -> list:
        """Return just the action sequence."""
        return [o.action for o in self.observations if o.action is not None]

    def states(self) -> list:
        """Return just the state sequence."""
        return [o.state for o in self.observations]

    def clean_observations(self) -> list["Observation"]:
        """Return only non-noise observations."""
        return [o for o in self.observations if not o.is_noise]