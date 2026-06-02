# gr_benchmark/extractors/base.py
"""
LandmarkExtractor ABC — strategy pattern for landmark extraction.

Swap extractors without changing recogniser logic:
  BFSExtractor — env.get_landmarks() (current, tabular)
  RPGExtractor — landmark_extractor.py (Python RPG backward chaining)
  JARExtractor — goalrecognizer1.2.jar subprocess (exact paper)
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class LandmarkSet:
    """
    A single extracted landmark set for one goal.

    landmarks: list of landmark items.
      BFS:  list of state keys (str)
      RPG:  list of frozenset[str] (disjunctive fact sets)
      JAR:  list of frozenset[str] (same as RPG)
    ordered_chains: optional ordering info (RPG/JAR only)
    """
    goal_key:       Any
    landmarks:      list          # list of landmark items
    ordered_chains: list = None   # LandmarkChain list (RPG/JAR only)
    extractor_name: str  = "unknown"


class LandmarkExtractor(ABC):
    """
    Abstract base class for landmark extraction strategies.

    Subclasses implement extract() for a specific method.
    LandmarkRecogniser takes an extractor instance and calls extract().
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier: 'BFS' | 'RPG' | 'JAR'"""

    @abstractmethod
    def extract(self, env, initial_state, goal, all_goals: list) -> LandmarkSet:
        """
        Extract landmarks for one goal.

        Parameters
        ----------
        env          : GREnvironment (for BFS/RPG) or None (JAR handles internally)
        initial_state: start state
        goal         : the candidate goal
        all_goals    : all candidate goals (needed for huniq sharing count)

        Returns
        -------
        LandmarkSet
        """

    def extract_all(self, env, initial_state, goal_set: list) -> dict:
        """
        Extract landmarks for all goals. Returns {goal_key: LandmarkSet}.
        Default: calls extract() per goal.
        """
        results = {}
        for goal in goal_set:
            ls = self.extract(env, initial_state, goal, goal_set)
            results[ls.goal_key] = ls
        return results

    @staticmethod
    def _goal_key(goal) -> Any:
        if isinstance(goal, (frozenset, tuple)):
            return goal
        if isinstance(goal, dict):
            return frozenset((k, str(v)) for k, v in goal.items())
        return str(goal)