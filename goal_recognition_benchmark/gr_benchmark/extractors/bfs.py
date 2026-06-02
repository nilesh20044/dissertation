# gr_benchmark/extractors/bfs.py
"""
BFS path-intersection landmark extractor.

Uses env.get_landmarks() — finds states on ALL shortest paths.
Works on any tabular GREnvironment.

Limitations (documented in thesis):
  - State-level landmarks, not fact-level
  - No ordering, no inference
  - Cannot use action preconditions/effects
"""
from gr_benchmark.extractors.base import LandmarkExtractor, LandmarkSet


class BFSExtractor(LandmarkExtractor):

    @property
    def name(self) -> str:
        return "BFS"

    def extract(self, env, initial_state, goal, all_goals: list) -> LandmarkSet:
        gk = self._goal_key(goal)
        lms = env.get_landmarks(initial_state, goal)
        # BFS returns list of states — convert to string keys
        lm_keys = [self._state_key(lm) for lm in lms]
        return LandmarkSet(
            goal_key       = gk,
            landmarks      = lm_keys,
            ordered_chains = None,
            extractor_name = self.name,
        )

    @staticmethod
    def _state_key(state) -> str:
        if isinstance(state, dict):
            return str(sorted(state.items()))
        return str(state)