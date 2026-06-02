# gr_benchmark/extractors/rpg.py
"""
RPG (Relaxed Planning Graph) landmark extractor.

Python port of PartialLandmarkGenerator.java from Pereira et al. 2020.
Implements backward chaining on the relaxed planning graph (delete
effects ignored) to find ordered disjunctive fact-landmark sets.

Source: gr_benchmark/landmark_extractor.py
"""
from gr_benchmark.extractors.base import LandmarkExtractor, LandmarkSet
from gr_benchmark.landmark_extractor import (
    extract_landmarks, LandmarkChain
)


class RPGExtractor(LandmarkExtractor):

    @property
    def name(self) -> str:
        return "RPG"

    def extract(self, env, initial_state, goal, all_goals: list) -> LandmarkSet:
        gk = self._goal_key(goal)

        # Convert goal and init_state to fact strings for the RPG extractor
        init_facts  = self._to_fact_set(initial_state)
        goal_facts  = self._to_fact_set(goal)
        operators   = self._get_operators(env)

        # Extract ordered landmark chains (List[LandmarkChain])
        chains = extract_landmarks(init_facts, goal_facts, operators)

        # Flatten to list of frozensets (one per landmark set in ordering)
        lms = []
        for chain in chains:
            for lm_set in chain.ordering:
                if lm_set not in lms:
                    lms.append(lm_set)

        return LandmarkSet(
            goal_key       = gk,
            landmarks      = lms,        # list of frozenset[str]
            ordered_chains = chains,
            extractor_name = self.name,
        )

    @staticmethod
    def _to_fact_set(state_or_goal) -> frozenset:
        """Convert any state/goal representation to frozenset of fact strings."""
        if isinstance(state_or_goal, frozenset):
            return state_or_goal
        if isinstance(state_or_goal, (set, list)):
            return frozenset(str(f) for f in state_or_goal)
        if isinstance(state_or_goal, dict):
            return frozenset(f"({k} {v})" for k, v in state_or_goal.items())
        if isinstance(state_or_goal, tuple):
            return frozenset([str(state_or_goal)])
        return frozenset([str(state_or_goal)])

    @staticmethod
    def _get_operators(env):
        """Get operator list from environment. Returns [] if not available."""
        # PDDLGym environments expose operators via _task
        if hasattr(env, '_task') and hasattr(env._task, 'operators'):
            return list(env._task.operators)
        # Tabular environments: build minimal operator stubs from transitions
        # For tabular domains, RPG falls back to BFS-compatible behaviour
        return []