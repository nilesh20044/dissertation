# gr_benchmark/landmark_extractor.py
"""
Partial Landmark Generator — Python port of PartialLandmarkGenerator.java
==========================================================================
Implements the landmark extraction algorithm from:
  Pereira, Oren & Meneguzzi (2020) — planning-landmarks3.0.jar

This IS the same algorithm the Java JAR uses internally.
Works on any STRIPS planning task (both tabular and PDDL domains).

Algorithm (Hoffmann et al. 2004, adapted):
  For each subgoal fact g in goal G:
    Build an ordered landmark chain via backward chaining on the
    relaxed planning graph (delete effects ignored).
    Each step in the chain is a DISJUNCTIVE fact set:
      "at some point, ALL facts in this set must be true simultaneously"

Usage:
    from gr_benchmark.landmark_extractor import extract_landmarks, achieved_landmarks
    from gr_benchmark.landmark_extractor import hgc_score, huniq_score

    chains = extract_landmarks(init_state, goal_facts, operators)
    achieved = achieved_landmarks(chains, observation_sequence, init_state, operators)
    score = hgc_score(chains, achieved)
"""
from __future__ import annotations
from collections import defaultdict


# ── Data types ─────────────────────────────────────────────────────

class LandmarkChain:
    """Ordered chain of disjunctive landmark sets for one subgoal."""
    def __init__(self, subgoal: str, ordering: list[frozenset]):
        self.subgoal  = subgoal          # the goal fact this chain serves
        self.ordering = ordering         # list of frozenset(fact_strings), ordered
    def __len__(self):
        return len(self.ordering)
    def __repr__(self):
        return f"LandmarkChain({self.subgoal}, {len(self.ordering)} steps)"


# ── Landmark extraction ─────────────────────────────────────────────

def extract_landmarks(
    init_state: frozenset,
    goal_facts:  frozenset,
    operators:   list,
) -> list[LandmarkChain]:
    """
    Extract ordered landmark chains for each goal fact.

    Parameters
    ----------
    init_state : frozenset of fact strings (e.g. {"(clear d)", "(on r p)", ...})
    goal_facts : frozenset of fact strings (the goal)
    operators  : list of GroundOperator (with .pre, .add, .delete as frozensets)

    Returns
    -------
    list of LandmarkChain — one per goal fact
    """
    # Build indexes
    achievers = defaultdict(list)   # fact -> [ops that add it]
    for op in operators:
        for fact in op.add:
            achievers[fact].append(op)

    chains = []
    for goal_fact in goal_facts:
        chain = _backward_chain(goal_fact, init_state, achievers, depth=0, max_depth=6)
        chains.append(LandmarkChain(goal_fact, chain))
    return chains


def _backward_chain(
    fact:       str,
    init_state: frozenset,
    achievers:  dict,
    depth:      int,
    max_depth:  int,
    visited:    set = None,
) -> list[frozenset]:
    """
    Recursively build landmark chain for one fact via backward chaining.

    Returns ordered list of frozensets (landmark steps), from earliest to latest.
    The last element is always {fact} itself.
    """
    if visited is None:
        visited = set()
    if fact in visited or depth > max_depth:
        return [frozenset([fact])]
    visited = visited | {fact}

    # The fact itself is always the last landmark
    if fact in init_state:
        return [frozenset([fact])]   # already true in init — trivial landmark

    # Find operators that achieve this fact
    ops = achievers.get(fact, [])
    if not ops:
        return [frozenset([fact])]

    # The necessary preconditions across ALL achievers form a landmark
    # (intersection of preconditions — facts needed by every achiever)
    # This is the "necessary precondition" landmark
    all_pres = [set(op.pre) for op in ops]
    if not all_pres:
        return [frozenset([fact])]

    # Intersection of all precondition sets = facts needed regardless of which achiever fires
    common_pres = set(all_pres[0])
    for pres in all_pres[1:]:
        common_pres &= pres

    # Remove facts already in init (they're trivial / always achieved)
    # Keep them only if they're informative (not in init)
    informative_pres = common_pres - init_state

    # Build chain by recursing on common preconditions
    earlier_steps = []
    seen_steps = set()

    for pre_fact in sorted(informative_pres):  # sorted for determinism
        sub_chain = _backward_chain(pre_fact, init_state, achievers, depth+1, max_depth, visited)
        for step in sub_chain:
            if step not in seen_steps:
                seen_steps.add(step)
                earlier_steps.append(step)

    # The preconditions themselves form a landmark set
    # (all facts that must be true before this fact can be achieved)
    if common_pres:
        pre_landmark = frozenset(common_pres)
        if pre_landmark not in seen_steps and pre_landmark != frozenset([fact]):
            earlier_steps.append(pre_landmark)

    # Final landmark is the fact itself
    earlier_steps.append(frozenset([fact]))
    return earlier_steps


# ── Achieved landmark computation ───────────────────────────────────

def achieved_landmarks(
    chains:      list[LandmarkChain],
    observations: list,              # list of Observation (state, action, next_state)
    init_state:  frozenset,
    operators:   list,
) -> set[frozenset]:
    """
    Compute achieved landmark sets from observations.

    Mirrors Recognizer.java getAchievedLandmarksForAllGoals():
      For each observed action o at current state s:
        observed_facts = pre(o) ∪ add(o) ∪ s
        Mark any landmark set L as achieved if L ⊆ observed_facts
        Infer earlier sets in same chain as achieved (ordering inference)

    Parameters
    ----------
    chains       : landmark chains from extract_landmarks()
    observations : list of Observation objects (state/action/next_state)
    init_state   : initial state facts
    operators    : list of GroundOperator

    Returns
    -------
    set of frozensets — each frozenset is an achieved landmark set
    """
    achieved = set()
    current_state = frozenset(init_state)

    # Always include init state facts as observed
    init_observed = frozenset(init_state)
    _check_achieved(chains, init_observed, achieved)

    for obs in observations:
        if obs.action is None:
            continue

        # Get the operator for this action
        if isinstance(obs.action, int) and operators:
            # Action is an index
            op = operators[obs.action] if obs.action < len(operators) else None
        else:
            op = obs.action  # Action is an operator object directly

        if op is not None:
            # observed_facts = pre(o) ∪ add(o) ∪ currentState
            observed_facts = op.pre | op.add | current_state
        else:
            # Fallback: use state + next_state from observation
            obs_facts = set()
            if obs.state      is not None: obs_facts.update(_state_to_facts(obs.state))
            if obs.next_state is not None: obs_facts.update(_state_to_facts(obs.next_state))
            observed_facts = frozenset(obs_facts)

        _check_achieved(chains, observed_facts, achieved)

        # Advance current state
        if op is not None:
            current_state = (current_state | op.add) - op.delete
        elif obs.next_state is not None:
            current_state = frozenset(_state_to_facts(obs.next_state))

    return achieved


def _check_achieved(
    chains: list[LandmarkChain],
    observed_facts: frozenset,
    achieved: set,
) -> None:
    """Check each landmark set and apply ordering inference. Modifies achieved in place."""
    for chain in chains:
        for i, lm_set in enumerate(chain.ordering):
            if lm_set not in achieved and lm_set.issubset(observed_facts):
                achieved.add(lm_set)
                # Ordering inference: if step i is achieved, infer all steps j < i
                for j in range(i):
                    achieved.add(chain.ordering[j])


def _state_to_facts(state) -> set:
    """Convert any state representation to a set of fact strings."""
    if isinstance(state, frozenset):
        return set(state)
    if isinstance(state, set):
        return state
    if isinstance(state, dict):
        # BlocksWorld dict state
        return {f"({k} {v})" for k, v in state.items() if v}
    if isinstance(state, tuple):
        # Tuple state (Hanoi, Grid) — convert to string
        return {str(state)}
    return {str(state)}


# ── Scoring functions ───────────────────────────────────────────────

def unique_landmark_sets(chains: list[LandmarkChain]) -> set[frozenset]:
    """All unique landmark sets across all chains (deduplication across subgoals)."""
    return {lm for chain in chains for lm in chain.ordering}


# hgc_score removed — use gr_interface.LandmarkAdapter.hgc()
# huniq_score removed — use gr_interface.LandmarkAdapter.huniq()