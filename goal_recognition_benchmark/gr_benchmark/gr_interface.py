# gr_benchmark/gr_interface.py
"""
Unified Goal Recognition Interface
=====================================
Standardises how recognisers interact with environments.

Problem it solves
-----------------
Each environment uses a different state/landmark representation:
  - Tabular (Grid, BlocksWorld, Hanoi): states are tuples/dicts,
    landmarks are WHOLE STATES on all optimal paths
  - PDDL: states are frozensets of fact strings,
    landmarks are DISJUNCTIVE FACT SETS (small subsets of facts)

A recogniser (Landmark, GRAQL) should not care which type it's given.
These adapters handle the conversion transparently.

Architecture
------------
                 ┌─────────────────────────────┐
                 │      GREnvironment          │
                 │  (get_all_states, etc.)     │
                 └──────────┬──────────────────┘
                            │
             ┌──────────────┼─────────────────────┐
             │              │                     │
    ┌────────▼────────┐ ┌───▼──────────┐  ┌──────▼──────────┐
    │ LandmarkAdapter │ │ GRAQLAdapter │  │ ObsAdapter      │
    │ - observed_keys │ │ - reset()    │  │ - build_problem │
    │ - achieved(lm)  │ │ - action_n   │  │                 │
    └─────────────────┘ └──────────────┘  └─────────────────┘

Each adapter detects the environment type and applies the right logic.
No changes to existing environments or recognisers.
"""
from __future__ import annotations
from typing      import Any
from collections import defaultdict


# ─── Environment type detection ────────────────────────────────────

def is_pddl_env(env) -> bool:
    """True if env is a PDDLEnvironment (states are frozensets of fact strings)."""
    return hasattr(env, '_task') and hasattr(env, 'domain_name')


def is_tabular_env(env) -> bool:
    """True if env is a tabular planning environment (Grid, BlocksWorld, Hanoi...)."""
    from gr_benchmark.core.environment import PlanningEnvironment
    return isinstance(env, PlanningEnvironment) and not is_pddl_env(env)


def state_type(env) -> str:
    """Return 'pddl', 'tabular', or 'model_free'."""
    if is_pddl_env(env):
        return 'pddl'
    from gr_benchmark.core.environment import PlanningEnvironment
    if isinstance(env, PlanningEnvironment):
        return 'tabular'
    return 'model_free'


# ─── Landmark adapter ──────────────────────────────────────────────

class LandmarkAdapter:
    """
    Normalises landmark checking across environment types.

    Usage:
        adapter = LandmarkAdapter(env)
        observed = adapter.observed_keys(problem)
        score = adapter.hgc(landmarks, observed)
        score = adapter.huniq(landmarks, observed, all_goal_landmarks)
    """

    def __init__(self, env):
        self.env  = env
        self.kind = state_type(env)

    def observed_keys(self, problem) -> set:
        """
        Build the set of all 'observed' keys from a GRProblem.

        PDDL:    union of all individual facts from every observed state
                 (landmark {f1,f2,f3} is achieved iff all fi in this set)

        Tabular: set of str(state) for every observed state
                 (landmark = whole state, checked by string equality)
        """
        if self.kind == 'pddl':
            facts: set[str] = set()
            if isinstance(problem.initial_state, frozenset):
                facts.update(problem.initial_state)
            for obs in problem.observations.observations:
                if isinstance(obs.state,      frozenset): facts.update(obs.state)
                if isinstance(obs.next_state, frozenset): facts.update(obs.next_state)
            return facts
        else:
            seen = {_sk(problem.initial_state)}
            for obs in problem.observations.observations:
                if obs.state      is not None: seen.add(_sk(obs.state))
                if obs.next_state is not None: seen.add(_sk(obs.next_state))
            return seen

    def landmark_key(self, lm) -> Any:
        """Convert a landmark to its hashable key form."""
        if isinstance(lm, frozenset):
            return lm
        return _sk(lm)

    def is_achieved(self, lm, observed: set) -> bool:
        """
        Check if a landmark is achieved given the observed set.

        PDDL:    landmark frozenset {f1,f2,f3} achieved iff all fi in observed
        Tabular: landmark state achieved iff str(lm) in observed
        """
        if isinstance(lm, frozenset):
            return lm.issubset(observed)
        return _sk(lm) in observed

    def hgc(self, landmarks: list, observed: set) -> float:
        """hgc(G, O) = |{lm in LM(G) : achieved(lm, O)}| / |LM(G)|"""
        if not landmarks:
            return 0.0
        n = sum(1 for lm in landmarks if self.is_achieved(lm, observed))
        return n / len(landmarks)

    def huniq(self, landmarks: list, observed: set,
               all_goal_landmarks: dict) -> float:
        """
        huniq(G, O) = Σ_achieved uniqueness(lm) / Σ_all uniqueness(lm)
        uniqueness(lm) = 1 / count(lm across all goals)
        """
        if not landmarks:
            return 0.0
        lm_count: dict = defaultdict(int)
        for g_lms in all_goal_landmarks.values():
            for lm in g_lms:
                lm_count[self.landmark_key(lm)] += 1
        total_u = achieved_u = 0.0
        for lm in landmarks:
            u = 1.0 / max(lm_count.get(self.landmark_key(lm), 1), 1)
            total_u += u
            if self.is_achieved(lm, observed):
                achieved_u += u
        return achieved_u / total_u if total_u > 0 else 0.0


# ─── GRAQL adapter ────────────────────────────────────────────────

class GRAQLAdapter:
    """
    Adds reset() and action_space to any PlanningEnvironment
    so GRAQLRecogniser can train on it.
    """
    def __init__(self, env, seed: int = None):
        from gr_benchmark.core.environment import PlanningEnvironment
        if not isinstance(env, PlanningEnvironment):
            raise TypeError(
                f"GRAQLAdapter requires a PlanningEnvironment, got {type(env).__name__}."
            )
        self._env   = env
        self._rng   = __import__('numpy').random.default_rng(seed)
        self._cache: list | None = None
        self.action_space = env.action_space
        self.TIER         = getattr(env, 'TIER', 2)

    def reset(self):
        if self._cache is None:
            self._cache = self._env.get_all_states()
        return self._cache[self._rng.integers(len(self._cache))]

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __repr__(self):
        return f"GRAQLAdapter({self._env!r})"


# ─── Observation adapter ──────────────────────────────────────────

class ObsAdapter:
    """
    Builds GRProblem instances from raw data, handling both
    tabular and PDDL state representations.
    """
    def __init__(self, env):
        self.env  = env
        self.kind = state_type(env)

    def from_pddl_data(self, init, true_goal, goal_set,
                        obs_actions, obs_pct):
        """Build a GRProblem from PDDL dataset fields."""
        from gr_benchmark.core.observation import Observation, ObservationSequence
        from gr_benchmark.core.problem     import GRProblem
        state  = frozenset(init)
        result = []
        for obs_str in obs_actions:
            idx = self.env.op_idx_from_obs(obs_str)
            if idx is None:
                continue
            nxt = self.env.transition(state, idx)
            result.append(Observation(state=state, action=idx, next_state=nxt))
            state = nxt
        return GRProblem(
            domain_name   = getattr(self.env, 'domain_name', 'PDDL'),
            initial_state = frozenset(init),
            true_goal     = true_goal,
            goal_set      = goal_set,
            observations  = ObservationSequence(
                observations  = result,
                true_goal     = true_goal,
                observability = obs_pct,
                noise_rate    = 0.0,
            ),
        )


# ─── Unified experiment runner ────────────────────────────────────

class BenchmarkRunner:
    """
    Runs landmark recognition experiments on any environment type.
    Handles both tabular and PDDL environments through adapters.
    """
    OBS_LEVELS = [0.10, 0.30, 0.50, 0.70, 1.00]

    def __init__(self, env, modes=None, threshold: float = 0.0, seed: int = 42):
        self.env       = env
        self.modes     = modes or ['hgc', 'huniq', 'filter']
        self.threshold = threshold
        self.seed      = seed
        self.adapter   = LandmarkAdapter(env)

    def run_tabular(self, start, true_goal, goal_set, n_episodes=50):
        from gr_benchmark.environments        import ObservationGenerator
        from gr_benchmark.recognisers.landmark import LandmarkRecogniser
        import time
        gen = ObservationGenerator(self.env, seed=self.seed)
        out = {}
        for mode in self.modes:
            rec  = LandmarkRecogniser(self.env, mode=mode, threshold=self.threshold)
            data = defaultdict(lambda: {"correct":0,"total":0,"rt":0.0})
            t0   = time.time()
            for obs in self.OBS_LEVELS:
                for ep in range(n_episodes):
                    try:
                        prob   = gen.generate(start, true_goal, goal_set,
                                              observability=obs, noise_rate=0.0,
                                              episode_id=ep)
                        result = rec.recognise(prob)
                        data[obs]["correct"] += int(result.correct)
                        data[obs]["rt"]      += result.runtime_ms
                        data[obs]["total"]   += 1
                    except Exception:
                        data[obs]["total"] += 1
            out[mode] = {"data": dict(data), "elapsed": time.time()-t0}
        return out

    def run_pddl_dir(self, domain_dir, max_per_obs=20):
        from gr_benchmark.environments.pddl_environment import load_pddl_problem
        from gr_benchmark.recognisers.landmark import LandmarkRecogniser
        from pathlib import Path
        import time
        OBS_DIRS = {"10":0.10,"30":0.30,"50":0.50,"70":0.70,"100":1.00}
        by_obs = {}
        for d, pct in OBS_DIRS.items():
            subdir = Path(domain_dir) / d
            if subdir.exists():
                tars = sorted(subdir.glob("*.tar.bz2"))[:max_per_obs]
                if tars:
                    by_obs[pct] = tars
        if not by_obs:
            return {}
        out = {}
        obs_builder = ObsAdapter(self.env)
        for mode in self.modes:
            rec  = LandmarkRecogniser(self.env, mode=mode, threshold=self.threshold)
            data = defaultdict(lambda: {"correct":0,"total":0,"rt":0.0})
            t0   = time.time()
            for obs_pct, tars in sorted(by_obs.items()):
                for tar in tars:
                    try:
                        env, init, true_goal, goal_set, obs_actions, _ = \
                            load_pddl_problem(str(tar))
                        rec.env = env
                        problem = obs_builder.from_pddl_data(
                            init, true_goal, goal_set, obs_actions, obs_pct)
                        result  = rec.recognise(problem)
                        data[obs_pct]["correct"] += int(result.correct)
                        data[obs_pct]["rt"]      += result.runtime_ms
                        data[obs_pct]["total"]   += 1
                    except Exception:
                        data[obs_pct]["total"] += 1
            out[mode] = {"data": dict(data), "elapsed": time.time()-t0}
        return out

    @staticmethod
    def print_table(results, domain=""):
        OBS = [0.10, 0.30, 0.50, 0.70, 1.00]
        if domain:
            print(f"\n  {domain}")
        print(f"  {'Mode':<8} " + "  ".join(f"{int(o*100):>4}%" for o in OBS) + "    Avg   time")
        for mode, res in results.items():
            d = res["data"]
            vals = []
            tc = tt = 0
            for obs in OBS:
                b = d.get(obs, {"correct":0,"total":0})
                a = b["correct"]/b["total"] if b["total"] else None
                vals.append(f"{a:.2f}" if a is not None else "  — ")
                tc += b["correct"]; tt += b["total"]
            avg = f"{tc/tt:.2f}" if tt else " — "
            print(f"  {mode:<8} " + "  ".join(f"{v:>5}" for v in vals) +
                  f"  {avg:>5}  ({res['elapsed']:.1f}s)")


# ─── Helper ────────────────────────────────────────────────────────

def _sk(state) -> str:
    """Convert any state to a string key."""
    if isinstance(state, dict):
        return str(sorted(state.items()))
    return str(state)