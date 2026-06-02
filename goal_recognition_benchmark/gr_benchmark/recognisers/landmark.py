# gr_benchmark/recognisers/landmark.py
"""
Landmark-based Goal Recognition — Pereira, Oren & Meneguzzi (2020)
===================================================================
Artificial Intelligence 279, 103217.
https://doi.org/10.1016/j.artint.2019.103217

Three recognition modes (matching the original JAR flags):
  hgc    — goal completion heuristic: |achieved| / |total|
  huniq  — uniqueness-weighted: Σ(1/share) achieved / Σ(1/share) all
  filter — hgc with threshold filtering of candidate set

Landmark extraction (swappable via extractor parameter):
  BFS  — env.get_landmarks(), state-level landmarks (default, tabular)
  RPG  — landmark_extractor.extract_landmarks(), fact-level (Python port)
  JAR  — use JARLandmarkRecogniser instead for exact Paper 1 results

Achievement checking:
  Uses LandmarkAdapter from gr_interface.py which handles both:
    PDDL tabular: frozenset.issubset(observed_facts)
    Tabular:      str(state) in observed_states

Public API (unchanged — run_paper1_experiments.py safe):
  LandmarkRecogniser(env, mode='hgc', threshold=0.0)
  .recognise(problem) -> RecognitionResult
  .train(domain_name, goal_set, env)  [pre-warms cache]
  .get_landmarks_for(initial_state, goal) -> list
"""
import time
import numpy as np

from gr_benchmark.core.recogniser import Recogniser, RecognitionResult
from gr_benchmark.core.problem    import GRProblem
from gr_benchmark.gr_interface    import LandmarkAdapter


class LandmarkRecogniser(Recogniser):

    VALID_MODES = ("hgc", "huniq", "filter")

    def __init__(self, env, mode: str = "hgc", threshold: float = 0.0,
                 extractor: str = "BFS"):
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got '{mode}'")
        super().__init__(name=f"Landmark-{mode}")
        self.env             = env
        self.mode            = mode
        self.threshold       = threshold
        self._extractor_name = extractor.upper()
        self._landmark_cache:  dict = {}
        self._action_lm_cache: dict = {}
        self._adapter        = LandmarkAdapter(env)
        self._extractor_obj  = self._make_extractor(extractor)

    # ── Public API ───────────────────────────────────────────────────

    def recognise(self, problem: GRProblem) -> RecognitionResult:
        t0        = time.time()
        goal_list = problem.goal_set
        self._ensure_landmarks(problem.initial_state, goal_list)

        # Build observed set via adapter (handles PDDL vs tabular correctly)
        observed = self._adapter.observed_keys(problem)

        # Landmark key sets for huniq sharing count
        goal_lm_key_sets = {
            self._gk(g): {self._lk(lm)
                          for lm in self._landmark_cache.get(self._gk(g), [])}
            for g in goal_list
        }
        # Build all_goal_landmarks dict for huniq (adapter format)
        all_goal_landmarks = {
            self._gk(g): self._landmark_cache.get(self._gk(g), [])
            for g in goal_list
        }

        # ── Score each goal ───────────────────────────────────────────
        raw: dict = {}
        for i, goal in enumerate(goal_list):
            gk  = self._gk(goal)
            lms = self._landmark_cache.get(gk, [])

            if self.mode in ("hgc", "filter"):
                raw[i] = self._adapter.hgc(lms, observed)
            else:
                raw[i] = self._adapter.huniq(lms, observed, all_goal_landmarks)

        # ── Apply threshold ───────────────────────────────────────────
        if raw:
            max_raw = max(raw.values())
            cutoff  = max_raw - self.threshold
            if self.mode == "filter":
                consistent = {i for i, s in raw.items() if s >= cutoff}
                if not consistent:
                    consistent = set(raw.keys())
                raw = {i: (s if i in consistent else 0.0) for i, s in raw.items()}
            elif self.threshold > 0.0:
                raw = {i: (s if s >= cutoff else 0.0) for i, s in raw.items()}

        # ── Prediction ────────────────────────────────────────────────
        best_idx       = max(raw, key=raw.get) if raw else 0
        predicted_goal = goal_list[best_idx]
        runtime_ms     = (time.time() - t0) * 1000

        # ── Normalised probability scores ─────────────────────────────
        arr   = np.array([raw.get(i, 0.0) for i in range(len(goal_list))], dtype=float)
        arr  -= arr.max()
        exp_v = np.exp(arr)
        probs = exp_v / exp_v.sum()
        goal_scores = {
            self._gk(goal_list[i]): float(probs[i])
            for i in range(len(goal_list))
        }

        return RecognitionResult(
            problem_id     = problem.problem_id,
            recogniser     = self.name,
            domain         = problem.domain_name,
            true_goal      = self._gk(problem.true_goal),
            predicted_goal = self._gk(predicted_goal),
            goal_scores    = goal_scores,
            correct        = (predicted_goal == problem.true_goal),
            runtime_ms     = runtime_ms,
            observability  = problem.observability(),
            noise_rate     = problem.noise_rate(),
        )

    # ── Training (pre-warms cache) ────────────────────────────────────

    def train(self, domain_name: str, goal_set: list, env=None) -> None:
        """Pre-compute and cache landmarks for all goals."""
        env = env or self.env
        # Update adapter if env changed
        if env is not self.env:
            self._adapter = LandmarkAdapter(env)
            self.env      = env

        all_states = env.get_all_states() if hasattr(env, 'get_all_states') else []
        if not all_states:
            return
        rep = all_states[0]

        print(f"  Pre-computing landmarks for {len(goal_set)} goals "
              f"[{self._extractor_name}]...", end=" ", flush=True)
        for goal in goal_set:
            gk = self._gk(goal)
            if gk not in self._landmark_cache:
                if self._extractor_name == "BFS":
                    self._landmark_cache[gk] = env.get_landmarks(rep, goal)
                else:
                    ls = self._extractor_obj.extract(env, rep, goal, goal_set)
                    self._landmark_cache[gk] = ls.landmarks
                self._action_lm_cache[gk] = env.optimal_plan(rep, goal)
        print("done")

    def get_landmarks_for(self, initial_state, goal) -> list:
        gk = self._gk(goal)
        if gk not in self._landmark_cache:
            if self._extractor_name == "BFS":
                self._landmark_cache[gk] = self.env.get_landmarks(initial_state, goal)
            else:
                ls = self._extractor_obj.extract(
                    self.env, initial_state, goal, [goal])
                self._landmark_cache[gk] = ls.landmarks
        return self._landmark_cache[gk]

    # ── Internal helpers ──────────────────────────────────────────────

    def _make_extractor(self, name: str):
        """
        Return extractor object.

        RPG requires PDDL-style named fact operators.
        Tabular environments (dicts/tuples) have no named facts,
        so RPG cannot extract meaningful landmarks — falls back to BFS.
        """
        n = name.upper()
        if n == "RPG":
            from gr_benchmark.gr_interface import is_pddl_env
            if is_pddl_env(self.env):
                from gr_benchmark.extractors.rpg import RPGExtractor
                return RPGExtractor()
            # Tabular env — RPG needs named PDDL facts, not possible here
            print("  ⚠  RPG extractor requires a PDDL environment."
                  " Falling back to BFS for tabular domain.")
            self._extractor_name = "BFS"
        if n == "JAR":
            from gr_benchmark.extractors.jar import JARExtractor
            return JARExtractor()
        from gr_benchmark.extractors.bfs import BFSExtractor
        return BFSExtractor()   # default / fallback

    def _ensure_landmarks(self, initial_state, goal_set: list) -> None:
        """Extract landmarks using the configured extractor (BFS/RPG/JAR)."""
        for goal in goal_set:
            gk = self._gk(goal)
            if gk not in self._landmark_cache:
                if self._extractor_name == "BFS":
                    # BFS: env.get_landmarks() — state-level landmarks
                    self._landmark_cache[gk] = self.env.get_landmarks(
                        initial_state, goal)
                else:
                    # RPG/JAR: extractor returns LandmarkSet with fact frozensets
                    ls = self._extractor_obj.extract(
                        self.env, initial_state, goal, goal_set)
                    self._landmark_cache[gk] = ls.landmarks

    def _gk(self, goal):
        """Hashable goal key."""
        if isinstance(goal, (frozenset, tuple)):
            return goal
        if isinstance(goal, dict):
            return frozenset((k, str(v)) for k, v in goal.items())
        return goal

    def _lk(self, lm):
        """Hashable landmark key — delegates to adapter."""
        return self._adapter.landmark_key(lm)