# gr_benchmark/capabilities.py
"""
Global Capabilities Registry
=============================
Single source of truth for what every recogniser and environment
supports. Used by experiment scripts to validate combinations
BEFORE training starts — not after 20 minutes of wasted compute.

Usage
-----
    from gr_benchmark.capabilities import registry, preflight_check

    # Check one combination
    issues = preflight_check("GRAQL-DivPoint", "GridOpen")
    if issues:
        for i in issues: print(i)

    # Check a full experiment config before running
    report = registry.validate_experiment({
        "recognisers": ["GRAQL-DivPoint", "Landmark-hgc"],
        "environments": ["GridOpen", "PDDLGymBlocks"],
        "requires":     ["optimal_plan", "landmarks"],
    })
    report.print()

    # Inspect anything
    registry.describe("GRAQL-DivPoint")
    registry.describe("GridOpen")
    registry.list_all()
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


# ═══════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT CAPABILITIES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class EnvCapabilities:
    """What an environment can and cannot provide."""
    name:              str
    state_type:        str          # 'tuple', 'dict', 'frozenset', 'continuous'
    action_type:       str          # 'discrete', 'continuous'
    state_space:       str          # 'finite', 'infinite'
    goal_type:         str          # 'tuple', 'dict', 'frozenset'

    # Feature flags
    has_get_all_states:  bool = True   # env.get_all_states() works
    has_optimal_plan:    bool = True   # env.optimal_plan(s, g) works
    has_landmarks:       bool = True   # env.get_landmarks(s, g) works
    has_valid_actions:   bool = True   # env.get_valid_actions(s) works
    has_transition:      bool = True   # env.transition(s, a) works
    has_reset:           bool = True   # env.reset() works
    has_pddl:            bool = False  # PDDL symbolic representation
    has_gym_interface:   bool = False  # OpenAI Gym / Gymnasium API

    notes: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
#  RECOGNISER CAPABILITIES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RecogniserCapabilities:
    """What a recogniser needs and what it supports."""
    name:          str
    family:        str          # 'landmark', 'rl', 'random', 'bayesian', 'planning'
    paper:         str          # citation shorthand

    # What it requires from the environment
    requires_get_all_states: bool = False
    requires_optimal_plan:   bool = False
    requires_landmarks:      bool = False
    requires_valid_actions:  bool = False
    requires_transition:     bool = False

    # What goal/state types it handles
    supported_goal_types:  list[str] = field(default_factory=list)
    supported_state_types: list[str] = field(default_factory=list)

    # Constructor parameters (name -> description)
    init_params: dict[str, str] = field(default_factory=dict)

    # Removed/renamed parameters that should generate warnings
    unsupported_params: dict[str, str] = field(default_factory=dict)

    # Behavioural notes for dissertation / docs
    notes: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
#  VALIDATION REPORT
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class CompatibilityReport:
    """Result of a pre-flight compatibility check."""
    recogniser:  str
    environment: str
    compatible:  bool
    errors:      list[str] = field(default_factory=list)   # blockers
    warnings:    list[str] = field(default_factory=list)   # non-fatal
    info:        list[str] = field(default_factory=list)   # useful notes

    def print(self):
        icon = "✅" if self.compatible else "❌"
        print(f"\n{icon}  {self.recogniser}  ×  {self.environment}")
        for e in self.errors:   print(f"   ❌ ERROR:   {e}")
        for w in self.warnings: print(f"   ⚠️  WARN:    {w}")
        for i in self.info:     print(f"   ℹ️  INFO:    {i}")
        if self.compatible and not self.warnings:
            print(f"   All checks passed.")


@dataclass
class ExperimentReport:
    """Result of validating a full experiment config."""
    pairs:          list[CompatibilityReport] = field(default_factory=list)
    param_warnings: list[str]                 = field(default_factory=list)

    @property
    def compatible(self) -> bool:
        return all(p.compatible for p in self.pairs)

    def print(self):
        print("\n" + "="*60)
        print("  PRE-FLIGHT EXPERIMENT COMPATIBILITY CHECK")
        print("="*60)
        errors = [p for p in self.pairs if not p.compatible]
        ok     = [p for p in self.pairs if p.compatible]
        print(f"  Pairs checked : {len(self.pairs)}")
        print(f"  ✅ Compatible : {len(ok)}")
        print(f"  ❌ Blocked    : {len(errors)}")
        for p in self.pairs:
            p.print()
        if self.param_warnings:
            print("\n  Parameter warnings:")
            for w in self.param_warnings:
                print(f"    ⚠️  {w}")
        print()
        if self.compatible:
            print("  ✅  All combinations are compatible. Safe to run.\n")
        else:
            print("  ❌  Fix errors above before running experiments.\n")


# ═══════════════════════════════════════════════════════════════════════════
#  REGISTRY
# ═══════════════════════════════════════════════════════════════════════════

class CapabilityRegistry:
    """
    Central registry. Holds all recogniser and environment capabilities.
    Validates combinations before experiments run.
    """

    def __init__(self):
        self._recognisers:  dict[str, RecogniserCapabilities] = {}
        self._environments: dict[str, EnvCapabilities]        = {}

    # ── Registration ───────────────────────────────────────────────────────

    def register_recogniser(self, caps: RecogniserCapabilities):
        self._recognisers[caps.name] = caps

    def register_environment(self, caps: EnvCapabilities):
        self._environments[caps.name] = caps

    # ── Lookup ─────────────────────────────────────────────────────────────

    def get_recogniser(self, name: str) -> RecogniserCapabilities | None:
        return self._recognisers.get(name)

    def get_environment(self, name: str) -> EnvCapabilities | None:
        return self._environments.get(name)

    # ── Compatibility check ────────────────────────────────────────────────

    def check(self, recogniser_name: str, env_name: str) -> CompatibilityReport:
        """Check one recogniser × environment pair."""
        rec = self._recognisers.get(recogniser_name)
        env = self._environments.get(env_name)

        errors, warnings, info = [], [], []

        if rec is None:
            return CompatibilityReport(
                recogniser_name, env_name, False,
                errors=[f"Recogniser '{recogniser_name}' not in registry. "
                        f"Known: {list(self._recognisers.keys())}"]
            )
        if env is None:
            return CompatibilityReport(
                recogniser_name, env_name, False,
                errors=[f"Environment '{env_name}' not in registry. "
                        f"Known: {list(self._environments.keys())}"]
            )

        # ── Feature requirement checks ─────────────────────────────────────
        checks = [
            (rec.requires_get_all_states, env.has_get_all_states,
             "get_all_states()",
             "Required for Q-table training (tabular RL). "
             "Use DQN variant for continuous/infinite state spaces."),

            (rec.requires_optimal_plan,   env.has_optimal_plan,
             "optimal_plan(s, g)",
             "Required for landmark extraction and trajectory generation. "
             "Implement a planner or use a different recogniser."),

            (rec.requires_landmarks,      env.has_landmarks,
             "get_landmarks(s, g)",
             "Required by Landmark recogniser. "
             "Implement BFS landmark extraction for this environment."),

            (rec.requires_valid_actions,  env.has_valid_actions,
             "get_valid_actions(s)",
             "Required for policy computation. "
             "All GREnvironment subclasses must implement this."),

            (rec.requires_transition,     env.has_transition,
             "transition(s, a)",
             "Required for Q-learning simulation. "
             "All GREnvironment subclasses must implement this."),
        ]

        for required, available, feature, fix in checks:
            if required and not available:
                errors.append(
                    f"{rec.name} requires {feature} but {env.name} does not support it. "
                    f"Fix: {fix}"
                )

        # ── Goal type compatibility ────────────────────────────────────────
        if (rec.supported_goal_types
                and env.goal_type not in rec.supported_goal_types):
            errors.append(
                f"{env.name} uses goal type '{env.goal_type}' but "
                f"{rec.name} only supports {rec.supported_goal_types}."
            )

        # ── State type compatibility ───────────────────────────────────────
        if (rec.supported_state_types
                and env.state_type not in rec.supported_state_types):
            errors.append(
                f"{env.name} uses state type '{env.state_type}' but "
                f"{rec.name} only supports {rec.supported_state_types}."
            )

        # ── Soft warnings ──────────────────────────────────────────────────
        if env.state_space == "infinite" and rec.requires_get_all_states:
            warnings.append(
                f"{env.name} has infinite state space — "
                f"get_all_states() may be very slow or approximate."
            )

        if rec.family == "rl" and not env.has_pddl:
            info.append(
                "RL recogniser on non-PDDL env — "
                "goal Q-values learned empirically (correct for tabular RL)."
            )

        if rec.family == "landmark" and env.has_pddl:
            info.append(
                "Landmark recogniser on PDDL env — "
                "landmark extraction uses BFS over PDDL state space (may be slow)."
            )

        compatible = len(errors) == 0
        return CompatibilityReport(
            recogniser_name, env_name, compatible,
            errors=errors, warnings=warnings, info=info
        )

    def check_params(self, recogniser_name: str,
                     params: dict[str, Any]) -> list[str]:
        """
        Check a parameter dict against a recogniser's known params.
        Returns list of warning strings (empty = all good).
        """
        rec = self._recognisers.get(recogniser_name)
        if rec is None:
            return [f"Recogniser '{recogniser_name}' not in registry."]

        warnings = []
        valid       = set(rec.init_params.keys())
        unsupported = rec.unsupported_params

        for k in params:
            if k in unsupported:
                warnings.append(
                    f"[{recogniser_name}] param '{k}' is unsupported — "
                    f"{unsupported[k]}"
                )
            elif k not in valid:
                warnings.append(
                    f"[{recogniser_name}] unknown param '{k}' — "
                    f"valid params: {sorted(valid)}"
                )
        return warnings

    def validate_experiment(self, config: dict) -> ExperimentReport:
        """
        Validate a full experiment config before it runs.

        config keys:
            recognisers  list[str]        — recogniser names
            environments list[str]        — environment names
            params       dict[str, dict]  — {recogniser_name: param_dict} (optional)
            requires     list[str]        — env features all envs must have (optional)

        Example:
            registry.validate_experiment({
                "recognisers":  ["GRAQL-DivPoint", "Landmark-hgc"],
                "environments": ["GridOpen", "PDDLGymBlocks"],
                "params": {
                    "GRAQL-DivPoint": {"n_episodes": 500, "goal_reward": 1}
                },
                "requires": ["optimal_plan"],
            })
        """
        report = ExperimentReport()

        recognisers  = config.get("recognisers", [])
        environments = config.get("environments", [])
        params       = config.get("params", {})
        requires     = config.get("requires", [])

        # Check every recogniser × environment pair
        for rec_name in recognisers:
            for env_name in environments:
                pair = self.check(rec_name, env_name)

                # Extra: check required features explicitly
                env = self._environments.get(env_name)
                if env:
                    for feature in requires:
                        if not getattr(env, f"has_{feature}", False):
                            pair.errors.append(
                                f"Experiment requires '{feature}' but "
                                f"{env_name} does not support it."
                            )
                            pair.compatible = False

                report.pairs.append(pair)

        # Check params for each recogniser
        for rec_name, rec_params in params.items():
            warnings = self.check_params(rec_name, rec_params)
            report.param_warnings.extend(warnings)

        return report

    # ── Inspection ─────────────────────────────────────────────────────────

    def describe(self, name: str):
        """Pretty-print capabilities of a recogniser or environment."""
        if name in self._recognisers:
            self._describe_recogniser(self._recognisers[name])
        elif name in self._environments:
            self._describe_environment(self._environments[name])
        else:
            print(f"'{name}' not found. "
                  f"Known: {list(self._recognisers.keys()) + list(self._environments.keys())}")

    def _describe_recogniser(self, r: RecogniserCapabilities):
        print(f"\n{'='*56}")
        print(f"  RECOGNISER: {r.name}  [{r.family}]")
        print(f"  Paper: {r.paper}")
        print(f"{'='*56}")
        reqs = [f for f, v in [
            ("get_all_states", r.requires_get_all_states),
            ("optimal_plan",   r.requires_optimal_plan),
            ("landmarks",      r.requires_landmarks),
            ("valid_actions",  r.requires_valid_actions),
            ("transition",     r.requires_transition),
        ] if v]
        print(f"  Env requirements : {reqs if reqs else 'none'}")
        print(f"  Goal types       : {r.supported_goal_types}")
        print(f"  State types      : {r.supported_state_types}")
        if r.init_params:
            print(f"\n  ✅ Init parameters:")
            for k, v in r.init_params.items():
                print(f"     {k:<22} {v}")
        if r.unsupported_params:
            print(f"\n  ❌ Unsupported (will warn):")
            for k, v in r.unsupported_params.items():
                print(f"     {k:<22} {v}")
        if r.notes:
            print(f"\n  Notes:")
            for n in r.notes: print(f"     • {n}")
        print()

    def _describe_environment(self, e: EnvCapabilities):
        print(f"\n{'='*56}")
        print(f"  ENVIRONMENT: {e.name}")
        print(f"{'='*56}")
        print(f"  State type   : {e.state_type}")
        print(f"  Action type  : {e.action_type}")
        print(f"  State space  : {e.state_space}")
        print(f"  Goal type    : {e.goal_type}")
        features = {
            "get_all_states":  e.has_get_all_states,
            "optimal_plan":    e.has_optimal_plan,
            "landmarks":       e.has_landmarks,
            "valid_actions":   e.has_valid_actions,
            "transition":      e.has_transition,
            "reset":           e.has_reset,
            "pddl":            e.has_pddl,
            "gym_interface":   e.has_gym_interface,
        }
        print(f"\n  Features:")
        for f, v in features.items():
            icon = "✅" if v else "❌"
            print(f"     {icon}  {f}")
        if e.notes:
            print(f"\n  Notes:")
            for n in e.notes: print(f"     • {n}")
        print()

    def list_all(self):
        """Print a compact overview of everything registered."""
        print(f"\n{'='*70}")
        print(f"  CAPABILITY REGISTRY OVERVIEW")
        print(f"{'='*70}")
        print(f"\n  RECOGNISERS ({len(self._recognisers)}):")
        print(f"  {'Name':<22} {'Family':<12} {'Needs states':<14} "
              f"{'Needs plan':<12} {'Needs lm'}")
        print(f"  {'-'*22} {'-'*12} {'-'*14} {'-'*12} {'-'*9}")
        for r in self._recognisers.values():
            print(f"  {r.name:<22} {r.family:<12} "
                  f"{'yes' if r.requires_get_all_states else 'no':<14} "
                  f"{'yes' if r.requires_optimal_plan   else 'no':<12} "
                  f"{'yes' if r.requires_landmarks      else 'no'}")

        print(f"\n  ENVIRONMENTS ({len(self._environments)}):")
        print(f"  {'Name':<22} {'States':<10} {'Plan':<7} {'Landmarks':<10} "
              f"{'Space':<10} {'PDDL'}")
        print(f"  {'-'*22} {'-'*10} {'-'*7} {'-'*10} {'-'*10} {'-'*5}")
        for e in self._environments.values():
            print(f"  {e.name:<22} "
                  f"{'✅' if e.has_get_all_states else '❌':<10} "
                  f"{'✅' if e.has_optimal_plan   else '❌':<7} "
                  f"{'✅' if e.has_landmarks      else '❌':<10} "
                  f"{e.state_space:<10} "
                  f"{'✅' if e.has_pddl           else '❌'}")
        print()


# ═══════════════════════════════════════════════════════════════════════════
#  SINGLETON REGISTRY INSTANCE
# ═══════════════════════════════════════════════════════════════════════════

registry = CapabilityRegistry()


# ── Register all recognisers ──────────────────────────────────────────────

registry.register_recogniser(RecogniserCapabilities(
    name   = "Random",
    family = "random",
    paper  = "Baseline",
    requires_get_all_states = False,
    requires_optimal_plan   = False,
    requires_landmarks      = False,
    requires_valid_actions  = False,
    requires_transition     = False,
    supported_goal_types    = ["tuple", "dict", "frozenset", "str"],
    supported_state_types   = ["tuple", "dict", "frozenset", "str", "continuous"],
    init_params             = {},
    unsupported_params      = {},
    notes                   = ["Requires no training. ~1/|G| accuracy always."],
))

registry.register_recogniser(RecogniserCapabilities(
    name   = "Landmark-hgc",
    family = "landmark",
    paper  = "Pereira et al. 2020 (AI Journal)",
    requires_get_all_states = False,
    requires_optimal_plan   = True,
    requires_landmarks      = True,
    requires_valid_actions  = False,
    requires_transition     = False,
    supported_goal_types    = ["tuple", "dict", "frozenset"],
    supported_state_types   = ["tuple", "dict", "frozenset"],
    init_params             = {
        "mode": "str — 'hgc' | 'huniq' (hgc = greedy consistent, huniq = unique)",
    },
    unsupported_params      = {},
    notes                   = [
        "hgc counts goals whose landmark sets are subsets of observed states.",
        "Requires optimal_plan() for BFS landmark extraction.",
        "Strong at high observability; weaker at <30% obs.",
    ],
))

registry.register_recogniser(RecogniserCapabilities(
    name   = "Landmark-huniq",
    family = "landmark",
    paper  = "Pereira et al. 2020 (AI Journal)",
    requires_get_all_states = False,
    requires_optimal_plan   = True,
    requires_landmarks      = True,
    requires_valid_actions  = False,
    requires_transition     = False,
    supported_goal_types    = ["tuple", "dict", "frozenset"],
    supported_state_types   = ["tuple", "dict", "frozenset"],
    init_params             = {
        "mode": "str — 'hgc' | 'huniq'",
    },
    unsupported_params      = {},
    notes                   = [
        "huniq counts unique landmarks — goals with landmarks seen only for them.",
        "Faster than hgc in practice (654x speedup measured). Same accuracy.",
    ],
))

_graql_init_params = {
    "alpha":           "float — Q-learning rate (paper: 0.1)",
    "gamma":           "float — discount factor (paper: 0.9)",
    "epsilon_start":   "float — initial exploration (paper: 1.0)",
    "epsilon_end":     "float — min exploration floor (paper: 0.3, floors here)",
    "n_episodes":      "int   — training episodes per goal (paper default: 500)",
    "divpoint_delta":  "float — divergence threshold, DivPoint only (default: 0.5)",
}
_graql_unsupported = {
    "goal_reward":   "removed — reward is always 1.0 (paper-accurate)",
    "learning_rate": "renamed — use 'alpha'",
    "discount":      "renamed — use 'gamma'",
    "exploration":   "renamed — use 'epsilon_start' / 'epsilon_end'",
    "delta":         "renamed — use 'divpoint_delta'",
    "n_goals":       "not a constructor param — pass goal_set to .train()",
    "reward":        "removed — reward is always 1.0",
}

registry.register_recogniser(RecogniserCapabilities(
    name   = "GRAQL-maxutil",
    family = "rl",
    paper  = "Amado et al. 2022 (AAAI-22)",
    requires_get_all_states = True,
    requires_optimal_plan   = False,
    requires_landmarks      = False,
    requires_valid_actions  = True,
    requires_transition     = True,
    supported_goal_types    = ["tuple", "dict", "frozenset", "str"],
    supported_state_types   = ["tuple", "dict", "frozenset"],
    init_params             = _graql_init_params,
    unsupported_params      = _graql_unsupported,
    notes                   = [
        "MaxUtil: Q(s,a) - mean Q(s,·). Best at high obs (≥70%).",
        "Fastest GRAQL variant (0.11ms avg runtime).",
        "Falls back gracefully when Q-tables undertrained.",
    ],
))

registry.register_recogniser(RecogniserCapabilities(
    name   = "GRAQL-KL",
    family = "rl",
    paper  = "Amado et al. 2022 (AAAI-22)",
    requires_get_all_states = True,
    requires_optimal_plan   = False,
    requires_landmarks      = False,
    requires_valid_actions  = True,
    requires_transition     = True,
    supported_goal_types    = ["tuple", "dict", "frozenset", "str"],
    supported_state_types   = ["tuple", "dict", "frozenset"],
    init_params             = _graql_init_params,
    unsupported_params      = _graql_unsupported,
    notes                   = [
        "KL-divergence between obs policy and goal policy.",
        "Best at low obs (10%) — dominates all other methods.",
        "Sensitive to noise; use MaxUtil for noisy observations.",
    ],
))

registry.register_recogniser(RecogniserCapabilities(
    name   = "GRAQL-DivPoint",
    family = "rl",
    paper  = "Amado et al. 2022 (AAAI-22)",
    requires_get_all_states = True,
    requires_optimal_plan   = False,
    requires_landmarks      = False,
    requires_valid_actions  = True,
    requires_transition     = True,
    supported_goal_types    = ["tuple", "dict", "frozenset", "str"],
    supported_state_types   = ["tuple", "dict", "frozenset"],
    init_params             = _graql_init_params,
    unsupported_params      = _graql_unsupported,
    notes                   = [
        "Finds first observation inconsistent with goal policy.",
        "Falls back to MaxUtil when Q-values have no discriminating signal.",
        "Best noise robustness at 30% noise (96.7% on Grid Open).",
        "divpoint_delta: lower = stricter (0.3 recommended for open grids).",
    ],
))

registry.register_recogniser(RecogniserCapabilities(
    name   = "GRAQL-DRACO",
    family = "rl",
    paper  = "Amado et al. feature-AC branch (GoalRecognitionAsRL, June 2025)",
    requires_get_all_states = True,
    requires_optimal_plan   = False,
    requires_landmarks      = False,
    requires_valid_actions  = True,
    requires_transition     = True,
    supported_goal_types    = ["tuple", "dict", "frozenset", "str"],
    supported_state_types   = ["tuple", "dict", "frozenset"],
    init_params             = _graql_init_params,
    unsupported_params      = _graql_unsupported,
    notes                   = [
        "DRACO: state-value based recognition (feature-AC branch).",
        "score(G) = 1 / Σ V_G(s_i)  where V(s) = max_a Q(s,a).",
        "Observed states with high value under G → G is the likely goal.",
        "Tabular adaptation: V(s) derived from Q-table (Bellman: V=max_a Q).",
        "Original uses neural AC critic get_v_s(); tabular uses Q-table.",
        "Falls back to MaxUtil when Σ V(s) ≤ 0 (undertrained/sparse reward).",
        "Key correction: uses softmin not softmax (all metrics are distances).",
        "Key correction: Q-table init at -1.0, epsilon floor 0.3 (paper-accurate).",
    ],
))

# Future recognisers (pre-registered as stubs — will error cleanly if used)
registry.register_recogniser(RecogniserCapabilities(
    name   = "R&G-Baseline",
    family = "planning",
    paper  = "Ramírez & Geffner 2010",
    requires_get_all_states = False,
    requires_optimal_plan   = True,
    requires_landmarks      = False,
    requires_valid_actions  = False,
    requires_transition     = False,
    supported_goal_types    = ["frozenset"],
    supported_state_types   = ["frozenset"],
    init_params             = {
        "planner": "str — path to FastDownward binary",
        "domain_pddl": "str — path to domain.pddl file",
    },
    unsupported_params      = {},
    notes                   = [
        "NOT YET IMPLEMENTED — requires FastDownward C++ planner.",
        "Will raise NotImplementedError if instantiated.",
        "Requires PDDL environment. Cannot run on Grid/Blocks Python envs.",
    ],
))

registry.register_recogniser(RecogniserCapabilities(
    name   = "DQN-Recogniser",
    family = "rl",
    paper  = "Paper 4 (Amado et al. / Dragan et al.)",
    requires_get_all_states = False,   # DQN doesn't need full state enumeration
    requires_optimal_plan   = False,
    requires_landmarks      = False,
    requires_valid_actions  = True,
    requires_transition     = True,
    supported_goal_types    = ["tuple", "dict", "frozenset"],
    supported_state_types   = ["tuple", "dict", "continuous"],
    init_params             = {
        "hidden_layers":   "list[int] — DQN architecture e.g. [64, 64]",
        "batch_size":      "int — replay buffer batch size",
        "replay_buffer":   "int — max replay buffer size",
        "n_episodes":      "int — training episodes",
        "alpha":           "float — learning rate",
        "gamma":           "float — discount factor",
    },
    unsupported_params      = _graql_unsupported,
    notes                   = [
        "NOT YET IMPLEMENTED — requires PyTorch.",
        "Handles continuous state spaces unlike tabular GRAQL.",
        "Suitable for larger domains where get_all_states() is infeasible.",
    ],
))


# ── Register all environments ─────────────────────────────────────────────

registry.register_environment(EnvCapabilities(
    name             = "GridOpen",
    state_type       = "tuple",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "tuple",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = False,
    notes = [
        "5×5 open grid, 4-directional movement.",
        "Many equally-optimal paths — DivPoint benefits from delta tuning.",
        "25 states, 4 actions. Fully tabular Q-learning feasible.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "GridMaze",
    state_type       = "tuple",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "tuple",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = False,
    notes = [
        "5×5 grid with walls forcing unique paths.",
        "Constrained paths make DivPoint and Landmarks stronger.",
        "All methods achieve ≥93% at high observability.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "BlocksWorld",
    state_type       = "dict",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "dict",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = False,
    notes = [
        "Pure Python 3-block Blocks World. Goals are stack configs.",
        "All 6 recognisers achieve 100% at all obs levels.",
        "Highly discriminative Q-values — best domain for DivPoint.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "PDDLGymBlocks",
    state_type       = "frozenset",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "frozenset",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = True,
    has_gym_interface  = True,
    notes = [
        "PDDLGym Blocks World. States are frozensets of PDDL literals.",
        "Env name may vary by PDDLGym version — check installed name.",
        "Landmark extraction uses BFS over PDDL state space (slower).",
        "Gym deprecation warning expected — use Gymnasium if possible.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "PDDLGymHanoi",
    state_type       = "frozenset",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "frozenset",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = True,
    has_gym_interface  = True,
    notes = [
        "PDDLGym Tower of Hanoi. Only 2 reachable goals in installed version.",
        "Env name may vary — confirm with pddlgym.envs registry.",
        "GRAQL achieves 100% on Hanoi at all obs levels.",
    ],
))

# Future: continuous env stub
registry.register_environment(EnvCapabilities(
    name             = "ContinuousGrid",
    state_type       = "continuous",
    action_type      = "continuous",
    state_space      = "infinite",
    goal_type        = "tuple",
    has_get_all_states = False,   # infinite — cannot enumerate
    has_optimal_plan   = False,   # no BFS on continuous space
    has_landmarks      = False,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = True,
    notes = [
        "NOT YET IMPLEMENTED.",
        "Infinite state space — tabular GRAQL/Landmarks INCOMPATIBLE.",
        "Only DQN-Recogniser and Random are compatible.",
        "Use check() to get a clear error before wasting compute.",
    ],
))


# ═══════════════════════════════════════════════════════════════════════════
#  CONVENIENCE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def preflight_check(recogniser_name: str, env_name: str,
                    params: dict | None = None,
                    verbose: bool = True) -> list[str]:
    """
    Quick pre-flight check. Returns list of error strings (empty = OK).
    Prints a formatted report if verbose=True.

    Example:
        errors = preflight_check("GRAQL-DivPoint", "GridOpen")
        if errors:
            raise RuntimeError("\\n".join(errors))
    """
    report = registry.check(recogniser_name, env_name)
    if params:
        report.warnings += registry.check_params(recogniser_name, params)
    if verbose:
        report.print()
    return report.errors

# ═══════════════════════════════════════════════════════════════════════════
#  NEW BUILT-IN ENVIRONMENTS (added with tier-system expansion)
# ═══════════════════════════════════════════════════════════════════════════

registry.register_environment(EnvCapabilities(
    name             = "FourRooms",
    state_type       = "tuple",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "tuple",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = False,
    notes = [
        "11×11 grid with 4 rooms and narrow doorways (default).",
        "Doorways are strong universal landmarks for cross-room goals.",
        "Landmark recognisers excel here — topology provides strong signal.",
        "DivPoint/ActionOnly underperform (many equally-valid paths per room).",
        "Tier 2 (PlanningEnvironment). Pure Python, no Gymnasium dependency.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "Hanoi",
    state_type       = "tuple",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "tuple",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = False,
    notes = [
        "Tower of Hanoi. Default: 3 disks, 3 pegs, 27 states.",
        "Highly structured: each goal has a sharply different optimal plan.",
        "All recognisers achieve high accuracy — most discriminative domain.",
        "Landmark sets are rich: many intermediate states are true landmarks.",
        "Used directly in Amado et al. AAAI-22 for evaluation.",
        "Tier 2 (PlanningEnvironment). Pure Python, no Gymnasium dependency.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "FrozenLake",
    state_type       = "tuple",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "tuple",
    has_get_all_states = True,
    has_optimal_plan   = False,   # Tier 1 only — no BFS planner
    has_landmarks      = False,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = False,
    notes = [
        "Deterministic FrozenLake (is_slippery=False). 4×4 or 8×8.",
        "Tier 1 (GREnvironment) — GRAQL and Random only.",
        "Holes are absorbing states — agent stays in hole permanently.",
        "Pure Python implementation — no Gymnasium import needed at runtime.",
        "Good domain for testing sparse-reward Q-table convergence.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "Taxi",
    state_type       = "tuple",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "tuple",
    has_get_all_states = True,
    has_optimal_plan   = False,   # Tier 1 only
    has_landmarks      = False,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = False,
    notes = [
        "Taxi pickup/dropoff on 5×5 grid. 500 states, 6 actions.",
        "Tier 1 (GREnvironment) — GRAQL and Random only.",
        "Goals differ by destination — pickup phase is shared across all goals.",
        "Tests whether recogniser can distinguish goals with shared prefixes.",
        "Classic RL benchmark from Dietterich 2000.",
    ],
))

registry.register_environment(EnvCapabilities(
    name             = "MiniGrid",
    state_type       = "tuple",
    action_type      = "discrete",
    state_space      = "finite",
    goal_type        = "tuple",
    has_get_all_states = True,
    has_optimal_plan   = True,
    has_landmarks      = True,
    has_valid_actions  = True,
    has_transition     = True,
    has_pddl           = False,
    has_gym_interface  = True,
    notes = [
        "MiniGrid — the PRIMARY test domain from Amado et al. AAAI-22.",
        "Requires: pip install minigrid",
        "State: (row, col, direction). 3 actions: turn-L, turn-R, forward.",
        "Empty-9x9, LavaCrossing, FourRooms variants supported.",
        "Tier 2 (PlanningEnvironment). BFS planner over position+direction.",
        "Use MINIGRID_AVAILABLE flag to check before import.",
    ],
))