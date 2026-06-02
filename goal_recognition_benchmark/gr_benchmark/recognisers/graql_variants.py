# gr_benchmark/recognisers/graql_variants.py
"""
Convenience wrappers for GRAQL distance measure variants.

Exposes GRAQL-KL and GRAQL-DivPoint as first-class recognisers
so they appear as separate rows in benchmark comparison tables.
From Amado et al. 2022 (AAAI-22) â€” all three measures are
evaluated independently in the original paper.

Safe construction:
  Use from_config(env, dict) to construct from an arbitrary config dict.
  Unknown or removed parameters are warned and dropped cleanly.

Capability checking:
  check_recogniser_compatibility(recogniser_instance, param_dict)
  â†’ tells you what will be accepted, ignored, and why.
"""

from .graql import GRAQLRecogniser

# â”€â”€ Capabilities registry â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
GRAQL_CAPABILITIES = {
    "supported_measures":   ["maxutil", "kl", "divpoint"],
    "supported_goal_types": ["tuple", "dict", "frozenset", "str"],
    "supported_obs_types":  ["state_action", "state_only", "action_only"],
    "init_params": {
        "alpha":           "float â€” Q-learning rate (paper: 0.1)",
        "gamma":           "float â€” discount factor (paper: 0.9)",
        "epsilon_start":   "float â€” initial exploration (paper: 1.0)",
        "epsilon_end":     "float â€” final exploration (paper: 0.01)",
        "n_episodes":      "int   â€” training episodes per goal (paper: 500â€“30000)",
        "divpoint_delta":  "float â€” divergence threshold, DivPoint only (default: 0.5)",
    },
    "unsupported_params": {
        "goal_reward":   "removed â€” reward is always 1.0 (paper-accurate)",
        "n_goals":       "not a constructor param â€” pass goal_set to .train()",
        "learning_rate": "renamed â€” use 'alpha'",
        "discount":      "renamed â€” use 'gamma'",
        "exploration":   "renamed â€” use 'epsilon_start' / 'epsilon_end'",
        "delta":         "renamed â€” use 'divpoint_delta'",
        "reward":        "removed â€” reward is always 1.0 (paper-accurate)",
    },
    "notes": [
        "DivPoint falls back to MaxUtil when Q-values have no discriminating signal.",
        "divpoint_delta only matters for DivPoint â€” ignored for maxutil/kl.",
        "All three measures share the same Q-tables â€” train once, use any measure.",
    ],
}

VALID_PARAMS     = set(GRAQL_CAPABILITIES["init_params"].keys()) | {"seed"}
UNSUPPORTED_MAP  = GRAQL_CAPABILITIES["unsupported_params"]   # param -> reason


def _safe_kwargs(kwargs: dict, recogniser_name: str) -> dict:
    """
    Filter kwargs to only those accepted by GRAQLRecogniser.__init__.
    Prints a clear warning for each unsupported or unknown parameter.
    """
    clean = {}
    for k, v in kwargs.items():
        if k in UNSUPPORTED_MAP:
            print(f"  [WARN] {recogniser_name}: "
                  f"ignoring unsupported param '{k}' â€” {UNSUPPORTED_MAP[k]}")
        elif k not in VALID_PARAMS:
            print(f"  [WARN] {recogniser_name}: "
                  f"ignoring unknown param '{k}'")
        else:
            clean[k] = v
    return clean


# â”€â”€ GRAQLKLRecogniser â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class GRAQLKLRecogniser(GRAQLRecogniser):
    """
    GRAQL with KL-divergence distance measure (Equation 5, Amado 2022).

    Scores goals by measuring divergence between the observed action
    distribution and the softmax policy from each Q-function.
    Lower KL-divergence = better goal match = higher score.

    Best for: dense observations (â‰¥30% obs), goal-directed domains.
    Capabilities: see GRAQL_CAPABILITIES
    """
    capabilities = GRAQL_CAPABILITIES

    def __init__(self, env,
                 alpha=0.5, gamma=0.9,
                 epsilon_start=1.0, epsilon_end=0.30,
                 n_episodes=500, **kwargs):
        seed = kwargs.pop("seed", 42)
        _safe_kwargs(kwargs, "GRAQLKLRecogniser")   # warn about bad kwargs
        super().__init__(
            env,
            measure       = "kl",
            alpha         = alpha,
            gamma         = gamma,
            epsilon_start = epsilon_start,
            epsilon_end   = epsilon_end,
            n_episodes    = n_episodes,
            seed          = seed,
        )
        self.name = "GRAQL-KL"

    @classmethod
    def from_config(cls, env, config: dict):
        """Safe constructor â€” unknown keys are warned and dropped."""
        safe = _safe_kwargs({k: v for k, v in config.items() if k != "env"},
                             "GRAQLKLRecogniser")
        return cls(env, **safe)


# â”€â”€ GRAQLDivPointRecogniser â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class GRAQLDivPointRecogniser(GRAQLRecogniser):
    """
    GRAQL with Divergence Point distance measure (Equation 6, Amado 2022).

    Finds the first observation inconsistent with goal g's policy.
    Later divergence = more consistent = higher score.

    Fallback behaviour: when Q-values have no discriminating signal
    (all goals score identically), automatically falls back to MaxUtil.
    This is correct â€” it means "not enough evidence yet."

    Best for: constrained domains (maze, Hanoi) at â‰¥50% observability.
    Parameter: divpoint_delta (default 0.5) â€” lower = stricter divergence.
    Capabilities: see GRAQL_CAPABILITIES
    """
    capabilities = GRAQL_CAPABILITIES

    def __init__(self, env,
                 alpha=0.5, gamma=0.9,
                 epsilon_start=1.0, epsilon_end=0.30,
                 n_episodes=500, **kwargs):
        seed = kwargs.pop("seed", 42)
        _safe_kwargs(kwargs, "GRAQLDivPointRecogniser")   # warn about bad kwargs
        super().__init__(
            env,
            measure        = "divpoint",
            alpha          = alpha,
            gamma          = gamma,
            epsilon_start  = epsilon_start,
            epsilon_end    = epsilon_end,
            n_episodes     = n_episodes,            seed           = seed,
        )
        self.name = "GRAQL-DivPoint"

    @classmethod
    def from_config(cls, env, config: dict):
        """Safe constructor â€” unknown keys are warned and dropped."""
        safe = _safe_kwargs({k: v for k, v in config.items() if k != "env"},
                             "GRAQLDivPointRecogniser")
        return cls(env, **safe)


# â”€â”€ Utility: capability checker â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def check_recogniser_compatibility(recogniser, param_dict: dict) -> dict:
    """
    Check whether a param_dict is compatible with a given recogniser instance.

    Returns a dict with:
      compatible  bool   â€” True if all params are accepted
      accepted    list   â€” params that will be used
      ignored     list   â€” params that will be dropped
      warnings    list   â€” human-readable explanation for each ignored param

    Example
    -------
    rec = GRAQLDivPointRecogniser(env)
    result = check_recogniser_compatibility(rec, {
        "n_episodes": 500,
        "goal_reward": 10,
        "delta": 0.1,
    })
    # result["warnings"] = [
    #   "'goal_reward' ignored â€” removed â€” reward is always 1.0",
    #   "'delta' ignored â€” renamed â€” use 'divpoint_delta'",
    # ]
    """
    caps = getattr(recogniser, "capabilities", None)
    if caps is None:
        return {
            "compatible": True,
            "accepted":   list(param_dict.keys()),
            "ignored":    [],
            "warnings":   [f"{type(recogniser).__name__} has no capabilities registry."],
        }

    accepted, ignored, warnings = [], [], []
    valid       = set(caps["init_params"].keys())
    unsupported = caps.get("unsupported_params", {})

    for k in param_dict:
        if k in valid:
            accepted.append(k)
        elif k in unsupported:
            ignored.append(k)
            warnings.append(f"'{k}' ignored â€” {unsupported[k]}")
        else:
            ignored.append(k)
            warnings.append(f"'{k}' unknown â€” not a valid param for "
                            f"{type(recogniser).__name__}")

    return {
        "compatible": len(ignored) == 0,
        "accepted":   accepted,
        "ignored":    ignored,
        "warnings":   warnings,
    }


def print_recogniser_capabilities(recogniser_class):
    """Pretty-print the capabilities of a recogniser class."""
    caps = getattr(recogniser_class, "capabilities", None)
    name = recogniser_class.__name__
    if caps is None:
        print(f"{name}: no capabilities registry"); return

    print(f"\n{'='*56}")
    print(f"  {name} â€” Supported Parameters")
    print(f"{'='*56}")
    print(f"  Measures    : {', '.join(caps['supported_measures'])}")
    print(f"  Goal types  : {', '.join(caps['supported_goal_types'])}")
    print(f"  Obs types   : {', '.join(caps['supported_obs_types'])}")
    print(f"\n  âœ…  Accepted init parameters:")
    for k, v in caps["init_params"].items():
        print(f"      {k:<20} {v}")
    print(f"\n  âŒ  Unsupported (will warn + drop):")
    for k, reason in caps["unsupported_params"].items():
        print(f"      {k:<20} {reason}")
    print(f"\n  Notes:")
    for note in caps["notes"]:
        print(f"      â€¢ {note}")
    print()