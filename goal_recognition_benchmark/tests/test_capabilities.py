# tests/test_capabilities.py

import pytest
from gr_benchmark.capabilities import registry, preflight_check


# ── 1. Registry population ────────────────────────────────────────────────────

def test_recognisers_registered():
    expected = [
        "Random", "Landmark-hgc", "Landmark-huniq",
        "GRAQL-maxutil", "GRAQL-KL", "GRAQL-DivPoint", "GRAQL-DRACO",
    ]
    for name in expected:
        assert registry.get_recogniser(name) is not None, \
            f"Recogniser '{name}' missing from registry"


def test_environments_registered():
    expected = ["GridOpen", "GridMaze", "BlocksWorld",
                "PDDLGymBlocks", "PDDLGymHanoi", "ContinuousGrid"]
    for name in expected:
        assert registry.get_environment(name) is not None, \
            f"Environment '{name}' missing from registry"


# ── 2. Valid combinations pass ────────────────────────────────────────────────

@pytest.mark.parametrize("rec,env", [
    ("GRAQL-maxutil",  "GridOpen"),
    ("GRAQL-KL",       "GridMaze"),
    ("GRAQL-DivPoint", "BlocksWorld"),
    ("GRAQL-DRACO",    "GridOpen"),
    ("GRAQL-DRACO",    "GridMaze"),
    ("GRAQL-DRACO",    "BlocksWorld"),
    ("Landmark-hgc",   "GridOpen"),
    ("Landmark-huniq", "GridMaze"),
    ("Random",         "GridOpen"),
    ("Random",         "ContinuousGrid"),
    ("Random",         "PDDLGymBlocks"),
    ("GRAQL-maxutil",  "PDDLGymBlocks"),
    ("Landmark-hgc",   "PDDLGymHanoi"),
    ("GRAQL-DRACO",    "PDDLGymBlocks"),
])
def test_valid_combination_compatible(rec, env):
    result = registry.check(rec, env)
    assert result.compatible, \
        f"{rec} × {env} should be compatible but got errors: {result.errors}"


# ── 3. Invalid combinations are blocked ───────────────────────────────────────

@pytest.mark.parametrize("rec,env,expected_in_error", [
    ("GRAQL-maxutil",  "ContinuousGrid", "get_all_states"),
    ("GRAQL-KL",       "ContinuousGrid", "get_all_states"),
    ("GRAQL-DivPoint", "ContinuousGrid", "get_all_states"),
    ("GRAQL-DRACO",    "ContinuousGrid", "get_all_states"),
    ("Landmark-hgc",   "ContinuousGrid", "optimal_plan"),
    ("Landmark-huniq", "ContinuousGrid", "optimal_plan"),
])
def test_invalid_combination_blocked(rec, env, expected_in_error):
    result = registry.check(rec, env)
    assert not result.compatible, \
        f"{rec} × {env} should be blocked but was compatible"
    assert any(expected_in_error in e for e in result.errors), \
        f"Expected '{expected_in_error}' in errors, got: {result.errors}"


# ── 4. Unknown names give clear errors ───────────────────────────────────────

def test_unknown_recogniser_gives_error():
    result = registry.check("FakeRecogniser", "GridOpen")
    assert not result.compatible
    assert any("Known:" in e for e in result.errors)


def test_unknown_environment_gives_error():
    result = registry.check("GRAQL-maxutil", "FakeEnv")
    assert not result.compatible
    assert any("Known:" in e for e in result.errors)


def test_both_unknown_gives_error():
    result = registry.check("FakeRec", "FakeEnv")
    assert not result.compatible


# ── 5. Parameter checking ─────────────────────────────────────────────────────

def test_valid_params_no_warnings():
    warns = registry.check_params("GRAQL-DivPoint", {
        "n_episodes": 500, "alpha": 0.1, "divpoint_delta": 0.3,
    })
    assert warns == [], f"Expected no warnings, got: {warns}"


def test_draco_valid_params_no_warnings():
    warns = registry.check_params("GRAQL-DRACO", {
        "n_episodes": 500, "alpha": 0.1, "gamma": 0.9,
        "epsilon_end": 0.3,
    })
    assert warns == [], f"Expected no warnings for DRACO, got: {warns}"


def test_removed_param_flagged():
    warns = registry.check_params("GRAQL-maxutil", {"goal_reward": 10})
    assert any("goal_reward" in w for w in warns)


def test_renamed_param_flagged():
    warns = registry.check_params("GRAQL-DivPoint", {"delta": 0.1})
    assert any("delta" in w for w in warns)


def test_unknown_param_flagged():
    warns = registry.check_params("GRAQL-KL", {"hidden_layers": [64, 64]})
    assert any("hidden_layers" in w for w in warns)


def test_valid_param_not_flagged():
    warns = registry.check_params("GRAQL-DivPoint", {"n_episodes": 500})
    assert not any("n_episodes" in w for w in warns)


def test_unknown_recogniser_param_check():
    warns = registry.check_params("DoesNotExist", {"n_episodes": 500})
    assert len(warns) > 0


# ── 6. Full experiment validation ────────────────────────────────────────────

def test_valid_experiment_compatible():
    report = registry.validate_experiment({
        "recognisers":  ["GRAQL-maxutil", "GRAQL-DRACO", "Landmark-hgc", "Random"],
        "environments": ["GridOpen", "GridMaze", "BlocksWorld"],
    })
    assert report.compatible


def test_experiment_with_bad_env_not_compatible():
    report = registry.validate_experiment({
        "recognisers":  ["GRAQL-maxutil", "GRAQL-DRACO", "Landmark-hgc"],
        "environments": ["ContinuousGrid"],
    })
    assert not report.compatible


def test_experiment_param_warnings_surfaced():
    report = registry.validate_experiment({
        "recognisers":  ["GRAQL-DRACO"],
        "environments": ["GridOpen"],
        "params": {
            "GRAQL-DRACO": {"goal_reward": 99, "n_episodes": 500},
        },
    })
    assert report.compatible
    assert any("goal_reward" in w for w in report.param_warnings)


def test_experiment_requires_feature_check():
    report = registry.validate_experiment({
        "recognisers":  ["Random"],
        "environments": ["ContinuousGrid"],
        "requires":     ["optimal_plan"],
    })
    assert not report.compatible


# ── 7. preflight_check() ─────────────────────────────────────────────────────

def test_preflight_valid_returns_empty():
    errors = preflight_check("GRAQL-DivPoint", "GridOpen", verbose=False)
    assert errors == []


def test_preflight_draco_valid():
    errors = preflight_check("GRAQL-DRACO", "GridOpen", verbose=False)
    assert errors == []


def test_preflight_draco_continuous_blocked():
    errors = preflight_check("GRAQL-DRACO", "ContinuousGrid", verbose=False)
    assert len(errors) > 0


def test_preflight_invalid_returns_errors():
    errors = preflight_check("GRAQL-maxutil", "ContinuousGrid", verbose=False)
    assert len(errors) > 0


def test_preflight_with_bad_params_warns():
    errors = preflight_check(
        "GRAQL-DivPoint", "GridOpen",
        params={"goal_reward": 1},
        verbose=False,
    )
    assert errors == []   # param warning ≠ hard blocker


# ── 8. Environment feature flags correct ─────────────────────────────────────

def test_continuous_grid_missing_features():
    env = registry.get_environment("ContinuousGrid")
    assert not env.has_get_all_states
    assert not env.has_optimal_plan
    assert not env.has_landmarks


def test_grid_open_has_all_features():
    env = registry.get_environment("GridOpen")
    assert env.has_get_all_states
    assert env.has_optimal_plan
    assert env.has_landmarks
    assert env.has_valid_actions
    assert env.has_transition


def test_pddlgym_has_pddl_flag():
    env = registry.get_environment("PDDLGymBlocks")
    assert env.has_pddl
    assert env.has_gym_interface


# ── 9. Recogniser requirement flags correct ──────────────────────────────────

def test_random_requires_nothing():
    rec = registry.get_recogniser("Random")
    assert not rec.requires_get_all_states
    assert not rec.requires_optimal_plan
    assert not rec.requires_landmarks


def test_graql_requires_states_and_actions():
    for name in ["GRAQL-maxutil", "GRAQL-KL", "GRAQL-DivPoint", "GRAQL-DRACO"]:
        rec = registry.get_recogniser(name)
        assert rec.requires_get_all_states, f"{name} should require get_all_states"
        assert rec.requires_valid_actions,  f"{name} should require valid_actions"
        assert rec.requires_transition,     f"{name} should require transition"


def test_draco_same_requirements_as_other_graql():
    """DRACO needs the same env features as other tabular GRAQL methods."""
    draco   = registry.get_recogniser("GRAQL-DRACO")
    maxutil = registry.get_recogniser("GRAQL-maxutil")
    assert draco.requires_get_all_states == maxutil.requires_get_all_states
    assert draco.requires_valid_actions  == maxutil.requires_valid_actions
    assert draco.requires_transition     == maxutil.requires_transition
    assert draco.requires_optimal_plan   == maxutil.requires_optimal_plan


def test_draco_notes_mention_value_function():
    rec = registry.get_recogniser("GRAQL-DRACO")
    combined = " ".join(rec.notes).lower()
    assert "value" in combined or "v(s)" in combined.lower()


def test_landmark_requires_plan_and_landmarks():
    for name in ["Landmark-hgc", "Landmark-huniq"]:
        rec = registry.get_recogniser(name)
        assert rec.requires_optimal_plan, f"{name} should require optimal_plan"
        assert rec.requires_landmarks,    f"{name} should require landmarks"
        assert not rec.requires_get_all_states, \
            f"{name} should NOT require get_all_states"


# ── 10. DRACO family / paper attribution ─────────────────────────────────────

def test_draco_family_is_rl():
    rec = registry.get_recogniser("GRAQL-DRACO")
    assert rec.family == "rl"


def test_draco_paper_mentions_feature_ac():
    rec = registry.get_recogniser("GRAQL-DRACO")
    assert "feature-AC" in rec.paper or "feature_ac" in rec.paper.lower() \
        or "feature" in rec.paper.lower()


# ── 11. Paper-accuracy corrections documented ────────────────────────────────

def test_graql_epsilon_end_documented():
    """epsilon_end should mention the 0.3 floor from the paper."""
    for name in ["GRAQL-maxutil", "GRAQL-KL", "GRAQL-DivPoint", "GRAQL-DRACO"]:
        rec = registry.get_recogniser(name)
        ep_doc = rec.init_params.get("epsilon_end", "")
        assert "0.3" in ep_doc or "floor" in ep_doc, \
            f"{name}: epsilon_end should document the 0.3 floor"


# ── 12. describe() and list_all() don't crash ────────────────────────────────

def test_describe_recogniser_no_crash(capsys):
    registry.describe("GRAQL-DRACO")
    out = capsys.readouterr().out
    assert "GRAQL-DRACO" in out


def test_describe_environment_no_crash(capsys):
    registry.describe("GridOpen")
    out = capsys.readouterr().out
    assert "GridOpen" in out


def test_describe_unknown_no_crash(capsys):
    registry.describe("DoesNotExist")
    out = capsys.readouterr().out
    assert "not found" in out.lower() or "Known" in out


def test_list_all_no_crash(capsys):
    registry.list_all()
    out = capsys.readouterr().out
    assert "RECOGNISERS" in out
    assert "ENVIRONMENTS" in out
    assert "GRAQL-DRACO" in out