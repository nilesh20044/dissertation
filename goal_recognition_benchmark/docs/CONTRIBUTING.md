# Contributing to GR Benchmark

Thank you for your interest in contributing. This document covers how to add new environments, recognisers, and metrics.

## Setup

```bash
git clone https://github.com/nileshkujur/goal-recognition-benchmark
cd goal-recognition-benchmark
pip install -e ".[dev]"
pre-commit install
```

## Running tests

```bash
pytest tests/           # full suite
pytest tests/ -k hanoi  # filter by name
pytest tests/ --cov     # with coverage
```

## Adding a new environment

1. **Choose your tier.** Tier 2 (planning) gets Landmark recognisers for free.

2. **Create `gr_benchmark/environments/my_env.py`:**

```python
from gr_benchmark.core.environment import PlanningEnvironment, ActionSpace

class MyEnv(PlanningEnvironment):
    TIER = 2

    def __init__(self):
        self.action_space = ActionSpace(n=4)

    def get_all_states(self) -> list:
        ...

    def get_valid_actions(self, state) -> list:
        ...  # EXCLUDE actions that leave state unchanged (self-loops)

    def transition(self, state, action):
        ...  # MUST be pure (no self modification)

    def is_goal(self, state, goal) -> bool:
        ...

    def optimal_plan(self, start, goal) -> list:
        ...  # BFS is fine

    def get_landmarks(self, start, goal) -> list:
        ...  # at minimum return [start, goal]
```

3. **Register in `gr_benchmark/capabilities.py`** — add an `EnvCapabilities(...)` block.

4. **Export from `gr_benchmark/environments/__init__.py`.**

5. **Add tests** in `tests/test_environments/`. Use `test_new_envs.py` as a template.

### Tier protocol contract

| Method | Required | Notes |
|---|---|---|
| `get_all_states()` | Tier 1+2 | Must be finite |
| `get_valid_actions(s)` | Tier 1+2 | Exclude self-loops |
| `transition(s, a)` | Tier 1+2 | Pure function, no side effects |
| `is_goal(s, g)` | Tier 1+2 | |
| `action_space.n` | Tier 1+2 | Total actions (0..n-1) |
| `optimal_plan(s, g)` | Tier 2 | Returns [] if s==g |
| `get_landmarks(s, g)` | Tier 2 | Must include start and goal |

## Adding a new recogniser

1. **Subclass `Recogniser`** from `gr_benchmark.core.recogniser`.
2. **Declare `MIN_TIER`** — minimum environment tier you need.
3. **Implement `recognise(problem) -> RecognitionResult`.**
4. **Use `self._build_result(problem, scores)`** — it handles normalisation.
5. **Register in `capabilities.py`** with a `RecogniserCapabilities(...)` block.
6. **Add tests** in `tests/test_recognisers/`.

```python
from gr_benchmark.core.recogniser import Recogniser, RecognitionResult
from gr_benchmark.core.problem import GRProblem

class MyRecogniser(Recogniser):
    MIN_TIER = 1

    def __init__(self, env):
        super().__init__(name="MyRecogniser")
        self.env = env

    def recognise(self, problem: GRProblem) -> RecognitionResult:
        import time
        t0 = time.time()
        # ... your algorithm ...
        scores = {goal: 0.25 for goal in problem.goal_set}  # example
        return self._build_result(problem, scores, start_time=t0)
```

## Code style

- Ruff is used for linting and formatting: `ruff check gr_benchmark/`
- Line length: 100 characters
- Type hints encouraged but not required for internal methods

## Pull request checklist

- [ ] Tests pass: `pytest tests/`
- [ ] Lint passes: `ruff check gr_benchmark/`
- [ ] New environment registered in `capabilities.py` and `__init__.py`
- [ ] New recogniser registered in `capabilities.py`
- [ ] `TIER` and `action_space` set on new environments
- [ ] `_build_result()` used in new recognisers (not manual `RecognitionResult()`)