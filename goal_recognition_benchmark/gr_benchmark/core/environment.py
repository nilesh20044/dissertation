# gr_benchmark/core/environment.py

from abc import ABC, abstractmethod
from typing import Any
from gymnasium.spaces import Discrete as ActionSpace  # exported alias used by all environments


class GREnvironment(ABC):
    """
    Abstract base class for all Goal Recognition environments.

    Every environment used in this benchmark must implement this
    interface. Decouples recognisers from specific implementations
    and makes it straightforward to add new domains.

    Minimal requirements for model-free recognisers (e.g. GRAQL):
      get_all_states, get_valid_actions, transition, is_goal

    For planning-based recognisers (e.g. Landmark), also implement
    PlanningEnvironment below.
    """

    @abstractmethod
    def get_all_states(self) -> list:
        """Return list of all reachable states in the domain."""
        raise NotImplementedError

    @abstractmethod
    def get_valid_actions(self, state: Any) -> list:
        """Return list of valid action indices from state."""
        raise NotImplementedError

    @abstractmethod
    def transition(self, state: Any, action: int) -> Any:
        """
        Deterministic transition T(state, action) -> next_state.
        Must be side-effect free.
        """
        raise NotImplementedError

    @abstractmethod
    def is_goal(self, state: Any, goal: Any) -> bool:
        """Return True if state satisfies goal."""
        raise NotImplementedError

    def action_name(self, action: int) -> str:
        """Human-readable action name. Override for better debugging."""
        return str(action)

    def state_name(self, state: Any) -> str:
        """Human-readable state name. Override for better debugging."""
        return str(state)

    def get_landmarks(self, start: Any, goal: Any) -> list:
        """
        Not available on Tier 1 environments.

        LandmarkRecogniser requires get_landmarks() — upgrade to a
        PlanningEnvironment (Tier 2) or use GRAQLRecogniser instead.
        """
        raise NotImplementedError(
            f"\n\n  {type(self).__name__} is a Tier 1 environment and has no planner.\n"
            f"\n"
            f"  LandmarkRecogniser needs get_landmarks() and optimal_plan().\n"
            f"  These require a Tier 2 PlanningEnvironment.\n"
            f"\n"
            f"  Options:\n"
            f"    • Use GRAQLRecogniser instead — it works with Tier 1 envs.\n"
            f"    • Switch to a Tier 2 env: HanoiEnv, FourRoomsEnv, GridNavEnv,\n"
            f"      BlocksWorldEnv, FourRoomsEnv, PDDLEnvironment.\n"
        )


class PlanningEnvironment(GREnvironment):
    """
    Extended interface for environments that support planning.

    Required by planning-based recognisers (Landmark, etc.)
    that need access to optimal plans and landmark structures.

    Extend this class when your domain has:
      - A known transition model
      - A tractable optimal planner (BFS, A*, PDDL solver)

    Leave unimplemented for:
      - Black-box simulators
      - Learned or stochastic transition models
      - Environments where optimal planning is intractable
    """

    @abstractmethod
    def optimal_plan(self, start: Any, goal: Any) -> list:
        """
        Return list of action indices forming an optimal (shortest) plan.
        Returns [] if start == goal or no plan exists.
        """
        raise NotImplementedError

    @abstractmethod
    def get_landmarks(self, start: Any, goal: Any) -> list:
        """
        Return list of landmark states for this (start, goal) pair.
        A landmark is a state that appears on ALL optimal plans.
        Returns at minimum [goal] and [start].
        """
        raise NotImplementedError


class MDPEnvironment(GREnvironment):
    """
    Extended interface for stochastic MDP environments.

    For future use — supports probabilistic transitions and
    model-free recognisers that work with stochastic dynamics.
    Extend this class when your domain has stochastic transitions.
    """

    @abstractmethod
    def transition_prob(self, state: Any, action: int, next_state: Any) -> float:
        """P(next_state | state, action)."""
        raise NotImplementedError

    @abstractmethod
    def reward(self, state: Any, action: int, next_state: Any, goal: Any) -> float:
        """R(state, action, next_state, goal)."""
        raise NotImplementedError

# Add at the bottom of environment.py

class GymWrapper:
    """
    Optional adapter that wraps any GREnvironment into a gym.Env.

    Use this when you need Gymnasium compatibility for RL training
    (e.g. GRAQL's Q-learning loop), but your core environment is a
    plain GREnvironment with no Gymnasium dependency.

    Usage:
        env    = MyPurePythonEnv()        # implements GREnvironment
        gym_env = GymWrapper(env)          # now has gym.Env interface
        graql   = GRAQLRecogniser(env)     # recogniser uses core interface
        # gym_env used only for RL training if needed externally

    Note: GridNavEnv and BlocksWorldEnv implement gym.Env directly
    for historical reasons. New environments should implement
    GREnvironment only and use GymWrapper if Gymnasium is needed.
    """

    def __init__(self, env: GREnvironment):
        assert isinstance(env, GREnvironment), \
            f"GymWrapper requires a GREnvironment, got {type(env)}"
        self._env   = env
        self._state = None
        self._goal  = None

    def reset(self, *, start=None, goal=None, seed=None, options=None):
        all_states  = self._env.get_all_states()
        self._state = start or all_states[0]
        self._goal  = goal
        return self._state, {"goal": goal}

    def step(self, action: int):
        next_state    = self._env.transition(self._state, action)
        reached       = self._env.is_goal(next_state, self._goal)
        reward        = 1.0 if reached else 0.0
        self._state   = next_state
        return next_state, reward, reached, False, {}

    def get_valid_actions(self, state):
        return self._env.get_valid_actions(state)

    def transition(self, state, action):
        return self._env.transition(state, action)

    def get_all_states(self):
        return self._env.get_all_states()

    def is_goal(self, state, goal):
        return self._env.is_goal(state, goal)

    # Forward planning methods if available
    def optimal_plan(self, start, goal):
        if isinstance(self._env, PlanningEnvironment):
            return self._env.optimal_plan(start, goal)
        raise NotImplementedError(
            f"{type(self._env).__name__} is not a PlanningEnvironment"
        )

    def get_landmarks(self, start, goal):
        if isinstance(self._env, PlanningEnvironment):
            return self._env.get_landmarks(start, goal)
        raise NotImplementedError(
            f"{type(self._env).__name__} is not a PlanningEnvironment"
        )