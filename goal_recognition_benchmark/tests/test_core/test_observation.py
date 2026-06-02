# tests/test_core/test_observation.py

import pytest
from gr_benchmark.core.observation import (
    Observation, ObservationSequence, ObservationType
)


def test_observation_types_exist():
    assert ObservationType.FULL.value    == "full"
    assert ObservationType.PARTIAL.value == "partial"
    assert ObservationType.NOISY.value   == "noisy"


def test_observation_creation():
    obs = Observation(state=(0,0), action=1, next_state=(1,0))
    assert obs.state      == (0, 0)
    assert obs.action     == 1
    assert obs.next_state == (1, 0)
    assert obs.is_noise   == False


def test_observation_noise_flag():
    obs = Observation(state=(0,0), action=2, next_state=(0,1), is_noise=True)
    assert obs.is_noise == True


def test_observation_sequence_actions():
    obs_list = [
        Observation(state=(0,0), action=1, next_state=(1,0)),
        Observation(state=(1,0), action=3, next_state=(1,1)),
        Observation(state=(1,1), action=None, next_state=None),
    ]
    seq = ObservationSequence(
        observations=obs_list, true_goal=(4,4),
        observability=0.5, noise_rate=0.0
    )
    assert len(seq)         == 3
    assert seq.actions()    == [1, 3]    # None excluded
    assert seq.states()     == [(0,0), (1,0), (1,1)]


def test_observation_sequence_clean():
    obs_list = [
        Observation(state=(0,0), action=1, next_state=(1,0), is_noise=False),
        Observation(state=(2,2), action=2, next_state=(2,1), is_noise=True),
        Observation(state=(1,0), action=3, next_state=(1,1), is_noise=False),
    ]
    seq   = ObservationSequence(observations=obs_list, true_goal=(4,4))
    clean = seq.clean_observations()
    assert len(clean) == 2
    assert all(not o.is_noise for o in clean)