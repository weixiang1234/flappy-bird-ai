import numpy as np
import pytest

from flappy_bird_ai.physics import BirdState, PhysicsConfig, step_bird


def test_gravity_and_semi_implicit_analytical_trajectory():
    config = PhysicsConfig()
    initial = BirdState(y=100.0, velocity_y=-20.0)
    state = initial
    steps = 20
    for _ in range(steps):
        previous_velocity = state.velocity_y
        state = step_bird(state, 0, config)
        assert state.velocity_y > previous_velocity
    assert state.velocity_y == pytest.approx(
        initial.velocity_y + steps * config.gravity * config.dt
    )
    assert state.y == pytest.approx(
        initial.y + steps * initial.velocity_y * config.dt
        + config.gravity * config.dt**2 * steps * (steps + 1) / 2
    )
    assert initial == BirdState(100.0, -20.0)


@pytest.mark.parametrize("initial_velocity", [-1000.0, 0.0, 1000.0])
def test_flap_resets_velocity_before_gravity(initial_velocity):
    state = step_bird(BirdState(200.0, initial_velocity), 1, PhysicsConfig())
    assert state.velocity_y == pytest.approx(-285.0)
    assert state.y == pytest.approx(195.25)


def test_repeated_flaps_do_not_accumulate_velocity():
    config = PhysicsConfig()
    first = step_bird(BirdState(200.0), 1, config)
    second = step_bird(first, 1, config)
    assert second.velocity_y == first.velocity_y


def test_fixed_actions_produce_identical_headless_trajectories():
    def rollout():
        state = BirdState(256.0)
        trajectory = []
        for action in [0, 0, 1, 0, 1, 0] * 10:
            state = step_bird(state, action, PhysicsConfig())
            trajectory.append(state)
        return trajectory

    assert rollout() == rollout()


@pytest.mark.parametrize("action", [-1, 2, 0.0, "1", None, True])
def test_invalid_action_is_rejected(action):
    with pytest.raises(ValueError):
        step_bird(BirdState(100.0), action, PhysicsConfig())


def test_numpy_integer_actions_are_supported():
    assert step_bird(BirdState(100.0), np.int64(1), PhysicsConfig()).velocity_y < 0


@pytest.mark.parametrize("kwargs", [
    {"dt": 0}, {"dt": -1}, {"gravity": -1}, {"flap_velocity": 0},
    {"gravity": float("nan")}, {"dt": float("inf")},
    {"flap_velocity": float("-inf")},
])
def test_invalid_physics_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PhysicsConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"y": float("nan")}, {"y": 100, "velocity_y": float("inf")},
])
def test_nonfinite_state_is_rejected(kwargs):
    with pytest.raises(ValueError):
        BirdState(**kwargs)
