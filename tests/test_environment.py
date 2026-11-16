from dataclasses import FrozenInstanceError, replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from flappy_bird_ai.environment import (
    EnvironmentConfig, EnvironmentState, FlappyBirdEnv, PipeState,
)
from flappy_bird_ai.physics import BirdState, step_bird


@pytest.fixture
def env():
    game = FlappyBirdEnv()
    game.reset(seed=42)
    return game


def arrange(env, *, y=300.0, pipes=None):
    # Cancel the next coast step's gravity to place exact contact geometries.
    c = env.config
    env._state = EnvironmentState(
        BirdState(y, -c.physics.gravity * c.physics.dt),
        tuple(pipes) if pipes is not None else env.state.pipes,
    )


def test_reset_defaults_and_observation(env):
    state, c = env.state, env.config
    assert state.bird == BirdState(300)
    assert state.score == state.elapsed_steps == 0
    assert not state.terminated and not state.truncated
    assert all(not p.passed for p in state.pipes)
    assert [p.identifier for p in state.pipes] == [0, 1]
    assert [p.x for p in state.pipes] == [400, 640]
    obs = env.reset(seed=42)
    assert obs.shape == (5,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs, [0.5, 0, 0.75,
                                   (state.pipes[0].gap_center - 300) / 600, 0.3])
    obs[:] = 123
    assert env.state == state
    with pytest.raises(FrozenInstanceError):
        state.score = 1


def test_physics_reuse_and_pipe_speed(env):
    before = env.state
    obs, reward, terminated, truncated, info = env.step(np.int64(1))
    assert env.state.bird == step_bird(before.bird, 1, env.config.physics)
    for old, new in zip(before.pipes, env.state.pipes):
        assert new.x == pytest.approx(old.x - 2.5)
        assert new.gap_center == old.gap_center
    assert reward == 0.01 and not terminated and not truncated
    assert info == dict(score=0, elapsed_steps=1, elapsed_seconds=1/60,
                        pipes_passed_this_step=0, collision_reason=None)
    assert obs[1] == pytest.approx(-0.95)


@pytest.mark.parametrize('y,x,reason', [
    (12, 400, 'upper_boundary'), (588, 400, 'lower_boundary'),
    (222, 100, 'upper_pipe'), (378, 100, 'lower_pipe'),
    (222, 112, 'upper_pipe'), (378, 28, 'lower_pipe'),
    (10, 400, 'upper_boundary'), (590, 400, 'lower_boundary'),
])
def test_contact_and_overlap_collisions(env, y, x, reason):
    # x describes the pipe position after movement.
    arrange(env, y=y, pipes=[PipeState(x + 2.5, 300, 0), PipeState(640, 300, 1)])
    obs, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated and reward == -10
    assert info['collision_reason'] == reason
    assert info['score'] == 0
    assert np.isfinite(obs).all()
    with pytest.raises(RuntimeError):
        env.step(0)


@pytest.mark.parametrize('y,x', [(300, 100), (222.001, 100), (377.999, 100),
                                (200, 112.001), (400, 27.999)])
def test_safe_gap_and_horizontal_nonoverlap(env, y, x):
    arrange(env, y=y, pipes=[PipeState(x + 2.5, 300, 0), PipeState(640, 300, 1)])
    assert not env.step(0)[2]


def test_score_once_and_pipe_selection_during_traversal(env):
    arrange(env, pipes=[PipeState(30.5, 300, 0), PipeState(270.5, 350, 1)])
    obs, reward, done, _, info = env.step(0)
    assert not done and reward == 0.01
    assert env.state.score == 0  # right edge equals bird's left edge
    assert obs[2] == pytest.approx((28 - 100) / 400)
    obs, reward, _, _, info = env.step(0)
    assert reward == 10.01 and info['pipes_passed_this_step'] == 1
    assert env.state.score == 1 and env.state.pipes[0].passed
    assert obs[2] == pytest.approx((265.5 - 100) / 400)
    assert obs[3] > 0  # gap below bird
    assert env.step(0)[1] == 0.01
    assert env.state.score == 1


def test_collision_prevents_scoring(env):
    arrange(env, y=12, pipes=[PipeState(20, 300, 0), PipeState(640, 300, 1)])
    assert env.step(0)[1] == -10
    assert env.state.score == 0
    assert not env.state.pipes[0].passed


def test_removal_replenishment_and_gap_bounds(env):
    seen = set()
    for _ in range(500):
        # Isolate pipe lifecycle from bird flight without introducing a controller.
        env._state = replace(env.state, bird=BirdState(300, -15))
        # Move the bird through a safe gap in this geometry fixture.
        env._state = replace(env.state, pipes=tuple(
            replace(p, gap_center=300) for p in env.state.pipes))
        env.step(0)
        pipes = env.state.pipes
        assert all(p.x + 60 >= 0 for p in pipes)
        assert pipes[-1].x > 400
        assert all(150 <= p.gap_center <= 450 for p in pipes)
        assert all(b.x - a.x == pytest.approx(240) for a, b in zip(pipes, pipes[1:]))
        seen.update(p.identifier for p in pipes)
    assert len(seen) >= 6
    assert env.state.score >= 3


def test_seeded_trajectories_and_rng_independence():
    a, b, unrelated = FlappyBirdEnv(), FlappyBirdEnv(), FlappyBirdEnv()
    for episode in range(3):
        seed = 42 if episode == 0 else None
        np.testing.assert_array_equal(a.reset(seed), b.reset(seed))
        assert a.state == b.state
        for action in [0] * 100:
            unrelated.reset(123)
            left, right = a.step(action), b.step(action)
            np.testing.assert_array_equal(left[0], right[0])
            assert left[1:] == right[1:]
            assert a.state == b.state
            if left[2] or left[3]:
                break


def test_seed_reset_restores_all_state_and_changes_gaps(env):
    initial = env.state
    for _ in range(100):
        if env.step(0)[2]:
            break
    assert env.state.terminated
    env.reset(42)
    assert env.state == initial
    env.reset(43)
    assert env.state.pipes != initial.pipes
    env.reset(42)
    env.reset()
    assert env.state.pipes != initial.pipes


@pytest.mark.parametrize('collision', [False, True])
def test_step_limit_and_collision_priority(collision):
    env = FlappyBirdEnv(EnvironmentConfig(max_steps=1))
    env.reset(0)
    if collision:
        arrange(env, y=12)
    obs, reward, terminated, truncated, info = env.step(0)
    assert terminated == collision
    assert truncated == (not collision)
    assert reward == (-10 if collision else 0.01)
    assert obs.shape == (5,) and info['elapsed_steps'] == 1
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(0)
    assert not env.state.terminated and not env.state.truncated
    assert env.state.elapsed_steps == 0


@pytest.mark.parametrize('action', [-1, 2, 0.0, '1', None, True])
def test_invalid_actions_do_not_mutate_state(env, action):
    before = env.state
    with pytest.raises(ValueError):
        env.step(action)
    assert env.state == before


def test_step_requires_reset():
    with pytest.raises(RuntimeError):
        FlappyBirdEnv().step(0)


@pytest.mark.parametrize('kwargs', [
    {'width': 0}, {'height': float('nan')}, {'pipe_speed': -1},
    {'gap_size': 24}, {'gap_margin': -1}, {'gap_margin': 300},
    {'pipe_spacing': 60}, {'initial_y': 12}, {'bird_x': 0},
    {'first_pipe_x': 112}, {'max_steps': 0}, {'max_steps': True},
    {'max_steps': 1.5}, {'physics': None},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EnvironmentConfig(**kwargs)


def test_full_episodes_without_pygame_or_display():
    source = '''
import sys
class BlockPygame:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'pygame':
            raise AssertionError('Pygame must not be imported')
sys.meta_path.insert(0, BlockPygame())
from flappy_bird_ai.environment import FlappyBirdEnv
for seed in range(5):
    env = FlappyBirdEnv()
    env.reset(seed)
    while True:
        _, _, terminated, truncated, _ = env.step(0)
        if terminated or truncated:
            break
assert 'pygame' not in sys.modules
'''
    process_env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'))
    process_env.pop('DISPLAY', None)
    process_env.pop('WAYLAND_DISPLAY', None)
    subprocess.run([sys.executable, '-c', source], env=process_env,
                   check=True, capture_output=True, text=True, timeout=10)


def test_generated_successor_sequence_is_reproducible():
    games = [FlappyBirdEnv(), FlappyBirdEnv()]
    for game in games:
        game.reset(17)
    seen = set()
    for _ in range(600):
        results = []
        for game in games:
            pipe = next(p for p in game.state.pipes if p.x + 60 >= 88)
            # Prescribe safe states to exercise many seeded replenishments.
            game._state = replace(game.state, bird=BirdState(pipe.gap_center, -15))
            results.append(game.step(0))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        assert results[0][1:] == results[1][1:]
        assert games[0].state == games[1].state
        assert not results[0][2] and not results[0][3]
        seen.update(p.identifier for p in games[0].state.pipes)
    assert len(seen) >= 7


def test_observations_do_not_alias_and_are_not_clipped(env):
    first = env.reset(42)
    saved = first.copy()
    second = env.step(0)[0]
    second[:] = -123
    np.testing.assert_array_equal(first, saved)
    assert env.state.bird.y == 300.25
    env._state = replace(env.state, bird=BirdState(590, 600))
    final, _, terminated, _, _ = env.step(0)
    assert terminated
    assert final[1] > 1
    assert final[0] == pytest.approx(env.state.bird.y / env.config.height)
