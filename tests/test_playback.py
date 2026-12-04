"""Playback changes scheduling, never simulation transitions or decisions."""
from dataclasses import replace
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import pygame
import pytest
from flappy_bird_ai.environment import EnvironmentConfig, FlappyBirdEnv
from flappy_bird_ai.mpc_controller import MPCController
from flappy_bird_ai.play import Game, SPEED_LEVELS, MAX_STEPS_PER_UPDATE
from flappy_bird_ai.renderer import PygameRenderer


def key(code):
    return pygame.event.Event(pygame.KEYDOWN, key=code)


def test_default_and_bounded_speed_selection():
    game = Game(FlappyBirdEnv(), seed=42)
    assert game.playback_speed == 1
    for _ in range(10): game.update(0, [key(pygame.K_a)])
    assert game.playback_speed == SPEED_LEVELS[0]
    for _ in range(10): game.update(0, [key(pygame.K_d)])
    assert game.playback_speed == SPEED_LEVELS[-1]


def test_pause_resume_no_backlog_or_stale_manual_action():
    game = Game(FlappyBirdEnv(), seed=42)
    dt = game.env.config.physics.dt
    game.update(dt / 2, [])
    state = game.env.state
    game.update(10, [key(pygame.K_p), key(pygame.K_SPACE)])
    game.update(100, [key(pygame.K_d), key(pygame.K_t)])
    assert game.env.state == state and game.paused
    assert game.accumulator == dt / 2
    game.update(100, [key(pygame.K_p)])
    assert game.env.state == state and not game.paused
    game.update(dt / 4, [])  # retained half tick plus half tick at 2x
    assert game.env.state.elapsed_steps == 1
    assert game.last_action == 0


class RecordingMPC(MPCController):
    def __init__(self):
        super().__init__()
        self.actions = []
    def act(self, observation):
        action = super().act(observation)
        self.actions.append(action)
        return action


def rollout(speed):
    config = replace(EnvironmentConfig(), max_steps=120)
    controller = RecordingMPC()
    game = Game(FlappyBirdEnv(config), seed=42, controller=controller)
    game.speed_index = SPEED_LEVELS.index(speed)
    while not game._done(): game.update(1/60, [])
    assert len(controller.actions) == game.env.state.elapsed_steps == 120
    return controller.actions, game.env.state, game.observation.tolist()


@pytest.mark.parametrize("speed", SPEED_LEVELS)
def test_speed_preserves_every_action_physics_and_outcome(speed):
    assert rollout(speed) == rollout(1.0)


def test_spike_retains_steps_and_replans_each_tick():
    controller = RecordingMPC()
    game = Game(FlappyBirdEnv(replace(EnvironmentConfig(), max_steps=60)), seed=42,
                controller=controller)
    game.update(1, [])
    assert game.env.state.elapsed_steps == MAX_STEPS_PER_UPDATE
    assert game.accumulator == pytest.approx(1 - MAX_STEPS_PER_UPDATE/60)
    assert game.telemetry("MPC")["catching_up"]
    while not game._done(): game.update(0, [])
    reference = RecordingMPC()
    env = FlappyBirdEnv(replace(EnvironmentConfig(), max_steps=60))
    observation = env.reset(seed=42)
    for _ in range(60): observation, *_ = env.step(reference.act(observation))
    assert controller.actions == reference.actions
    assert game.env.state == env.state


@pytest.mark.parametrize("elapsed", [-1, float("inf"), float("nan")])
def test_invalid_elapsed_rejected(elapsed):
    with pytest.raises(ValueError): Game(FlappyBirdEnv()).update(elapsed, [])


@pytest.mark.parametrize("manual", [False, True])
def test_panel_controls_are_context_sensitive_and_render_read_only(manual):
    game = Game(FlappyBirdEnv(), seed=42, controller=None if manual else MPCController())
    game.update(1/60, [])
    game.update(0, [key(pygame.K_p)])
    state = game.env.state
    renderer = PygameRenderer(game.env.config)
    labels = []
    original = renderer._text
    def record(text, *args, **kwargs):
        labels.append(text)
        return original(text, *args, **kwargs)
    renderer._text = record
    try:
        renderer.telemetry = game.telemetry("Manual" if manual else "MPC")
        renderer.draw(state)
        # Playback speed and status are displayed separately.
        assert any("PLAYBACK" in text and "1×" in text for text in labels)
        assert "Paused" in labels

        # Controls must remain appropriate for the selected mode.
        assert ("SPACE  flap" in labels) == manual
        assert any(text.startswith("T  plan") for text in labels) != manual

        # Performance information must remain visible.
        assert "PERFORMANCE" in labels
        assert "Time" in labels

        # Rendering must not modify the simulation.
        assert game.env.state == state
    finally: renderer.close()
