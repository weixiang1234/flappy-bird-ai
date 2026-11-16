from copy import deepcopy
from dataclasses import replace

import pytest

from flappy_bird_ai.environment import EnvironmentConfig, FlappyBirdEnv

pygame = pytest.importorskip('pygame')
from flappy_bird_ai.play import Game, run
from flappy_bird_ai.renderer import PygameRenderer


@pytest.fixture(autouse=True)
def dummy_display(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    yield
    pygame.quit()


def key(keycode, kind=pygame.KEYDOWN):
    return pygame.event.Event(kind, key=keycode)


def test_space_waits_for_tick_and_flaps_once():
    game = Game(FlappyBirdEnv(), seed=42)
    dt = game.env.config.physics.dt
    game.update(dt / 2, [key(pygame.K_SPACE)])
    assert game.env.state.elapsed_steps == 0
    game.update(dt / 2, [])
    assert game.env.state.bird.velocity_y == -285
    game.update(dt, [key(pygame.K_SPACE)])  # repeat while held is ignored
    assert game.env.state.bird.velocity_y == -270
    game.update(dt, [key(pygame.K_SPACE, pygame.KEYUP), key(pygame.K_SPACE)])
    assert game.env.state.bird.velocity_y == -285


def test_catchup_uses_single_flap_then_coasts():
    game = Game(FlappyBirdEnv(), seed=42)
    reference = FlappyBirdEnv()
    reference.reset(42)
    for action in [1, 0, 0]:
        reference.step(action)
    game.update(3 * game.env.config.physics.dt, [key(pygame.K_SPACE)])
    assert game.env.state == reference.state


def test_frame_rate_does_not_change_fixed_step_physics():
    slow = Game(FlappyBirdEnv(), seed=42)
    fast = Game(FlappyBirdEnv(), seed=42)
    for _ in range(10):
        slow.update(1/30, [])
    for _ in range(80):
        fast.update(1/240, [])
    assert slow.env.state.elapsed_steps == fast.env.state.elapsed_steps == 20
    assert slow.env.state == fast.env.state


@pytest.mark.parametrize('terminal', [False, True])
def test_restart_after_end_clears_timing_and_pending_input(terminal):
    game = Game(FlappyBirdEnv(EnvironmentConfig(max_steps=1)), seed=42)
    old_pipes = game.env.state.pipes
    if terminal:
        game.env._state = replace(game.env.state,
                                  bird=replace(game.env.state.bird, y=590))
    game.update(1/60, [])
    assert game.env.state.terminated == terminal
    assert game.env.state.truncated == (not terminal)
    ended = game.env.state
    game.update(10, [key(pygame.K_SPACE)])
    assert game.env.state == ended
    game.update(10, [key(pygame.K_r)])
    assert not game.env.state.terminated and not game.env.state.truncated
    assert game.env.state.elapsed_steps == game.env.state.score == 0
    assert game.env.state.bird.y == 300
    assert game.env.state.bird.velocity_y == 0
    assert game.env.state.pipes != old_pipes
    assert game.accumulator == 0 and not game.pending_flap


def test_restart_during_live_episode():
    game = Game(FlappyBirdEnv(), seed=42)

    game.update(1 / 60, [])
    assert game.env.state.elapsed_steps == 1

    game.update(0, [key(pygame.K_r)])

    assert game.env.state.elapsed_steps == 0
    assert game.env.state.score == 0
    assert game.env.state.bird.y == 300
    assert not game.paused


@pytest.mark.parametrize('event', [key(pygame.K_ESCAPE), pygame.event.Event(pygame.QUIT)])
def test_quit_does_not_step(event):
    game = Game(FlappyBirdEnv(), seed=42)
    before = game.env.state
    game.update(1, [event])
    assert not game.running and game.env.state == before


def test_focus_loss_cancels_pending_flap():
    game = Game(FlappyBirdEnv(), seed=42)
    game.update(0, [key(pygame.K_SPACE), pygame.event.Event(pygame.WINDOWFOCUSLOST)])
    game.update(1/60, [])
    assert game.env.state.bird.velocity_y == 15


def test_drawing_preserves_state_rng_and_future_transitions():
    env, reference = FlappyBirdEnv(), FlappyBirdEnv()
    env.reset(42)
    reference.reset(42)
    renderer = PygameRenderer(env.config)
    assert renderer.screen.get_size() == (680, 600)
    for action in [0, 1, 0, 0] * 5:
        before, rng = env.state, deepcopy(env._rng.bit_generator.state)
        renderer.draw(env.state)
        renderer.draw(env.state)
        assert env.state == before
        assert env._rng.bit_generator.state == rng
        env.step(action)
        reference.step(action)
        assert env.state == reference.state
    # Exercise both end-screen messages without changing the simulator.
    renderer.draw(replace(env.state, terminated=True))
    renderer.draw(replace(env.state, truncated=True))
    assert env.state == reference.state
    renderer.close()
    assert not pygame.display.get_init()


@pytest.mark.parametrize('exit_event', [key(pygame.K_ESCAPE), pygame.event.Event(pygame.QUIT)])
def test_real_loop_launches_draws_and_exits(monkeypatch, exit_event):
    original_draw = PygameRenderer.draw
    draws = []

    def draw_and_exit(self, state):
        original_draw(self, state)
        draws.append(state)
        pygame.event.post(exit_event)

    monkeypatch.setattr(PygameRenderer, 'draw', draw_and_exit)
    run(seed=42)
    assert len(draws) == 1
    assert not pygame.display.get_init()
    assert not pygame.font.get_init()


def test_loop_cleans_up_if_drawing_fails(monkeypatch):
    def broken_draw(self, state):
        raise RuntimeError('test rendering failure')

    monkeypatch.setattr(PygameRenderer, 'draw', broken_draw)
    with pytest.raises(RuntimeError, match='test rendering failure'):
        run(seed=42)
    assert not pygame.display.get_init()






def test_mpc_game_replans_every_fixed_step_and_matches_headless():
    from flappy_bird_ai.mpc_controller import MPCController
    controller=MPCController()
    game=Game(FlappyBirdEnv(EnvironmentConfig(max_steps=3)),seed=42,controller=controller)
    reference=FlappyBirdEnv(EnvironmentConfig(max_steps=3));obs=reference.reset(42)
    headless=MPCController()
    for _ in range(3):obs,*_=reference.step(headless.act(obs))
    game.update(3/60,[])
    assert game.env.state==reference.state
    assert controller.last_diagnostic['observation']==headless.last_diagnostic['observation']
    game.update(0,[key(pygame.K_r)])
    game.update(1/60,[])
    assert game.env.state.elapsed_steps==1
    assert controller.last_diagnostic['observation'][1]==0


def test_mpc_runner_launches_and_exits(monkeypatch):
    original=PygameRenderer.draw
    def draw(self,state):
        original(self,state)
        pygame.event.post(pygame.event.Event(pygame.QUIT))
    monkeypatch.setattr(PygameRenderer,'draw',draw)
    run(seed=42,show_plan=True)
    assert not pygame.display.get_init()
