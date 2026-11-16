"""Flappy Bird AI: autonomous gameplay using model predictive control."""
import argparse
from collections.abc import Iterable
import os
import math
import pygame
from .environment import FlappyBirdEnv
from .mpc_controller import MPCController
from .renderer import PygameRenderer

SPEED_LEVELS = (0.5, 1.0, 2.0, 4.0)
MAX_STEPS_PER_UPDATE = 12


class Game:
    """Fixed-step gameplay; view flags and telemetry never enter policy inputs."""
    def __init__(self, env: FlappyBirdEnv, seed=None, controller=None,
                 show_plan=False):
        self.env = env
        self.controller = controller
        self.observation = env.reset(seed=seed)
        self.running = True
        self.show_plan = show_plan
        self.speed_index = 1
        self.paused = False
        self.best_score = 0
        self._reset_controls()

    def _reset_controls(self):
        self.accumulator = 0.0
        self.pending_flap = False
        self.space_down = False
        self.flap_count = 0
        self.last_action = None
        self.diagnostic = None
        reset = getattr(self.controller, 'reset', None)
        if callable(reset):reset()

    @property
    def playback_speed(self):
        return SPEED_LEVELS[self.speed_index]

    def update(self, elapsed: float, events: Iterable[pygame.event.Event]):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("elapsed must be finite and nonnegative")
        restarted = False
        pause_changed = False
        for event in events:
            if event.type == pygame.QUIT:self.running = False
            elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:self.space_down = False
            elif event.type == pygame.WINDOWFOCUSLOST:self.space_down = self.pending_flap = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:self.running = False
                elif event.key == pygame.K_a:
                    self.speed_index = max(0, self.speed_index - 1)
                elif event.key == pygame.K_d:
                    self.speed_index = min(len(SPEED_LEVELS) - 1, self.speed_index + 1)
                elif event.key == pygame.K_p and not getattr(event, 'repeat', False):
                    self.paused = not self.paused
                    pause_changed = True
                    self.pending_flap = False
                elif event.key == pygame.K_t and self.controller is not None:self.show_plan = not self.show_plan
                elif event.key == pygame.K_SPACE:
                    if self.controller is None and not self.space_down and not self._done() and not self.paused:
                        self.pending_flap = True
                    self.space_down = True
                elif event.key == pygame.K_r:
                    self.observation = self.env.reset()
                    self._reset_controls()
                    self.paused = False
                    restarted = True                
        if not self.running or restarted:return
        if self._done():
            self.accumulator = 0.0
            self.pending_flap = False
            return
        # Ignore pause/resume frame time; retain only the pre-pause backlog.
        # No wall time is accumulated while paused, and no physics ticks are skipped.
        if self.paused or pause_changed:return
        self.accumulator += elapsed * self.playback_speed
        dt = self.env.config.physics.dt
        steps = 0
        # Bound work per frame to keep input responsive; retain outstanding ticks.
        while self.accumulator + 1e-12 >= dt and not self._done() and steps < MAX_STEPS_PER_UPDATE:
            steps += 1
            action = self.controller.act(self.observation) if self.controller is not None else int(self.pending_flap)
            self.observation, _, _, _, _ = self.env.step(action)
            self.last_action = action
            self.flap_count += action
            self.best_score = max(self.best_score, self.env.state.score)
            self.diagnostic = getattr(self.controller, 'last_diagnostic', None)
            self.pending_flap = False
            self.accumulator = max(0.0, self.accumulator-dt)

    def _done(self):return self.env.state.terminated or self.env.state.truncated

    def telemetry(self, label):
        return dict(mode=label,flaps=self.flap_count,best=self.best_score,action=self.last_action,
                    diagnostic=self.diagnostic,show_plan=self.show_plan,
                    speed=self.playback_speed,paused=self.paused,manual=self.controller is None,
                    catching_up=self.accumulator >= self.env.config.physics.dt)


def run(seed=None, *, manual=False, show_plan=False,
        frames=None, headless=False):
    if headless:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        os.environ['SDL_AUDIODRIVER'] = 'dummy'
    env = FlappyBirdEnv()
    controller = None if manual else MPCController()
    game = Game(env, seed, controller, show_plan)
    renderer = None
    try:
        renderer = PygameRenderer(env.config)
        label = 'Manual' if manual else 'Model Predictive Control'
        pygame.display.set_caption(f'Flappy Bird AI — {label}')
        if controller is not None:renderer.control_label = f'{label} auto   R restart   ESC quit'
        clock = pygame.time.Clock()
        rendered = 0
        while game.running and (frames is None or rendered < frames):
            elapsed = env.config.physics.dt if headless else clock.tick(60)/1000.0
            game.update(elapsed, pygame.event.get())
            if game.running:
                renderer.telemetry = game.telemetry(label)
                renderer.draw(game.env.state)
                rendered += 1
    finally:
        if renderer is not None:renderer.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--manual', action='store_true', help='play with SPACE instead of MPC')
    parser.add_argument('--show-plan', action='store_true', help='show the selected MPC trajectory')
    parser.add_argument('--headless', action='store_true', help='dummy display for a finite smoke run')
    parser.add_argument('--frames', type=int, help='exit after this many rendered frames')
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:parser.error('--frames must be positive')
    if args.headless and args.frames is None:parser.error('--headless requires --frames')
    if args.manual and args.show_plan:parser.error('--show-plan is only available in autonomous mode')
    run(args.seed,manual=args.manual,show_plan=args.show_plan,frames=args.frames,headless=args.headless)

if __name__ == '__main__':main()
