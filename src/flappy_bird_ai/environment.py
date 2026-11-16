"""Seeded headless environment; rendering and controllers are independent."""

from dataclasses import dataclass, field, replace
import math
from numbers import Integral

import numpy as np

from .physics import BirdState, PhysicsConfig, step_bird
from .collision_geometry import collision_reason


@dataclass(frozen=True)
class EnvironmentConfig:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    width: float = 400.0
    height: float = 600.0
    bird_x: float = 100.0
    initial_y: float = 300.0
    bird_half_size: float = 12.0
    pipe_speed: float = 150.0
    pipe_width: float = 60.0
    gap_size: float = 180.0
    pipe_spacing: float = 240.0
    gap_margin: float = 60.0
    first_pipe_x: float = 400.0
    max_steps: int = 18_000

    def __post_init__(self) -> None:
        if not isinstance(self.physics, PhysicsConfig):
            raise ValueError("physics must be a PhysicsConfig")
        for name in ("width", "height", "bird_half_size", "pipe_speed",
                     "pipe_width", "gap_size", "pipe_spacing"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("bird_x", "initial_y", "gap_margin", "first_pipe_x"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not self.bird_half_size < self.bird_x < self.width - self.bird_half_size:
            raise ValueError("bird must start inside horizontal boundaries")
        if not self.bird_half_size < self.initial_y < self.height - self.bird_half_size:
            raise ValueError("bird must start inside vertical boundaries")
        if self.gap_margin < 0 or self.gap_size + 2 * self.gap_margin > self.height:
            raise ValueError("gap and margins must fit within height")
        if self.gap_size <= 2 * self.bird_half_size:
            raise ValueError("gap must be larger than bird")
        if self.pipe_spacing <= self.pipe_width:
            raise ValueError("pipe spacing must exceed pipe width")
        if self.first_pipe_x <= self.bird_x + self.bird_half_size:
            raise ValueError("first pipe must start ahead of bird")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, Integral) or self.max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")


@dataclass(frozen=True)
class PipeState:
    x: float
    gap_center: float
    identifier: int
    passed: bool = False


@dataclass(frozen=True)
class EnvironmentState:
    bird: BirdState
    pipes: tuple[PipeState, ...]
    score: int = 0
    elapsed_steps: int = 0
    terminated: bool = False
    truncated: bool = False


class FlappyBirdEnv:
    """Call reset before step. State snapshots are immutable, observations copies.

    The local RNG and next pipe identifier are additional internal bookkeeping;
    `state` alone is not a serialization of the complete random simulator state.
    Collision checks use endpoint geometry, not swept trajectories.
    """

    def __init__(self, config: EnvironmentConfig | None = None) -> None:
        self.config = config if config is not None else EnvironmentConfig()
        self._rng = np.random.default_rng()
        self._next_pipe_id = 0
        self._state: EnvironmentState | None = None

    @property
    def state(self) -> EnvironmentState:
        if self._state is None:
            raise RuntimeError("call reset before accessing state or stepping")
        return self._state

    def _new_pipe(self, x: float) -> PipeState:
        c = self.config
        center = self._rng.uniform(c.gap_margin + c.gap_size / 2,
                                   c.height - c.gap_margin - c.gap_size / 2)
        pipe = PipeState(x=x, gap_center=float(center), identifier=self._next_pipe_id)
        self._next_pipe_id += 1
        return pipe

    def _replenish(self, pipes: list[PipeState]) -> tuple[PipeState, ...]:
        c = self.config
        # Keep a pipe beyond the right edge as the visible world's successor.
        while pipes[-1].x <= c.width:
            pipes.append(self._new_pipe(pipes[-1].x + c.pipe_spacing))
        return tuple(pipe for pipe in pipes if pipe.x + c.pipe_width >= 0)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._next_pipe_id = 0
        pipes = self._replenish([self._new_pipe(self.config.first_pipe_x)])
        self._state = EnvironmentState(BirdState(self.config.initial_y), pipes)
        return self._observation()

    def _collision(self, bird: BirdState, pipes: list[PipeState]) -> str | None:
        c = self.config
        return collision_reason(bird.y, c.bird_x, c.bird_half_size, c.height,
            ((pipe.x, pipe.gap_center) for pipe in pipes), c.pipe_width, c.gap_size)

    def _observation(self) -> np.ndarray:
        c, state = self.config, self.state
        pipe = next(pipe for pipe in state.pipes
                    if pipe.x + c.pipe_width >= c.bird_x - c.bird_half_size)
        return np.array([
            state.bird.y / c.height,
            state.bird.velocity_y / abs(c.physics.flap_velocity),
            (pipe.x - c.bird_x) / c.width,
            (pipe.gap_center - state.bird.y) / c.height,
            c.gap_size / c.height,
        ], dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        state, c = self.state, self.config
        if state.terminated or state.truncated:
            raise RuntimeError("episode ended; call reset before stepping")
        # step_bird validates actions before any environment state is changed.
        bird = step_bird(state.bird, action, c.physics)
        pipes = [replace(pipe, x=pipe.x - c.pipe_speed * c.physics.dt)
                 for pipe in state.pipes]
        elapsed_steps = state.elapsed_steps + 1
        collision = self._collision(bird, pipes)
        passed = 0
        if collision is None:
            for index, pipe in enumerate(pipes):
                if not pipe.passed and pipe.x + c.pipe_width < c.bird_x - c.bird_half_size:
                    pipes[index] = replace(pipe, passed=True)
                    passed += 1
        terminated = collision is not None
        truncated = not terminated and elapsed_steps >= c.max_steps
        self._state = EnvironmentState(
            bird, self._replenish(pipes), state.score + passed,
            elapsed_steps, terminated, truncated,
        )
        reward = -10.0 if terminated else 0.01 + 10.0 * passed
        info = {
            "score": self.state.score,
            "elapsed_steps": elapsed_steps,
            "elapsed_seconds": elapsed_steps * c.physics.dt,
            "pipes_passed_this_step": passed,
            "collision_reason": collision,
        }
        return self._observation(), reward, terminated, truncated, info
