"""Fixed-step bird dynamics in pixels and seconds; positive y points down."""

from dataclasses import dataclass
import math
from numbers import Integral


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1.0 / 60.0
    gravity: float = 900.0
    flap_velocity: float = -300.0

    def __post_init__(self) -> None:
        for name in ("dt", "gravity", "flap_velocity"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.dt <= 0 or self.gravity <= 0 or self.flap_velocity >= 0:
            raise ValueError("Require dt > 0, gravity > 0, and flap_velocity < 0")


@dataclass(frozen=True)
class BirdState:
    y: float
    velocity_y: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.y) or not math.isfinite(self.velocity_y):
            raise ValueError("Bird position and velocity must be finite")


def step_bird(
    state: BirdState, action: int, config: PhysicsConfig
) -> BirdState:
    """Reset velocity on flap, apply gravity, then integrate position.

    Collision handling belongs to the environment, so positions are not clamped.
    """
    if isinstance(action, bool) or not isinstance(action, Integral) or action not in (0, 1):
        raise ValueError("action must be integer 0 (coast) or 1 (flap)")
    velocity = config.flap_velocity if action == 1 else state.velocity_y
    velocity += config.gravity * config.dt
    return BirdState(y=state.y + velocity * config.dt, velocity_y=velocity)
