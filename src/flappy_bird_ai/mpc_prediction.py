"""Observation-only, free-flight bird prediction using the shared physics model."""

from dataclasses import dataclass, field
import math
from collections.abc import Iterable

import numpy as np

from .physics import BirdState, PhysicsConfig, step_bird


@dataclass(frozen=True)
class PredictionModel:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    observation_height: float = 600.0
    observation_velocity_scale: float = 300.0

    def __post_init__(self) -> None:
        if not isinstance(self.physics, PhysicsConfig):
            raise ValueError('physics must be a PhysicsConfig')
        for name in ('observation_height', 'observation_velocity_scale'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')


def predict_trajectory(observation: np.ndarray, action_sequence: Iterable[int],
                       model: PredictionModel = PredictionModel()) -> np.ndarray:
    """Return float64 (H+1, 2) rows [y pixels, velocity pixels/second].

    Row zero decodes the observation. Later rows follow the supplied actions.
    This is unconstrained bird motion, not collision detection or an episode
    predictor. Observation decoding scales describe the actual observation
    interface and must not change when testing mismatched model dynamics.
    """
    obs = np.asarray(observation)
    if obs.shape != (5,) or not np.isfinite(obs).all():
        raise ValueError('observation must be a finite vector of shape (5,)')
    state = BirdState(float(obs[0])*model.observation_height,
                      float(obs[1])*model.observation_velocity_scale)
    rows = [(state.y, state.velocity_y)]
    for action in action_sequence:
        state = step_bird(state, action, model.physics)
        rows.append((state.y, state.velocity_y))
    return np.array(rows, dtype=np.float64)
