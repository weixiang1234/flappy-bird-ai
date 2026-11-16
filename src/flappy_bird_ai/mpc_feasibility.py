"""Observation-only geometric feasibility, with explicit unknown/precision limits."""

from dataclasses import dataclass, field
import math

import numpy as np

from .collision_geometry import boundary_clearances, pipe_clearances, collision_reason
from .mpc_prediction import PredictionModel, predict_trajectory


@dataclass(frozen=True)
class FeasibilityModel:
    bird: PredictionModel = field(default_factory=PredictionModel)
    width: float = 400.
    bird_x: float = 100.
    bird_half_size: float = 12.
    pipe_width: float = 60.
    pipe_speed: float = 150.
    pipe_spacing: float = 240.
    gap_size: float = 180.
    contact_tolerance: float = 1e-4

    def __post_init__(self):
        if not isinstance(self.bird, PredictionModel):
            raise ValueError('bird must be a PredictionModel')
        for name in ('width', 'bird_x', 'bird_half_size', 'pipe_width',
                     'pipe_speed', 'pipe_spacing', 'gap_size'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'invalid {name}')
        if self.pipe_spacing <= self.pipe_width:
            raise ValueError('spacing must exceed pipe width')
        if not math.isfinite(self.contact_tolerance) or self.contact_tolerance < 0:
            raise ValueError('invalid contact tolerance')


def predict_feasibility(observation, actions, model: FeasibilityModel = FeasibilityModel()) -> dict:
    """Predict endpoint collisions from a live observation and public parameters.

    Row zero is the initial sample. Later rows are hypothetical free flight even
    after collision. Only the assessed prefix has a feasibility interpretation.
    Precision ambiguity is a diagnostic guard, not a robust error bound.
    Episode age is not observed, so time-limit truncation cannot be predicted.
    """
    trajectory = predict_trajectory(observation, actions, model.bird)
    obs = np.asarray(observation)
    height = model.bird.observation_height
    radius = model.bird_half_size
    tolerance = model.contact_tolerance
    if not np.isclose(float(obs[4])*height, model.gap_size, rtol=1e-6, atol=1e-4):
        raise ValueError('observed gap differs from public gap configuration')
    center = (float(obs[0])+float(obs[3]))*height
    initial_x = model.bird_x+float(obs[2])*model.width
    rows = []
    first_collision = first_uncertain = unknown = cleared = None
    for step, (y, velocity) in enumerate(trajectory):
        x = initial_x-step*model.pipe_speed*model.bird.physics.dt
        boundary = boundary_clearances(float(y), radius, height)
        pipe = pipe_clearances(float(y), model.bird_x, radius, x,
                               model.pipe_width, center, model.gap_size)
        reason = collision_reason(float(y), model.bird_x, radius, height,
                                  [(x, center)], model.pipe_width, model.gap_size)
        # Fixed public spacing bounds earliest influence of an unseen successor.
        if unknown is None and x-model.bird_x+model.pipe_spacing <= radius+tolerance:
            unknown = step
        if cleared is None and x+model.pipe_width < model.bird_x-radius-tolerance:
            cleared = step
        horizontal_margin = min(abs(x-(model.bird_x+radius)),
                                abs(x+model.pipe_width-(model.bird_x-radius)))
        vertical_margin = min(float(y)-radius-(center-model.gap_size/2),
                              center+model.gap_size/2-(float(y)+radius))
        uncertain = tolerance > 0 and (
            min(abs(v) for v in boundary) <= tolerance
            or (pipe is not None and min(abs(v) for v in pipe) <= tolerance)
            or (horizontal_margin <= tolerance and vertical_margin <= tolerance))
        if step > 0:
            if reason is not None and first_collision is None:
                first_collision = dict(step=step, category=reason)
            if uncertain and first_uncertain is None:
                first_uncertain = step
        rows.append(dict(
            step=step, y=float(y), velocity=float(velocity), pipe_x=x,
            pipe_distance=x-model.bird_x, gap_center=center,
            gap_top=center-model.gap_size/2, gap_bottom=center+model.gap_size/2,
            upper_boundary_clearance=boundary[0], lower_boundary_clearance=boundary[1],
            upper_pipe_clearance=pipe[0] if pipe is not None else None,
            lower_pipe_clearance=pipe[1] if pipe is not None else None,
            nominal_collision=reason, precision_ambiguous=uncertain,
            unknown_obstacle_may_influence=unknown is not None))

    horizon = len(trajectory)-1
    collision_step = first_collision['step'] if first_collision else None
    if (first_collision and (unknown is None or collision_step < unknown)
            and (first_uncertain is None or collision_step < first_uncertain)):
        status = 'collision_predicted'
    elif first_uncertain is not None and (unknown is None or first_uncertain <= unknown):
        status = 'precision_ambiguous'
    elif unknown is not None:
        status = 'insufficient_observable_information'
    else:
        status = 'collision_free_observed_horizon'
    stop = min([horizon]+[v for v in (collision_step, first_uncertain, unknown) if v is not None])
    assessed = rows[1:stop+1]
    pipe_values = [min(row['upper_pipe_clearance'], row['lower_pipe_clearance'])
                   for row in assessed if row['upper_pipe_clearance'] is not None]
    if status == 'collision_free_observed_horizon':
        conclusion = ('collision_free_candidate_clears_observed_pipe' if cleared is not None
                      else 'insufficient_horizon')
    else:
        conclusion = status
    return dict(
        status=status, trajectory=rows, nominal_collision=first_collision,
        first_precision_ambiguous_step=first_uncertain, unknown_obstacle_from_step=unknown,
        observed_pipe_cleared_step=cleared, observed_pipe_clearance_conclusion=conclusion,
        assessed_through_step=stop,
        min_boundary_clearance=min((min(row['upper_boundary_clearance'], row['lower_boundary_clearance'])
                                    for row in assessed), default=None),
        min_pipe_clearance=min(pipe_values, default=None))
