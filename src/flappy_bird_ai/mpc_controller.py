"""Minimal finite-candidate receding-horizon controller using public observations."""

from dataclasses import dataclass, field
import math
from time import perf_counter

import numpy as np

from .mpc_candidates import generate_candidates
from .mpc_feasibility import FeasibilityModel, predict_feasibility


@dataclass(frozen=True)
class MPCParameters:
    horizon: int = 30
    approach_distance: float = 240.0
    clearance_margin: float = 24.0
    alignment_weight: float = 1.0
    velocity_weight: float = 0.1
    flap_weight: float = 0.03
    clearance_weight: float = 2.0
    terminal_weight: float = 1.0

    def __post_init__(self):
        generate_candidates(self.horizon)
        for name in ('approach_distance', 'clearance_margin'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('alignment_weight', 'velocity_weight', 'flap_weight',
                     'clearance_weight', 'terminal_weight'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be nonnegative and finite')


def trajectory_cost(prediction, actions, model=FeasibilityModel(), parameters=MPCParameters(),
                    prefix_steps=None):
    """Dimensionless cost on a valid prefix; never fit unknown successor gaps."""
    count = len(actions) if prefix_steps is None else prefix_steps
    rows = prediction['trajectory'][1:count+1] or prediction['trajectory'][:1]
    height = model.bird.observation_height
    velocity_scale = model.bird.observation_velocity_scale
    gap_clearance = model.gap_size/2-model.bird_half_size
    if gap_clearance <= 0:
        raise ValueError('gap must fit bird')
    alignment, velocity, clearance = [], [], []
    for row in rows:
        # Once this pipe clears, its center is no longer a useful future target.
        relevant = row['pipe_x']+model.pipe_width >= model.bird_x-model.bird_half_size
        proximity = (max(0., 1-max(row['pipe_distance']-model.bird_half_size, 0.)
                         /parameters.approach_distance) if relevant else 0.)
        alignment.append(proximity*((row['y']-row['gap_center'])/gap_clearance)**2)
        velocity.append(proximity*(row['velocity']/velocity_scale)**2)
        margins = [row['upper_boundary_clearance'], row['lower_boundary_clearance']]
        if row['upper_pipe_clearance'] is not None:
            margins += [row['upper_pipe_clearance'], row['lower_pipe_clearance']]
        clearance.append((max(0., parameters.clearance_margin-min(margins))
                          /parameters.clearance_margin)**2)
    last = rows[-1]
    target = (1-proximity)*height/2+proximity*last['gap_center']
    terms = dict(alignment=float(np.mean(alignment)), velocity=float(np.mean(velocity)),
                 flaps=sum(actions[:count]), clearance=float(np.mean(clearance)),
                 terminal=((last['y']-target)/height)**2+0.1*(last['velocity']/velocity_scale)**2)
    weights = dict(alignment=parameters.alignment_weight, velocity=parameters.velocity_weight,
                   flaps=parameters.flap_weight, clearance=parameters.clearance_weight,
                   terminal=parameters.terminal_weight)
    return sum(weights[key]*value for key, value in terms.items()), terms


@dataclass
class MPCController:
    parameters: MPCParameters = field(default_factory=MPCParameters)
    model: FeasibilityModel = field(default_factory=FeasibilityModel)
    last_diagnostic: dict | None = field(default=None, init=False)

    def act(self, observation: np.ndarray) -> int:
        start = perf_counter()
        candidates = generate_candidates(self.parameters.horizon)
        records = []
        predictions = []
        for index, sequence in enumerate(candidates):
            prediction = predict_feasibility(observation, sequence, self.model)
            predictions.append(prediction)
            feasible = prediction['status'] == 'collision_free_observed_horizon'
            limits = [self.parameters.horizon+1]
            for key in ('first_precision_ambiguous_step', 'unknown_obstacle_from_step'):
                if prediction[key] is not None:
                    limits.append(prediction[key])
            if prediction['nominal_collision'] is not None:
                limits.append(prediction['nominal_collision']['step'])
            prefix = max(0, min(limits)-1)
            cost, terms = trajectory_cost(prediction, sequence, self.model, self.parameters, prefix)
            records.append(dict(index=index, sequence=list(sequence), feasible=feasible,
                status=prediction['status'], known_safe_prefix_steps=prefix, cost=cost, cost_terms=terms,
                min_boundary_clearance=prediction['min_boundary_clearance'],
                min_pipe_clearance=prediction['min_pipe_clearance'],
                nominal_collision=prediction['nominal_collision'],
                first_precision_ambiguous_step=prediction['first_precision_ambiguous_step'],
                unknown_obstacle_from_step=prediction['unknown_obstacle_from_step']))
        feasible_records = [r for r in records if r['feasible']]
        if feasible_records:
            selected = min(feasible_records, key=lambda r: (r['cost'], r['index']))
        else:
            selected = min(records, key=lambda r: (-r['known_safe_prefix_steps'], r['cost'], r['index']))
        self.last_diagnostic = dict(
            observation=np.asarray(observation).tolist(), horizon=self.parameters.horizon,
            candidate_count=len(records), feasible_candidates=len(feasible_records),
            selected_index=selected['index'], selected_sequence=selected['sequence'],
            action=selected['sequence'][0], cost=selected['cost'], cost_terms=selected['cost_terms'],
            min_boundary_clearance=selected['min_boundary_clearance'],
            min_pipe_clearance=selected['min_pipe_clearance'], predicted_status=selected['status'],
            known_safe_prefix_steps=selected['known_safe_prefix_steps'],
            fallback=not bool(feasible_records),
            selection_reason=('minimum_cost_feasible' if feasible_records else 'longest_known_safe_prefix_fallback'),
            candidates=records, selected_trajectory=predictions[selected['index']]['trajectory'],
            planning_seconds=perf_counter()-start)
        return self.last_diagnostic['action']
