from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from flappy_bird_ai.environment import FlappyBirdEnv
from flappy_bird_ai.mpc_candidates import generate_candidates
from flappy_bird_ai.mpc_controller import MPCController, MPCParameters, trajectory_cost
from flappy_bird_ai.mpc_feasibility import FeasibilityModel, predict_feasibility


@pytest.mark.parametrize('horizon',[1,5,15,30,60,300])
def test_candidates_deterministic_bounded_and_valid(horizon):
    sequences=generate_candidates(horizon)
    assert sequences==generate_candidates(horizon)
    assert len(sequences)==len(set(sequences))<=11
    assert all(len(s)==horizon and set(s)<={0,1} for s in sequences)
    assert (0,)*horizon in sequences and (1,)+(0,)*(horizon-1) in sequences
    if horizon>=5:
        assert any(s[0]==0 and sum(s)==1 for s in sequences)
        assert any(sum(s)>=2 for s in sequences)


@pytest.mark.parametrize('horizon',[0,301,True,1.5])
def test_invalid_horizon(horizon):
    with pytest.raises(ValueError):generate_candidates(horizon)


def test_cost_has_independently_checkable_units_and_weights():
    row=dict(y=300.,velocity=150.,pipe_x=110.,pipe_distance=10.,gap_center=300.,
             upper_boundary_clearance=288.,lower_boundary_clearance=288.,
             upper_pipe_clearance=78.,lower_pipe_clearance=78.)
    cost,terms=trajectory_cost(dict(trajectory=[row,row]),(1,))
    assert terms==dict(alignment=0.,velocity=.25,flaps=1,clearance=0.,terminal=.025)
    assert cost==pytest.approx(.025+.03+.025)
    row['lower_pipe_clearance']=12
    assert trajectory_cost(dict(trajectory=[row,row]),(0,))[1]['clearance']==.25


def test_far_away_gap_is_not_tracked_and_passed_pipe_is_ignored():
    env=FlappyBirdEnv();obs=env.reset(1)
    prediction=predict_feasibility(obs,[0])
    a=trajectory_cost(prediction,(0,))
    changed=deepcopy(prediction)
    for row in changed['trajectory']:row['gap_center']+=100
    assert trajectory_cost(changed,(0,))==a
    for row in changed['trajectory']:
        row['pipe_x']=-100;row['pipe_distance']=-200
    assert trajectory_cost(changed,(0,))[1]['alignment']==0


def deterministic_part(diagnostic):
    return {key:value for key,value in diagnostic.items() if key!='planning_seconds'}


def test_observation_only_deterministic_and_no_mutation():
    env=FlappyBirdEnv();obs=env.reset(42)
    before=env.state;rng=deepcopy(env._rng.bit_generator.state);saved=obs.copy()
    controller=MPCController();action=controller.act(obs);first=deepcopy(controller.last_diagnostic)
    assert controller.act(obs)==action
    assert deterministic_part(first)==deterministic_part(controller.last_diagnostic)
    np.testing.assert_array_equal(obs,saved)
    assert env.state==before and env._rng.bit_generator.state==rng
    assert action==first['selected_sequence'][0]
    assert not first['fallback'] and first['predicted_status']=='collision_free_observed_horizon'


def test_colliding_candidates_filtered_before_cost():
    env=FlappyBirdEnv();obs=env.reset(0)
    for _ in range(45):obs,*_=env.step(0)
    controller=MPCController();assert controller.act(obs)==1
    d=controller.last_diagnostic
    assert any(not r['feasible'] and r['nominal_collision'] for r in d['candidates'])
    assert d['feasible_candidates']>0 and not d['fallback']
    assert d['candidates'][d['selected_index']]['feasible']


def test_tie_breaks_by_candidate_order():
    parameters=MPCParameters(alignment_weight=0,velocity_weight=0,flap_weight=0,
                             clearance_weight=0,terminal_weight=0)
    env=FlappyBirdEnv();obs=env.reset(0);controller=MPCController(parameters)
    assert controller.act(obs)==0
    assert controller.last_diagnostic['selected_index']==0


def test_no_feasible_candidate_uses_latest_valid_prefix_then_cost():
    env=FlappyBirdEnv();obs=env.reset(0)
    for _ in range(60):obs,*_=env.step(1)
    controller=MPCController();controller.act(obs);d=controller.last_diagnostic
    assert d['fallback'] and d['feasible_candidates']==0
    selected=d['candidates'][d['selected_index']]
    assert selected['known_safe_prefix_steps']==max(r['known_safe_prefix_steps'] for r in d['candidates'])
    assert d['selection_reason']=='longest_known_safe_prefix_fallback'


def test_unknown_successor_is_never_classified_feasible():
    model=FeasibilityModel(pipe_spacing=80)
    obs=np.array([.5,0,(30-100)/400,0,.3])
    controller=MPCController(model=model);controller.act(obs);d=controller.last_diagnostic
    assert d['fallback'] and d['feasible_candidates']==0
    assert d['predicted_status']=='insufficient_observable_information'
    assert all(not r['feasible'] and r['unknown_obstacle_from_step']==0 for r in d['candidates'])


def test_replans_after_changed_observation_and_only_returns_one_action():
    env=FlappyBirdEnv();obs=env.reset(42);controller=MPCController()
    action=controller.act(obs);first=deepcopy(controller.last_diagnostic)
    obs,_,_,_,_=env.step(action)
    assert env.state.elapsed_steps==1
    controller.act(obs)
    assert controller.last_diagnostic['observation']==obs.tolist()
    assert controller.last_diagnostic['observation']!=first['observation']
    assert first['selected_trajectory']!=controller.last_diagnostic['selected_trajectory']
    assert env.state.elapsed_steps==1


def test_headless_import_does_not_import_simulator_or_learning():
    source='''
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('pygame','torch') or fullname.endswith('.environment'):
            raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
from flappy_bird_ai.mpc_controller import MPCController
assert MPCController().act([.5,0,.75,0,.3]) in (0,1)
'''
    subprocess.run([sys.executable,'-c',source],check=True,capture_output=True,timeout=10,
        env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src')))


@pytest.mark.parametrize('kwargs',[dict(flap_weight=-1),dict(clearance_margin=0),dict(velocity_weight=np.nan)])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):MPCParameters(**kwargs)


def test_precision_ambiguous_candidates_do_not_enter_feasible_set():
    # Coast lands exactly on floor; flap still has a valid alternative.
    obs=np.array([587.75/600,0,.75,(300-587.75)/600,.3],dtype=np.float32)
    controller=MPCController(MPCParameters(horizon=1));assert controller.act(obs)==1
    d=controller.last_diagnostic
    assert any(r['status']=='precision_ambiguous' and not r['feasible'] for r in d['candidates'])
    assert not d['fallback']


def test_fallback_cost_excludes_post_collision_samples():
    env=FlappyBirdEnv();obs=env.reset(0)
    for _ in range(60):obs,*_=env.step(1)
    controller=MPCController();controller.act(obs)
    for record in controller.last_diagnostic['candidates']:
        prediction=predict_feasibility(obs,record['sequence'])
        prefix=record['known_safe_prefix_steps']
        for row in prediction['trajectory'][prefix+1:]:
            row['y']=float('inf');row['velocity']=float('inf')
        assert trajectory_cost(prediction,record['sequence'],prefix_steps=prefix)[0]==record['cost']
