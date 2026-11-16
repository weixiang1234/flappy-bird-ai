from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from flappy_bird_ai.collision_geometry import collision_reason, pipe_clearances
from flappy_bird_ai.environment import FlappyBirdEnv
from flappy_bird_ai.mpc_feasibility import FeasibilityModel, predict_feasibility


@pytest.mark.parametrize('y,x,center,expected',[
    (12,400,300,'upper_boundary'),(588,400,300,'lower_boundary'),
    (222,112,300,'upper_pipe'),(378,28,300,'lower_pipe'),
    (300,112,300,None),(222,112.001,300,None),
])
def test_touching_and_shared_geometry(y,x,center,expected):
    assert collision_reason(y,100,12,600,[(x,center)],60,180)==expected


def test_geometry_matches_original_collision_comparisons():
    rng=np.random.default_rng(134)
    for _ in range(5000):
        y=float(rng.uniform(-20,620));pipes=rng.uniform([0,150],[450,450],(3,2))
        expected=None
        if y-12<=0:expected='upper_boundary'
        elif y+12>=600:expected='lower_boundary'
        else:
            for x,center in pipes:
                if 112>=x and 88<=x+60:
                    if y-12<=center-90:expected='upper_pipe';break
                    if y+12>=center+90:expected='lower_pipe';break
        assert collision_reason(y,100,12,600,pipes,60,180)==expected


@pytest.mark.parametrize('y,v,x,expected',[
    (16.75,0,400,'upper_boundary'),(587.75,0,400,'lower_boundary'),
    (226.75,0,114.5,'upper_pipe'),(377.75,0,30.5,'lower_pipe'),
])
def test_exact_contact_at_next_step(y,v,x,expected):
    # Float64 measurements isolate exact touching from float32 decoding ambiguity.
    obs=np.array([y/600,v/300,(x-100)/400,(300-y)/600,.3])
    action=1 if expected in ('upper_boundary','upper_pipe') else 0
    result=predict_feasibility(obs,[action],FeasibilityModel(contact_tolerance=0))
    assert result['status']=='collision_predicted'
    assert result['nominal_collision']==dict(step=1,category=expected)


def test_clearance_means_edge_separation_not_gap_center_error():
    assert pipe_clearances(300,100,12,110,60,300,180)==(78,78)
    assert pipe_clearances(378,100,12,110,60,300,180)==(156,0)
    assert pipe_clearances(300,100,12,113,60,300,180) is None
    obs=np.array([.5,0,.75,0,.3])
    result=predict_feasibility(obs,[0])
    assert result['min_pipe_clearance'] is None
    assert result['min_boundary_clearance']==pytest.approx(287.75)
    assert result['observed_pipe_clearance_conclusion']=='insufficient_horizon'


def test_float32_contact_is_not_certified_safe():
    obs=np.array([587.75/600,0,.75,(300-587.75)/600,.3],dtype=np.float32)
    result=predict_feasibility(obs,[0])
    assert result['status']=='precision_ambiguous'
    assert result['first_precision_ambiguous_step']==1


def test_hidden_successor_is_explicit_even_if_observed_pipe_is_safe():
    obs=np.array([.5,0,(30-100)/400,0,.3])
    actions=[int(i%40==0) for i in range(100)]
    result=predict_feasibility(obs,actions)
    assert result['unknown_obstacle_from_step']==64
    assert result['status']=='insufficient_observable_information'
    assert result['observed_pipe_clearance_conclusion']!='collision_free_candidate_clears_observed_pipe'


def test_pipe_motion_after_observation_switch_tracks_original_pipe():
    env=FlappyBirdEnv();obs=env.reset(1)
    before=env.state;rng=deepcopy(env._rng.bit_generator.state);saved=obs.copy()
    result=predict_feasibility(obs,[0]*5)
    assert env.state==before and env._rng.bit_generator.state==rng
    np.testing.assert_array_equal(obs,saved)
    assert [r['pipe_x'] for r in result['trajectory']]==[400-2.5*i for i in range(6)]
    assert result==predict_feasibility(obs,[0]*5)




@pytest.mark.parametrize('kwargs',[dict(pipe_speed=0),dict(pipe_spacing=50),dict(contact_tolerance=-1),dict(bird=None)])
def test_invalid_model(kwargs):
    with pytest.raises(ValueError):FeasibilityModel(**kwargs)


def test_gap_config_validation_and_empty_horizon():
    with pytest.raises(ValueError):predict_feasibility(np.zeros(5),[0])
    assert len(predict_feasibility(np.array([.5,0,.75,0,.3]),[])['trajectory'])==1
