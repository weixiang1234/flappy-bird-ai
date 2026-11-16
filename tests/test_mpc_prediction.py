from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from flappy_bird_ai.environment import FlappyBirdEnv
from flappy_bird_ai.mpc_prediction import PredictionModel,predict_trajectory


@pytest.mark.parametrize('horizon',[1,5,15,30])
@pytest.mark.parametrize('sequence',['coast','single','repeat'])
def test_nominal_matches_environment_at_requested_horizons(horizon,sequence):
    env=FlappyBirdEnv();obs=env.reset(42)
    for action in [0]*5+[1]+[0]*3:
        obs,*_=env.step(action)
    actions=([0]*horizon if sequence=='coast' else [1]+[0]*(horizon-1) if sequence=='single' else [1]*horizon)
    saved=obs.copy();before=env.state;rng=deepcopy(env._rng.bit_generator.state)
    predicted=predict_trajectory(obs,actions)
    assert env.state==before and env._rng.bit_generator.state==rng
    np.testing.assert_array_equal(obs,saved)
    assert predicted.shape==(horizon+1,2) and predicted.dtype==np.float64
    for index,action in enumerate(actions,1):
        _,_,term,trunc,_=env.step(action)
        np.testing.assert_allclose(predicted[index],[env.state.bird.y,env.state.bird.velocity_y],atol=3e-5,rtol=0)
        if term or trunc:
            break


@pytest.mark.parametrize('velocity',[-120.,180.])
def test_analytical_discrete_coast_trajectory(velocity):
    obs=np.array([.5,velocity/300,.75,0,.3])
    n=30;model=PredictionModel();p=predict_trajectory(obs,[0]*n,model)
    dt,g=model.physics.dt,model.physics.gravity
    assert p[-1,0]==pytest.approx(300+n*velocity*dt+g*dt**2*n*(n+1)/2)
    assert p[-1,1]==pytest.approx(velocity+n*g*dt)


def test_repeated_flaps_and_single_flap_reset():
    obs=np.array([.5,2.,.75,0,.3])
    p=predict_trajectory(obs,[1]*30)
    np.testing.assert_allclose(p[1:,1],-285)
    np.testing.assert_allclose(p[:,0],300-np.arange(31)*4.75)
    assert predict_trajectory(obs,[1])[1,1]==-285


def test_mismatch_keeps_observation_velocity_scale_fixed():
    obs=np.array([.5,-.75,.75,0,.3])
    nominal=PredictionModel();weak=replace(nominal,physics=replace(nominal.physics,flap_velocity=-240))
    a=predict_trajectory(obs,[0]*30,nominal);b=predict_trajectory(obs,[0]*30,weak)
    np.testing.assert_array_equal(a,b)
    a=predict_trajectory(obs,[1]+[0]*29,nominal);b=predict_trajectory(obs,[1]+[0]*29,weak)
    assert b[-1,1]-a[-1,1]==pytest.approx(60)
    assert b[-1,0]-a[-1,0]==pytest.approx(30)


@pytest.mark.parametrize('preparation,next_actions', [([1]*59,[1]*5),([0]*46,[0]*5)])
def test_near_boundaries_final_transition_matches_but_prediction_continues(preparation,next_actions):
    env=FlappyBirdEnv();obs=env.reset(0)
    for action in preparation:
        obs,_,terminated,_,_=env.step(action)
        assert not terminated
    p=predict_trajectory(obs,next_actions)
    for i,action in enumerate(next_actions,1):
        _,_,terminated,truncated,_=env.step(action)
        np.testing.assert_allclose(p[i],[env.state.bird.y,env.state.bird.velocity_y],atol=3e-5,rtol=0)
        if terminated or truncated:break
    assert terminated and i<len(next_actions)
    assert len(p)==len(next_actions)+1  # Free flight, no simulator stepping after termination.


@pytest.mark.parametrize('action',[-1,2,True,0.,'1'])
def test_invalid_actions_follow_shared_physics_validation(action):
    with pytest.raises(ValueError):predict_trajectory(np.zeros(5),[action])


@pytest.mark.parametrize('obs',[np.zeros(4),np.zeros((1,5)),np.full(5,np.nan)])
def test_invalid_observation(obs):
    with pytest.raises(ValueError):predict_trajectory(obs,[0])


@pytest.mark.parametrize('kwargs',[dict(observation_height=0),dict(observation_velocity_scale=np.inf),dict(physics=None)])
def test_bad_model_parameters(kwargs):
    with pytest.raises(ValueError):PredictionModel(**kwargs)


def test_empty_horizon_numpy_actions_and_custom_public_scales():
    model=PredictionModel(observation_height=800,observation_velocity_scale=200)
    obs=np.array([.25,.5,.1,0,.3])
    np.testing.assert_array_equal(predict_trajectory(obs,[],model),[[200,100]])
    assert predict_trajectory(obs,np.array([0,1],np.int64),model).shape==(3,2)




def test_predictor_has_no_rendering_or_learning_dependency():
    source='''
import sys
class Block:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('pygame','torch'):
            raise AssertionError('predictor must be numerical/headless only')
sys.meta_path.insert(0,Block())
import numpy as np
from flappy_bird_ai.mpc_prediction import predict_trajectory
assert predict_trajectory(np.zeros(5),[0,1]).shape==(3,2)
'''
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
    subprocess.run([sys.executable,'-c',source],env=env,check=True,capture_output=True,text=True,timeout=10)
