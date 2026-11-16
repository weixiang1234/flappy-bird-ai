from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from flappy_bird_ai.environment import EnvironmentConfig, FlappyBirdEnv
from flappy_bird_ai.mpc_controller import MPCController

ROOT=Path(__file__).resolve().parents[1]


def test_core_source_and_parameters_preserved():
    hashes=json.loads((ROOT/'tests/fixtures/core_hashes.json').read_text())
    for name,expected in hashes.items():
        assert hashlib.sha256((ROOT/'src/flappy_bird_ai'/name).read_bytes()).hexdigest()==expected
    c=MPCController()
    assert c.parameters.horizon==30 and c.parameters.flap_weight==.03
    from flappy_bird_ai.mpc_candidates import generate_candidates
    assert len(generate_candidates())==9


@pytest.mark.parametrize('seed',[42,30000,30001])
def test_development_seed_equivalence_to_original_mpc(seed):
    reference=json.loads((ROOT/'tests/fixtures/mpc_reference.json').read_text())
    expected=next(r for r in reference['records'] if r['seed']==seed)
    env=FlappyBirdEnv(EnvironmentConfig(max_steps=reference['max_steps']))
    obs=env.reset(seed);c=MPCController();actions=bytearray()
    transitions=hashlib.sha256();plans=hashlib.sha256()
    while True:
        action=c.act(obs);obs,reward,term,trunc,info=env.step(action);actions.append(action)
        transitions.update(obs.tobytes())
        transitions.update(struct.pack('<ddd??',reward,env.state.bird.y,env.state.bird.velocity_y,term,trunc))
        d={k:v for k,v in c.last_diagnostic.items() if k!='planning_seconds'}
        plans.update(json.dumps(d,sort_keys=True,separators=(',',':')).encode())
        if term or trunc:break
    assert len(actions)==expected['steps'] and info['score']==expected['score']
    assert hashlib.sha256(actions).hexdigest()==expected['action_sha256']
    assert transitions.hexdigest()==expected['transition_sha256']
    assert plans.hexdigest()==expected['plan_sha256']


@pytest.fixture
def dummy_display(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy');monkeypatch.setenv('SDL_AUDIODRIVER','dummy')
    yield
    import pygame
    pygame.quit()


def test_default_run_uses_mpc_and_manual_flag_skips_planner(dummy_display,monkeypatch):
    import flappy_bird_ai.play as play
    calls=[];original=play.MPCController
    def factory():
        c=original();act=c.act
        def tracked(obs):calls.append(obs.copy());return act(obs)
        c.act=tracked
        return c
    monkeypatch.setattr(play,'MPCController',factory)
    play.run(42,headless=True,frames=3)
    assert len(calls)==3
    play.run(42,manual=True,headless=True,frames=3)
    assert len(calls)==3


def test_real_plan_alignment_clipping_and_render_noninterference(dummy_display):
    from flappy_bird_ai.play import Game
    from flappy_bird_ai.renderer import PygameRenderer,trajectory_points
    env=FlappyBirdEnv();c=MPCController();game=Game(env,42,c,True)
    game.update(1/60,[])
    state=env.state;rng=deepcopy(env._rng.bit_generator.state);diagnostic=deepcopy(game.diagnostic)
    points=trajectory_points(diagnostic,env.config)
    assert points[0][0]==env.config.bird_x
    assert points[0][1]==diagnostic['selected_trajectory'][1]['y']
    assert points[0][1]==pytest.approx(env.state.bird.y,abs=3e-5)
    assert len(points)==diagnostic['known_safe_prefix_steps']
    assert points[-1][0]==100+2.5*(len(points)-1)
    view=PygameRenderer(env.config);view.telemetry=game.telemetry('Model Predictive Control')
    view.draw(env.state);view.draw(env.state);view.close()
    assert env.state==state and env._rng.bit_generator.state==rng
    assert c.last_diagnostic==diagnostic
    diagnostic['known_safe_prefix_steps']=0
    assert trajectory_points(diagnostic,env.config)==[]


def test_toggle_and_ignored_space_do_not_change_autonomous_actions(dummy_display):
    import pygame
    from flappy_bird_ai.play import Game
    a=Game(FlappyBirdEnv(),42,MPCController());b=Game(FlappyBirdEnv(),42,MPCController())
    for _ in range(100):
        a.update(1/60,[pygame.event.Event(pygame.KEYDOWN,key=pygame.K_t),pygame.event.Event(pygame.KEYDOWN,key=pygame.K_SPACE)])
        b.update(1/60,[])
        assert a.last_action==b.last_action and a.env.state==b.env.state


def test_restart_clears_stale_plan(dummy_display):
    import pygame
    from flappy_bird_ai.play import Game
    game=Game(FlappyBirdEnv(EnvironmentConfig(max_steps=1)),42,MPCController(),True)
    game.update(1/60,[]);assert game.diagnostic is not None
    game.update(0,[pygame.event.Event(pygame.KEYDOWN,key=pygame.K_r)])
    assert game.diagnostic is None and game.flap_count==0
    assert game.observation[1]==0


@pytest.mark.parametrize('flags',[[],['--show-plan'],['--manual']])
def test_cli_launches_outside_source_and_exits(flags,tmp_path):
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    result=subprocess.run([sys.executable,'-m','flappy_bird_ai.play',*flags,'--headless','--frames','3','--seed','42'],
        cwd=tmp_path,env=env,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('flags',[['--frames','0'],['--headless'],['--manual','--show-plan']])
def test_invalid_cli_arguments(flags):
    result=subprocess.run([sys.executable,'-m','flappy_bird_ai.play',*flags],capture_output=True,text=True,timeout=15)
    assert result.returncode==2


def test_minimal_runtime_has_no_checkpoint_or_learning_dependency():
    source=ROOT/'src/flappy_bird_ai'
    expected={'__init__.py','physics.py','environment.py','collision_geometry.py','mpc_candidates.py',
              'mpc_controller.py','mpc_prediction.py','mpc_feasibility.py','renderer.py','play.py'}
    assert {p.name for p in source.glob('*.py')}==expected
    assert not list(source.rglob('*.pt'))
    code='''
import sys
class Block:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('torch','tensorflow'):
            raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
from flappy_bird_ai.play import run
run(42,headless=True,frames=2,show_plan=True)
'''
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
