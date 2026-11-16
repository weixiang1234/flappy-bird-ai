"""Read-only Pygame showcase. The overlay displays the controller's real plan."""
import pygame
from .environment import EnvironmentConfig, EnvironmentState

SIDEBAR_WIDTH = 280


def trajectory_points(diagnostic, config):
    """Post-action plan, projected forward against the current scrolling pipes.

    Row 1 is the current state because the selected first action already executed.
    Horizontal displacement represents future scroll, not a new bird x dynamic.
    """
    if not diagnostic:return []
    limit = diagnostic['known_safe_prefix_steps']
    return [(config.bird_x+config.pipe_speed*config.physics.dt*(r['step']-1),r['y'])
            for r in diagnostic['selected_trajectory'][1:limit+1]]


class PygameRenderer:
    def __init__(self, config: EnvironmentConfig):
        self.config = config
        self.control_label = 'SPACE flap   R restart   ESC quit'
        self.telemetry = {}
        pygame.display.init();pygame.font.init()
        self.screen = pygame.display.set_mode((round(config.width)+SIDEBAR_WIDTH,round(config.height)))
        pygame.display.set_caption('Flappy Bird AI')
        self.font = pygame.font.Font(None,32)
        self.small_font = pygame.font.Font(None,22)
        self.score_font = pygame.font.Font(None,64)

    def draw(self, state: EnvironmentState):
        c=self.config;t=self.telemetry
        self.screen.fill((17,28,42))
        self.screen.set_clip(pygame.Rect(0,0,round(c.width),round(c.height)))
        self.screen.fill((221,240,247))
        for pipe in state.pipes:
            top=round(pipe.gap_center-c.gap_size/2);bottom=round(pipe.gap_center+c.gap_size/2)
            for rect in (pygame.Rect(round(pipe.x),0,round(c.pipe_width),top),
                         pygame.Rect(round(pipe.x),bottom,round(c.pipe_width),round(c.height)-bottom)):
                pygame.draw.rect(self.screen,(49,143,101),rect)
                pygame.draw.rect(self.screen,(25,91,69),rect,2)
        d=t.get('diagnostic')
        if t.get('show_plan') and not (state.terminated or state.truncated):
            points=trajectory_points(d,c)
            if len(points)>1:
                color=(13,125,175) if d['predicted_status']=='collision_free_observed_horizon' else (218,126,39)
                pygame.draw.lines(self.screen,color,False,points,3)
                for point in points[::5]:pygame.draw.circle(self.screen,color,point,3)
                # Future flap markers correspond to actual actions in the selected plan.
                for index,action in enumerate(d['selected_sequence'][1:len(points)],1):
                    if action:pygame.draw.circle(self.screen,(176,63,117),points[index],4)
        bird=pygame.Rect(round(c.bird_x-c.bird_half_size),round(state.bird.y-c.bird_half_size),
                         round(2*c.bird_half_size),round(2*c.bird_half_size))
        pygame.draw.rect(self.screen,(247,188,61),bird,border_radius=3)
        pygame.draw.rect(self.screen,(113,78,23),bird,2,border_radius=3)
        pygame.draw.circle(self.screen,(29,43,53),(bird.right-6,bird.top+7),2)
        pygame.draw.line(self.screen,(41,75,87),(0,0),(round(c.width),0),2)
        pygame.draw.line(self.screen,(41,75,87),(0,round(c.height)-1),(round(c.width),round(c.height)-1),2)
        if state.terminated or state.truncated:
            shade=pygame.Surface((round(c.width),round(c.height)),pygame.SRCALPHA)
            shade.fill((12,24,37,210));self.screen.blit(shade,(0,0))
            for i,line in enumerate(('Game over' if state.terminated else 'Time limit reached',
                                     f'Score {state.score}','Press R to restart')):
                text=self.font.render(line,True,(245,248,252))
                self.screen.blit(text,text.get_rect(center=(round(c.width/2),240+i*40)))
        self.screen.set_clip(None)
        self._sidebar(state,t,d)
        pygame.display.flip()

    def _sidebar(self,state,t,d):
        x=round(self.config.width)+24
        self._text('FLAPPY BIRD AI',(x,28))
        self._text(t.get('mode','Model Predictive Control'),(x,64),small=True,color=(86,200,208))
        self._text(str(state.score),(x,108),font=self.score_font)
        self._text('PIPES PASSED',(x,164),small=True,color=(158,180,199))
        elapsed=state.elapsed_steps*self.config.physics.dt
        for i,(label,value) in enumerate((('Sim time',f'{elapsed:.1f} s'),('Flaps',str(t.get('flaps',0))),
                    ('Best score',str(t.get('best',0))),('Last action','—' if t.get('action') is None else 'Flap' if t['action'] else 'Coast'))):
            self._text(label,(x,190+26*i),small=True,color=(158,180,199))
            self._text(value,(x+134,190+26*i),small=True)
        if d:
            self._text(f"MPC {d['horizon']} steps / {d['horizon']*self.config.physics.dt:.2f} s",(x,305),small=True)
            self._text(f"Feasible {d['feasible_candidates']}/{d['candidate_count']}",(x,330),small=True)
            self._text(f"Planning {d['planning_seconds']*1000:.2f} ms",(x,355),small=True)
            margins=[v for v in (d['min_boundary_clearance'],d['min_pipe_clearance']) if v is not None]
            clearance=f'{min(margins):.1f} px' if margins else 'unknown'
            self._text('Pred. clearance '+clearance,(x,380),small=True)
            self._text('Fallback' if d['fallback'] else 'Nominal feasible plan',(x,405),small=True,color=(158,180,199))
        speed=t.get('speed',1.0)
        status='Paused' if t.get('paused') else 'Running'
        self._text(f"Playback  {speed:g}×  ·  {status}",(x,445),small=True,color=(86,200,208))
        self._text('A / D  speed    P  pause',(x,474),small=True,color=(158,180,199))
        instruction='SPACE  flap' if t.get('manual') else 'T  plan '+('ON' if t.get('show_plan') else 'OFF')
        self._text(instruction,(x,501),small=True,color=(158,180,199))
        if t.get('catching_up') and not t.get('paused'):
            self._text('Catching up with playback',(x,526),small=True,color=(247,188,61))
        self._text('R  restart    ESC  quit',(x,552),small=True,color=(158,180,199))

    def _text(self,text,position,*,small=False,font=None,color=(238,244,250)):
        chosen=font or (self.small_font if small else self.font)
        self.screen.blit(chosen.render(text,True,color),position)

    def close(self):
        pygame.display.quit();pygame.font.quit()
