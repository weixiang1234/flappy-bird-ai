"""Read-only Pygame showcase. The overlay displays the controller's real plan."""
import pygame
import math
from .environment import EnvironmentConfig, EnvironmentState

SIDEBAR_WIDTH = 280

def create_bird_sprite(size=24, wing_pose="rest"):
    """Create an antialiased cartoon bird using Pygame primitives."""
    scale = 4

    surface = pygame.Surface(
        (size * scale, size * scale),
        pygame.SRCALPHA
    )

    def point(x, y):
        return (round(x * scale), round(y * scale))

    def rect(x, y, w, h):
        return pygame.Rect(
            round(x * scale),
            round(y * scale),
            round(w * scale),
            round(h * scale)
        )

    # Tail
    pygame.draw.polygon(
        surface,
        (214, 140, 42),
        [point(6, 12), point(1, 8), point(2, 17)]
    )

    # Body outline
    pygame.draw.ellipse(
        surface,
        (151, 99, 42),
        rect(2, 3, 20, 19)
    )

    # Golden body
    pygame.draw.ellipse(
        surface,
        (255, 204, 72),
        rect(3, 3, 18, 18)
    )

    # Body highlight
    pygame.draw.ellipse(
        surface,
        (255, 229, 139),
        rect(6, 5, 9, 5)
    )

    # Wing positions for different flight states
    wing_shapes = {
        "up": (6, 6, 10, 12),
        "rest": (5, 12, 11, 7),
        "down": (6, 15, 11, 6),
    }

    x, y, width, height = wing_shapes[wing_pose]

    # Wing outline
    pygame.draw.ellipse(
        surface,
        (164, 106, 38),
        rect(x, y, width, height)
    )

    # Wing fill
    pygame.draw.ellipse(
        surface,
        (238, 159, 51),
        rect(x + 1, y + 1, width - 2, height - 2)
    )

    # Eye
    pygame.draw.ellipse(
        surface,
        (255, 250, 240),
        rect(14, 6, 7, 7)
    )

    # Pupil
    pygame.draw.circle(
        surface,
        (35, 46, 55),
        point(18, 9),
        round(1.8 * scale)
    )

    # Beak
    pygame.draw.polygon(
        surface,
        (232, 125, 43),
        [point(19, 12), point(23, 13), point(19, 16)]
    )

    return pygame.transform.smoothscale(
        surface,
        (size, size)
    )

def trajectory_points(diagnostic, config):
    """Post-action plan, projected forward against the current scrolling pipes.

    Row 1 is the current state because the selected first action already executed.
    Horizontal displacement represents future scroll, not a new bird x dynamic.
    """
    if not diagnostic:return []
    limit = diagnostic['known_safe_prefix_steps']
    return [(config.bird_x+config.pipe_speed*config.physics.dt*(r['step']-1),r['y'])
            for r in diagnostic['selected_trajectory'][1:limit+1]]

def draw_smooth_trajectory(surface, points, color):
    """Draw an antialiased trajectory without modifying predicted points."""
    if len(points) < 2:
        return

    scale = 3
    padding = 9

    left = math.floor(min(p[0] for p in points)) - padding
    top = math.floor(min(p[1] for p in points)) - padding
    right = math.ceil(max(p[0] for p in points)) + padding + 1
    bottom = math.ceil(max(p[1] for p in points)) + padding + 1

    width = right - left
    height = bottom - top

    canvas = pygame.Surface(
        (width * scale, height * scale),
        pygame.SRCALPHA
    )

    scaled_points = [
        (
            round((x - left) * scale),
            round((y - top) * scale)
        )
        for x, y in points
    ]

    # Subtle translucent halo
    pygame.draw.lines(
        canvas,
        (*color, 45),
        False,
        scaled_points,
        8 * scale
    )

    # Main trajectory
    pygame.draw.lines(
        canvas,
        (*color, 255),
        False,
        scaled_points,
        2 * scale
    )

    # Rounded joins
    for point in scaled_points:
        pygame.draw.circle(
            canvas,
            (*color, 255),
            point,
            scale
        )

    # Downsample for smooth edges
    smooth = pygame.transform.smoothscale(
        canvas,
        (width, height)
    )

    surface.blit(smooth, (left, top))

def create_sky_background(width, height):
    """Create a subtle vertical sky gradient."""
    background = pygame.Surface((width, height))

    top_color = (224, 243, 250)
    bottom_color = (207, 231, 244)

    for y in range(height):
        t = y / max(1, height - 1)

        color = tuple(
            round(top * (1 - t) + bottom * t)
            for top, bottom in zip(top_color, bottom_color)
        )

        pygame.draw.line(
            background,
            color,
            (0, y),
            (width - 1, y)
        )

    return background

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
        bird_size = round(2 * config.bird_half_size)

        self.bird_sprites = {
            pose: create_bird_sprite(bird_size, pose)
            for pose in ("up", "rest", "down")
        }

        self.sky_background = create_sky_background(
            round(config.width),
            round(config.height)
        )

    def draw(self, state: EnvironmentState):
        c=self.config;t=self.telemetry
        self.screen.fill((17,28,42))
        self.screen.set_clip(pygame.Rect(0,0,round(c.width),round(c.height)))
        self.screen.blit(
            self.sky_background,
            (0, 0)
        )
        # Draw pipes with subtle highlights and shading
        for pipe in state.pipes:
            top = round(pipe.gap_center - c.gap_size / 2)
            bottom = round(pipe.gap_center + c.gap_size / 2)

            rectangles = (
                pygame.Rect(
                    round(pipe.x),
                    0,
                    round(c.pipe_width),
                    top
                ),
                pygame.Rect(
                    round(pipe.x),
                    bottom,
                    round(c.pipe_width),
                    round(c.height) - bottom
                )
            )

            for rect in rectangles:
                # Main pipe body
                pygame.draw.rect(
                    self.screen,
                    (49, 143, 101),
                    rect
                )

                # Subtle left highlight
                if rect.height > 8:
                    pygame.draw.line(
                        self.screen,
                        (105, 188, 145),
                        (rect.left + 5, rect.top + 3),
                        (rect.left + 5, rect.bottom - 4),
                        3
                    )

                # Subtle right shadow
                if rect.height > 8:
                    pygame.draw.line(
                        self.screen,
                        (35, 115, 83),
                        (rect.right - 5, rect.top + 3),
                        (rect.right - 5, rect.bottom - 4),
                        3
                    )

                # Pipe outline
                pygame.draw.rect(
                    self.screen,
                    (25, 91, 69),
                    rect,
                    2
                )
        d=t.get('diagnostic')
        if t.get('show_plan') and not (state.terminated or state.truncated):
            points=trajectory_points(d,c)
            if len(points)>1:
                color=(13,125,175) if d['predicted_status']=='collision_free_observed_horizon' else (218,126,39)
                draw_smooth_trajectory(
                    self.screen,
                    points,
                    color
                )
                # Future flap markers correspond to actual actions in the selected plan.
                for index, action in enumerate(
                    d["selected_sequence"][1:len(points)],
                    1
                ):
                    if action:
                        position = (
                            round(points[index][0]),
                            round(points[index][1])
                        )

                        # Small white outline
                        pygame.draw.circle(
                            self.screen,
                            (245, 250, 255),
                            position,
                            3
                        )

                        # Magenta center
                        pygame.draw.circle(
                            self.screen,
                            (190, 65, 125),
                            position,
                            2
                        )
        # Draw bird independently of MPC trajectory and flap markers
        bird = pygame.Rect(
            round(c.bird_x - c.bird_half_size),
            round(state.bird.y - c.bird_half_size),
            round(2 * c.bird_half_size),
            round(2 * c.bird_half_size)
        )

        # Select wing pose based on vertical velocity
        velocity = state.bird.velocity_y

        if velocity < -120:
            wing_pose = "up"
        elif velocity > 120:
            wing_pose = "down"
        else:
            wing_pose = "rest"

        self.screen.blit(
            self.bird_sprites[wing_pose],
            bird.topleft
        )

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

    def _sidebar(self, state, t, d):
        """Render a compact dashboard without modifying simulation state."""
        panel_x = round(self.config.width)
        card_x = panel_x + 12
        card_width = SIDEBAR_WIDTH - 24
        text_x = card_x + 14
        right_x = card_x + card_width - 14

        white = (238, 244, 250)
        muted = (158, 180, 199)
        accent = (86, 200, 208)
        warning = (247, 188, 61)

        def card(y, height):
            rect = pygame.Rect(card_x, y, card_width, height)
            pygame.draw.rect(
                self.screen, (24, 42, 59), rect, border_radius=10
            )
            pygame.draw.rect(
                self.screen, (41, 63, 80), rect, 1, border_radius=10
            )

        def metric(label, value, y, color=white):
            self._text(label, (text_x, y), small=True, color=muted)

            rendered = self.small_font.render(str(value), True, color)
            self.screen.blit(
                rendered,
                (right_x - rendered.get_width(), y)
            )

        # -------------------------------------------------
        # Header
        # -------------------------------------------------
        self._text("FLAPPY BIRD AI", (text_x, 25))

        self._text(
            t.get("mode", "Model Predictive Control"),
            (text_x, 62),
            small=True,
            color=accent
        )

        # -------------------------------------------------
        # Performance
        # -------------------------------------------------
        card(96, 190)

        self._text(
            "PERFORMANCE",
            (text_x, 107),
            small=True,
            color=accent
        )

        self._text(
            str(state.score),
            (text_x, 125),
            font=self.score_font
        )

        self._text(
            "PIPES PASSED",
            (text_x, 187),
            small=True,
            color=muted
        )

        pygame.draw.line(
            self.screen,
            (51, 75, 94),
            (text_x, 215),
            (right_x, 215)
        )

        elapsed = state.elapsed_steps * self.config.physics.dt

        action = t.get("action")
        action_name = (
            "—" if action is None
            else "Flap" if action
            else "Coast"
        )

        # Two-column performance metrics
        self._text("Time", (text_x, 225), small=True, color=muted)
        self._text(f"{elapsed:.1f}s", (text_x + 65, 225), small=True)

        self._text("Flaps", (text_x + 128, 225), small=True, color=muted)
        self._text(
            str(t.get("flaps", 0)),
            (right_x - 30, 225),
            small=True
        )

        self._text("Best", (text_x, 252), small=True, color=muted)
        self._text(
            str(t.get("best", 0)),
            (text_x + 65, 252),
            small=True
        )

        self._text("Action", (text_x + 128, 252), small=True, color=muted)

        rendered_action = self.small_font.render(
            action_name, True, white
        )
        self.screen.blit(
            rendered_action,
            (right_x - rendered_action.get_width(), 252)
        )

        # -------------------------------------------------
        # MPC Planning
        # -------------------------------------------------
        card(296, 178)

        self._text(
            "MPC PLANNING",
            (text_x, 307),
            small=True,
            color=accent
        )

        if d:
            horizon = d["horizon"] * self.config.physics.dt

            metric(
                "Prediction horizon",
                f"{horizon:.2f} s",
                334
            )

            metric(
                "Feasible candidates",
                f"{d['feasible_candidates']}/{d['candidate_count']}",
                361,
                accent if d["feasible_candidates"] else warning
            )

            metric(
                "Planning time",
                f"{d['planning_seconds'] * 1000:.2f} ms",
                388
            )

            margins = [
                value
                for value in (
                    d["min_boundary_clearance"],
                    d["min_pipe_clearance"]
                )
                if value is not None
            ]

            clearance = (
                f"{min(margins):.1f} px"
                if margins else "Unknown"
            )

            metric(
                "Pred. clearance",
                clearance,
                415
            )

            pygame.draw.line(
                self.screen,
                (51, 75, 94),
                (text_x, 440),
                (right_x, 440)
            )

            status = (
                "Fallback: limited feasible plan"
                if d["fallback"]
                else "Nominal feasible plan"
            )

            self._text(
                status,
                (text_x, 447),
                small=True,
                color=warning if d["fallback"] else accent
            )

        else:
            self._text(
                "No MPC plan available",
                (text_x, 342),
                small=True,
                color=muted
            )

        # -------------------------------------------------
        # Controls
        # -------------------------------------------------
        card(484, 112)

        speed = t.get("speed", 1.0)
        paused = t.get("paused", False)

        self._text(
            f"PLAYBACK  {speed:g}×",
            (text_x, 495),
            small=True,
            color=accent
        )

        status = "Paused" if paused else "Running"

        self._text(
            status,
            (right_x - self.small_font.size(status)[0], 495),
            small=True,
            color=warning if paused else accent
        )
        
        self._text(
            "A / D  speed     P  pause",
            (text_x, 522),
            small=True,
            color=muted
        )

        instruction = (
            "SPACE  flap"
            if t.get("manual")
            else f"T  plan {'ON' if t.get('show_plan') else 'OFF'}"
        )

        self._text(
            instruction,
            (text_x, 548),
            small=True,
            color=muted
        )

        bottom_message = (
            "Catching up"
            if t.get("catching_up") and not paused
            else "R  restart     ESC  quit"
        )

        self._text(
            bottom_message,
            (text_x, 572),
            small=True,
            color=warning if bottom_message == "Catching up" else muted
        )

    def _text(self,text,position,*,small=False,font=None,color=(238,244,250)):
        chosen=font or (self.small_font if small else self.font)
        self.screen.blit(chosen.render(text,True,color),position)

    def close(self):
        pygame.display.quit();pygame.font.quit()
