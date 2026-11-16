# Flappy Bird AI

### Autonomous Gameplay Using Model Predictive Control

A compact Pygame application that plans ahead, checks collision feasibility,
and replans at every simulation step. The same validated MPC algorithm drives
the game and its optional prediction overlay.

![Actual MPC gameplay with the selected prediction shown](assets/gameplay.gif)

## Run

Python 3.12 is recommended; Python >=3.10 is supported by the package metadata.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m flappy_bird_ai.play
```

MPC starts automatically. Optional modes:

```bash
python -m flappy_bird_ai.play --show-plan
python -m flappy_bird_ai.play --seed 42
python -m flappy_bird_ai.play --manual
```

**A / D** select playback speed (0.5×, 1×, 2×, 4×; default 1×).
**P** pauses/resumes. **SPACE** flaps in manual mode · **T** toggles the MPC plan · **R** restarts the game at any time.

Runtime dependencies are only **NumPy and Pygame**. No model download, GPU or
private repository is required.

## How it works

At each fixed 1/60-second tick, the controller:

1. Receives bird position/velocity and the currently observed pipe gap.
2. Predicts **nine candidate action sequences over 30 steps**.
3. Checks boundaries and pipe collisions using the shared simulation geometry.
4. Chooses a feasible sequence using alignment, velocity, flap count, clearance
   and terminal-state costs.
5. Executes **only the first action**, then replans from the next observation.

Feasibility takes priority over cost. Horizon 30, flap weight 0.03, candidate
generation and fallback are unchanged from the validated implementation.
The interface shows score, selected action, horizon, feasible-candidate count,
planning time and predicted clearance.

With `--show-plan`, the blue line is the planner's **actual selected trajectory**;
magenta dots mark planned future flaps. It starts at the post-action current state
and stops at the known valid prefix. Horizontal displacement represents future
scroll against the currently drawn pipe; the physical bird's x remains fixed.
Toggling the overlay does not call the planner or change actions. Candidate
trajectories are deliberately not all drawn, to keep the view readable.

## Reported research validation

| Validation | Verified result supplied from the completed research |
|---|---|
| Frozen 300-second benchmark | **100/100 episodes completed** |
| Five simulated hours | **11,249 consecutive pipes passed** |
| Additional long episodes | **10 one-hour episodes completed without collision** |

These are prior research results, not experiments rerun by this showcase.
The extended-run figures are supplied by the project author; their raw logs are
not bundled here. The 100-episode completion Wilson 95% interval is **96.3–100%**.
Time-limit completion does **not** establish indefinite reliability, robustness
to changed physics, or any world-record claim. The app retains the nominal
300-second episode cap.

## Verify

```bash
python -m pip install -e '.[test]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python -m flappy_bird_ai.play --headless --frames 180 --seed 42
python -m flappy_bird_ai.play --show-plan --headless --frames 180 --seed 42
python -m flappy_bird_ai.play --manual --headless --frames 180
```

Headless smoke runs use a dummy display and one simulation tick per frame.
Normal gameplay scales wall-clock time in a fixed-step accumulator. The panel's
**Sim time** measures gameplay time, not wall time. MPC replans at every 1/60-second
simulation tick at every speed. Pausing accumulates no new simulation time;
resuming ignores that frame's elapsed time and retains any pre-pause remainder.
At most 12 ticks execute per rendered frame. Frame spikes retain their backlog
rather than dropping actions or changing physics; "Catching up" indicates lag.
At 4×, MPC must make 240 decisions per wall-clock second. Slower machines can
fall behind the requested speed; input and rendering remain available between
batches. Speed changes also work while paused. Restart after game over resumes
at the selected speed. Manual inputs are applied on the next simulated tick;
accelerated playback makes manual play harder.
See the [verification report](docs/verification.md) for installation, equivalence,
rendering and packaging evidence. Final benchmark seeds were not rerun.

```text
src/flappy_bird_ai/   Physics, environment, MPC and Pygame entry point
assets/              Gameplay recording and screenshot
tests/               Essential numerical, controller and application checks
docs/                Verification report
```

## Limitations

The observation omits successor gaps and episode age. Prediction uses nominal
physics and endpoint collision geometry. Nine candidates are not an exhaustive
search, the clearance margin is a soft cost, and fallback is best effort.
The overlay is a plan, not a guarantee that every displayed future state will
be executed. Typical research planning times were under 2 ms, but rare roughly
76 ms outliers mean this is not a hard real-time controller. No physical-robot
or model-mismatch robustness claim is made.