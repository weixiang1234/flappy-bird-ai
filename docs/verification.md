# Verification

The public application contains only the deterministic environment, shared
physics/geometry, existing MPC predictor/feasibility/candidates/controller, and
Pygame view/entry point. It has no training pipeline or checkpoint dependency.

## Preservation and equivalence

The seven core modules were compared read-only against the private source and
match byte-for-byte. No private module was imported or executed, and no private
file was modified. Their copied-source hashes are retained in
`tests/fixtures/core_hashes.json`.

Development seeds **42, 30000 and 30001** have reference rollouts captured from
the original copied MPC before showcase edits. Up to 600 steps per seed are
checked for exact action, observation/reward/physical-transition and non-timing
plan hashes. `tests/fixtures/mpc_reference.json` holds those reference values.
The default planner remains H=30, nine candidates, flap weight .03, with the
original feasibility-first ordering, fallback and per-step replanning.

## Genuine visualization

Only `last_diagnostic['selected_trajectory']` is drawn. Row 1 corresponds to the
state after the already executed first action; earlier row zero and states after
the valid prefix are omitted. Future x is a scroll-frame projection, not an extra
physical dynamic. Rendering and toggling the plan do not request more actions or
modify state/RNG. Tests compare overlay-on/off actions and simulation snapshots.

The GIF records an actual seeded MPC rollout. It is not a mocked or generated
trajectory. A dummy display can verify drawing and shutdown, but not human
keyboard feel or native desktop appearance.

## Evidence scope

The 100/100 300-second result comes from the completed frozen research benchmark.
The five-hour 11,249-pipe result and ten additional one-hour collision-free episodes
are verified research results supplied by the project author in the showcase
requirements; raw extended-run logs are not copied into this application. This
public-build verification does not independently reproduce those long experiments
or access consumed final seeds.

## Completed checks

- **173 automated tests passed**, with no skips, both in the public environment
  and in a separate clean environment without any learning framework.
- Python **3.12.3**, NumPy **2.5.5**, Pygame **2.6.1**; pytest **9.2.0** is only
  a development dependency. Runtime installation requires NumPy and Pygame only.
- A built wheel was installed into a clean temporary virtual environment.
  Default MPC, `--show-plan`, and `--manual` each completed a 180-frame dummy-display
  CLI run from outside the source checkout. No source/private project path was
  present on that interpreter's import path; no neural framework was installed.
- The wheel contains exactly the ten intended runtime Python modules, no model
  files and no research/comparison code. `pip check` reports no broken dependencies.
- Physics equations, seeded transitions, collision contact, candidate selection,
  fallback, manual input, restart, CLI validation and rendering are covered.
- Overlay-on/off actions and states match. Drawing repeatedly does not change the
  environment or planner. All three development reference traces match exact
  action/transition hashes and non-timing MPC diagnostic hashes.
- The GIF is **100 frames at 100 ms**, recording **600 physics steps / ten simulated
  seconds**, seed **42**, with the actual selected-plan overlay. Its complete
  action hash matches the original MPC reference. The 680×600 window includes a
  400×600 physics world plus a 280 px sidebar; the world geometry is unchanged.
- Documentation links resolve locally. Research comparison figures, neural model
  files and training/audit modules are absent from the staged public tree.
- A fresh local Git repository was initialized on `main` and staged for review.
  It has **zero commits**, **no remote**, and no copied history. Local configuration
  rejects HTTP/HTTPS/git network transports and permits SSH. No push or publication
  occurred. Proposed future commands are in the README.

The distribution build and all checks use the public workspace or temporary
verification directories. No private interpreter, checkpoint, experiment or Git
operation is involved. The private source was read only for seven file checksums;
no private file was written. Native desktop interaction remains a manual check.

## Playback controls verification

Playback scheduling and sidebar controls were added without changing any core
physics, environment, collision, predictor, feasibility, candidate or MPC module.
The supported levels are 0.5×, 1× (default), 2× and 4×. A/D select adjacent levels;
P pauses/resumes; T toggles the actual plan in MPC mode; SPACE flaps only in manual
mode. R restarts an ended episode, preserving speed and resuming playback.

The accumulator scales wall time only; the simulation timestep remains 1/60 s.
Every simulated tick invokes MPC once. A frame executes at most 12 ticks before
returning to event processing/rendering. Excess elapsed time stays in the
accumulator; it is not dropped or converted into larger physics steps. Pausing
adds no elapsed time, and resume-frame time is ignored. A pre-pause remainder is
retained. If processing falls behind the requested speed, the panel reports
“Catching up”; effective wall-clock speed can consequently be lower than selected.

- **185 tests passed** (the original 173 plus 12 playback tests), no skips.
  Tests cover bounded/default speeds, pause/resume, manual input while paused,
  exact action/state equivalence across all four speeds, per-tick replanning,
  retained frame-spike backlog, invalid elapsed times and read-only contextual
  playback-panel rendering. Existing core-hash/reference tests still pass.
- The overlay CLI launched and exited cleanly with a dummy display. The updated
  wheel was also built and installed into a temporary environment; NumPy/Pygame
  runtime dependencies were copied locally for an offline check. Overlay and
  manual CLI smoke runs passed from outside the source checkout.
- A local scheduling-only 4× check used seed 42 for 150 updates / 600 simulated
  steps. Four-step batch computation: mean **7.01 ms**, median **6.90 ms**,
  95th percentile **7.56 ms**, maximum **8.41 ms**. No measured batch exceeded
  16.67 ms. This short check excludes rendering/event overhead and is not a
  sustained throughput or hard real-time guarantee. At 4×, the required rate is
  240 MPC decisions per wall-clock second.
- All 15 protected-file hashes (core modules, reference fixtures, media and Git
  index/config/HEAD) remained unchanged. No private project files were accessed,
  no final benchmark was rerun, and no commit, staging or publication occurred.

Launch from the installed public project using `python -m flappy_bird_ai.play`;
add `--show-plan` to start with the genuine trajectory visible. Native keyboard
feel and desktop appearance remain manual checks; dummy SDL verifies drawing,
input-event handling and shutdown.
