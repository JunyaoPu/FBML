# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FBML (Flappy Bird Machine Learning) uses genetic algorithms and neural networks to evolve AI-controlled birds that learn to play Flappy Bird. Features a full menu system with model save/load, configurable training parameters, and training visualization.

## Running the Project

```bash
uv run python main_flappy_bird.py
uv run python -m unittest discover tests   # headless, a few seconds
```

## Architecture

### main_flappy_bird.py
Central game file containing pygame loop, menu system, and training logic. Key game states:
- `STATE_MENU` → `STATE_MODEL_SELECT` → `STATE_TRAIN_SETTINGS` → `STATE_TRAIN`
- `STATE_MENU` → `STATE_MODEL_SELECT` → `STATE_RUN_MODEL`
- `STATE_MENU` → `STATE_PLAY` (human play)

Game constants: screen=288x512, pipe gap=130px.

PLAY, RUN MODEL and SCREENSAVER share one scalar implementation of the physics (`move_bird`, `move_pipes`, `has_crashed`, ...). `simulate_generation` is the batched version for training; `tests/` checks that the two agree.

### Genetics/birdnetclass.py
Neural network (BirdNet) for bird decisions:
- **Input**: 5 nodes (dx and dy for each of the next two pipes, velocity) normalized to roughly [-1, 1]
- `looks_ahead`: whether the net switches to the next pipe as soon as it clears one (see `pipe_view`). Stored in the `.npz`; models without it were trained under the older rule and keep it
- **Hidden**: Configurable layers, default [4]
- **Output**: 1 node with sigmoid, flap if > 0.5
- Xavier uniform weight initialization, no bias weights

### Genetics/populationclass.py
Population management and evolution:
- **Selection**: Top N% survive as parents (configurable parent_fraction)
- **Breeding**: Clone parents into children with weighted selection (better parents more likely)
- **Mutation**: Gaussian noise on 10% of weights, rate scales by parent rank (0.5x for best, 1.5x for worst)
- **Elitism**: Parents survive unmutated; the best-ever bird replaces the last child when it isn't already the current best
- `rank(fitness)` is the only place fitness is credited to birds; call it before `evolve()`

### Training Settings (configurable in-game)
- Population size (default 50)
- Mutation rate (default 0.1)
- Parent fraction (default 30%)
- Network structure (default [4])
- Runs per bird (default 3) - multi-run evaluation for fitness
- Max pipes (default 5000) - a run ends here, so a bird that never dies can't stall training
- Fitness method: avg, min, geo (geometric mean), harm (harmonic mean)

Settings persist to `training_settings.json`.

### Model Storage
- Models saved as `.npz` (weights) + `.json` (settings) in `models/`
- Each new best is autosaved as `autosave_MMDD_HHMMSS`, removed once the user saves or declines on exit
- On exit the finalists are re-flown on fresh courses (`retest`) and the winner is the one saved
- Files in older formats (3-input nets, raw weight dumps) are hidden from the menus
- Training outputs (CSV logs, PNG graphs) in `outputs/YYYY-MM-DD/`

## Key Implementation Details

- When continuing training from a saved model, network structure is locked (inferred from weights)
- Population initialization from model: bird 0 = exact copy, birds 1-N = mutated clones
- Fitness = distance traveled (evaluated over multiple runs, aggregated by selected method)
- All runs of all birds are simulated in one batched pass (`simulate_generation`); the population is split into whole-bird slices across `SIM_PROCESSES` processes, the main process flying and rendering slice 0
- Under `min` fitness a bird's remaining runs are ended at its first death (its minimum is already known)
- `BatchNet` runs the sigmoid net in an exactly equivalent tanh form (`fold_sigmoid_into_tanh`); `BirdNet` and saved weights stay sigmoid
- The per-generation diagnostic log is built from death records of the batched sim, not a separate re-simulation
- Window is resizable with dynamic scaling
