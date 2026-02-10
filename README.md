# Pickup/Drop AIF (Julia)

This project models **two coupled Active Inference (AIF) agents** for a
pickup-and-drop task:

- **Model A (beliefs)** infers the object type and reports uncertainty.
- **Model B (actions)** selects a grasp/lift action using its **own** generative
  model of liftability (independent of Model A).

Loop:

1. Model A provides a belief (and uncertainty).
2. Model B acts based on its own generative model.
3. The world responds.
4. Model B observes the outcome and updates its posterior.
5. Model A updates its posterior using the same new evidence.
6. Repeat.

## Run

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia scripts/run.jl
```

## Visualize (separate vs combined)

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia scripts/visualize.jl
```

The plot is saved to `outputs/comparison.png` and compares:

- Model A only (random actions) vs multi-AIF vs message passing vs independent actions on belief entropy.
- Model B only vs multi-AIF vs message passing vs independent actions on success rate.

## MuJoCo visualizer

Requires MuJoCo.jl (already in `Project.toml`) and visualiser dependencies:

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); using MuJoCo; MuJoCo.install_visualiser()'
```

Run the MuJoCo visualizer with the AIF controller:

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia scripts/visualize_mujoco.jl
```

## Training + visualization (simple GUI)

Interactive terminal menu to tune parameters, run batch comparisons, and save plots:

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia scripts/train_gui.jl
```

## Game-style simulator (MuJoCo visualiser)

Interactive mission flow with scoring and summary plots:

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia scripts/game_simulator.jl
```

HUD + controls in the visualizer:

- HUD shows mission name, progress, action/grip, score, success/damage, entropy.
- `Space`: pause/resume simulation (built-in visualizer control).
- `R`: reset current mission stats and simulation state.
- `N`: advance to the next mission and reset stats.
- `F2`: toggle HUD visibility.


## Notes

- Model A uses a categorical belief over object types (e.g., light/medium/heavy).
- Model B maintains a separate categorical belief over mass hypotheses and
  chooses actions by minimizing a simple expected free energy objective
  (risk - information gain + effort cost).
