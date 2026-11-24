# Bouncing ball: the 3T and Go2's 1T, trained alike

The ball counterpart of [`../go2_1t_h8_fair`](../go2_1t_h8_fair/README.md). The contact NRD
study's ball model (`ContactNRD-Ball`) is three transformers: core, collision and contact
`TokenNet`s (`src/nrdlab/models/contact.py`). This folder trains **Go2's one transformer, unchanged**,
inside the ball 3T's own objective. That way the data, sampling, losses, pushes, rollouts, optimiser,
update budget and selection are the same, and the network is the difference.

| | 3T | this 1T |
| --- | --- | --- |
| Network | core, collision, contact: three `TokenNet`s, 4 layers, 4 heads, width 128 each | `Go2SurrogateModel` (the study's 1T): 6 layers, 8 heads, width 256, no bias. These are the settings of Go2's fair 1T |
| History | 4 states (`configs/train.json`) | 4 (context 4; Go2's fair 1T used its 3T's history of 8) |
| Tokens | per kind of input (state, differences, query, partner) | one per time step, `[state_t]` (the ball has no commands) |
| Output | `Δs_core + Σ_pairs g · Δs_pair`; the position follows the new velocity (`assemble`) | `Δv, Δω` from the newest token; the position follows the new velocity through the same `assemble` |
| Contact | explicit switches per pair (ball–floor, ball–wall) | implicit; no switches |
| Stages | `core` fit, `collision`, `cotrain` | `cotrain` only. The 3T's fits run on an untrained 3T to produce the windows and `ρ_c` |
| Core loss scale | `core.out_std` | the 1T's `target_std` |
| History noise | starts from the fitted core's error | starts from the 1T's own error |
| Everything else in `cotrain` | the study's `train.json` | = 3T |

Parameter counts for both are logged at start-up and saved in the run's `manifest.json`.

## The second 1T: the 3T core's network

`train_core.py` trains a second 1T. Its network is the 3T's own core `TokenNet`, alone: the same
class, width 128, 4 heads, 4 layers, FFN 512, and the same tokens (current state, history
differences, query). It also keeps the core's ridge-fitted linear path and zero-initialised heads,
and has about 0.8M parameters. There is no collision or contact network: every step, contact or
not, is `assemble(cur, core(...), 0)`. Its core loss scale and starting history noise are the 3T's
own. The only differences from the 3T are one network instead of three, no collision stage, and the
contact and rollout terms training the core. Runs go to
`runs/ContactNRD-Ball/train-model-1t-core/`. The checkpoint is a `contact_nrd` bundle with untrained
collision and contact networks; `evaluate.py --core-t` steps it by its core alone.

## Files

- `one_t.py`: the 1T's architecture, normalisation from the 3T's data, and `OneTransformerNet` (the
  1T behind the 3T interface).
- `train_core.py`, `core_t.py`: the second 1T (the 3T core network alone).
- `train.py`: the training. Runs go to `runs/ContactNRD-Ball/train-model-1t-fair/`.
- `evaluate.py`: the study's test of the 1T and the 3T(s) on the 1,800 test shots, from the
  `contact_nrd_test` dataset. The 1T has no switches, so its contact events show as n/a.
- `job.sbatch`: the Slurm job (MI300X, `mi3001x`). See its header for the modes.

## Running

```bash
# the 1T, full schedule (submit again if it ends at the 4 h limit: it resumes)
sbatch --export=ALL,PY=<venv>/bin/python reproduce/ball_1t_fair/job.sbatch
# the second 1T (3T core network)
sbatch --export=ALL,MODE=core reproduce/ball_1t_fair/job.sbatch
# a 3T retrained with the same seed, for a same-machine baseline
sbatch --export=ALL,PY=<venv>/bin/python,MODE=three reproduce/ball_1t_fair/job.sbatch
# the test
sbatch --export=ALL,PY=<venv>/bin/python,MODE=eval,ONE_T=<1T run>/checkpoints/best.pt,THREE_T=<3T run> \
    reproduce/ball_1t_fair/job.sbatch
```

The datasets: training `contact_nrd` (`nrdlab hub pull contact-nrd --part bouncing_ball-train`) and
test `contact_nrd_test` (`--part bouncing_ball-test`). The released 3T is
`contact_nrd/bouncing_ball/seed61` (`--part bouncing_ball-models`).

## Option C: the unified loss (`--loss unified`)

`unified.py` replaces the co-training's three balanced terms with one supervised loss for the
single networks (why: `loss_balancing_explained.md`). The `onestep` term is the one-step error over
all steps in one per-channel unit (RMS of the one-step change over training windows), with half of
each batch drawn from contact steps (`--contact-frac`). The rollout term is the 3T's, in the same
unit (`--rollout-weight`, 0 to drop it). It uses `balance="none"`. Learning rate, schedule,
updates, clip, checks and selection stay the 3T's. This is no longer the 3T's objective, so runs
live under `train-model-1t-unified`.

```bash
sbatch reproduce/ball_1t_fair/job_1t_unified.sbatch
sbatch --export=ALL,CF=0.3,RW=0 reproduce/ball_1t_fair/job_1t_unified.sbatch
```
