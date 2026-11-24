# Bouncing ball ablation: one network or three, transformer or MLP

> **Record of the stored runs.** The numbers below come from runs of the NRDLab code base on the AMD cluster. The
> scripts that trained and scored them are copied, unchanged, to
> [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../../scripts/contact_nrd/arch_ablation/original_jobs)
> and run in an NRDLab checkout. The result files and checkpoints are on the Hub (`uwsbel/NeDM`,
> `contact_nrd/arch_ablation/bouncing_ball/`).

The contact NRD study's ball model (`ContactNRD-Ball`) is three transformers: core, collision and contact
`TokenNet`s. The **3T is the released model** (`contact_nrd/bouncing_ball/models/`, seeds 61 and 62). The 3M, 1T and
1M are trained on the same data with seed 61 ([`../README.md`](../README.md)).

## The four models

| | 3T (released) | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| Networks | core, collision, contact | the same | one | one: the 3M's core network alone |
| Trunk | transformer: 4 layers, 4 heads, width 128, FFN 512 | residual MLP over each network's flattened tokens: 4 blocks, 128 → 512 → 128 | causal transformer: 6 layers, 8 heads, no bias, width 256 | residual MLP: 4 blocks, 128 → 512 → 128 |
| Parameters | 2 397 853 | 2 110 493 (core 648 556, collision 729 515, contact 732 422) | 4 795 648 | 648 556 |
| Tokens | per kind of input (state, differences, query, partner) | the same | one per time step, `[state_t]` (the ball has no commands) | the core network's |
| Contact | explicit switches per pair (ball–floor, ball–wall) | the same | implicit; no switches | implicit; no switches |
| Loss | the 3T's | the 3T's full schedule | unified | unified |
| Run (`ContactNRD-Ball/`) | – | `train-model-3m/2026-11-10_23-31-22_ball_3m_s61` | `train-model-1t-unified/2026-11-17_22-34-26_ball_1t_unified_s61` | `train-model-1m-unified/2026-11-17_22-31-35_ball_1m_unified_s61` |

**The 3M's trunk.** Every `TokenNet` keeps its tokens, embeddings, zero-initialised heads, ridge-fitted linear path
and output scale. Only the trunk changes: the masked token sequence is flattened, projected to the width (128) and
passed through as many pre-LN residual MLP blocks (width, FFN 512, width, GELU) as the transformer had layers (4).
This is the residual MLP of the 3M on every case.

**The ball's 1M is another network than the 1M of push-T and G1.** It is the 3M's core network alone, stepping every
state, contact or not; it keeps the core's ridge-fitted linear path, and its output scale is refitted to the unified
loss's unit. It is not the one-token-per-step residual MLP of the other cases, and it has about a quarter of the 3T's
parameters.

**The unified loss** replaces the co-training's three balanced terms with one supervised loss for a single network
(why: [`loss_balancing_explained.md`](loss_balancing_explained.md); [`training_setup.md`](../training_setup.md)).

## Results

Ball position error at 1.7 s (step 85, after the floor and wall contacts), median over the 1 800 test shots. Lower is
better.

| 3T, seed 61 | 3T, seed 62 | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| **0.90 mm** | **0.90 mm** | 1.05 mm | 33.4 mm | 14.7 mm |

The 3M is within 20 % of the 3T. The one-network models are 16 to 37 times behind it: with two short bounces per
shot, the explicit contact network is the right design.

## Files

On the Hub, in `contact_nrd/arch_ablation/bouncing_ball/`:

- `horizon_errors.json`: the error at every step; the models are the keys `3t_seed61`, `3t_seed62`, `3m_seed61`,
  `1t_unified_seed61`, `1m_unified_seed61`
- `checkpoints/bouncing_ball_{3m,1t,1m}_s61.pt` and each run's record in `runs/`

[`plot_horizon.py`](../../../scripts/contact_nrd/arch_ablation/bouncing_ball/plot_horizon.py) redraws the horizon
figure from `horizon_errors.json`.

## Scripts of the stored runs

| Model | Job | Code |
| --- | --- | --- |
| 3M | `original_jobs/reproduce/ball_mlp/job_3m.sbatch` | `reproduce/ball_mlp/train_3m.py`, `mlp.py`, `train_common.py` |
| 1T | `original_jobs/reproduce/ball_1t_fair/job_1t_unified.sbatch` | `reproduce/ball_1t_fair/train.py --loss unified`, `one_t.py`, `unified.py` |
| 1M | `original_jobs/reproduce/ball_mlp/job_1m_unified.sbatch` | `reproduce/ball_mlp/train_1m.py --loss unified` |
| Scores | – | `reproduce/ball_1t_fair/horizon_eval.py`, `evaluate.py` |

The NeDM implementation (`scripts/contact_nrd/arch_ablation/reproduce.sh bouncing_ball`) is a separate
implementation of an earlier design and did not produce these numbers ([`../README.md`](../README.md)).
