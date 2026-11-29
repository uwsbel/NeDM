# Bouncing ball ablation: one network or three, transformer or MLP

> **Record of the stored runs.** The numbers below come from runs of the NRDLab code base on the AMD cluster. The
> scripts that trained and scored them are copied to
> [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../../scripts/contact_nrd/arch_ablation/original_jobs)
> and run in an NRDLab checkout. The result files and checkpoints are on the Hub (`uwsbel/NeDM`,
> `contact_nrd/arch_ablation/bouncing_ball/`).

The contact NRD study's ball model (`ContactNRD-Ball`) is three transformers: core, collision and contact
`TokenNet`s. The **3T is the released model** (`contact_nrd/bouncing_ball/models/`, seeds 61 and 62). The 3M, 1T and
1M are trained on the same data with seed 61 ([`../README.md`](../README.md)).

## The four models

| | 3T (released) | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| Networks | core, collision, contact | the same | one | one |
| Trunk | transformer: 4 layers, 4 heads, width 128, FFN 512 | residual MLP over each network's flattened tokens: 2 blocks at width 256, hidden 516 (core) and 356 (collision, contact) | causal transformer: 6 layers, 8 heads, no bias, width 184, FFN 699 | residual MLP over the 4 flattened step tokens: 2 blocks at width 512, hidden 921; token width 184 |
| Parameters | 2 397 853 | 2 398 389 (+0.02 %) | 2 398 808 (+0.04 %) | 2 397 851 (0.00 %) |
| Tokens | per kind of input (state, differences, query, partner) | the same | one per time step, `[state_t]` (the ball has no commands) | the same |
| Contact | explicit switches per pair (ball–floor, ball–wall) | the same | implicit; no switches | implicit; no switches |
| Loss | the 3T's | the 3T's full schedule (collision 30 000, co-training 120 000 updates) | unified, 120 000 updates | unified, with the linear path, 120 000 updates |
| Selection | the study's score | official score | motion score | motion score |
| Run (`ContactNRD-Ball/train-model-matched/`) | – | `2026-11-26_00-07-17_ball_3m_s61` | `2026-11-26_07-53-03_ball_1t_ffn_unified_s61` | `2026-11-26_00-08-33_ball_1m_unified_lin_s61` |

**Sized to the 3T.** Each of the 3M's trunks has its hidden width solved for the transformer trunk it replaces. The
1T's width moves in steps of 8, which left it 3.45 % above the 3T (`ball_1t_unified_s61`, 2 480 504, not stored), so
its blocks' FFN width is solved as well: 699 in place of 4 × 184 = 736. The 1M's hidden width is solved for the 3T's
total. The 1M is the one-token-per-step residual MLP of the other cases.

**The unified loss** replaces the co-training's three balanced terms with one supervised loss for a single network
(why: [`loss_balancing_explained.md`](loss_balancing_explained.md); [`training_setup.md`](../training_setup.md)).

## Results

Free rollouts of the 1 800 test shots from each shot's first state. Lower is better.

| Model | Target position, median (mm) | Target position, p95 (mm) | Path error, median (mm) | Motion score | Contact events right |
| --- | --- | --- | --- | --- | --- |
| 3M | 1.77 | 4.46 | 1.01 | 0.0057 | 100 % |
| 1T | 6.33 | 13.98 | 3.63 | 0.0175 | not predicted |
| 1M | 9.04 | 20.59 | 4.72 | 0.0255 | not predicted |

The one-network models are 3.6 (1T) and 5.1 (1M) times behind the 3M in median target position.

**The released 3T has no score from this test among the stored files.** Its stored number is from the earlier horizon
file, another measure: 0.90 mm median position error at step 85 (1.7 s), both seeds. NRDLab's
`reproduce/hpcfund/matched_ablation_test.sbatch` (not copied here) scores the 3T with this test.

## Files

On the Hub, in `contact_nrd/arch_ablation/bouncing_ball/`:

- `test_scores_bouncing_ball_{3m,1t,1m}_s61.json`
- `checkpoints/bouncing_ball_{3m,1t,1m}_s61.pt` and each run's record in `runs/`
- `other_results/horizon_errors.json`: the released 3T's error at every step (keys `3t_seed61`, `3t_seed62`). The
  file is kept whole, so it also holds six earlier runs that are not stored

No horizon file exists for the size-matched runs.
[`plot_horizon.py`](../../../scripts/contact_nrd/arch_ablation/bouncing_ball/plot_horizon.py) draws the earlier runs
from `horizon_errors.json`.

## Scripts of the stored runs

| Model | Job | Code |
| --- | --- | --- |
| 3M | `original_jobs/reproduce/hpcfund/matched_ablation.sbatch` (task 2) | `reproduce/matched_ablation/train.py --case bouncing_ball --arch 3m` |
| 1T | the same (task 3) | `reproduce/matched_ablation/train.py --case bouncing_ball --arch 1t --loss unified --solve-ffn` |
| 1M | the same (task 4) | `reproduce/matched_ablation/train.py --case bouncing_ball --arch 1m --loss unified --linear` |
| Scores | the same jobs, after training | `reproduce/matched_ablation/test.py` |

The networks and their sizing are in `reproduce/g1_ablation/nets.py`. The folders `original_jobs/reproduce/ball_mlp`
and `ball_1t_fair` hold the scripts of the earlier ball runs.

The NeDM implementation (`scripts/contact_nrd/arch_ablation/reproduce.sh bouncing_ball`) is a separate
implementation and did not produce these numbers ([`../README.md`](../README.md)).
