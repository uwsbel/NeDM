# SO101 push-T ablation: one network or three, transformer or MLP

> **Record of the stored runs.** The numbers below come from runs of the NRDLab code base on the AMD cluster. The
> scripts that trained and scored them are copied to
> [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../../scripts/contact_nrd/arch_ablation/original_jobs)
> and run in an NRDLab checkout. The result files and checkpoints are on the Hub (`uwsbel/NeDM`,
> `contact_nrd/arch_ablation/so101_push_t/`).

A 2 × 2 on the push-T NRD (**3T, 3M, 1T, 1M**; [`../README.md`](../README.md)), on the push-T study's NRD corpus
(`nrd_data`, 144 112 training / 7 828 validation episodes), seed 61. The **3T is the released
`so101_push_rl/nrd/rot_sc8_s61`** and is not retrained.

SO101 has two moving bodies that push each other: the arm (10 channels) and the T (13). The 1T and 1M read **both
bodies as one token per step**, `[arm | T]`, each padded to 13 channels (26 in total), plus the arm's command. One head
outputs the change of both bodies. As in the 3T, joint angles, the T's position and its quaternion are not taken from
the network: `assemble` integrates them from the new rates.

## The four models

| | 3T (released) | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| Networks | core, collision, contact | the same | one, both bodies | the same |
| Trunk | transformer: 4 layers, 4 heads, width 128, FFN 512 | residual MLP over each network's flattened tokens: 4 blocks, 128 → FFN → 128, FFN 658 (core) and 499 (collision, contact), solved for the 3T's count (7 / 17 / 17 tokens) | causal transformer: 6 layers, 8 heads, no bias, width 184 | residual MLP over the 4 flattened step tokens: 2 blocks at width 512, hidden 929; token width 184 |
| Parameters | 2 420 190 | 2 420 030 (−0.01 %) | 2 487 496 (+2.8 %) | 2 421 960 (+0.07 %) |
| Commands read | the current one | the current one | all 4 | all 4 |
| Loss | the 3T's | the 3T's | unified | unified, with the linear path |
| Gradient updates | – | 150 000 (collision 30 000 + co-training 120 000) | 150 000 | 150 000 |
| Selection | official score | official score | motion score | motion score |
| Run (`ContactNRD-SO101PushT/train-model-ablation/`) | – | `2026-11-26_08-01-13_so101_3m_encoder_matched_s61` | `2026-11-18_11-25-58_so101_1t_unified_s61` | `2026-11-21_23-56-48_so101_1m_unified_lin_s61` |

The residual MLP block is `x + Linear(GELU(Linear(LayerNorm(x))))`; padded tokens are zeroed before flattening
(`original_jobs/reproduce/g1_ablation/nets.py`, `original_jobs/reproduce/ball_mlp/mlp.py`). The sizes are in each run's
`manifest.json`.

**Motion score**: the official free-rollout score (p95 target position + 0.5 · p95 path RMS + 5 cm · p95 target
angle + 0.05 · (1 − events right) + non-finite) without its events term. The one-network models predict no contacts,
so they are selected and compared on it; the 3T and 3M get both.

**Caveat**: the released 3T was trained with an older schedule (`core_clean`/`core_noisy` 30 000 each, contact
160 000, co-training 20 000 at LR 1e-4, warm-started from `rot_sc7_s61`).

## Results

Free rollouts of the 1 000 test episodes: the T's position error at the target step (4 s), the T's angle error, and
the motion score. Lower is better.

| Model | Position, median (mm) | Position, p95 (mm) | Angle, median (rad) | Motion score | Contact events right |
| --- | --- | --- | --- | --- | --- |
| **3T (released)** | **0.44** | 2.35 | **0.0044** | **0.0044** | 72.3 % |
| 3M | 0.69 | 18.00 | 0.0062 | 0.0299 | 69.2 % |
| 1T | 0.84 | **2.29** | 0.0093 | 0.0045 | not predicted |
| 1M | 1.06 | 3.08 | 0.0078 | 0.0057 | not predicted |

The 1T comes within 5 % of the 3T's motion score; the 1M is about 30 % behind it. The 3M's median is the
closest to the 3T's, but its p95 is about eight times the 3T's.

## Files

On the Hub, in `contact_nrd/arch_ablation/so101_push_t/`:

- `test_scores_so101_push_t_{3m,1t,1m}_s61.json`
- `other_results/test_scores_so101_push_t_3t_s61.json`: the 3T (key `released_3t_s61`). The file is kept whole, so it
  also holds three earlier runs that are not stored
- `checkpoints/so101_push_t_{3m,1t,1m}_s61.pt` and each run's record in `runs/`

No horizon file exists for the size-matched 3M, and the earlier `horizon_errors.json` is no longer on the Hub;
[`plot_horizon.py`](../../../scripts/contact_nrd/arch_ablation/so101_push_t/plot_horizon.py) needs that file.

## Scripts of the stored runs

| Model | Job | Code |
| --- | --- | --- |
| 3M | `original_jobs/reproduce/hpcfund/matched_ablation.sbatch` (task 8) | `reproduce/so101_ablation/train.py --arch 3m --mlp encoder_matched` |
| 1T | `original_jobs/reproduce/hpcfund/unified_1net_train.sbatch` (task 4) | `reproduce/so101_ablation/train.py --arch 1t --loss unified` |
| 1M | `original_jobs/reproduce/hpcfund/one_mlp_linear_train.sbatch` | `reproduce/so101_ablation/train.py --arch 1m --seed 61 --linear --loss unified` |
| Scores | the same jobs | `reproduce/so101_ablation/test.py` |

The NeDM implementation (`scripts/contact_nrd/arch_ablation/reproduce.sh so101_push_t`) is a separate
implementation and did not produce these numbers ([`../README.md`](../README.md)).
