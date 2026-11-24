# G1 locomotion ablation: one network or three, transformer or MLP

> **Record of the stored runs.** The numbers below come from runs of the NRDLab code base on the AMD cluster. The
> scripts that trained and scored them are copied, unchanged, to
> [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../../scripts/contact_nrd/arch_ablation/original_jobs)
> and run in an NRDLab checkout. The result files and checkpoints are on the Hub (`uwsbel/NeDM`,
> `contact_nrd/arch_ablation/g1_locomotion/`).

A 2 × 2 on the contact NRD of `ContactNRD-G1Locomotion` (**3T, 3M, 1T, 1M**; [`../README.md`](../README.md)): the
study's `train_g1_locomotion.json`, history 4, seed 61. The **3T is the released G1 contact NRD**
(`contact_nrd/g1_locomotion/models/`, seeds 61 and 62) and is not retrained.

## The four models

| | 3T (released) | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| Networks | core, collision, contact | the same | one | one |
| Trunk | transformer: 4 layers, 4 heads, width 128, FFN 512 | residual MLP over each network's flattened tokens: 4 blocks, 128 → 512 → 128 (7 / 12 / 12 tokens) | causal transformer: 6 layers, 8 heads, no bias, width 256 | residual MLP over the 4 flattened step tokens: 2 blocks at width 512, hidden 1 986; token width 256 |
| Parameters | 2 530 941 | 2 243 581 | 4 829 696 | 4 839 389 |
| Tokens | one per kind of input | the same | one per model step: `[state_t, command_t]` × 4 | the same |
| Commands read | the current one | the current one | all 4 | all 4 |
| Contact switches (2 pairs, the feet) | the collision network's; they gate the contact network | the same | none; reported as all off | none |
| Loss | the 3T's | the 3T's | unified | unified, with the linear path |
| Selection | official score (7 terms) | motion score | motion score | motion score |
| Run (`ContactNRD-G1Locomotion/`) | – | `train-model-ablation/2026-11-20_11-49-31_g1_3m_encoder_s61` | `train-model-1t-unified/2026-11-18_11-13-12_g1_1t_unified_s61` | `train-model-ablation/2026-11-21_23-43-38_g1_1m_orig_unified_lin_s61` |

The official score is the evaluation block's task score (lower is better). Two of its 7 terms (`event_error_rate`,
onset `timing_s`) score the predicted contact switches, which a one-network model does not predict. So the comparison
uses the **motion score**: the other 5 terms.

## Results

One open-loop rollout per test episode (3 608 episodes). Lower is better.

| Model | Motion score | Full score |
| --- | --- | --- |
| 3T (released, seed 61) | 3.009 | 4.951 |
| 3T (released, seed 62) | 2.974 | 4.888 |
| 3M | 3.458 | 5.450 |
| **1T** | **1.778** | not predicted |
| 1M | 2.022 | not predicted |

Both one-network models beat the 3T on the motion score; the 3M is behind it.

## Caveats

- The 1T and the 1M have about twice the parameters of the 3T and read the command history. A difference in score
  cannot be put on one cause.
- The one-network models and the 3M are selected on the motion score, the released 3T on the official score.
- One seed (61) of each trained model, so the seed spread is not measured.
- The 1T's network was built by the earlier one-transformer code (`reproduce/g1_1t_fair/train.py`): 4 829 696
  parameters, against 4 833 024 for the same sizes in `reproduce/g1_ablation/nets.py`, which built the 1M.

## Files

On the Hub, in `contact_nrd/arch_ablation/g1_locomotion/`:

- `test_scores_g1_locomotion_{3m,1t,1m}_s61.json`; the 1T's file also holds the 3T of both seeds
- `horizon_errors.json` and `.npz` (per episode): the models are the keys `3t_seed61`, `3t_seed62`,
  `3m_encoder_seed61`, `1t_unified_seed61`, `1m_unified_lin_seed61`
- `scene.npz`, `scene_start.json`: the four models on one nominal episode, for rendering
- `checkpoints/g1_locomotion_{3m,1t,1m}_s61.pt` and each run's record in `runs/`

[`plot_horizon_families.py`](../../../scripts/contact_nrd/arch_ablation/g1_locomotion/plot_horizon_families.py) and
[`plot_bars.py`](../../../scripts/contact_nrd/arch_ablation/g1_locomotion/plot_bars.py) redraw the figures from
`horizon_errors.json`.

## Scripts of the stored runs

| Model | Job | Code |
| --- | --- | --- |
| 3M | `original_jobs/reproduce/hpcfund/three_mlp_encoder_train.sbatch` (task 1) | `reproduce/g1_ablation/train.py --arch 3m --mlp encoder --seed 61` |
| 1T | `original_jobs/reproduce/hpcfund/unified_1net_train.sbatch` (task 2) | `reproduce/g1_1t_fair/train.py --seed 61 --loss unified` |
| 1M | `original_jobs/reproduce/hpcfund/one_mlp_linear_train.sbatch` | `reproduce/g1_ablation/train.py --arch 1m --seed 61 --budget original --linear --loss unified` |
| Scores | the same jobs | `reproduce/g1_ablation/test.py`, `reproduce/g1_1t_fair/test.py`, `reproduce/g1_ablation/horizon_eval.py`, `scene.py` |

The NeDM implementation (`scripts/contact_nrd/arch_ablation/reproduce.sh g1_locomotion`) is a separate
implementation of an earlier design and did not produce these numbers ([`../README.md`](../README.md)).
