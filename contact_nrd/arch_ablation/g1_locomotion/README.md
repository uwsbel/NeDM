# G1 locomotion ablation: one network or three, transformer or MLP

> **Record of the stored runs.** The numbers below come from runs of the NRDLab code base on the AMD cluster. The
> scripts that trained and scored them are copied to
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
| Trunk | transformer: 4 layers, 4 heads, width 128, FFN 512 | residual MLP over each network's flattened tokens: 2 blocks at width 256, hidden 516 (core) and 356 (collision, contact) (7 / 12 / 12 tokens) | causal transformer: 6 layers, 8 heads, no bias, width 184, FFN 747 | residual MLP over the 4 flattened step tokens: 2 blocks at width 512, hidden 973; token width 184 |
| Parameters | 2 530 941 | 2 531 477 (+0.02 %) | 2 530 920 (0.00 %) | 2 536 741 (+0.23 %) |
| Tokens | one per kind of input | the same | one per model step: `[state_t, command_t]` × 4 | the same |
| Commands read | the current one | the current one | all 4 | all 4 |
| Contact switches (2 pairs, the feet) | the collision network's; they gate the contact network | the same | none; reported as all off | none |
| Loss | the 3T's | the 3T's | unified | unified, with the linear path |
| Gradient updates | – | 150 000 (collision 30 000 + co-training 120 000) | 150 000 | 150 000 |
| Selection | official score (7 terms) | official score | motion score | motion score |
| Run (`ContactNRD-G1Locomotion/`) | – | `train-model-ablation/2026-11-29_17-54-53_g1_3m_official_s61` | `train-model-ablation/2026-11-29_14-48-22_g1_1t_ffn_unified_150k_s61` | `train-model-ablation/2026-11-29_14-48-23_g1_1m_unified_lin_150k_s61` |

The official score is the evaluation block's task score (lower is better). Two of its 7 terms (`event_error_rate`,
onset `timing_s`) score the predicted contact switches, which a one-network model does not predict. So the comparison
uses the **motion score**: the other 5 terms.

## Results

One open-loop rollout per test episode (3 608 episodes). Lower is better.

| Model | Motion score | Full score |
| --- | --- | --- |
| 3T (released, seed 61) | 3.009 | 4.951 |
| 3T (released, seed 62) | 2.974 | 4.888 |
| 3M | 4.647 | 6.842 |
| **1T** | **1.766** | not predicted |
| 1M | 2.174 | not predicted |

Both one-network models beat the 3T on the motion score; the 3M is behind it. An earlier 3M selected on the motion
score (`g1_3m_s61`, not stored) kept the same state of training and has the same scores.

## Caveats

- All three trained models are at the 3T's parameter count (`--budget matched`). The one-network models also read
  the command history, so a difference in score cannot be put on one cause.
- The one-network models are selected on the motion score, the released 3T and the 3M on the official score.
- One seed (61) of each trained model, so the seed spread is not measured.
- No horizon or scene file exists yet for the stored runs; those of earlier runs are not on the Hub.

## Files

On the Hub, in `contact_nrd/arch_ablation/g1_locomotion/`:

- `test_scores_g1_locomotion_{3m,1t,1m}_s61.json`
- `other_results/test_scores_g1_locomotion_3t_s61.json`: the released 3T of both seeds. The file is kept whole, so it
  also holds an earlier 1T that is not stored
- `checkpoints/g1_locomotion_{3m,1t,1m}_s61.pt` and each run's record in `runs/`

[`plot_horizon_families.py`](../../../scripts/contact_nrd/arch_ablation/g1_locomotion/plot_horizon_families.py) and
[`plot_bars.py`](../../../scripts/contact_nrd/arch_ablation/g1_locomotion/plot_bars.py) need the earlier
`horizon_errors.npz`, which is not on the Hub.

## Scripts of the stored runs

| Model | Job | Code |
| --- | --- | --- |
| 3M | `original_jobs/reproduce/hpcfund/one_net_150k_train.sbatch` (task 7) | `reproduce/g1_ablation/train.py --arch 3m --seed 61 --budget matched --select official` |
| 1T | the same (task 0) | `reproduce/g1_ablation/train.py --arch 1t --seed 61 --budget matched --loss unified --solve-ffn --updates 150000` |
| 1M | the same (task 1) | `reproduce/g1_ablation/train.py --arch 1m --seed 61 --budget matched --loss unified --linear --updates 150000` |
| Scores | the same jobs, after training | `reproduce/g1_ablation/test.py` |
| Error against horizon | `original_jobs/reproduce/hpcfund/ablation_horizon.sbatch` (task 3) | `reproduce/matched_ablation/horizon.py`; its output is not on the Hub yet |

The NeDM implementation (`scripts/contact_nrd/arch_ablation/reproduce.sh g1_locomotion`) is a separate
implementation and did not produce these numbers ([`../README.md`](../README.md)).
