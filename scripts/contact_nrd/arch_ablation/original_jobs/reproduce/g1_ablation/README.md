# G1 ablation: one network or three, transformer or MLP

A 2 × 2 ablation on `ContactNRD-G1Locomotion` (history 4): **1T, 1M, 3T, 3M**, all at the G1 3T's parameter budget, 3 seeds each (61, 62, 63). Only the trunk (the part that mixes the tokens) changes between T and M; only the number of networks changes between 1 and 3.

| | 1T | 1M | 3T | 3M |
| --- | --- | --- | --- | --- |
| Networks | one | one | core, collision, contact | core, collision, contact |
| Trunk | the study's Go2 1T `StudyBackbone`: 6 layers, 8 heads, causal | residual MLP over the flattened 4 step tokens | `TokenEncoder`: 4 layers, 4 heads, width 128, MLP 512 | residual MLP over each network's flattened tokens, hidden width solved per network to match its `TokenEncoder` |
| Token width | 184 | 184 (the 1T's embedding) | 128 | 128 (the 3T's embeddings) |
| MLP | – | width 512, 2 blocks, hidden 973 | – | width 256, 2 blocks, hidden 516 (core) / 356 (collision, contact) |
| Conventions | no bias, normal(0.02) | the same | bias, normal(0.02), block outputs scaled 1/√(2L) | the same |
| Parameters | 2 506 632 | 2 530 376 | 2 530 941 | 2 531 477 |
| Commands read | all 4 | all 4 | the current one | the current one |
| Stages | co-training 120 000 | the same | core fit, collision 30 000, co-training 120 000 | the same |
| Selection | motion score | motion score | motion score | motion score |

Shared: the 3T's objective code and settings (losses, batches, history noise, pushes, rollouts, optimiser, checks every 10 000 updates), the data, the seeds and the test. The residual MLP block is `x + Linear(GELU(Linear(LayerNorm(x))))`, the transformer block's own MLP form; invalid (padded) tokens are zeroed before flattening. See [`nets.py`](nets.py).

The motion score is the evaluation score without its two contact-event terms (`reproduce/g1_1t_fair`), so all four are selected and compared on the same terms; the 3T and 3M also get the official score.

Optional: `--budget original` trains a 1T at the Go2 1T's width 256 (4.83 M parameters) and a 1M of the same size, to link back to the study's 1T.

## What is trained here (the M models)

The T models already exist: the G1 1T of [`../g1_1t_fair`](../g1_1t_fair/README.md) (width 256, 4 829 696 parameters, seed 61) and the released G1 3Ts (seeds 61, 62). So only the M models are trained, each matched to its T:

| Run | Model | Matched to | Parameters |
| --- | --- | --- | --- |
| `g1_1m_orig_s61` | 1M, token width 256, `--budget original` | the existing 1T | ≈ 4.83 M |
| `g1_3m_s61` | 3M | the 3T | 2 531 477 |

## Running (from the repository root)

```bash
sbatch reproduce/hpcfund/g1_ablation_train.sbatch   # 2 array tasks; each trains, then tests its run
# resubmit the same line until every task's log ends with G1_ABLATION_DONE
```

Each task writes `reproduce/g1_ablation/test_scores_<run>.json`; the T models' scores are in `../g1_1t_fair/test_scores.json`. Runs go to `$NRDLAB_DATA/runs/ContactNRD-G1Locomotion/train-model-ablation/`.

## Caveats

- 1/3 also changes the commands read (all 4 vs the current one), as in the study's designs.
- The 1T here is narrower (184) than the study's 1T (256) to meet the budget; `--budget original` covers the original size.
- The released 3Ts were selected on the official score, the M models on the motion score.
- The existing 1T uses NRDLab's `_Backbone`; the 1M keeps the study's `inp` / position-embedding front end. Both are at the same size (within 0.1%).

## Unified loss (1T, 1M)

`--loss unified` retrains a one-network model with the ball's option C
([`../ball_1t_fair/unified.py`](../ball_1t_fair/unified.py)): one one-step loss over all steps in
one per-channel unit, contact steps oversampled, the rollout term in the same unit, no balancing.
Network, data, seed, schedule and selection are unchanged. The 1T is
`../g1_1t_fair/train.py --loss unified` (runs under `train-model-1t-unified`, scores in
`../g1_1t_fair/test_scores_unified.json`); the 1M is `train.py --arch 1m --budget original --loss
unified` (run `g1_1m_orig_unified_s61`). Job:
[`../hpcfund/unified_1net_train.sbatch`](../hpcfund/unified_1net_train.sbatch) (tasks 2, 3).
