# Size-matched ablation: every 3M, 1T and 1M at the 3T's parameter count

One rule on every case: the **3T as released**, and the **3M, 1T and 1M each solved to the 3T's
count** (the design of the SO101 push-T ablation and of NeDM's port,
`nedm.contact_nrd.arch_ablation`).

| Model | Shape | What is solved |
| --- | --- | --- |
| 3T | three `TokenNet`s, `TokenEncoder` trunks (4 layers, 4 heads, width 128, FFN 512) | nothing: the released model |
| 3M | the 3T with each trunk a residual MLP over its flattened tokens (width 256, 2 blocks) | each trunk's hidden width, for the parameters of the `TokenEncoder` it replaces |
| 1T | one causal transformer, 6 layers, 8 heads, one token per step holding every moving body | the width (a multiple of 8), for the 3T's total |
| 1M | the 1T with its attention blocks replaced by a residual MLP (width 512, 2 blocks) | the hidden width, for the 3T's total |

Training is that of the published setups: the 3M on the 3T's schedule, the 1T with the unified
loss, the 1M with the unified loss and the linear path. The sizes are solved by
[`../g1_ablation/nets.py`](../g1_ablation/nets.py) (`three_mlp_config`, `one_config`).

## Runs

| Case | 3T | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| G1 | 2 530 941 | exists: `g1_3m_s61`, 2 531 477 | **new** `g1_1t_unified_s61`, 2 506 632 | **new** `g1_1m_unified_lin_s61`, 2 530 376 + linear path |
| SO101 push-T | 2 420 190 | exists: `so101_3m_s61`, 2 420 086 | exists: `so101_1t_unified_s61`, 2 487 496 | exists: `so101_1m_unified_lin_s61`, 2 421 960 |
| Bouncing ball | 2 397 853 | **new** `ball_3m_s61`, 2 398 389 | **new** `ball_1t_unified_s61`, 2 480 504 | **new** `ball_1m_unified_lin_s61`, 2 397 752 + linear path |
| Pool | 2 404 916 | **new** `pool_3m_s61`, 2 404 812 | **new** `pool_1t_unified_s61`, 2 483 816 | **new** `pool_1m_unified_lin_s61`, 2 405 160 + linear path |

The counts of the new runs are those of the same design in NeDM's port
(`tests/contact_nrd/arch_ablation/<case>/test_networks.py`); each run's log and `manifest.json`
hold the actual one. The 1T's width moves in steps of 8, so it lands 1 % below (G1) to 3.4 %
above (ball, pool) the 3T; the 3M and the 1M are within 0.1 %.

**Within 3 % everywhere** (tasks 3, 6 and 8 of [`../hpcfund/matched_ablation.sbatch`](../hpcfund/matched_ablation.sbatch)).
Three models were further off, and each gets one more width solved, nothing else changed:

| Run | Was | What is solved | Expected |
| --- | --- | --- | --- |
| `ball_1t_ffn_unified_s61` | `ball_1t_unified_s61`, 2 480 504 (+3.45 %) | the blocks' FFN width: 699, not 4 × 184 = 736 (`train.py --solve-ffn`) | 2 398 808 (+0.04 %) |
| `pool_1t_ffn_unified_s61` | `pool_1t_unified_s61`, 2 483 816 (+3.28 %) | the same: 700 | 2 404 328 (−0.02 %) |
| `so101_3m_encoder_matched_s61` | `so101_3m_encoder_s61`, 2 296 670 (−5.1 %) | each `MLPEncoder`'s FFN width: core 658, collision and contact 499, not 512 (`--mlp encoder_matched`) | 2 420 030 (−0.01 %) |

- G1 runs are trained by [`../g1_ablation/train.py`](../g1_ablation/train.py) with its default
  `--budget matched` (the earlier G1 1T and 1M used `--budget original`, width 256).
- Ball and pool runs are trained by [`train.py`](train.py) here and tested by [`test.py`](test.py).
  They replace the earlier variants: the ball's `MLPEncoder` 3M, width-256 1T and core-alone 1M,
  and the pool's `TokenMLP` 3M and single-layout 1T and 1M.

## Running (from the repository root)

```bash
sbatch reproduce/hpcfund/matched_ablation.sbatch   # 9 array tasks; each trains, then tests its run
# resubmit the same line until every task's log ends with MATCHED_ABLATION_DONE
```

Each task writes `test_scores_<run>.json` (G1: in `../g1_ablation/`, push-T: in `../so101_ablation/`, ball and pool:
here). [`../hpcfund/matched_ablation.sbatch`](../hpcfund/matched_ablation.sbatch) is NRDLab's
`matched_ablation_train.sbatch` and `matched_ablation_fit.sbatch` in one file, without the two 1T runs the second
replaced (`ball_1t_unified_s61`, `pool_1t_unified_s61`); it trains the nine size-matched models that are on the Hub.

## Not matched by this rule

- **Updates.** The one-network models train for the co-training stage's 120 000 updates (push-T:
  150 000, the 3T's collision and co-training updates together); `train.py --updates` changes it.
- **Selection.** The 3M of the ball, the pool and push-T is selected on the official score, the
  G1 3M and every one-network model on the motion score.
- **More than the trunk differs for one network**: it reads the command history, gets no contact
  label as a target and is trained with the unified loss.
