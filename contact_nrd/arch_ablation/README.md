# Architecture ablation: one network or three, transformer or MLP

**Follow-on work, not part of the paper.** The contact NRD ([`contact_nrd/`](../README.md))
is three transformer networks: core, collision and contact. This study asks which part of that design
matters, with a 2 × 2:

| | Three networks | One network |
| --- | --- | --- |
| **Transformer trunk** | 3T (the contact NRD) | 1T |
| **Residual MLP trunk** | 3M | 1M |

One setup per cell and one stored run per setup and case. One rule on every case: the **3T as released**, and the
**3M, 1T and 1M each sized to the 3T's parameter count**.

| Setup | Networks | Trunk | Training |
| --- | --- | --- | --- |
| **3T** | three (core, collision, contact) | transformer: 4 layers, 4 heads, width 128, FFN 512 | the released contact NRD |
| **3M** | three | residual MLP, each trunk at the size of the transformer trunk it replaces | the 3T's schedule |
| **1T** | one | causal transformer over one token per step: 6 layers, 8 heads, width 184 | unified loss |
| **1M** | one | residual MLP: 2 blocks at width 512, hidden width solved | unified loss and the linear path |

The 3M and the 1M use the same block, `x + Linear(GELU(Linear(LayerNorm(x))))` over the flattened tokens. **The 3M's
trunk has two shapes** in the stored runs: 2 blocks at width 256 with the hidden width solved (ball, pool; `flat` in
the original scripts), and the 3T's depth and width, 4 blocks, 128 → FFN → 128 (push-T, G1; `encoder`,
`MLPEncoder`). On push-T the FFN width is solved for the 3T's count; on G1 it is the 3T's 512, so that run is 11 %
below the 3T. The 1T's width moves in steps of 8; on the ball and the pool its blocks' FFN width is solved as well
(699 and 700 in place of 736). [`training_setup.md`](training_setup.md) gives the training of every setup, and
[`original_jobs/reproduce/matched_ablation/README.md`](../../scripts/contact_nrd/arch_ablation/original_jobs/reproduce/matched_ablation/README.md)
the sizing rule.

Cases: [`bouncing_ball/`](bouncing_ball/README.md), [`pool/`](pool/README.md),
[`so101_push_t/`](so101_push_t/README.md), [`g1_locomotion/`](g1_locomotion/README.md).

## Results at a glance

Lower is better. Seed 61; the 3T is the released model.

| Case (metric) | 3T | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| SO101 push-T (T position at 4 s, median / p95, mm) | **0.44** / 2.35 | 0.69 / 18.00 | 0.84 / **2.29** | 1.06 / 3.08 |
| SO101 push-T (test motion score) | **0.0044** | 0.0299 | 0.0045 | 0.0057 |
| G1 (test motion score) | 3.009 | 3.458 | **1.890** | 2.234 |
| Bouncing ball (target position, median, mm) | no score from this test | 1.77 | 6.33 | 9.04 |
| Pool (ball B at 2.0 s, median, mm) | 0.69 (earlier scoring script) | 1.20 | 3.53 | 5.87 |

- **Sizes.** Every 3M, 1T and 1M is within 3 % of its 3T, except the G1 3M (11 % below).
- **Ball and pool 3T.** The stored score files of the size-matched runs do not hold the released 3T. The pool's 3T
  numbers are those of the earlier scoring script (`pool/other_results/results.json`); the ball's 3T has only its earlier
  horizon file, which is another measure (0.90 mm at step 85).
- **No horizon file, figure or video exists for the size-matched runs**, and the files of the earlier runs are no
  longer on the Hub. Each case's `other_results/` holds one file with the released 3T.

## Results in full

The same tables as the Hub's `contact_nrd/arch_ablation/README.md`. Every score is an open-loop rollout against
recorded test episodes; lower is better for every error and score.

### SO101 push-T (1,000 test episodes)

| Setup | Shape | Parameters | Motion score | Target position, median (mm) | Target position, p95 (mm) | Target angle, median (rad) | Contact events right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3T | 4 layers, 4 heads, width 128 | 2,420,190 | 0.0044 | 0.44 | 2.35 | 0.0044 | 72.3 % |
| 3M | 4 blocks, 128 → FFN → 128; FFN 658 (core), 499 (collision, contact) | 2,420,030 (−0.01 %) | 0.0299 | 0.69 | 18.00 | 0.0062 | 69.2 % |
| 1T | 6 layers, 8 heads, width 184 | 2,487,496 (+2.8 %) | 0.0045 | 0.84 | 2.29 | 0.0093 | not predicted |
| 1M | 2 blocks, width 512, hidden 929 | 2,421,960 (+0.07 %) | 0.0057 | 1.06 | 3.08 | 0.0078 | not predicted |

Sources: `so101_push_t/test_scores_so101_push_t_{3m,1t,1m}_s61.json` and, for the 3T,
`so101_push_t/other_results/test_scores_so101_push_t_3t_s61.json` (key `released_3t_s61`).

### G1 locomotion (3,608 test episodes)

The motion score is the evaluation score without the two contact-event terms, so it compares setups that do and do
not predict contacts. The full score exists only for setups that predict contacts. The released 3T was selected on
the full score (7 terms); the 3M, 1T and 1M were selected on the motion score (its 5 terms without contact events).

| Setup | Shape | Parameters | Motion score | Full score |
| --- | --- | --- | --- | --- |
| 3T, seed 61 | 4 layers, 4 heads, width 128 | 2,530,941 | 3.009 | 4.951 |
| 3T, seed 62 | 4 layers, 4 heads, width 128 | 2,530,941 | 2.974 | 4.888 |
| 3M | 4 blocks, 128 → 512 → 128 | 2,243,581 (−11.4 %) | 3.458 | 5.450 |
| 1T | 6 layers, 8 heads, width 184 | 2,506,632 (−1.0 %) | 1.890 | not predicted |
| 1M | 2 blocks, width 512, hidden 973 | 2,536,741 (+0.2 %) | 2.234 | not predicted |

Sources: `g1_locomotion/test_scores_g1_locomotion_{3m,1t,1m}_s61.json` and, for the 3T,
`g1_locomotion/other_results/test_scores_g1_locomotion_3t_s61.json`, which holds the released 3T of both seeds (keys
`released_3t_seed61`, `released_3t_seed62`) and an earlier 1T. The 3M is not size-matched.

### Bouncing ball (1,800 test shots)

| Setup | Shape | Parameters | Motion score | Target position, median (mm) | Target position, p95 (mm) | Path error, median (mm) | Contact events right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3M | 2 blocks, width 256; hidden 516 (core), 356 (collision, contact) | 2,398,389 (+0.02 %) | 0.0057 | 1.77 | 4.46 | 1.01 | 100 % |
| 1T | 6 layers, 8 heads, width 184, FFN 699 | 2,398,808 (+0.04 %) | 0.0175 | 6.33 | 13.98 | 3.63 | not predicted |
| 1M | 2 blocks, width 512, hidden 921 | 2,397,851 (0.00 %) | 0.0255 | 9.04 | 20.59 | 4.72 | not predicted |

Sources: `bouncing_ball/test_scores_bouncing_ball_{3m,1t,1m}_s61.json`. **The released 3T (2,397,853 parameters) has
no score from this test among these files.** `bouncing_ball/other_results/horizon_errors.json` holds the 3T in another
measure than the columns above (keys `3t_seed61`, `3t_seed62`: 0.90 mm median position error at step 85).

### Pool (4,800 test episodes)

| Setup | Shape | Parameters | Target position, median (mm) | Target position, p95 (mm) | Path error, median (mm) | Contact events right |
| --- | --- | --- | --- | --- | --- | --- |
| 3T, seed 61 | 4 layers, 4 heads, width 128 | 2,404,916 | 0.69 | 2.41 | 0.41 | 4,787 |
| 3T, seed 62 | 4 layers, 4 heads, width 128 | 2,404,916 | 0.64 | 2.52 | 0.38 | 4,783 |
| 3M | 2 blocks, width 256; hidden 516 (core), 196 (collision, contact) | 2,404,812 (0.00 %) | 1.20 | 4.15 | 0.72 | 4,782 |
| 1T | 6 layers, 8 heads, width 184, FFN 700 | 2,404,328 (−0.02 %) | 3.53 | 10.08 | 2.17 | not predicted |
| 1M | 2 blocks, width 512, hidden 923 | 2,405,520 (+0.03 %) | 5.87 | 17.43 | 3.54 | not predicted |

Sources: `pool/test_scores_pool_{3m,1t,1m}_s61.json` (motion scores: 0.0053, 0.0129, 0.0223) and, for the 3T,
`pool/other_results/results.json` (keys `3T s61`, `3T s62`). **The 3T rows were written by an earlier scoring script** than the
other three; the 3T has no score from the newer test among these files.

## Where everything is

| What | Where |
| --- | --- |
| Results and checkpoints of the stored runs | The Hugging Face dataset `uwsbel/NeDM`, folder `contact_nrd/arch_ablation/` (its `README.md` has the full tables, its `MANIFEST.md` the run behind every file). Every case folder has the same tree: `checkpoints/`, `runs/` and `test_scores_<case>_{3m,1t,1m}_s61.json`. `<case>/other_results/` holds one file with the released 3T's results |
| The scripts that trained and scored the stored runs | [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../scripts/contact_nrd/arch_ablation/original_jobs): unchanged copies of the NRDLab scripts. They run in an NRDLab checkout, not in NeDM |
| A local copy of the results | `artifacts/contact_nrd/arch_ablation/` of the checkout (not in git) |

### The original scripts

Paths under `scripts/contact_nrd/arch_ablation/original_jobs/`, as in the NRDLab repository.

| Case | Setup | Job script | Code it runs |
| --- | --- | --- | --- |
| SO101 push-T | 3M | `reproduce/hpcfund/matched_ablation.sbatch` (task 8) | `reproduce/so101_ablation/train.py --arch 3m --mlp encoder_matched` |
| SO101 push-T | 1T | `reproduce/hpcfund/unified_1net_train.sbatch` (task 4) | `reproduce/so101_ablation/train.py --arch 1t --loss unified` |
| SO101 push-T | 1M | `reproduce/hpcfund/one_mlp_linear_train.sbatch` | `reproduce/so101_ablation/train.py --arch 1m --linear --loss unified` |
| G1 | 3M | `reproduce/hpcfund/three_mlp_encoder_train.sbatch` (task 1) | `reproduce/g1_ablation/train.py --arch 3m --mlp encoder` |
| G1 | 1T | `reproduce/hpcfund/matched_ablation.sbatch` (task 0) | `reproduce/g1_ablation/train.py --arch 1t --budget matched --loss unified` |
| G1 | 1M | `reproduce/hpcfund/matched_ablation.sbatch` (task 1) | `reproduce/g1_ablation/train.py --arch 1m --budget matched --loss unified --linear` |
| Bouncing ball | 3M, 1T, 1M | `reproduce/hpcfund/matched_ablation.sbatch` (tasks 2, 3, 4) | `reproduce/matched_ablation/train.py --case bouncing_ball` (1T: `--loss unified --solve-ffn`; 1M: `--loss unified --linear`) |
| Pool | 3M, 1T, 1M | `reproduce/hpcfund/matched_ablation.sbatch` (tasks 5, 6, 7) | `reproduce/matched_ablation/train.py --case pool`, the same options |

**`matched_ablation.sbatch` trains and tests in one job**: each of its nine array tasks trains one model and then
writes its `test_scores_<run>.json` (`reproduce/matched_ablation/test.py`, `reproduce/g1_ablation/test.py`,
`reproduce/so101_ablation/test.py`). It is the one file here that is not an unchanged copy: it is NRDLab's
`matched_ablation_train.sbatch` and `matched_ablation_fit.sbatch` merged, with the same commands, without the two 1T
runs that the second script replaced.

Shared code: `reproduce/g1_ablation/nets.py` (the networks and their sizing, for every case),
`reproduce/ball_1t_fair/unified.py` (the unified loss), `reproduce/g1_1t_fair/train.py` (the one-network model, its
linear path, the motion score), `reproduce/ball_mlp/mlp.py` (the `MLPEncoder` trunk of the push-T and G1 3M).

The other copies are unchanged, so they also hold what this study no longer keeps: the three earlier `hpcfund` job
scripts have array tasks for Go2 on rigid ground and for runs that were replaced, the folders `ball_1t_fair`,
`ball_mlp`, `g1_1t_fair` and `pool_arch` and `recipes/` belong to the earlier ball, G1 and pool runs, and the training
scripts have options for earlier variants (`--mlp shrink`, `--loss 3t`, `--budget original`). They import the `nrdlab` package and a few NRDLab scripts that are not copied here.

## The NeDM implementation

[`src/nedm/contact_nrd/arch_ablation/`](../../src/nedm/contact_nrd/arch_ablation),
[`reproduce.sh`](../../scripts/contact_nrd/arch_ablation/reproduce.sh), `<case>/train.sbatch` and the tests in
[`tests/contact_nrd/arch_ablation/`](../../tests/contact_nrd/arch_ablation) are a separate implementation on NeDM's
own contact NRD code. **It did not produce the stored results, and its one-network models are an earlier design**:
its 3M is the design of the stored ball and pool 3M (2 blocks at width 256, sized to the 3T's count), but its 1T and
1M are trained with the 3T's three balanced loss terms, without the unified loss, the linear path or the solved FFN
width. The checkpoints on the Hub are in NRDLab's
formats and do not load with `nedm.contact_nrd.arch_ablation.checkpoints.load_model`.

```bash
scripts/contact_nrd/arch_ablation/reproduce.sh pool            # likewise bouncing_ball, so101_push_t, g1_locomotion
PYTHONPATH=src python -m unittest discover -s tests/contact_nrd/arch_ablation -t .
```

The figure and video scripts `<case>/*.py` in [`scripts/contact_nrd/arch_ablation/`](../../scripts/contact_nrd/arch_ablation)
read the horizon, rollout and scene files of the earlier runs from a local copy
([`layout.py`](../../scripts/contact_nrd/arch_ablation/layout.py)). Those files are no longer on the Hub, except the
ball's `horizon_errors.json`, and no such file exists for the size-matched runs.

## Known limitations

- **One seed per setup** (61), except the released 3T (61 and 62). Small differences between rows are not resolved.
- **The comparison is between complete recipes.** The one-network models also read the command history, get no
  contact label as a target, and are trained with the unified loss; the 3T and the 3M read the current command only.
- **The G1 3M is not size-matched**, and the 3M's trunk has two shapes across the cases.
- **The ball's 3T has no score from the test of its other three rows**, and the pool's 3T rows come from an earlier
  scoring script.
- **No horizon file, figure or video exists for the size-matched runs.**
