# Architecture ablation: one network or three, transformer or MLP

**Follow-on work, not part of the paper.** The contact NRD ([`contact_nrd/`](../README.md))
is three transformer networks: core, collision and contact. This study asks which part of that design
matters, with a 2 × 2:

| | Three networks | One network |
| --- | --- | --- |
| **Transformer trunk** | 3T (the contact NRD) | 1T |
| **Residual MLP trunk** | 3M | 1M |

One setup per cell and one stored run per setup and case, seed 61. One rule on every case: the **3T as released**,
and the **3M, 1T and 1M each sized to the 3T's parameter count and trained for the 3T's 150,000 updates**.

| Setup | Networks | Trunk | Loss |
| --- | --- | --- | --- |
| **3T** | three (core, collision, contact) | transformer: 4 layers, 4 heads, width 128, FFN 512 | the released contact NRD |
| **3M** | three | residual MLP over the flattened tokens: 2 blocks, width 256 | the 3T's |
| **1T** | one | causal transformer, one token per step: 6 layers, 8 heads, width 184 | unified |
| **1M** | one | residual MLP: 2 blocks, width 512, plus a linear path | unified |

[`training_setup.md`](training_setup.md) gives the training of every setup. Cases:
[`bouncing_ball/`](bouncing_ball/README.md), [`pool/`](pool/README.md),
[`so101_push_t/`](so101_push_t/README.md), [`g1_locomotion/`](g1_locomotion/README.md).

## Results

Every score is a free model rollout against recorded test episodes; lower is better. Parameters in brackets are the
difference from the case's 3T. The motion score leaves out the contact-event terms, so it exists for every setup; the
full score exists only for setups that predict contacts.

| Case | Setup | Parameters | Motion score | Full score | Position error | Contact events right |
| --- | --- | --- | --- | --- | --- | --- |
| Bouncing ball | 3T | 2,397,853 | no score from this test | – | – | – |
| | 3M | 2,398,389 (+0.02 %) | 0.0057 | 0.0057 | 1.77 / 4.46 mm | 100 % |
| | 1T | 2,398,808 (+0.04 %) | 0.0226 | not predicted | 7.37 / 18.12 mm | not predicted |
| | 1M | 2,397,851 (0.00 %) | 0.0286 | not predicted | 8.83 / 23.20 mm | not predicted |
| Pool | 3T, seed 61 | 2,404,916 | not in its file | – | 0.69 / 2.41 mm | 99.7 % |
| | 3T, seed 62 | 2,404,916 | not in its file | – | 0.64 / 2.52 mm | 99.6 % |
| | 3M | 2,404,812 (0.00 %) | 0.0053 | 0.0055 | 1.20 / 4.15 mm | 99.6 % |
| | 1T | 2,404,328 (−0.02 %) | 0.0120 | not predicted | 3.11 / 9.44 mm | not predicted |
| | 1M | 2,405,520 (+0.03 %) | 0.0195 | not predicted | 5.37 / 15.41 mm | not predicted |
| SO101 push-T | 3T | 2,420,190 | 0.0044 | 0.0182 | 0.44 / 2.35 mm | 72.3 % |
| | 3M | 2,420,086 (0.00 %) | 0.0715 | 0.0861 | 4.68 / 42.62 mm | 70.8 % |
| | 1T | 2,421,256 (+0.04 %) | 0.0058 | not predicted | 1.09 / 3.04 mm | not predicted |
| | 1M | 2,421,960 (+0.07 %) | 0.0057 | not predicted | 1.06 / 3.08 mm | not predicted |
| G1 locomotion | 3T, seed 61 | 2,530,941 | 3.009 | 4.951 | 1.236 m | – |
| | 3T, seed 62 | 2,530,941 | 2.974 | 4.888 | 1.266 m | – |
| | 3M | 2,531,477 (+0.02 %) | 4.647 | 6.842 | 2.021 m | – |
| | 1T | 2,530,920 (0.00 %) | 1.766 | not predicted | 0.775 m | not predicted |
| | 1M | 2,536,741 (+0.23 %) | 2.174 | not predicted | 0.956 m | not predicted |

- **Position error.** Ball, pool and push-T: error of the scored body at the target step, median / 95th percentile
  over the test episodes. G1: 95th percentile of the robot's position error over 1 s windows.
- **Test episodes.** Ball 1,800, pool 4,800, push-T 1,000, G1 3,608.
- **Scores are not comparable across cases**: each case has its own metric and units.
- **The ball's and the pool's 3T.** The stored score files do not hold the released 3T. The pool's 3T rows are those
  of an earlier scoring script; the ball's 3T has only an earlier horizon file. `reproduce/matched_ablation/test.py`
  without `--run` scores the released 3T with the test of the other rows.

## Consistency of the twelve trained setups

The twelve trained models are the 3M, 1T and 1M of each of the four cases. The 3T is the released model and is not
retrained.

| Property | 3M (4 cases) | 1T (4 cases) | 1M (4 cases) | Same across cases | Same across setups |
| --- | --- | --- | --- | --- | --- |
| Parameters, against the case's 3T | 0.00 % to +0.02 % | −0.02 % to +0.04 % | 0.00 % to +0.23 % | yes | yes, within 0.25 % |
| Trunk shape | 2 blocks, width 256 | 6 layers, 8 heads, width 184 | 2 blocks, width 512 | yes | no: the variable under study |
| What is solved to reach the 3T's size | hidden width of each trunk | FFN width (699 to 747) | hidden width (921 to 973) | yes | – |
| Updates | 30,000 + 120,000 | 150,000 | 150,000 | yes | yes, 150,000 in total |
| Learning rate, schedule, warm-up, rollout term | 0.001, cosine, 2,000, weight 8 every 8 updates | same | same | yes | yes |
| Loss | the 3T's terms | unified | unified | yes | no: one network has no contact target |
| Linear path | as the 3T | no | yes | yes | no: 1T and 1M differ |
| State kept from training | best full score | best motion score | best motion score | yes | no: one network has no full score |
| Seed | 61 | 61 | 61 | yes | yes |
| Test | the case's test episodes | same | same | yes | yes |
| Run date (2026) | push-T 11-10, ball and pool 11-26, G1 11-29 | 11-28 to 11-29 | push-T 11-21, others 11-29 | no | no |

- **Across cases, each setup is the same model family**, sized, trained and selected by one rule.
- **Within a case, size and training length are equal**, so a large gap between setups is not an effect of capacity
  or of the number of updates.
- **One network against three is more than a change of trunk**: the loss, the contact target, the command history
  and the selection score change with it.
- **1T against 1M is not the trunk alone**: the 1M has the linear path and the 1T has not.
- **The 3T is not part of the matched training**: it is the released model.
- **One seed per trained setup.** On the ball, 30,000 more updates alone moved the 1T's motion score by 29 %, so gaps
  of that order are not resolved.
- **The 3M's result depends on the shape of its MLP.** On push-T, a 4-block MLP of the 3T's width and the same size
  scored 0.0299 where this one scores 0.0715; both are behind the 3T's 0.0044.

## Where everything is

| What | Where |
| --- | --- |
| Results and checkpoints of the stored runs | The Hugging Face dataset `uwsbel/NeDM`, folder `contact_nrd/arch_ablation/` (its `MANIFEST.md` names the run behind every file). Every case folder has the same tree: `checkpoints/`, `runs/`, `test_scores_<case>_{3m,1t,1m}_s61.json` and `other_results/` with one file of the released 3T |
| The scripts that trained and scored the stored runs | [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../scripts/contact_nrd/arch_ablation/original_jobs): copies of the NRDLab scripts. They run in an NRDLab checkout, not in NeDM |
| A local copy of the results | `artifacts/contact_nrd/arch_ablation/` of the checkout (not in git) |

### The original scripts

Paths under `scripts/contact_nrd/arch_ablation/original_jobs/`, as in the NRDLab repository. Every job script trains
its model and then writes its `test_scores_<run>.json`.

| Case | Setup | Run | Job script | Code it runs |
| --- | --- | --- | --- | --- |
| Bouncing ball | 3M | `ball_3m_s61` | `reproduce/hpcfund/matched_ablation.sbatch` (task 0) | `reproduce/matched_ablation/train.py --case bouncing_ball --arch 3m` |
| Bouncing ball | 1T | `ball_1t_ffn_unified_150k_s61` | `reproduce/hpcfund/one_net_150k_train.sbatch` (task 2) | `reproduce/matched_ablation/train.py --case bouncing_ball --arch 1t --loss unified --solve-ffn --updates 150000` |
| Bouncing ball | 1M | `ball_1m_unified_lin_150k_s61` | the same (task 3) | `reproduce/matched_ablation/train.py --case bouncing_ball --arch 1m --loss unified --linear --updates 150000` |
| Pool | 3M | `pool_3m_s61` | `reproduce/hpcfund/matched_ablation.sbatch` (task 1) | `reproduce/matched_ablation/train.py --case pool --arch 3m` |
| Pool | 1T | `pool_1t_ffn_unified_150k_s61` | `reproduce/hpcfund/one_net_150k_train.sbatch` (task 4) | `reproduce/matched_ablation/train.py --case pool`, the ball's 1T options |
| Pool | 1M | `pool_1m_unified_lin_150k_s61` | the same (task 5) | `reproduce/matched_ablation/train.py --case pool`, the ball's 1M options |
| SO101 push-T | 3M | `so101_3m_s61` | `reproduce/hpcfund/so101_ablation_train.sbatch` (task 2) | `reproduce/so101_ablation/train.py --arch 3m` |
| SO101 push-T | 1T | `so101_1t_ffn_unified_s61` | `reproduce/hpcfund/one_net_150k_train.sbatch` (task 6) | `reproduce/so101_ablation/train.py --arch 1t --loss unified --solve-ffn` |
| SO101 push-T | 1M | `so101_1m_unified_lin_s61` | `reproduce/hpcfund/one_mlp_linear_train.sbatch` | `reproduce/so101_ablation/train.py --arch 1m --linear --loss unified` |
| G1 | 3M | `g1_3m_official_s61` | `reproduce/hpcfund/one_net_150k_train.sbatch` (task 7) | `reproduce/g1_ablation/train.py --arch 3m --budget matched --select official` |
| G1 | 1T | `g1_1t_ffn_unified_150k_s61` | the same (task 0) | `reproduce/g1_ablation/train.py --arch 1t --budget matched --loss unified --solve-ffn --updates 150000` |
| G1 | 1M | `g1_1m_unified_lin_150k_s61` | the same (task 1) | `reproduce/g1_ablation/train.py --arch 1m --budget matched --loss unified --linear --updates 150000` |

**Scoring a stored run again.** In an NRDLab checkout, with the run under `$NRDLAB_DATA/runs/`:

```bash
python reproduce/matched_ablation/test.py out.json --case pool --run pool_1t_ffn_unified_150k_s61   # ball: --case bouncing_ball
python reproduce/so101_ablation/test.py   out.json --run so101_1t_ffn_unified_s61
python reproduce/g1_ablation/test.py      out.json --run g1_1t_ffn_unified_150k_s61
```

These three scripts gave the twelve stored scores again on another machine (an RTX 4090, 2026-11-30): every motion
and full score equal to the digits of the table above.

**Error against horizon.** `reproduce/hpcfund/ablation_horizon.sbatch` (`reproduce/matched_ablation/horizon.py`)
writes `horizon_errors_<case>.json` for the released 3T and the three stored runs of a case. Its output is not on the
Hub yet.

Shared code: `reproduce/g1_ablation/nets.py` (the networks and their sizing, for every case),
`reproduce/ball_1t_fair/unified.py` (the unified loss), `reproduce/g1_1t_fair/train.py` (the one-network model, its
linear path, the motion score), `reproduce/ball_mlp/mlp.py` (loaded by `nets.py` for its `--mlp encoder` options,
which no stored run uses).

`matched_ablation.sbatch` is the one job script here that is not an unchanged copy: it is the two 3M tasks of
NRDLab's `matched_ablation_train.sbatch` with each run's test added after its training. The other job scripts are
unchanged, so some of their array tasks train runs that are not stored (`so101_ablation_train.sbatch` tasks 0 and 1,
the G1 and Go2 tasks of `one_mlp_linear_train.sbatch`), and the training scripts keep options for earlier variants
(`--mlp shrink`, `--mlp encoder`, `--loss 3t`, `--budget original`). The scripts import the `nrdlab` package.

## The NeDM implementation

[`src/nedm/contact_nrd/arch_ablation/`](../../src/nedm/contact_nrd/arch_ablation),
[`reproduce.sh`](../../scripts/contact_nrd/arch_ablation/reproduce.sh), `<case>/train.sbatch` and the tests in
[`tests/contact_nrd/arch_ablation/`](../../tests/contact_nrd/arch_ablation) are a separate implementation on NeDM's
own contact NRD code. **It did not produce the stored results, and its one-network models are an earlier design**:
its 3M is the stored 3M (2 blocks at width 256, sized to the 3T's count), but its 1T and 1M are trained with the
3T's three balanced loss terms, without the unified loss, the linear path or the solved FFN width.

Its test, `python -m nedm.contact_nrd.arch_ablation.test`, scores the released 3T and gives the scores of the original
test (pool: motion 0.0031 and 0.0032, full 0.0032 and 0.0034 for seeds 61 and 62). It does not load the stored 3M, 1T
and 1M: those checkpoints are in NRDLab's format (`config` + `state_dict`) and
`nedm.contact_nrd.arch_ablation.checkpoints.load_model` reads NeDM's.

```bash
scripts/contact_nrd/arch_ablation/reproduce.sh pool            # likewise bouncing_ball, so101_push_t, g1_locomotion
PYTHONPATH=src python -m unittest discover -s tests/contact_nrd/arch_ablation -t .
```

The figure and video scripts `<case>/*.py` in [`scripts/contact_nrd/arch_ablation/`](../../scripts/contact_nrd/arch_ablation)
read the horizon, rollout and scene files of earlier runs from a local copy
([`layout.py`](../../scripts/contact_nrd/arch_ablation/layout.py)). Those files are not on the Hub, and no such file
exists yet for the stored runs.

## Known limitations

- **One seed per setup** (61), except the released 3T (61 and 62). Small differences between rows are not resolved.
- **The comparison is between complete recipes.** The one-network models also read the command history, get no
  contact label as a target, and are trained with the unified loss; the 3T and the 3M read the current command only.
- **The ball's 3T has no stored score from the test of its other three rows**, and the pool's 3T rows come from an
  earlier scoring script.
- **No horizon file, figure or video exists yet for the stored runs.**
- **The runs are of different dates and code states**: push-T's 3M is of 2026-11-10 and its 1M of 2026-11-21, the
  ball's and the pool's 3M of 2026-11-26, every other run of 2026-11-28 or 2026-11-29.
