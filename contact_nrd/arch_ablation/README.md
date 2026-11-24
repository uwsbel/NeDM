# Architecture ablation: one network or three, transformer or MLP

**Follow-on work, not part of the paper.** The contact NRD ([`contact_nrd/`](../README.md))
is three transformer networks: core, collision and contact. This study asks which part of that design
matters, with a 2 × 2:

| | Three networks | One network |
| --- | --- | --- |
| **Transformer trunk** | 3T (the contact NRD) | 1T |
| **Residual MLP trunk** | 3M | 1M |

One setup per cell, the same on every case, and one stored run per setup and case:

| Setup | Networks | Trunk | Training |
| --- | --- | --- | --- |
| **3T** | three (core, collision, contact) | transformer: 4 layers, 4 heads, width 128, FFN 512 | the released contact NRD |
| **3M** | three | residual MLP with the 3T's depth and widths: 4 blocks, 128 → 512 → 128 | the 3T's schedule |
| **1T** | one | causal transformer over one token per step: 6 layers, 8 heads | unified loss |
| **1M** | one | residual MLP: 2 blocks at width 512 | unified loss and the linear path |

The 3M and the 1M use the same block, `x + Linear(GELU(Linear(LayerNorm(x))))` over the flattened tokens, and differ
in shape only: each follows its own T model. The original scripts and the run names call the 3M's trunk `encoder`
(`MLPEncoder`). [`training_setup.md`](training_setup.md) gives the training of every setup.

Cases: [`bouncing_ball/`](bouncing_ball/README.md), [`pool/`](pool/README.md),
[`so101_push_t/`](so101_push_t/README.md), [`g1_locomotion/`](g1_locomotion/README.md).

## Results at a glance

Lower is better. Seed 61; the 3T is the released model.

| Case (metric) | 3T | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| SO101 push-T (T position at 4 s, median / p95, mm) | **0.44** / 2.35 | 0.80 / 36.51 | 0.84 / **2.29** | 1.06 / 3.08 |
| SO101 push-T (test motion score) | **0.0044** | 0.0618 | 0.0045 | 0.0057 |
| G1 (test motion score) | 3.009 | 3.458 | **1.778** | 2.022 |
| Bouncing ball (position at 1.7 s, median, mm) | **0.90** | 1.05 | 33.4 | 14.7 (another network, see below) |
| Pool (ball B at 2.0 s, median, mm) | **0.69** | no run of this setup | no run of this setup | no run of this setup |

- **Pool.** The stored pool 3M, 1T and 1M are an earlier design, not the setups above; see [`pool/`](pool/README.md).
- **Ball 1M.** It is the 3M's core network alone, trained with the unified loss, not the step-token 1M of push-T and
  G1; see [`bouncing_ball/`](bouncing_ball/README.md).
- **Sizes.** The G1 one-network models have about twice the 3T's parameters; the push-T ones are within 3 % of it.

## Where everything is

| What | Where |
| --- | --- |
| Results and checkpoints of the stored runs | The Hugging Face dataset `uwsbel/NeDM`, folder `contact_nrd/arch_ablation/` (its `README.md` has the full tables, its `MANIFEST.md` the run behind every file) |
| The scripts that trained and scored the stored runs | [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../scripts/contact_nrd/arch_ablation/original_jobs): unchanged copies of the NRDLab scripts. They run in an NRDLab checkout, not in NeDM |
| A local copy of the results | `artifacts/contact_nrd/arch_ablation/` of the checkout (not in git) |

### The original scripts

Paths under `scripts/contact_nrd/arch_ablation/original_jobs/`, as in the NRDLab repository.

| Case | Setup | Job script | Code it runs |
| --- | --- | --- | --- |
| SO101 push-T | 3M | `reproduce/hpcfund/three_mlp_encoder_train.sbatch` (task 2) | `reproduce/so101_ablation/train.py --arch 3m --mlp encoder` |
| SO101 push-T | 1T | `reproduce/hpcfund/unified_1net_train.sbatch` (task 4) | `reproduce/so101_ablation/train.py --arch 1t --loss unified` |
| SO101 push-T | 1M | `reproduce/hpcfund/one_mlp_linear_train.sbatch` | `reproduce/so101_ablation/train.py --arch 1m --linear --loss unified` |
| G1 | 3M | `reproduce/hpcfund/three_mlp_encoder_train.sbatch` (task 1) | `reproduce/g1_ablation/train.py --arch 3m --mlp encoder` |
| G1 | 1T | `reproduce/hpcfund/unified_1net_train.sbatch` (task 2) | `reproduce/g1_1t_fair/train.py --loss unified` |
| G1 | 1M | `reproduce/hpcfund/one_mlp_linear_train.sbatch` | `reproduce/g1_ablation/train.py --arch 1m --budget original --linear --loss unified` |
| Bouncing ball | 3M | `reproduce/ball_mlp/job_3m.sbatch` | `reproduce/ball_mlp/train_3m.py` |
| Bouncing ball | 1T | `reproduce/ball_1t_fair/job_1t_unified.sbatch` | `reproduce/ball_1t_fair/train.py --loss unified` |
| Bouncing ball | 1M | `reproduce/ball_mlp/job_1m_unified.sbatch` | `reproduce/ball_mlp/train_1m.py --loss unified` |
| Pool (earlier design) | 3M, 1T, 1M | `recipes/contact_nrd/hpcfund/pool_arch.sbatch` | NRDLab's `ContactNRD-Pool-3Mlp`, `-1Transformer` and `-1Mlp` tasks; `reproduce/pool_arch/evaluate.py` |

Shared code: `reproduce/g1_ablation/nets.py` (the networks of push-T and G1), `reproduce/ball_mlp/mlp.py` (the
residual MLP trunk of the 3M), `reproduce/ball_1t_fair/unified.py` (the unified loss),
`reproduce/g1_1t_fair/train.py` (the one-network model, its linear path, the motion score). Each folder's `test.py`,
`horizon_eval.py` and `scene.py` wrote the score, horizon and scene files.

The copies are unchanged, so they also hold what this study no longer keeps: the three `hpcfund` job scripts have
array tasks for Go2 on rigid ground, and the training scripts have options for earlier variants (`--mlp flat`,
`--mlp shrink`, `--loss 3t`). They import the `nrdlab` package and a few NRDLab scripts that are not copied here.

## The NeDM implementation

[`src/nedm/contact_nrd/arch_ablation/`](../../src/nedm/contact_nrd/arch_ablation),
[`reproduce.sh`](../../scripts/contact_nrd/arch_ablation/reproduce.sh), `<case>/train.sbatch` and the tests in
[`tests/contact_nrd/arch_ablation/`](../../tests/contact_nrd/arch_ablation) are a separate implementation on NeDM's
own contact NRD code. **It did not produce the stored results, and it implements an earlier design**: a 3M whose
trunks are sized to the 3T's parameter count (2 blocks at width 256), and a 1T and 1M trained with the 3T's three
balanced loss terms, without the unified loss and without the linear path. The checkpoints on the Hub are in NRDLab's
formats and do not load with `nedm.contact_nrd.arch_ablation.checkpoints.load_model`.

```bash
scripts/contact_nrd/arch_ablation/reproduce.sh pool            # likewise bouncing_ball, so101_push_t, g1_locomotion
PYTHONPATH=src python -m unittest discover -s tests/contact_nrd/arch_ablation -t .
```

The figure scripts `<case>/*.py` in [`scripts/contact_nrd/arch_ablation/`](../../scripts/contact_nrd/arch_ablation)
redraw from the stored result files; [`layout.py`](../../scripts/contact_nrd/arch_ablation/layout.py) says where
those are.

## Known limitations

- **One seed per setup** (61), except the released 3T (61 and 62). Small differences between rows are not resolved.
- **The comparison is between complete recipes.** The one-network models also read the command history, get no
  contact label as a target, and are trained with the unified loss; the 3T and the 3M read the current command only.
- **Parameter counts are not matched everywhere** (the tables in the case READMEs give them).
- **No pool run of the 3M, 1T and 1M setups exists**, and the ball's 1M is another network.
