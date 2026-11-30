# Pool (billiards): the 3T against its architecture ablations

> **Record of the stored runs.** The numbers below come from runs of the NRDLab code base on the AMD cluster. The
> scripts that trained and scored them are copied to
> [`scripts/contact_nrd/arch_ablation/original_jobs/`](../../../scripts/contact_nrd/arch_ablation/original_jobs)
> and run in an NRDLab checkout. The result files and checkpoints are on the Hub (`uwsbel/NeDM`,
> `contact_nrd/arch_ablation/pool/`).

The contact NRD study's pool case (`ContactNRD-Pool`): a cue ball A strikes ball B on a 2.54 m x 1.27 m
table with four cushions; the test asks where ball B is 2.0 s after the shot. The **3T is the released model**
(`contact_nrd/pool/models/`, seeds 61 and 62): three transformer networks, core, collision and contact. The 3M, 1T
and 1M are trained on the same data with seed 61, each sized to the 3T's parameter count
([`../README.md`](../README.md)).

## The four models

| | 3T (released) | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| Networks | core, collision, contact | the same | one, both balls | the same |
| Trunk | transformer: 4 layers, 4 heads, width 128, FFN 512 | residual MLP over each network's flattened tokens: 2 blocks at width 256, hidden 516 (core) and 196 (collision, contact) | causal transformer: 6 layers, 8 heads, no bias, width 184, FFN 700 | residual MLP over the 4 flattened step tokens: 2 blocks at width 512, hidden 923; token width 184 |
| Parameters | 2 404 916 | 2 404 812 (0.00 %) | 2 404 328 (−0.02 %) | 2 405 520 (+0.03 %) |
| Contact | explicit switches per pair | the same | implicit; no switches | implicit; no switches |
| Loss | the 3T's | the 3T's full schedule (collision 30 000, co-training 120 000 updates) | unified, 150 000 updates | unified, with the linear path, 150 000 updates |
| Selection | the study's score | official score | motion score | motion score |
| Run (`ContactNRD-Pool/train-model-matched/`) | – | `2026-11-26_00-09-23_pool_3m_s61` | `2026-11-29_16-46-21_pool_1t_ffn_unified_150k_s61` | `2026-11-29_16-53-39_pool_1m_unified_lin_150k_s61` |

The 1T's width moves in steps of 8, which left it 3.28 % above the 3T (`pool_1t_unified_s61`, 2 483 816, not
stored), so its blocks' FFN width is solved as well: 700 in place of 4 × 184 = 736.

## Results

Free rollouts of the 4 800 test shots. Lower is better.

| Model | Ball B at 2 s, median / p95 (mm) | Path RMS, median / p95 (mm) | Events right | Motion score |
| --- | --- | --- | --- | --- |
| 3T s61 (earlier scoring script) | 0.69 / 2.41 | 0.41 / 1.31 | 4787 / 4800 | – |
| 3T s62 (earlier scoring script) | 0.64 / 2.52 | 0.38 / 1.44 | 4783 / 4800 | – |
| 3M | 1.20 / 4.15 | 0.72 / 2.25 | 4782 / 4800 | 0.0053 |
| 1T | 3.11 / 9.44 | 1.85 / 5.12 | not predicted | 0.0120 |
| 1M | 5.37 / 15.41 | 3.21 / 8.21 | not predicted | 0.0195 |

- **The 3T rows are not from the test of the other three.** They are the numbers of the earlier evaluation
  (`other_results/results.json`, equal to the published ones); the stored score files do not hold the released 3T.
  `original_jobs/reproduce/matched_ablation/test.py --case pool` without `--run` scores it with this test.
- The one-network models are 2.6 (1T) and 4.5 (1M) times behind the 3M in ball B's median position.
- The one-network models have no contact switches to score; their position errors are the comparison.

## Files

On the Hub, in `contact_nrd/arch_ablation/pool/`:

- `test_scores_pool_{3m,1t,1m}_s61.json`
- `checkpoints/pool_{3m,1t,1m}_s61.pt` and each run's record in `runs/`
- `other_results/results.json`: the released 3T (keys `3T s61`, `3T s62`). The file is kept whole, so it also holds
  three earlier runs that are not stored (`3Mlp`, `1Mlp`, `1Transformer`)

No rollout or scene file exists for the stored runs, and those of the earlier runs are not on the Hub.
The figure and video scripts in [`scripts/contact_nrd/arch_ablation/pool/`](../../../scripts/contact_nrd/arch_ablation/pool)
(`figures.py`, `scene.py`, `chrono_video.py`) need those earlier `rollouts.npz` and `results.json`.

## Scripts of the stored runs

| Model | Job | Code |
| --- | --- | --- |
| 3M | `original_jobs/reproduce/hpcfund/matched_ablation.sbatch` (task 1) | `reproduce/matched_ablation/train.py --case pool --arch 3m` |
| 1T | `original_jobs/reproduce/hpcfund/one_net_150k_train.sbatch` (task 4) | `reproduce/matched_ablation/train.py --case pool --arch 1t --loss unified --solve-ffn --updates 150000` |
| 1M | the same (task 5) | `reproduce/matched_ablation/train.py --case pool --arch 1m --loss unified --linear --updates 150000` |
| Scores | the same jobs, after training | `reproduce/matched_ablation/test.py` |
| Error against horizon | `original_jobs/reproduce/hpcfund/ablation_horizon.sbatch` (task 1) | `reproduce/matched_ablation/horizon.py`; its output is not on the Hub yet |

The networks and their sizing are in `reproduce/g1_ablation/nets.py`.

The NeDM implementation (`scripts/contact_nrd/arch_ablation/reproduce.sh pool`) is a separate implementation and did
not produce these numbers ([`../README.md`](../README.md)).
