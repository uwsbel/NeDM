# Architecture ablation: training setups compared

How each stored model of the ablation was trained, side by side. The names:

| | Three networks (core, collision, contact) | One network |
| --- | --- | --- |
| **Transformer trunk** | **3T**: the contact NRD as designed ([`contact_nrd/`](../README.md)) | **1T** |
| **Residual MLP trunk** | **3M** | **1M** |

Everything here describes the **stored runs**: NRDLab runs on the AMD cluster, whose results and checkpoints are on
the Hub (`uwsbel/NeDM`, `contact_nrd/arch_ablation/`) and whose scripts are copied, unchanged, to
[`scripts/contact_nrd/arch_ablation/original_jobs/`](../../scripts/contact_nrd/arch_ablation/original_jobs). Every
number is from the run's `manifest.json` or `cfg.yaml` (on the Hub in `<case>/runs/`) or from the case's README.
Section 7 says how the NeDM implementation (`nedm.contact_nrd.arch_ablation`) differs.

## 1. The four systems

| | Bouncing ball | Pool | SO101 push-T | G1 locomotion |
| --- | --- | --- | --- | --- |
| Folder | [`bouncing_ball/`](bouncing_ball/README.md) | [`pool/`](pool/README.md) | [`so101_push_t/`](so101_push_t/README.md) | [`g1_locomotion/`](g1_locomotion/README.md) |
| Task name of the runs | `ContactNRD-Ball` | `ContactNRD-Pool` | `ContactNRD-SO101PushT` | `ContactNRD-G1Locomotion` |
| Training data | `contact_nrd` (`bouncing_ball-train`) | `pool-train` | `nrd_data`: 144 112 training, 7 828 validation episodes | `g1_locomotion-train` (19 GB) |
| Scored on | 1 800 test shots | 4 800 test shots | 1 000 test episodes | 3 608 test episodes |
| Model step | 20 ms | 20 ms | 20 ms | 20 ms |
| History | 4 | 4 | 4 | 4 |
| Seed | 61 | 61 | 61 | 61 |
| Base config | `train.json` | `train.json` | `train.json` | `train_g1_locomotion.json` (`ridge` 0.1) |
| Moving bodies in a one-network model | 1 | 2 (both balls) | 2 (arm and T, one token per step) | 1 |

`train.json` is [`configs/contact_nrd/train.json`](../../configs/contact_nrd/train.json).

## 2. Which model was trained, and its size

"Released" means the checkpoint of the contact NRD release, not retrained for this study.

| System | 3T | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| SO101 push-T | released `so101_push_rl/nrd/rot_sc8_s61`; 2 420 190 | 2 420 030 (`encoder_matched`: FFN 658 core, 499 collision and contact) | 2 487 496 (width 184) | 2 421 960 (token width 184, hidden 929) |
| G1 locomotion | released, seeds 61 and 62; 2 530 941 | 2 243 581 (`encoder`: FFN 512; not matched) | 2 506 632 (width 184; `--budget matched`) | 2 536 741 (token width 184, hidden 973; `--budget matched`) |
| Bouncing ball | released, seeds 61 and 62; 2 397 853 | 2 398 389 (`flat`: hidden 516 core, 356 collision and contact) | 2 398 808 (width 184, FFN 699) | 2 397 851 (token width 184, hidden 921) |
| Pool | released, seeds 61 and 62; 2 404 916 | 2 404 812 (`flat`: hidden 516 core, 196 collision and contact) | 2 404 328 (width 184, FFN 700) | 2 405 520 (token width 184, hidden 923) |

The rule: the 3M, 1T and 1M are each sized to the 3T's parameter count
([`original_jobs/reproduce/matched_ablation/README.md`](../../scripts/contact_nrd/arch_ablation/original_jobs/reproduce/matched_ablation/README.md)).

- **3M.** Each trunk's free width is solved for the transformer trunk it replaces (793 344 parameters). The trunk has
  two shapes (section 3). The G1 3M is the exception: its FFN stays at the 3T's 512, 11 % below the 3T.
- **1T.** The width moves in steps of 8 and is 184 on every case. That is within 3 % on push-T and G1. On the ball
  and the pool it was 3.4 % and 3.3 % above, so the blocks' FFN width is solved as well (`--solve-ffn`).
- **1M.** The hidden width is solved; within 0.3 % everywhere.

## 3. Network

| | 3T | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| Networks | core, collision, contact; no shared weights | the same three | one | one |
| Trunk | transformer: 4 layers, 4 heads, width 128, FFN 512 | residual MLP over each network's flattened tokens, in two shapes. Push-T, G1 (`encoder`): `Linear(tokens × 128 → 128)`, 4 blocks 128 → FFN → 128, `LayerNorm`. Ball, pool (`flat`): 2 blocks at width 256 with the hidden width solved | causal transformer: 6 layers, 8 heads, no bias, width 184; FFN 736, or 699 (ball) and 700 (pool) | residual MLP over the flattened step tokens: `Linear(4 × d → 512)`, 2 blocks at width 512 with the hidden width solved for the parameter target, `Linear(512 → d)`, `LayerNorm` |
| MLP block | – | `x + Linear(GELU(Linear(LayerNorm(x))))`; padded tokens zeroed before flattening | – | the same |
| Tokens | one per kind of input: state, history differences, command, query, partner | the same | one per time step: `[state_t, command_t]` | the same |
| Commands read | the current one | the current one | the whole history (4) | the whole history |
| Contact | explicit: the collision network switches each pair on or off, the contact network adds its change | the same | implicit: no switches | implicit: no switches |
| Start of training | zero heads on a ridge-fitted linear path | the same | normal(0, 0.02) | the linear path: a ridge fit of the one-step change on the newest standardised state and command is added to the head's output, and the head's last layer starts at zero |
| Integrated channels | positions, quaternions and joint angles follow from the new rates (`assemble`) | the same | the same | the same |

The 3M and the 1M use the same block and differ in shape. The scripts and the run names call the 3M's 4-block trunk
`encoder` (`MLPEncoder`, `original_jobs/reproduce/ball_mlp/mlp.py`) and its 2-block trunk `flat`; the 1M's is
`ResidualMLP`. All are built and sized by `original_jobs/reproduce/g1_ablation/nets.py`.

## 4. Training schedule

Shared by every model unless a row says otherwise: AdamW, learning rate 1e-3 with cosine decay to 1 % of it, gradient
clip 1.0, no weight decay, a check every 10 000 updates, and the best check kept.

| | 3T | 3M | 1T | 1M |
| --- | --- | --- | --- | --- |
| Fits before training | core ridge linear start, input statistics, contact scale `ρ_c` | the same | the 3T's fits on an untrained 3T (for the windows, the push guard, the noise), then the network's own statistics | the same, then the linear path's ridge fit |
| Collision stage | 30 000 updates, LR 1e-3, batch 2 048, warm-up 1 000, then frozen | the same | none | none |
| Co-training | 120 000 updates, warm-up 2 000 | the same | 120 000 (SO101: 150 000) | as its 1T |
| Loss | core + contact + rollout, each divided by its running mean | the same | unified (below) | unified |
| History noise and dropout | noise on the history differences, at the network's own one-step error, measured again at every check; history entries dropped at random | the same | the same | the same |
| Pushes | after the first quarter, half of the contact windows use 1 to 3 of the model's own steps as history | the same | the same | the same |

**The unified loss** (`original_jobs/reproduce/ball_1t_fair/unified.py`). With the 3T's balanced terms, a single
network gets its gradient mostly from the precise contact-free core term and learns the contacts poorly
([`loss_balancing_explained.md`](bouncing_ball/loss_balancing_explained.md)). The unified loss changes only the
co-training loss:

| | The 3T's loss | Unified |
| --- | --- | --- |
| Terms | core (contact-free steps) + contact (contact steps) + rollout | one one-step term over all steps + the same rollout term |
| Unit | core in its output scale, contact in `ρ_c`, rollout in `4ρ_c` | one per-channel unit for both: the RMS of the one-step change over 200 000 training windows |
| Batch | 4 096 contact-free + 4 096 contact windows | 8 192 windows: half from contact steps (`contact_frac` 0.5), half from all steps |
| Rollout term | every 8th update, batch 128, weight 8, ramped in over the first quarter, horizon 0.1 s to 1.0 s over the first half | the same |
| Weighting | each term divided by its running mean | fixed weights, no balancing |

With the linear path (the 1M), the output scale left by the ridge fit is set to the unit and the fit is rescaled, so
the start is unchanged.

Per-system differences:

| System | Difference |
| --- | --- |
| SO101 push-T | The one-network models get 150 000 updates, the 3T's collision + co-training total. The released 3T was trained with an older schedule (`core_clean` and `core_noisy` 30 000 each, contact 160 000, co-training 20 000 at LR 1e-4, warm-started from `rot_sc7_s61`) |
| G1 locomotion | `ridge` 0.1 for the core's linear start (1e-6 elsewhere). The released 3Ts were trained by `nedm.contact_nrd.train` |
| Bouncing ball, pool | None: `original_jobs/reproduce/matched_ablation/train.py` trains the 3M on the 3T's schedule and the 1T and 1M with the unified loss for 120 000 updates |

## 5. Checkpoint selection and the score reported

| System | 3T and 3M selected on | 1T and 1M selected on | Compared on |
| --- | --- | --- | --- |
| Bouncing ball | released 3T: the study's score. 3M: official score | motion score | target position, path RMS and motion score, 1 800 test shots (3M, 1T, 1M; the 3T has no score from this test) |
| Pool | released 3T: the study's score. 3M: official score | motion score | ball B position at 2.0 s, path RMS, contact events, 4 800 test shots (the 3T from an earlier scoring script) |
| SO101 push-T | official score: p95 target position + 0.5 · p95 path RMS + 5 cm · p95 target angle + 0.05 · (1 − events right) + non-finite | motion score: the same without the events term | motion score for all four; official score for 3T and 3M |
| G1 locomotion | released 3T: official score (7 terms). 3M: motion score | motion score: the 5 terms without contact events | motion score for all four; official score for 3T and 3M |

## 6. What is not matched

- **Commands.** One-network models read the command history, three-network models only the current command.
- **Loss.** One-network models are trained with the unified loss, three-network models with the 3T's. A one-or-three
  comparison changes the network count, the commands read and the loss at once: it compares complete recipes.
- **Size.** Section 2.
- **Selection.** One-network models predict no contact events, so they cannot be selected on a score with an events
  term. Where the released 3T was selected on the official score (SO101, G1), the one-network models were selected on
  the motion score.
- **Released 3Ts.** The SO101 3T used an older schedule and the G1 3Ts the study's own trainer.
- **Seeds.** One seed (61) for every trained model.
- **The 3M's trunk.** Two shapes (section 3), and the G1 3M is not size-matched (section 2).
- **The 3T's scores on the ball and the pool.** Not from the test that scored the 3M, 1T and 1M.

## 7. The NeDM implementation against the stored runs

`nedm.contact_nrd.arch_ablation` is a separate implementation on NeDM's own contact NRD code;
`scripts/contact_nrd/arch_ablation/reproduce.sh <case>` runs it. It did not produce the stored results, and its
one-network models are an earlier design.

| | Stored runs (`original_jobs/`) | `nedm.contact_nrd.arch_ablation` |
| --- | --- | --- |
| 3M | ball, pool: 2 blocks at width 256, the hidden width solved. Push-T, G1: 4 blocks, 128 → FFN → 128 | residual MLP of 2 blocks at width 256, the hidden width solved so that each trunk has the size of the Encoder it replaces (the stored ball and pool design) |
| 1T | 6 layers, 8 heads; unified loss; FFN width solved on the ball and the pool | 6 layers, 8 heads; the 3T's three balanced loss terms |
| 1M | 2 blocks at width 512; unified loss; linear path | 2 blocks at width 512; the 3T's three balanced loss terms; no linear path |
| Systems | ball, pool, SO101, G1 | ball, pool, SO101, G1 |
| Checkpoints | NRDLab's formats (`config` + `state_dict`, or an NRDLab bundle) | NeDM's; `checkpoints.load_model` does not read the stored ones |
| Verified | full runs, the stored results | unit tests on the sizes; short runs on subsets of the four cases; no full run |
