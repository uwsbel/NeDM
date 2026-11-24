# G1: the 3T and a one transformer trained the same way

The G1 counterpart of [`../go2_1t_h8_fair`](../go2_1t_h8_fair/README.md). The 3T is the contact NRD of `ContactNRD-G1Locomotion` (the study's `train_g1_locomotion.json`: history 4, core, collision and contact `TokenNet`s, 2 530 941 parameters). The 1T is one causal transformer trained by the same objective code, [`train.py`](train.py).

| | 3T | 1T |
| --- | --- | --- |
| Network | core, collision, contact: 4 layers, 4 heads, width 128 each (2 530 941 parameters) | one causal transformer, 6 layers, 8 heads, width 256, no bias, one change head (about 4.83 M parameters, counted by hand) |
| Tokens | one per kind of input | one per model step: `[state_t, command_t]` × 4 |
| Commands read | the current one | all 4 |
| Output | `Δcore + Σ gate · Δcontact`, then `assemble` | its own change, then the same `assemble` |
| Contact switches (2 pairs, the feet) | the collision network's logits ≥ 0; they gate the contact network | none (the original 1T's design); reported as all off |
| Integrated channels (position, quaternion, joint angles) | from the new rates | the same |
| Stages | core fit, collision 30 000, co-training 120 000 | co-training 120 000 (the 3T's fits run on an untrained 3T, for the windows and scales) |
| Losses, sampling, history noise, pushes, rollouts, optimiser, checks | the study's | the same code and settings; core term in the 1T's `target_std` |
| Checkpoint selection | the official score (7 terms) | the motion score (the 5 terms without contacts) |
| Seed | 61 | 61 |

The 3T reference is the study's released G1 3T, seeds 61 and 62 (`contact_nrd/g1_locomotion/seed61|62`). It was trained by the study's released `train.py`, which NRDLab's objective reproduces bit for bit (`docs/status.md`). Both are scored by the study's test (`nrdlab.tasks.contact_nrd.scoring.test_report`) on the G1 test episodes. The official score is the evaluation block's task score (lower is better). Two of its 7 terms (`event_error_rate`, onset `timing_s`) score the predicted contact switches, which the 1T does not predict. So the comparison uses the **motion score**: the other 5 terms (target position, orientation and joint error at 1 s, fall disagreement, non-finite fraction), for every model. `test.py` also gives the 3Ts' official score.

## Running (from the repository root)

```bash
sbatch reproduce/hpcfund/g1_1t_fair_train.sbatch
```

One script trains and then tests, on mi3001x. Training stops at each job's 4 h limit: submit the same script again until the log ends with `G1_1T_FAIR_DONE`. The last job runs the test, writing `test_scores.json` (the motion score of the 1T and of the released 3Ts, and the 3Ts' official score). Once training is done, a submission runs only the test.

The test episodes and the released 3T weights (`contact-nrd` parts `g1_locomotion-test`, `g1_locomotion-models`) are already pulled into `$NRDLAB_CACHE`.

## Caveats

- The 1T has about twice the parameters of the 3T and reads the command history. As with Go2, a difference in score cannot be put on one cause.
- The 1T is selected on the motion score, the 3Ts on the official score. A 3T selected on the motion score might rank its checkpoints differently.
- One seed of the 1T. The released 3T has two (61, 62), which gives some sense of the seed spread.
- The 3T reference was trained by the study's code, not by an NRDLab run in this folder. NRDLab's own full G1 3T run (test score 4.8837 against the released 4.9513) is not readable from this account.
