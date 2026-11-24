# How the 3T's loss was applied to one network, and why it failed on the ball

> Bouncing ball (`ContactNRD-Ball`), seed 61. Companion to
> [`loss_balancing_explained.md`](loss_balancing_explained.md).
>
> Status: sections 1–4 describe the code. Section 5 is a reading of the training logs; no run
> has isolated the mechanism. Section 7 gives the measured results.

**In one sentence:** the "fair" 1T keeps the 3T's training code unchanged and only swaps the
model that answers, so one network is graded by two rulers that were made for two different
networks, and on the ball those two rulers differ by about a factor of a million.

---

## 1. How the 3T predicts one step

The 3T splits every step into a smooth part and a jump part.

```mermaid
flowchart LR
    H["history<br/>4 states"] --> CORE["core network<br/>smooth change"]
    H --> COLL["collision network<br/>touching on this step?"]
    H --> CONT["contact network<br/>the jump"]
    COLL --> SW{"switch<br/>on / off"}
    CONT --> SW
    CORE --> ADD(("+"))
    SW -- "on: add the jump<br/>off: add exactly 0" --> ADD
    ADD --> NEXT["next state"]
```

```
next state = current + core(...) + switch × contact(...)
```

The switch is hard: on a contact-free step the contact network contributes exactly zero.

---

## 2. The 3T's three loss terms

The loss is split the same way as the model. Each term has its own steps, its own ruler (the
unit its error is divided by), and its own network.

```mermaid
flowchart LR
    subgraph data["training steps"]
        F["contact-free steps"]
        C["contact steps"]
        R["rollouts, 0.1–1 s<br/>half start just before a contact"]
    end
    F --> L1["core loss<br/>ruler: out_std<br/>(free-flight residual, tiny)"]
    C --> L2["contact loss<br/>ruler: ρ_c<br/>(fraction of the jump)"]
    R --> L3["rollout loss<br/>ruler: 4·ρ_c, Huber"]
    L1 --> N1["core network"]
    L2 --> N2["contact network"]
    L2 -. "partly" .-> N1
    L3 --> N1
    L3 --> N2
```

| Term | Steps | Ruler | Meaning of "error = 1" |
| --- | --- | --- | --- |
| `core` | no contact | `core.out_std` | as good as the linear fit of free flight |
| `contact` | recorded contact | `ρ_c` | off by a small fraction of the jump |
| `rollout` | paths up to 1 s | `4·ρ_c` | the same, along a path |

Before they are summed, each term is divided by its own running average (the balancing):

```
total = core / avg(core) + contact / avg(contact) + 8 × rollout / avg(rollout)
```

This design is sound for three networks: each ruler measures the network that owns that kind of
step.

---

## 3. What the "fair" 1T changes

`train.py` and `train_core.py` subclass the 3T's objective. Only the boxes marked **changed**
differ.

```mermaid
flowchart TB
    subgraph kept["kept from the 3T (same code, same settings)"]
        K1["which steps each term samples"]
        K2["the two rulers: out_std and ρ_c"]
        K3["balancing by running average"]
        K4["optimiser, 120 000 updates, checks"]
    end
    subgraph changed["changed"]
        X1["who predicts: one network<br/>next = current + network(...)<br/>the switch is ignored"]
        X2["which weights get the gradient:<br/>the one network, from all three terms"]
        X3["no collision stage"]
    end
    SETUP["3T's fits run once on an untrained 3T<br/>only to produce the step lists and the rulers"] --> kept
    kept --> TRAIN["co-training"]
    changed --> TRAIN
```

Two variants were trained this way:

| Variant | Network | Core ruler |
| --- | --- | --- |
| 1T, Go2 network (`train.py`) | Go2's transformer, 4.8 M parameters | its own `target_std` |
| 1T, 3T core (`train_core.py`) | the 3T's core `TokenNet`, alone, 0.8 M | the 3T's `core.out_std` |

The ball 1M runs (`../ball_mlp/train_1m.py`) are the second variant with an MLP trunk.

---

## 4. One training update of the "fair" 1T

```mermaid
flowchart TB
    S1["draw 4 096 contact-free steps"] --> P1["the network predicts each"]
    S2["draw 4 096 contact steps"] --> P2["the same network predicts each<br/>(it must make the bounce itself)"]
    S3["every 8th update:<br/>128 rollouts up to 1 s"] --> P3["the same network rolls forward"]
    P1 --> E1["core loss<br/>error ÷ free-flight ruler"]
    P2 --> E2["contact loss<br/>error ÷ contact ruler"]
    P3 --> E3["rollout loss"]
    E1 --> B["divide each by its running average, add"]
    E2 --> B
    E3 --> B
    B --> G["one gradient step on the one network"]
```

So one output has two jobs: be extremely precise on free flight (term 1) and produce the bounce
(term 2).

---

## 5. Why that breaks on the ball

The two rulers, from the run's fit row (`metrics.jsonl`, 1T core):

| Quantity | Value |
| --- | --- |
| Free flight: error of the linear start, vertical velocity (median) | about 5e-6 m/s |
| Bounce: vertical velocity change on a contact step (RMS) | about 8.2 m/s |
| Ratio | about 10⁶ |

```mermaid
flowchart TD
    A["to bounce, the output must jump by ~8 m/s<br/>when the ball is near the floor"] --> B["a smooth network cannot make the jump perfectly sharp"]
    B --> C["part of the jump leaks into nearby free-flight steps"]
    C --> D["on the free-flight ruler, a leak of 0.001 m/s<br/>is already a huge error"]
    D --> E["cheapest solution: never bounce"]
    E --> F["contact loss stays at 2.7e6<br/>ball falls through the floor: tens of metres at 1.7 s"]
```

The log of the 1T core run fits this picture:

| Update | Core loss | Contact loss |
| --- | --- | --- |
| 10 000 | 75 | 2.70e6 |
| 20 000 | 0.033 | 2.70e6 |
| 40 000 | 5.1e-4 | 2.71e6 |
| 120 000 | 2.6e-4 | 2.71e6 |

The core loss of 75 at the first check shows the network was pulled away from its free-flight
fit early on. The contact loss did not improve, and the network settled back on the linear
start.

**Why the 3T is not affected.** The same two rulers never meet:

```mermaid
flowchart LR
    subgraph three["3T"]
        a1["free-flight ruler"] --> n1["core network"]
        a2["contact ruler"] --> n2["contact network"]
        n2 --> g{"switch"}
        g -- "off outside contact:<br/>no leak possible" --> out1["next state"]
        n1 --> out1
    end
    subgraph one["fair 1T"]
        b1["free-flight ruler"] --> m["one network"]
        b2["contact ruler"] --> m
        m --> out2["next state<br/>no switch: leaks are possible"]
    end
```

---

## 6. The fix that was tried: one ruler for all steps

`unified.py` (`--loss unified`) removes the split.

```mermaid
flowchart TB
    U1["draw 8 192 steps:<br/>half contact steps, half any step"] --> U2["the network predicts each"]
    U2 --> U3["onestep loss<br/>error ÷ ONE ruler:<br/>typical one-step change over all training steps"]
    U4["rollouts, as before"] --> U5["rollout loss, in the same ruler"]
    U3 --> U6["add, no balancing"]
    U5 --> U6
    U6 --> U7["one gradient step"]
```

| | 3T design on one network | Unified |
| --- | --- | --- |
| One-step terms | `core` + `contact` | one `onestep` term |
| Rulers | two (free flight, contact) | one (all steps) |
| Balancing | each term ÷ its running average | none |
| A missed bounce | negligible next to the core term | a very large error that drives the gradient |

This is the original Go2 1T's design (one loss, all steps alike). The pool's
`layout: single` is close to it: its `joint` term also covers all steps, with the output scale
fitted on all steps.

---

## 7. Results on the ball

Validation, 900 episodes, seed 61, lower is better.

| Model | Loss | Score | Position error at 1.7 s (median) |
| --- | --- | --- | --- |
| 3T (released) | 3T | 0.0025 | about 1 mm |
| 3M | 3T | 0.0031 | 1.07 mm |
| 1M | unified | 0.090 | 14.3 mm |
| 1T, Go2 network | unified | 0.153 (best, update 110 000) | 34.0 mm |
| 1M | 3T design | 38.8 | 28.0 m |
| 1T, 3T core | 3T design | 45.8 | 33.6 m |
| 1T, Go2 network | 3T design | 36.98 (best) | about 25 m |

With one ruler the same networks learn the bounce: the error drops from tens of metres to
centimetres. They are still 35–60 times worse than the 3T.

## 8. What is still open

- The unified runs are scored on validation only, not on the 1 800 test shots.
- The unified loss changes two things at once (one ruler, no balancing). The ball with the
  pool's joint layout, which keeps the balancing
  (`recipes/contact_nrd/hpcfund/arch_case.sbatch bouncing_ball`), has not been run, so the two
  changes cannot be separated yet.
- One seed per model.
