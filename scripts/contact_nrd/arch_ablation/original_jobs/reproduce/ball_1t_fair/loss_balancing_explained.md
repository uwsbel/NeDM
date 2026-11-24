# Why the single network never learns the bounce / 为什么单网络学不会反弹

> Bouncing ball (`ContactNRD-Ball`), seed 61. Covers the 1T (Go2 network), the 1T (3T core
> network) and the 1M; the 3T / 3M are the reference.
> 弹跳球案例，种子 61。讨论 1T（Go2 网络）、1T（3T core 网络）和 1M，以 3T / 3M 为对照。
>
> Status / 状态: the observations come from the training logs; the mechanism is derived from the
> code and **has not yet been tested by a dedicated run**.
> 观察来自训练日志；机制是从代码推导出来的，**还没有用专门的实验验证**。

---

## 1. What we see / 现象

| model / 模型 | params / 参数 | best score | 1.7 s position error (median) / 1.7 s 位置误差中位数 | contact loss |
|---|---|---|---|---|
| 3T (released) | ~0.8M × 3 | 0.0025 | ~1 mm | falls / 下降 |
| 3M | 2.11M | 0.0031 | 1.07 mm | 18 |
| 1T (Go2 network) | 4.8M | 36.98 | 25 m | **≈ 2.7e6, flat / 不动** |
| 1T (3T core network) | 0.8M | 45.75 | 33.6 m | **≈ 2.7e6, flat / 不动** |
| 1M | 0.65M | 38.72 | 27.9 m | **≈ 2.7e6, flat / 不动** |

A contact loss of about $2.7\times10^{6}$ is what a model scores when it **predicts no bounce at
all** (section 4). Errors of tens of metres at 1.7 s fit a ball that misses the first contact
and keeps falling:

contact loss ≈ $2.7\times10^{6}$ 恰好是**完全不预测反弹**的模型的得分（见第 4 节）。1.7 s 时几十米的误差，
正好对应球错过第一次接触、穿过地面继续下落：

$$
\Delta z_{\text{free fall}} \approx \tfrac12 g t^2 = \tfrac12 \cdot 9.81 \cdot 1.7^2 \approx 14\ \text{m}
$$

The rest comes from the initial downward speed and the upward travel the real ball makes after
bouncing. 其余部分来自初始下落速度，以及真实球反弹后向上运动的距离。

```mermaid
flowchart LR
    A["ball falling<br/>球下落"] --> B{"first contact<br/>第一次接触"}
    B -- "3T / 3M: gate on<br/>开关打开" --> C["velocity flips<br/>速度反向 ✔"]
    B -- "1T / 1M: no bounce predicted<br/>不预测反弹" --> D["passes through the floor<br/>穿过地面"]
    D --> E["states never seen in training<br/>训练中没见过的状态"]
    E --> F["error grows: tens of metres<br/>误差增长到几十米"]
```

---

## 2. The loss that is actually backpropagated / 实际反向传播的损失

The co-training stage has three terms. The trainer (`src/nrdlab/models/trainer.py:822-842`)
divides each term by its **EMA** (exponential moving average) before adding them up:

co-training 阶段有三项损失。trainer 在相加之前，先把每一项除以它自己的 **EMA**（指数滑动平均）：

$$
\mathcal{L}_{\text{total}}
= \sum_{i\in\{\text{core},\,\text{contact},\,\text{rollout}\}} w_i\,\frac{L_i}{\bar L_i}
$$

$$
\bar L_i \leftarrow 0.99\,\bar L_i + 0.01\,L_i \qquad(\text{first value: } \bar L_i = L_i)
$$

```python
# trainer.py: what one update does / 一次更新做的事
self._ema[name] = v if first else 0.99 * self._ema[name] + 0.01 * v   # v = float(L_i): a plain number, no gradient / 纯数字，没有梯度
part = weight * value / max(self._ema[name], 1e-30)                     # L_i / EMA_i
total.backward()
clip_grad_norm_(params, 1.0)      # clips the whole gradient / 对整个梯度裁剪
AdamW.step()
```

| term / 项 | $w_i$ | how often / 频率 | what it measures / 衡量什么 | unit / 单位 |
|---|---|---|---|---|
| core | 1 | every update / 每次 | free-flight one-step error / 自由飞行单步误差 | 1T: `target_std`; 1M: `core.out_std` |
| contact | 1 | every update / 每次 | one-step error on contact steps / 接触步单步误差 | $\rho_c = \kappa\cdot\text{RMS}$ (tiny / 很小) |
| rollout | 8 | every 8th / 每 8 次 | Huber error of free rollouts / 自由 rollout 的 Huber 误差 | same $\rho_c$, $\delta=1$ |

> 💡 $\bar L_i$ has no gradient: to backprop it is just a **constant divisor**.
> $\bar L_i$ 没有梯度，对反向传播来说只是一个**常数除数**。

The **idea**: the terms come in very different units ($10^{6}$ vs $10^{-4}$), so dividing each by
its typical size makes them "pull alike".

**初衷**：各项的数量级差别巨大（$10^{6}$ 对 $10^{-4}$），除以各自的典型大小后，大家"用力相当"。

---

## 3. The side effect: gradient grows as 1 / error / 副作用：梯度 ∝ 1 / 误差

Write the term as a squared error $L_i \approx e_i^2$. Since $\bar L_i \approx L_i$:

把每一项写成平方误差 $L_i \approx e_i^2$。因为 $\bar L_i \approx L_i$：

$$
\nabla_\theta \frac{L_i}{\bar L_i}
\;\approx\; \frac{\nabla_\theta\, e_i^2}{e_i^2}
\;=\; \frac{2\,\nabla_\theta e_i}{e_i}
\qquad\Longrightarrow\qquad
\big\|\nabla_\theta \tfrac{L_i}{\bar L_i}\big\| \;\propto\; \frac{1}{e_i} \;=\; \frac{1}{\sqrt{L_i}}
$$

**The smaller a term's error, the harder it pulls.** 某一项误差越小，它的拉力反而越大。

Numbers for the Go2-network 1T at update 100k / Go2 网络 1T 在第 100k 步的数值：

| term | raw $L_i$ | gradient scale $\propto 1/\sqrt{L_i}$ |
|---|---|---|
| core | $4\times10^{-9}$ | $\approx 1.6\times10^{4}$ |
| contact | $2.7\times10^{6}$ | $\approx 6\times10^{-4}$ |
| rollout (Huber, linear region / 线性区) | 172 | $\approx 8/172 \approx 0.05$ |

$$
\frac{\|\nabla \text{core}\|}{\|\nabla \text{contact}\|}
\approx \sqrt{\frac{2.7\times10^{6}}{4\times10^{-9}}} \approx 10^{7.4}
$$

The core term pulls about **$10^{7}$–$10^{8}$ times harder** than the contact term.
core 项的拉力约是 contact 项的 **$10^{7}$–$10^{8}$ 倍**。

> ⚠️ Rollout: the Huber loss with $\delta=1$ in units of the tiny $\rho_c$ is almost always in its
> linear region, so its gradient is bounded and cannot rescue the bounce either.
> Rollout：以很小的 $\rho_c$ 为单位、$\delta=1$ 的 Huber 损失几乎总在线性区，梯度有上限，也救不回反弹。

### A self-tightening trap / 自我收紧的陷阱

```mermaid
flowchart TD
    A["core error e_core falls<br/>core 误差下降"] --> B["EMA_core falls<br/>EMA_core 变小"]
    B --> C["core gradient ∝ 1/e_core grows<br/>core 梯度变大"]
    C --> D["AdamW step and the clip set by core<br/>AdamW 步长和裁剪都由 core 决定"]
    D --> E["contact gradient is relatively negligible<br/>contact 梯度相对可以忽略"]
    E --> F["network keeps refining free flight<br/>网络继续打磨自由飞行"]
    F --> A
```

The log matches this loop / 日志正好符合这个循环 (Go2-network 1T / Go2 网络 1T):

| update | core loss | contact loss | rollout loss |
|---|---|---|---|
| 10k | 1.1e-4 | 2.58e6 | 55 |
| 50k | 1.2e-7 | 2.71e6 | 116 |
| 100k | 4.3e-9 | 2.71e6 | 172 |
| 120k | 4.3e-10 | 2.79e6 | 696 |

Core loss falls a million-fold; contact never moves; rollout gets worse.
core loss 降了约一百万倍；contact 完全不动；rollout 越来越差。

---

## 4. Why 2.7e6 means "no bounce" / 为什么 2.7e6 等于"不反弹"

The contact loss is measured in units of $\rho_c = \kappa \cdot \text{RMS}(\text{contact change})$,
with $\kappa = 5\times10^{-4}$ for velocity and $3\times10^{-3}$ for angular velocity
(`TYPE_RULES`). A model that predicts **no** bounce has error ≈ RMS, so per velocity channel:

contact 损失的单位是 $\rho_c = \kappa \cdot \text{RMS}$（接触变化量的均方根），速度的 $\kappa = 5\times10^{-4}$，
角速度的 $\kappa = 3\times10^{-3}$。完全不反弹的模型误差 ≈ RMS，所以每个速度通道：

$$
\left(\frac{\text{RMS}}{\kappa\cdot \text{RMS}}\right)^2 = \frac{1}{\kappa^2}
= \frac{1}{(5\times10^{-4})^2} = 4\times10^{6}
$$

Averaged with the smaller angular-velocity channels, this gives ≈ $2.7\times10^{6}$.
和角速度通道（数值较小）一起平均后，大约是 $2.7\times10^{6}$。

---

## 5. Why 3T / 3M are fine under the same rule / 为什么 3T / 3M 在同样的规则下没问题

Same losses, same balancing, same clip, same AdamW. The difference is **which weights each
gradient reaches**:

损失、平衡方式、裁剪和 AdamW 都一样。区别在于**每项梯度落到哪些权重上**：

```mermaid
flowchart LR
    subgraph three["3T / 3M: separate networks / 分开的网络"]
        c1["core loss"] --> N1["core net"]
        c2["contact loss"] --> N2["contact net"]
        c2 -. "share via core_grad=True / 一部分" .-> N1
        N3["collision net"] --> G{"gate 1[collision ≥ 0]<br/>开关"}
        G --> N2
    end
    subgraph one["1T / 1M: one network / 一个网络"]
        d1["core loss"] --> M["shared weights<br/>共享权重"]
        d2["contact loss"] --> M
        d3["rollout loss"] --> M
    end
```

3T update rule / 3T 的更新规则:

$$
s_{t+1} = s_t + \Delta s_{\text{core}} + \sum_{\text{pairs}} \mathbb{1}[\text{collision} \ge 0]\;\Delta s_{\text{contact}}
$$

1. **Separate weights → separate AdamW scaling.** AdamW scales each weight's step by its own
   gradient history, so the contact network gets full-size steps even though its raw gradient is
   about $10^{-7}$ of the core's.
   **权重分开 → AdamW 各自缩放。** AdamW 按每个权重自己的梯度历史缩放步长，所以 contact 网络照样能迈出正常大小的步子。
2. **The gate isolates the jump.** Outside contact the gate is 0, so $\Delta s_{\text{contact}}$
   is exactly zero: learning the bounce **cannot** damage free flight.
   **开关隔离了跳变。** 不接触时开关为 0，$\Delta s_{\text{contact}}$ 恰好为零：学反弹**不会**破坏自由飞行。

In one network, all three gradients add up in the same weights, so
$\nabla_{\text{core}}$ (about $10^{7}\times$ larger) sets AdamW's scale and the clip, and the contact
part is lost:

在单网络里三项梯度加在同一组权重上，大约大 $10^{7}$ 倍的 $\nabla_{\text{core}}$ 决定了 AdamW 的缩放和裁剪，contact 部分就丢了：

$$
g_\theta = \underbrace{\nabla_{\text{core}}}_{\sim 10^{4}} + \underbrace{\nabla_{\text{contact}}}_{\sim 10^{-3}} + \underbrace{\nabla_{\text{rollout}}}_{\sim 10^{-2}},
\qquad
\Delta\theta_{\text{AdamW}} \approx -\eta\,\frac{g_\theta}{\sqrt{v_\theta}} \approx \text{direction of } \nabla_{\text{core}}
$$

---

## 6. A bounce is a step function / 反弹是一个阶跃函数

Over one 20 ms step / 在一个 20 ms 的步长里：

$$
\Delta v_z =
\begin{cases}
-g\,\Delta t \approx -0.2\ \text{m/s} & z - r > |v_z|\,\Delta t \quad\text{(free flight / 自由飞行)}\\[4pt]
\approx (1+e)\,|v_z| \;\;(\text{several m/s / 几 m/s}) & z - r \le |v_z|\,\Delta t \quad\text{(contact / 接触)}
\end{cases}
$$

($e$ is the coefficient of restitution, $r$ the ball radius. $e$ 为恢复系数，$r$ 为球半径。)

A smooth network has to draw a sharp boundary in $(z, v_z)$. Any attempt bends the output for
**neighbouring free-flight states** too, which costs a lot of core loss (section 3). So the
cheapest choice is to **not bounce at all**.

光滑网络必须在 $(z, v_z)$ 空间画出很陡的边界。任何尝试都会同时改变**相邻自由飞行状态**的输出，带来巨大的 core 损失（第 3 节）。
所以最"便宜"的选择就是**干脆不反弹**。

> For the core-structured models (1T core, 1M) there is one more obstacle: `core.out_std` was fitted on
> free-flight steps only, so a velocity flip of several m/s is **hundreds of times** the output
> scale, and the zero-initialised heads would need huge weights to reach it.
> 对 core 结构的模型（1T core、1M）还有一个额外障碍：`core.out_std` 只用自由飞行步拟合，几 m/s 的速度反转是输出尺度的**几百倍**，
> 零初始化的输出头需要非常大的权重才能达到。

---

## 7. Keeping balancing, adding contact weight / 保留平衡，加大 contact 权重

$$
\mathcal{L}_{\text{total}} = 1\cdot\frac{L_{\text{core}}}{\bar L_{\text{core}}}
+ \boxed{w_c}\cdot\frac{L_{\text{contact}}}{\bar L_{\text{contact}}}
+ 8\cdot\frac{L_{\text{rollout}}}{\bar L_{\text{rollout}}}
$$

```python
# multiply the contact term's TermCfg.weight / 放大 contact 项的权重
losses = [replace(t, weight=t.weight * w_c) if t.name == "contact" else t
          for t in cotrain.losses]
```

- $w_c$ multiplies the contact gradient by exactly $w_c$. $w_c$ 正好把 contact 梯度乘以 $w_c$。
- **Catch / 问题**: the gap grows from about $10^{3}$ early to $10^{7}$–$10^{8}$ late, so a **fixed** $w_c$
  is enough early and too weak later. Try $w_c \in \{10^2, 10^3, 10^4\}$ **from update 0**, so the
  bounce is learned before the gap opens; once the contact error falls, its own $1/e$ growth takes over.
  差距从早期约 $10^{3}$ 增长到后期 $10^{7}$–$10^{8}$，**固定**的 $w_c$ 早期够用、后期不够。建议**从第 0 步**就用
  $w_c \in \{10^2, 10^3, 10^4\}$，让反弹在差距拉开之前学会；一旦 contact 误差下降，它自己的 $1/e$ 增长就会接手。
- **More robust / 更稳的办法**: a floor on the core EMA, so its gradient stops growing:
  给 core 的 EMA 设下限，让它的梯度不再无限增长：

$$
\frac{L_{\text{core}}}{\max(\bar L_{\text{core}},\ \varepsilon_{\text{core}})}
$$

- **Fairness / 公平性**: apply the same change to the 3T too, or report it as "1T with tuned contact
  weight". 3T 也要用同样的设置，或者把结果标注为"调过 contact 权重的 1T"。
- **What to watch / 看什么**: `contact_loss` drops below $2.7\times10^6$ and `target_pos_median_mm`
  goes from metres to millimetres; a small rise in `core_loss` is expected.
  `contact_loss` 低于 $2.7\times10^6$，`target_pos_median_mm` 从米级降到毫米级；`core_loss` 略升是正常的。

---

## 8. Summary / 小结

| cause / 原因 | effect / 后果 |
|---|---|
| balancing divides by the EMA → gradient $\propto 1/e$ / 除以 EMA → 梯度 $\propto 1/e$ | the precise core term takes over / 精确的 core 项主导 |
| one set of shared weights / 共享一组权重 | AdamW and the clip follow core; contact is lost / AdamW 和裁剪跟着 core，contact 被淹没 |
| bounce = step in $(z, v_z)$ / 反弹是阶跃 | learning it hurts nearby free flight / 学它会伤到相邻的自由飞行 |
| tiny $\rho_c$, Huber in linear region / $\rho_c$ 很小，Huber 在线性区 | rollout can't rescue it / rollout 救不回来 |
| (core-structured models) `out_std` from free flight only / 只用自由飞行拟合 | bounce is out of output range / 反弹超出输出范围 |

**3T / 3M avoid all of this** with separate weights and a hard gate.
**3T / 3M 靠分开的权重和硬开关，避开了上面所有问题。**

### Next tests / 下一步验证
1. 1M with $w_c \in \{10^2, 10^3, 10^4\}$, balancing kept / 保留平衡。
2. 1M with a floor on the core EMA / core EMA 加下限。
3. A diagnostic job: per-term gradient norms on the saved 1T / 1M checkpoints (confirms section 3).
   诊断 job：在已保存的 1T / 1M checkpoint 上测各项梯度范数（验证第 3 节）。

---

## 9. Option C in code / 方案 C 的实现

`unified.py`, `--loss unified` for `train.py` (1T) and `../ball_mlp/train_1m.py` (1M):

$$
\mathcal{L} = \underbrace{\frac{1}{|B|}\sum_{j\in B}\Big\|\frac{\hat s_{j}-s_{j}}{u}\Big\|^2}_{\text{onestep: } B = 50\%\ \text{contact} + 50\%\ \text{all steps}}
\;+\; w_r\,\mathcal{L}_{\text{rollout}}(\text{unit } u),
\qquad u_c = \text{RMS}_{\text{train}}(s_{t+1}-s_t)_c
$$

- One unit $u$ for all steps, so bounce errors are naturally large and drive the gradient.
  所有步共用一个单位 $u$，反弹误差天然很大，自然主导梯度。
- `balance="none"`: no $1/e$ feedback. 不做平衡，没有 $1/e$ 正反馈。
- 1M: `core.out_std` refit to $u$ (linear path rescaled, same predictions). 1M 的 `out_std` 改为 $u$。
