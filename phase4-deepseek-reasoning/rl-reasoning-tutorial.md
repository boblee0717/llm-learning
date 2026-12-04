# 推理后训练实战课：R1、GRPO、RLVR 评测与 DPO

配合第四阶段第 7–8 课。建议分两次读：第一次约 35 分钟，拆 R1 流水线并手算 GRPO；第二次约 30 分钟，做 pass@k 实验并推导 DPO。实验只用 Python 3 标准库，不需要下载模型或使用 GPU。原文和对应问题在[四篇论文对读](rl-reasoning-reading-guide.md)。

这四篇分别回答四个工程问题：**在哪一阶段改模型、梯度怎么加权、怎么证明确实变强、没有在线反馈时怎么对齐。**

## 1. R1：先画训练图，再决定删哪一步

**读原文：**[Nature 版 Fig. 2 与 Methods](https://www.nature.com/articles/s41586-025-09422-z)。

```text
R1-Zero 实验：DeepSeek-V3-Base → 直接做推理 RL

正式 R1：DeepSeek-V3-Base → 冷启动 SFT → 推理 RL
                          → 拒绝采样造数据 + 再做 SFT
                          → 混合场景 RL → R1
                                            └→ 生成训练数据，另训蒸馏小模型
```

箭头表示**流程和产物依赖**，不是每一步都原地续训上一阶段的权重。尤其注意拒绝采样后的 SFT：原文用推理 RL 阶段的模型生成推理数据，合并通用数据后再微调 DeepSeek-V3-Base。R1-Zero 则是独立实验，不是正式 R1 的前置 checkpoint。

| 阶段 | 它提供了什么 | 跳过后优先检查什么 |
| --- | --- | --- |
| 冷启动 SFT | 给正式 R1 一个可读、可训练的输出起点 | 同预算下的早期训练稳定性、输出格式、语言混杂率 |
| 推理 RL | 用可验证奖励强化能答对的推理轨迹；R1 也用了语言一致性信号 | 数学和代码正确率；拒绝采样还能获得多少合格推理数据 |
| 拒绝采样 + SFT | 从候选中筛出合格推理数据，再和通用任务数据一起训练 | 通用任务回归、推理输出质量，以及后续 RL 的起点差异 |
| 混合场景 RL | 在保留推理信号的同时，兼顾通用场景的有用性和无害性 | 指令遵循、帮助性、安全性及推理是否回退；不能只看 AIME |

**我会先做的消融：**如果短期只想知道可验证推理是否已经够好，先比较最后一轮 RL 前后的 checkpoint。用同一套提示词、解码预算和评分器分别打数学/代码、指令遵循和安全三组分。这个设计直接回答「最后这一轮带来了什么」，不等于建议生产版本删掉它。若删的是推理 RL，后续训练数据也变了，就不能把最终差异全归因于推理 RL 的参数更新。

**自测：**如果删了冷启动仍能答对数学题，但答案更常混用语言，你会怎样区分冷启动数据和后续语言一致性奖励的作用？先写下两组控制实验与各自的观测指标。

## 2. GRPO：看清哪一项在决定更新力度

**读原文：**[DeepSeekMath §4.1.1–4.1.2](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)，再对照 [Dr. GRPO §3](https://arxiv.org/html/2503.20783v2#S3)。

令同一道题有 $G$ 个回答，结果奖励为 $R_i$，回答长度为 $L_i$。结果监督版本把同一个 $A_i$ 用于该回答的生成 token：

$$
A_i = \frac{R_i-\operatorname{mean}(R)}{\operatorname{std}(R)},\qquad
r_{i,t}=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,<t})}.
$$

按 DeepSeekMath 的写法，每个回答内对 token 取均值，再对回答取均值。省略外层对 prompt 和采样的期望，一组的最大化目标为：

$$
\frac{1}{G}\sum_{i=1}^G \frac{1}{L_i}\sum_{t=1}^{L_i}
\left[\min\left(r_{i,t}A_i, \operatorname{clip}(r_{i,t},1-\epsilon,1+\epsilon)A_i\right)
-\beta\widehat{D}_{\mathrm{KL},i,t}\right].
$$

| PPO 到 GRPO | 怎么变 | 别混淆 |
| --- | --- | --- |
| 优势估计 | 不再训练单独的 value critic；结果监督用同题样本的相对奖励 | 组均值是 baseline；除组标准差是另一件事 |
| PPO clipping | 保留；限制会让目标继续获益的过大比率变化 | 分母是采样策略 $\pi_{\mathrm{old}}$，不是 reference；clip 不保证实际比率都落在区间内 |
| KL | DeepSeekMath 把相对 reference 的 KL 惩罚直接纳入目标；论文对照的 PPO/RLHF 把 KL 加入奖励 | 这是正则化目标的选择，不是 clipping；具体 PPO 实现可不同 |
| 聚合方式 | 原始 GRPO 每个回答除自身长度，组内等权 | 与按所有 token 总数统一聚合或用固定常数归一化不同 |

### 两个手算：标准差和长度怎么改变权重

先忽略 KL、clipping，令比率为 1，只比较每个 token 的标量系数 $A_i/L_i$，不是完整梯度。标准差例子使用总体标准差（而非样本标准差）。

- **长度：**一题的奖励为 `[1, 1, 0, 0]`，优势是 `[1, 1, -1, -1]`。两条正确轨迹分别长 2 和 8 个 token，则每 token 系数分别是 $1/2$ 和 $1/8$（共同的 $1/G$ 省略）。同样是失败轨迹，越长则每 token 负系数绝对值越小。不能据此认为整体参数梯度必然正好相差四倍，各 token 的梯度向量不同。
- **标准差：**四个样本里只有一个正确时，均值为 0.25、标准差约 0.433，唯一正确项优势为 1.732；三对一错时，唯一错误项优势为 −1.732。对比未做标准差归一时的 $\pm0.75$，它改变了不同组的相对权重。全组同分时没有相对奖励信号；实现要避免 0 除，不能把该组当作「全对所以大力强化」。

**怎么回答「有偏」：**先说参照目标。相对按序列回报写出的策略梯度，逐回答除长度和依 prompt/样本而变的标准差分别重加权回答内 token 和不同题的样本；Dr. GRPO 主要讨论这两项。进一步说，同组均值若包含样本自身，在简单独立同分布、无 clipping/标准差归一的推导里，相对 leave-one-out baseline 有 $(G-1)/G$ 的缩放，不应混称为题间难度加权。PPO clipping 也是为了稳定而选择的代理目标，并不等价于无裁剪策略梯度；KL 则有意改变优化目标。对照某个实现前，先确认它究竟按 token、按回答还是按 batch 求均值。

**自测：**设 $\epsilon=0.2$，$A=1$、$r=1.5$ 时代理目标取 1.2；换成 $A=-1$ 会取什么？为什么错误答案概率已经升高时，不该把惩罚也截掉？

## 3. Yue：如何区分「更容易采到」和「学了新解法」

**读原文：**[NeurIPS 会议 PDF，§2.2 与 Fig. 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/537d5aa768c2d534016a4d06f87bc8fb-Paper-Conference.pdf#page=4)及[作者的 AIME 案例](https://limit-of-rlvr.github.io/#case-study)。

`pass@k` 问的是每题独立生成 $k$ 次，至少一次通过 verifier 的概率。它是**给定 verifier 的覆盖率**，不是生产时「从 $k$ 个答案里自动选出正确答案」的成功率；后者还取决于选答案的规则。Fig. 2 的部分实验里，RL 模型小 $k$ 更强，但增大 $k$ 后 base 追上或反超。作者补采样后，先前 64 抽没解出的 4 道题，起点模型全都能解：三道在 1,024 抽以内，一道用到 5,120 抽。它挑战了「64 抽没看到，所以这个策略不可能出现」；它不排除其他模型、任务或奖励设置可以学到新策略。

### CPU 实验：不新增任何可解题，也能让曲线交叉

两道等权题。base 单次通过率是 60%、10%；RL 后变成 90%、0.1%。模型对两题都保留非零成功概率，只改变采样分布。将下面的代码保存为 `pass_at_k_demo.py`，然后运行 `python3 pass_at_k_demo.py`：

```python
from math import isclose

def mean_pass_at_k(probs, k):
    # 独立抽样的理论值；先按题计算，再求平均。
    return sum(1 - (1 - p) ** k for p in probs) / len(probs)

base = (0.60, 0.10)
rl = (0.90, 0.001)
for k in (1, 2, 4, 8, 16, 64):
    print(f"k={k:>2}  base={mean_pass_at_k(base, k):.2%}  RL={mean_pass_at_k(rl, k):.2%}")

assert isclose(mean_pass_at_k(base, 1), 0.35)
assert isclose(mean_pass_at_k(rl, 1), 0.4505)
assert mean_pass_at_k(base, 8) > mean_pass_at_k(rl, 8)
```

预期：`k=1` 为 35.00% 对 45.05%；`k=8` 为 78.44% 对 50.40%。把 RL 的第二题从 0.1% 改成 5%，再看交叉在哪出现。真实评测若只有每题 $n$ 个实际样本，其中 $c$ 个通过，常用估计是 $1-\binom{n-c}{k}/\binom{n}{k}$（$k\le n$，分子在 $n-c<k$ 时为 0），不是把所有题混在一起先求一个平均 $p$。

### 什么结果更像「学到了一种新策略」？

1. **先定义策略。**例如代码题从枚举改用可验证的递推，并能给出递推成立的不变量；别用 CoT 写得更长或说了「等等」来当策略标签。
2. **再做持出对照。**拿未训练过的题族变体，用同一提示协议和 verifier 比 base 与 RL。既比相同采样次数，也比相同总生成 token；重复多组随机种子。
3. **验证解法而非只验末尾答案。**像在线评测加隐藏用例一样，用反例、证明检查或可执行证书核对关键步骤。可以参照 [Wen et al. ICLR 2026 Fig. 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/517f9b9c227b9dd51dba4560f37165ed-Paper-Conference.pdf#page=4) 对比仅验答案与验推理链的结果；它的推理链 verifier 是模型，仍要检查其误判和域偏差。
4. **解释为证据强弱。**如果 RL 在多个持出变体上稳定产出可验证的新策略，而 base 在充分预算下仍找不到，这是更强的操作性证据。有限次没看到只能约束该策略有多罕见，不能证明 base 的概率严格为 0。

## 4. DPO：用固定偏好数据换掉训练中的在线试错

**读原文：**[NeurIPS 论文 §3–4](https://proceedings.nips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)。

给定同一 prompt 的偏好对 $(y_w,y_l)$，赢家和输家分别是 $y_w$、$y_l$。在 Bradley–Terry 假设下偏好概率由奖励差决定。KL 正则化的最优策略形式是 $\pi^*(y\mid x)\propto \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$。把奖励写回为相对 reference 的 log 概率比后，同一 prompt 下的归一化常数在两答案相减时抵消：

```math
z=\beta\left[
\left(\log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x)\right)
- \left(\log\pi_{\mathrm{ref}}(y_w\mid x)-\log\pi_{\mathrm{ref}}(y_l\mid x)\right)
\right],\qquad
\mathcal L=-\log\sigma(z).
```

先看相对间隔，不只看当前模型是否偏好赢家。若 reference 的「赢家 logp − 输家 logp」为 1，当前策略为 2，取 $\beta=0.5$，则 $z=0.5$，loss 约 0.474；初始两种间隔相同则 $z=0$，loss 约 0.693。这不是要求赢家的绝对概率每一步都上升，而是直接优化相对于 reference 的成对间隔。

| 不做训练时在线采样 | 得到 | 放弃 |
| --- | --- | --- |
| 标准离线 DPO | 固定偏好对上直接优化；不需要另外拟合奖励模型或在训练循环里跑 rollout | 不能主动探索当前策略产生的新答案并即时获取它们的偏好反馈；已有数据不覆盖的行为更难纠正 |
| 在线 PPO / GRPO | 采样分布能随模型更新，可用在线可验证信号评估新解法 | 要承担生成、验证、参考分数计算和稳定训练的成本；奖励不可靠时也可能优化错目标 |

固定数据不等于数据从没经过采样：原论文的偏好对可以先用起点策略生成，再做离线优化。你也可以刷新偏好数据，但那是额外的在线采集流程，不能归功于一次固定数据的 DPO 训练。

**自测：**同一个代码题，新策略生成了一个从未出现在偏好数据里的更快解；隐藏测试能验正确性、测耗时。标准 DPO 和在线 GRPO 各自会在什么条件下收到这条解法的训练信号？

## 5. 把四篇串成一个实验

给一个小模型一批可判题的代码任务，先从相同 checkpoint 出发，再分别用固定偏好对训练 DPO、用可执行测试训练 GRPO。保留同一 base 对照，固定题族划分和评测器。分别报告**单次正确率、固定总 token 的多采样覆盖率、经验证的策略种类、输出长度及训练生成开销**。把正确性与偏好指标分开，不要用一项平均分替代全部结果。先做测量，再讨论该删哪段训练或选哪种算法。

**转到 Systems Lab 的时机：**当问题变成 rollout 吞吐和长尾、训练/推理引擎的策略概率不一致、权重同步和显存账单时，接着读 [LLM Systems Lab 的 R1/RL 训推专题](https://github.com/boblee0717/llm-systems-lab/tree/main/course/extras/r1-rl-infra)。理论、统计和论文只维护在本项目，避免两边各存一份。
