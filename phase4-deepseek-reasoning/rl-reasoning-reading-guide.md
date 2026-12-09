# 推理后训练：四篇论文对读

配合第四阶段第 7–8 课。先读指定章节，或直接打开[完整教程：推理后训练实战课](rl-reasoning-tutorial.md)，边读边手算。

仓库内可直接打开 [DeepSeek-R1（Nature 版）](../papers/deepseek/DeepSeek-R1_Nature_2025.pdf) 和 [Yue 等人的 RLVR 论文（NeurIPS 版）](../papers/efficient-training/Yue_RL_Reasoning_Beyond_the_Base_Model_NeurIPS_2025.pdf)。

## R1 入门的 30 分钟

1. **前 10 分钟，看一次回答怎样得到奖励。** 读 R1 论文 Methods 中的 “Rule-based rewards”。沿用刚练过的 token 概率，先只看正确性奖励：同一道算术题让模型答四次，每次生成一段过程和一个最终答案。给每条回答打分，想想评分器需要知道哪些信息。原实验还单独检查输出格式。
2. **接下来 10 分钟，手算一次组内比较。** 假设四条回答格式都合格，正确性得分依次为 `[1, 0, 1, 0]`。算平均分，再用每条得分减去平均分。说说训练会鼓励哪些回答。这个练习只算 GRPO 优势的分子。
3. **最后 10 分钟，读 Fig. 2。** 从 DeepSeek-V3-Base 出发，分别追踪 R1-Zero 实验和正式 R1 的训练起点。合上图，用一句话说清正式 R1 在第一轮推理强化学习之前，用什么数据做了什么训练。

## 四篇论文对读

| 论文 | 本地 PDF 与阅读位置 | 对读问题 |
| --- | --- | --- |
| DeepSeek-AI，**DeepSeek-R1**（Nature 2025） | [Nature 版 PDF](https://www.nature.com/articles/s41586-025-09422-z.pdf) · [期刊页面](https://www.nature.com/articles/s41586-025-09422-z)；看 Fig. 2 和 R1 的训练阶段 | 如果只允许删掉正式 R1 流水线的一步，先删哪一步？哪些指标会掉，哪些可能保持？先区分 R1-Zero 实验、R1 的训练和后续蒸馏。 |
| Shao et al.，**DeepSeekMath**（2024） | [PDF](../papers/deepseek/DeepSeekMath_Pushing_the_Limits_of_Mathematical_Reasoning_2024.pdf) · [§4.1.1](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)；从 §4 的目标函数开始 | GRPO 对 PPO 改了哪些项、保留了哪些项？哪些项相对所选目标改变了梯度权重？把组内基线、标准差归一化、序列长度平均和 KL 项分开看。 |
| Yue et al.，**Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?**（NeurIPS 2025，Runner-Up） | [会议 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/537d5aa768c2d534016a4d06f87bc8fb-Paper-Conference.pdf) · [作者案例](https://limit-of-rlvr.github.io/#case-study)；先看 Fig. 2 | 什么结果才支持 RL 增加了一种新的推理模式，而不是让已有解法更容易被采到？对照固定采样次数和固定总 token 预算，再想怎样验证策略能泛化。 |
| Rafailov et al.，**DPO**（NeurIPS 2023，Runner-Up） | [本地作者版 PDF](../papers/efficient-training/Direct_Preference_Optimization_2023.pdf) · [会议页面](https://proceedings.nips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)；先看 §3–4 | 标准离线 DPO 在训练时不从当前策略采样，放弃了什么？把「偏好数据最初怎么来的」和「训练中能否探索当前策略的新输出」分开。 |

**十分钟入口：**先讨论 Yue。原先在 64 次采样下只有 RL 后模型解出的 4 道 AIME 2024 题，作者加大预算后用 RL 前的起点模型也解了出来（3 道在 1,024 次以内，另 1 道在 5,120 次采样时找到解）。这四个例子能挑战哪种结论？什么对照才能区分「更容易找到」和「学会一种新方法」？

**可选延伸：**InstructGPT、AlphaProof、Absolute Zero、spurious rewards、ScaleRL。

### GRPO 周边 RL 算法速查（配合实战课第 2 节）

| 算法 | 论文与链接 | 一句话定位 |
| --- | --- | --- |
| **RLOO** | Ahmadian et al., *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs*（[arXiv:2402.14740](https://arxiv.org/abs/2402.14740)） | 无 Critic + 组内留一基线，无标准差归一化 |
| **REINFORCE++** | Hu et al., *REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models*（[arXiv:2501.03262](https://arxiv.org/abs/2501.03262)） | 无 Critic + PPO clip + 全局 Batch 优势归一化 |
| **Dr. GRPO** | Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*（[arXiv:2503.20783](https://arxiv.org/abs/2503.20783)） | 去掉 $1/L_i$ 与 $\operatorname{std}(R)$，消除长度与难度偏置 |
| **DAPO** | ByteDance Seed & Tsinghua AIR, *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*（[arXiv:2503.14476](https://arxiv.org/abs/2503.14476)） | Clip-Higher、动态采样、Token-Level Loss、超长软塑形 |
| **VAPO** | ByteDance Seed, *VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks*（[arXiv:2504.05118](https://arxiv.org/abs/2504.05118)） | 重修长 CoT 下的 Critic / Value 路线（长度自适应 GAE 等） |
| **CISPO** | MiniMax, *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*（[arXiv:2506.13585](https://arxiv.org/abs/2506.13585)） | 裁剪重要性权重而非归零梯度，保住低概率反思词更新 |
| **GSPO** | Qwen Team, *Group Sequence Policy Optimization*（[arXiv:2507.18071](https://arxiv.org/abs/2507.18071)） | 长度归一化序列级比率与裁剪，显著稳定 MoE 长 CoT RL |
