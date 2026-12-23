# 现代前沿论文：DeepSeek 与核心后训练 / 微调精选

> 这份清单接在 Transformer / GPT-3 / InstructGPT / Chinchilla 之后读。遵循「宁缺毋滥」原则，只保留**源头级 / 改格局**且紧扣训推系统与核心后训练主线的 7 篇论文（已移出偏数据工程与常规大参数实证的 DeepSeek-Coder、Llama 3、Qwen2.5）。

## 推荐阅读顺序

| 顺序 | 论文 | 主题 | 状态 / 读法 |
|------|------|------|-------------|
| 1 | DeepSeekMoE | 细粒度专家拆分与共享专家 | 抓架构动机与路由设计 |
| 2 | DeepSeek-V2 | MLA（KV Cache 压缩）+ DeepSeekMoE | **核心精读**：MLA 与矩阵吸收 |
| 3 | DeepSeek-V3 | 大规模 MoE、FP8、DualPipe、MTP、无辅助损失均衡 | **核心精读**：训推系统与架构全貌 |
| 4 | DeepSeekMath | GRPO 源头论文 | 定点读 §4.1 GRPO 目标函数 |
| 5 | DeepSeek-R1 | RLVR 推理后训练与 Colocated RL Infra | ✅ 已精读收官 |
| 6 | QLoRA | NF4 + 双重量化 + 分页优化器 | 已备逐句笔记，按需查用 |
| 7 | DPO | 绕开 RM 与 PPO 的偏好对齐解析简化 | 定点读 §3–4，配 `03_rlhf.py` |

## 1. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models (2024)

- **状态**: 未读（定点看架构动机）
- **文件**: [DeepSeekMoE_Towards_Ultimate_Expert_Specialization_2024.pdf](deepseek/DeepSeekMoE_Towards_Ultimate_Expert_Specialization_2024.pdf)
- **来源**: [arxiv.org/abs/2401.06066](https://arxiv.org/abs/2401.06066)、[GitHub](https://github.com/deepseek-ai/DeepSeek-MoE)
- **建议读法**: 看 Abstract / Introduction 与 §2–3 的 fine-grained experts、shared experts 设计动机即可，不必细啃下游评测表。
- **一句话**: DeepSeek 系列 MoE 路线的底层积木：用更细粒度专家和共享专家减少知识冗余，让「总参数很大、每 token 激活很少」更有效。

## 2. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (2024)

- **状态**: 待精读（高优先级）
- **文件**: [DeepSeek-V2_Strong_Economical_Efficient_MoE_2024.pdf](deepseek/DeepSeek-V2_Strong_Economical_Efficient_MoE_2024.pdf)
- **来源**: [arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)、[GitHub](https://github.com/deepseek-ai/DeepSeek-V2)
- **建议读法**: 重点精读 §2.1 MLA（低秩键值联合压缩、解耦 RoPE、推理矩阵吸收）与推理显存/吞吐分析。
- **一句话**: MLA 的源头论文——把 MoE 与 Multi-head Latent Attention 组合起来，在保持质量的前提下把 KV Cache 压缩一个数量级。

## 3. DeepSeek-V3 Technical Report (2024)

- **状态**: 待精读（最高优先级）
- **文件**: [DeepSeek-V3_Technical_Report_2024.pdf](deepseek/DeepSeek-V3_Technical_Report_2024.pdf)
- **来源**: [arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)、[GitHub](https://github.com/deepseek-ai/DeepSeek-V3)、[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V3)
- **建议读法**: 重点精读架构（MLA + 无辅助损失负载均衡 MoE + MTP）与基础设施章节（DualPipe 流水线通信计算重叠、跨节点全对全通信、细粒度 FP8 混合精度训练）。
- **一句话**: 现代大规模 MoE 训推系统工程的标杆论文，把算法架构、底层通信并行与低精度数值设计打通成一体。

## 4. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (2024)

- **状态**: 定点查读（GRPO 部分已结合 R1 吃透）
- **文件**: [DeepSeekMath_Pushing_the_Limits_of_Mathematical_Reasoning_2024.pdf](deepseek/DeepSeekMath_Pushing_the_Limits_of_Mathematical_Reasoning_2024.pdf)
- **来源**: [arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300)、[Hugging Face](https://huggingface.co/deepseek-ai/deepseek-math-7b-base)
- **建议读法**: 定点读 §4.1 GRPO 目标函数与 §4.2 PPO/GRPO/RL 统一范式分析，跳过数据清洗细节。
- **一句话**: GRPO 的源头论文：去掉 Critic/Value 模型、改用组内相对回报估计优势，为 R1 大规模 RLVR 铺平显存与稳定性道路。

## 5. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (2025)

- **状态**: ✅ 已精读收官（Nature 正文/Methods + 86 页完整版附录 B.1 / B.4.4 / B.5 / G.1–G.2）
- **文件**: [Nature 版](deepseek/DeepSeek-R1_Nature_2025.pdf) · [86 页完整版](deepseek/DeepSeek-R1_Incentivizing_Reasoning_Capability_2025.pdf)
- **来源**: [arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)、[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-R1)、[Open-R1 复现项目](https://github.com/huggingface/open-r1)
- **一句话**: 确立「强基座 + 可验证规则奖励 + 大规模 RLVR」的推理后训练范式，并在附录完整披露了 Colocated RL Infrastructure 的显存接力与数据装箱设计。

## 6. QLoRA: Efficient Finetuning of Quantized LLMs (2023)

- **状态**: 已备逐句笔记，按需查用
- **文件**: [QLoRA_Efficient_Finetuning_of_Quantized_LLMs_2023.pdf](efficient-training/QLoRA_Efficient_Finetuning_of_Quantized_LLMs_2023.pdf)
- **配套笔记**: [qlora_2023_sentence_by_sentence.md](notes/qlora_2023_sentence_by_sentence.md)
- **来源**: [arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314)、[GitHub](https://github.com/artidoro/qlora)
- **建议读法**: 重点抓 NF4 信息论最优分桶、double quantization 与 paged optimizers 三项机制，对照 `phase3-training/01_lora.py` 和 `02_quantization.py`。
- **一句话**: 把 4-bit 量化与 LoRA 结合的源头级工程创新，改写单卡微调大模型的显存门槛。

## 7. Direct Preference Optimization: Your Language Model is Secretly a Reward Model (2023)

- **状态**: 定点读 §3–4
- **文件**: [Direct_Preference_Optimization_2023.pdf](efficient-training/Direct_Preference_Optimization_2023.pdf)
- **来源**: [arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)、[Hugging Face TRL DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer)
- **建议读法**: 聚焦 §3–4 推导链（闭式解 → 隐式奖励 → 配分函数抵消），对照 `phase3-training/03_rlhf.py` 与 [推理后训练四篇论文对读](../phase4-deepseek-reasoning/rl-reasoning-reading-guide.md)。
- **一句话**: 把 RLHF 简化为离线偏好分类损失的范式级工作，工程上绕开了奖励模型与在线 PPO 的复杂性。

## 配套训练 / 视频材料

- **DeepSeek-R1 复现练习**: [Hugging Face Open-R1](https://github.com/huggingface/open-r1)；适合看数据生成、SFT、GRPO/RL 的开源复现路线。
- **后训练总览视频课**: [Fine-tuning & RL for LLMs: Intro to Post-training](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training/)；把 SFT、偏好优化与 RL 串起来。
- **量化视频课**: [Quantization in Depth](https://www.deeplearning.ai/courses/quantization-in-depth/)；配合 QLoRA 和 `phase3-training/02_quantization.py`。

## 轻量推进顺序

1. **训推架构线**：DeepSeekMoE（动机）→ DeepSeek-V2（MLA 精读）→ DeepSeek-V3（FP8 / DualPipe / MTP 精读）。
2. **后训练线**：DeepSeekMath（GRPO §4.1）+ DeepSeek-R1（已完成）+ DPO（§3–4）。
3. **按需查用**：QLoRA（查 NF4 / 分页优化器机制）。

## 公众号选题规划：DeepSeek 三连看（MoE → V2 → V3）

> 计划把 **DeepSeekMoE + DeepSeek-V2 + DeepSeek-V3** 三篇合在一起，按「遇到什么工程痛点 → 先打什么补丁 → 下一代怎么根治」的三幕演化史，产出一篇硬核公众号长文（与已开的 KV 巧思系列构成双主线）。

### 三幕主线结构
1. **第一幕 · DeepSeekMoE（架构起手）**：传统粗粒度 MoE（如 GShard）专家知识冗余、专业化不足 → **细粒度专家拆分 + 共享专家隔离**。
2. **第二幕 · DeepSeek-V2（规模化踩坑与补丁）**：Attention 侧祭出 **MLA** 砍穿 KV Cache；MoE 放大到 236B 撞上跨卡 All-to-All 通信暴涨与负载不均 → 补上 **Device-Limited Routing**（限制每 token 最多发去 `M` 台设备）+ 三项辅助均衡损失 + Token Dropping。
3. **第三幕 · DeepSeek-V3（拆掉拐杖与系统封神）**：去掉与主任务抢梯度的辅助均衡损失、改用**无辅助损失动态偏置均衡**且不再丢 token；把算法与集群焊死——**DualPipe** 隐藏跨节点通信气泡 + **细粒度 FP8 训练** + **MTP**。

### 省时取材读法
- **DeepSeek-V2（当前在读）**：精读 §2.1 MLA + §2.2 MoE 工程补丁 + 附录 D 消融核账。
- **DeepSeekMoE**：定点读 §2–§3（约 30 分钟），抓细粒度拆分、共享专家的动机图与 GShard 对比消融表。
- **DeepSeek-V3**：精读 §2 架构升级（无辅助损失均衡 / MTP）+ §3 基础设施（DualPipe / 跨节点 All-to-All / FP8 训练）。
