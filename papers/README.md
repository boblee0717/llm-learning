# 必读论文

> **选文与精读原则（宁缺毋滥）**：论文太多读不完，**只有源头级 / 改格局、或与当前主线（训推系统、推理优化、KV Cache、并行调度、核心后训练）强绑定的论文才值得留在学习计划里**。开读新论文前先做 2 分钟质量筛查——直白判断「真创新是什么、是不是旧瓶装新酒」；一般的增量改进、大厂大参数实证报告或偏离主线的论文直接 5 分钟看核心结论即可，不入学习计划，不花多晚逐句啃。
>
> **2026-12-15 清单瘦身说明**：已将不符合上述标准的 34 篇论文/文章移出学习计划（包括小米 MiMiMo、Llama 3、Qwen2.5、DeepSeek-Coder、14 篇早期 RLHF 前传/指令微调/对齐伦理案例、7 篇过时或非主线 Attention/ViT 延伸、以及 9 篇 RAG/Agent/Harness/物理哲学延伸）。本地历史 PDF 暂保留作冷归档、不再计为待读任务。

## 精选入口

- [frontier-ai-2024-2025.md](frontier-ai-2024-2025.md)：DeepSeek 架构/后训练与 QLoRA / DPO 精选清单（7 篇）
- [推理后训练四篇论文对读](../phase4-deepseek-reasoning/rl-reasoning-reading-guide.md)：DeepSeek-R1、DeepSeekMath、Yue RLVR 与 DPO 对读指南

---

## 一、架构与 Scaling 底座（源头经典，配合第二阶段）

### 1. Attention Is All You Need (2017)
- **文件**: [Attention_Is_All_You_Need_2017.pdf](core-transformers/Attention_Is_All_You_Need_2017.pdf)
- **配套笔记**: [3.1–3.2.2](notes/attention_is_all_you_need_reading_3.1_3.2.2.md) · [3.3](notes/attention_is_all_you_need_reading_3.3.md) · [3.4–3.5](notes/attention_is_all_you_need_reading_3.4_3.5.md) · [QKV 精读](notes/notes_attention_qkv.md)
- **作者**: Vaswani et al. (Google)
- **重点章节**: Section 3 (Model Architecture), Figure 1, Figure 2
- **一句话**: 提出 Transformer 架构，用纯注意力机制取代 RNN，现代大模型的总源头。

### 2. GPT-1 (2018) / BERT (2018) / GPT-2 (2019) / GPT-3 (2020)
- **GPT-1**: [GPT1_2018_improving_language_understanding.pdf](core-transformers/GPT1_2018_improving_language_understanding.pdf) — 生成式预训练 + 判别式微调，Decoder 迁移学习起点
- **BERT**: [BERT_2018.pdf](core-transformers/BERT_2018.pdf) · [笔记](notes/bert_reading_model_architecture.md) — 双向 Transformer Encoder，开创预训练 + 微调范式
- **GPT-2**: [GPT2_Language_Models_are_Unsupervised_Multitask_Learners_2019.pdf](core-transformers/GPT2_Language_Models_are_Unsupervised_Multitask_Learners_2019.pdf) · [笔记](notes/notes_gpt2_input_and_model.md) — 纯 Decoder 语言模型，证明无监督多任务预训练的威力
- **GPT-3**: [GPT3_Language_Models_are_Few_Shot_Learners_2020.pdf](core-transformers/GPT3_Language_Models_are_Few_Shot_Learners_2020.pdf) · [2.1 笔记](notes/gpt3_reading_2.1_model_and_architectures.md) — 175B 参数，确立 In-context Learning 与大模型规模范式

### 3. Scaling Laws 与大 Batch 训练（配第二阶段第 6 课）
- **Scaling Laws for Neural Language Models** (Kaplan et al., 2020)
  - **文件**: [Scaling_Laws_for_Neural_Language_Models_2020.pdf](scaling-laws/Scaling_Laws_for_Neural_Language_Models_2020.pdf) · [笔记](notes/scaling_laws_kaplan_2020.md)
  - **重点**: Abstract / Introduction / §3.1 三条幂律曲线（Figure 1）
  - **一句话**: 揭示语言模型 loss 随参数量 $N$、数据量 $D$ 与算力 $C$ 呈幂律下降的规律。
- **Training Compute-Optimal Large Language Models** (Chinchilla, Hoffmann et al., 2022)
  - **文件**: [Training_Compute_Optimal_Large_Language_Models_Chinchilla_2022.pdf](scaling-laws/Training_Compute_Optimal_Large_Language_Models_Chinchilla_2022.pdf) · [笔记](notes/chinchilla_compute_optimal_2022.md)
  - **重点**: Abstract / §1 / §3 Table 3 / §4.1 Chinchilla vs Gopher
  - **一句话**: 修正 Kaplan 结论：固定训练算力下 $N$ 与 $D$ 应大致按 1:20 同步扩展，奠定现代预训练配比口径。
- **An Empirical Model of Large-Batch Training** (McCandlish et al., 2018)
  - **文件**: [An_Empirical_Model_of_Large_Batch_Training_2018.pdf](scaling-laws/An_Empirical_Model_of_Large_Batch_Training_2018.pdf) · [笔记](notes/large_batch_training_mccandlish_2018.md)
  - **重点**: `B_crit`（临界 batch size）与 `B_noise`（梯度噪声尺度），理解数据并行扩展的上限。
  - **一句话**: 量化「batch size 扩到多大开始浪费算力」，是大规模分布式数据并行训练的核心理论依据。

---

## 二、推理优化、KV Cache 与性能工程（当前核心主线）

> 可结合第三阶段第 4 课和 [`kv_cache_numpy_demo.py`](../phase3-training/kv_cache_numpy_demo.py) 阅读。

### 4. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)
- **状态**: 待精读（最高优先级）
- **文件**: [FlashAttention_Fast_and_Memory_Efficient_Exact_Attention_2022.pdf](kv-cache/FlashAttention_Fast_and_Memory_Efficient_Exact_Attention_2022.pdf)
- **来源**: [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
- **一句话**: 用 tiling + online softmax 在 SRAM 内完成精确注意力计算，不向 HBM 落地 $O(N^2)$ 注意力矩阵，彻底改写 GPU 训推性能格局。

### 5. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM, Kwon et al., 2023)
- **状态**: 已读完，已整理[公众号文章](../phase3-training/paged-attention-wechat/README.md)和[图文排版预览](../phase3-training/paged-attention-wechat/index.html)
- **文件**: [PagedAttention_vLLM_Efficient_Memory_Management_2023.pdf](kv-cache/PagedAttention_vLLM_Efficient_Memory_Management_2023.pdf)
- **来源**: [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
- **一句话**: 借鉴操作系统的分页机制，按需分配固定大小的 KV 块。不同序列可以共享相同前缀的缓存，每条序列的最后一块仍可能有空位。

### 6. KV Cache 架构压缩：MQA (2019) · GQA (2023) · YOCO (2024)
- **Fast Transformer Decoding: One Write-Head is All You Need** (MQA, Shazeer, 2019)
  - **状态**: 未读（短篇源头）
  - **文件**: [Fast_Transformer_Decoding_MQA_2019.pdf](kv-cache/Fast_Transformer_Decoding_MQA_2019.pdf) · [arxiv.org/abs/1911.02150](https://arxiv.org/abs/1911.02150)
  - **一句话**: 所有 Query 头共享同一份 K/V，是架构级 KV Cache 压缩的鼻祖。
- **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** (Ainslie et al., 2023)
  - **状态**: 未读
  - **文件**: [GQA_Training_Generalized_Multi_Query_Transformer_2023.pdf](kv-cache/GQA_Training_Generalized_Multi_Query_Transformer_2023.pdf) · [arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)
  - **一句话**: MHA 与 MQA 的分组折中，成为现代开源大模型默认 KV Cache 方案。
- **You Only Cache Once: Decoder-Decoder Architectures for Language Models** (YOCO, Sun et al., 2024)
  - **状态**: 已备中文教程与实验（按需速览，不逐句精读）
  - **文件**: [You_Only_Cache_Once_YOCO_2024.pdf](kv-cache/You_Only_Cache_Once_YOCO_2024.pdf) · [中文教程](notes/yoco_2024.md) · [NumPy 实验](../phase3-training/yoco_numpy_demo.py)
  - **一句话**: 跨层 KV 共享的源头架构（Self-Decoder 产一份全局 KV，Cross-Decoder 复用），作为 MQA/GQA/MLA 之外的跨层压缩对照。

### 7. Performance Hints (Jeff Dean & Sanjay Ghemawat, 2023; 2025 更新)
- **状态**: 未读（资料已就位，配合 4060 GPU 性能实测）
- **文件**: [Performance_Hints_Jeff_Dean_Sanjay_Ghemawat_2025.md](performance-engineering/Performance_Hints_Jeff_Dean_Sanjay_Ghemawat_2025.md)
- **建议读法**: 时间盒 60–90 分钟，重点读 Estimation / Measurement、Better memory representation、Avoid unnecessary work、Bulk operations，把访存局部性与批量摊薄映射到 KV Cache、FlashAttention 与 continuous batching。
- **一句话**: 顶级系统性能工程方法论——先估算数量级、再 profile 实测，真正的提速来自少搬数据、少做无效工作与批量化。

---

## 三、分布式训练与并行调度（当前核心主线）

### 8. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (Rajbhandari et al., 2020)
- **状态**: 待精读（概念 + 看图，最高优先级）
- **文件**: [ZeRO_Memory_Optimizations_Toward_Training_Trillion_Parameter_Models_2020.pdf](distributed-training/ZeRO_Memory_Optimizations_Toward_Training_Trillion_Parameter_Models_2020.pdf)
- **来源**: [arxiv.org/abs/1910.02054](https://arxiv.org/abs/1910.02054)
- **建议读法**: 抓住三点——训练显存构成（参数 / 梯度 / 优化器状态 / 激活）、ZeRO-1/2/3 沿 $N$ 卡切分冗余的显存与通信账、以及与 DP/TP/PP 和 PyTorch FSDP 的关系。
- **一句话**: 分布式训练显存切分鼻祖（FSDP 等价原型），彻底解决数据并行下万亿参数模型的显存墙。

---

## 四、DeepSeek 架构与核心后训练（当前核心主线）

### 9. DeepSeek 架构与系统主线（2024–2025）
> 详细阅读顺序与配套笔记见 [frontier-ai-2024-2025.md](frontier-ai-2024-2025.md)。

- **DeepSeekMoE** (2024) — [PDF](deepseek/DeepSeekMoE_Towards_Ultimate_Expert_Specialization_2024.pdf)：细粒度专家拆分 + 共享专家，DeepSeek 稀疏架构积木。
- **DeepSeek-V2** (2024) — [PDF](deepseek/DeepSeek-V2_Strong_Economical_Efficient_MoE_2024.pdf)：**MLA（Multi-head Latent Attention）源头论文**，用低秩潜变量压缩 KV Cache 并融合矩阵吸收推理优化。
- **DeepSeek-V3 Technical Report** (2024) — [PDF](deepseek/DeepSeek-V3_Technical_Report_2024.pdf)：**训推系统封神之作**——MLA + 无辅助损失负载均衡 MoE + 细粒度 FP8 训练 + DualPipe 通信计算重叠 + MTP。
- **DeepSeekMath** (2024) — [PDF](deepseek/DeepSeekMath_Pushing_the_Limits_of_Mathematical_Reasoning_2024.pdf)：**GRPO 算法源头**（定点精读 §4.1 即可，不必通读数据构建细节）。
- **DeepSeek-R1** (2025) — [Nature 版 PDF](deepseek/DeepSeek-R1_Nature_2025.pdf) · [86 页完整版 PDF](deepseek/DeepSeek-R1_Incentivizing_Reasoning_Capability_2025.pdf)（✅ **已精读收官**）：RLVR 推理后训练范式、多阶段流水线、蒸馏边界与 Colocated RL Infrastructure。

### 10. 核心后训练、对齐与高效微调（2017–2025）
> 配合第三阶段 [`03_rlhf.py`](../phase3-training/03_rlhf.py) 与第四阶段 [推理后训练四篇论文对读](../phase4-deepseek-reasoning/rl-reasoning-reading-guide.md)。

- **Proximal Policy Optimization Algorithms** (PPO, Schulman et al., 2017)
  - **状态**: 按需定点查 §3 式 (7)
  - **文件**: [PPO_Proximal_Policy_Optimization_Algorithms_2017.pdf](efficient-training/PPO_Proximal_Policy_Optimization_Algorithms_2017.pdf)
  - **一句话**: RLHF 与 GRPO 的共同策略优化母体，用比率裁剪在更新幅度与训练稳定性间取平衡。
- **InstructGPT** (Ouyang et al., 2022)
  - **状态**: 定点读 Figure 2 + §3
  - **文件**: [InstructGPT_Training_LMs_to_Follow_Instructions_2022.pdf](core-transformers/InstructGPT_Training_LMs_to_Follow_Instructions_2022.pdf)
  - **一句话**: SFT → RM → PPO 三段式 RLHF 落地到通用指令遵循的里程碑。
- **Direct Preference Optimization** (DPO, Rafailov et al., 2023)
  - **状态**: 定点读 §3–4（配 `03_rlhf_self_write.py`）
  - **文件**: [Direct_Preference_Optimization_2023.pdf](efficient-training/Direct_Preference_Optimization_2023.pdf)
  - **一句话**: 将 RLHF 解析闭式解代回偏好模型，省去显式 RM 与在线 RL 采样，简化为分类损失。
- **Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?** (Yue et al., NeurIPS 2025)
  - **状态**: 待读（配 R1 反方/证伪对照）
  - **文件**: [Yue_RL_Reasoning_Beyond_the_Base_Model_NeurIPS_2025.pdf](efficient-training/Yue_RL_Reasoning_Beyond_the_Base_Model_NeurIPS_2025.pdf)
  - **一句话**: 用大采样预算 `pass@k` 检验 RLVR 究竟是「学会新推理能力」还是「把基座已有正确路径的概率抬高」。
- **QLoRA: Efficient Finetuning of Quantized LLMs** (Dettmers et al., 2023)
  - **状态**: 已备逐句笔记（按需查用）
  - **文件**: [QLoRA_Efficient_Finetuning_of_Quantized_LLMs_2023.pdf](efficient-training/QLoRA_Efficient_Finetuning_of_Quantized_LLMs_2023.pdf) · [逐句笔记](notes/qlora_2023_sentence_by_sentence.md)
  - **一句话**: NF4 + Double Quantization + Paged Optimizers，把 4-bit 量化与 LoRA 结合，改写单卡微调显存上限。

---

## 阅读技巧

- **开读前先做 2 分钟筛查** —— 先确认真创新在哪，决定「逐句精读」还是「5 分钟抓结论与关键图」
- **带着系统问题读** —— 优化的是算力、显存容量、HBM 带宽、通信还是后训练样本效率？代价是什么？
- **重点看图、表和核心公式** —— 对照代码或推理/训练框架实现，不逐字翻译非核心实验章节
