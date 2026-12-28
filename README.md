# LLM Learning — 从零理解大模型

> 面向后端开发者的大模型学习路径，用代码理解原理。

## 我的学习进度

已完成底座：第一阶段前三课、第二阶段全部 6 课（含从零 GPT 与 Scaling Law）、**第三阶段第 1 课 LoRA（一刷 + 2026-09 二刷 6/6 TODO 关课）+ 第 2 课量化（一刷 6/6 TODO + 2026-09 二刷 Part 1–4 & TODO-1~4）+ 第 3 课 RLHF（Part 1–5 精读 + `dpo_loss` TODO）+ 第 4 课推理优化（Part 1–2 KV Cache 精读 + 真实 4060 GPU 附加实验 [`04_gpu_experiments.py`](phase3-training/04_gpu_experiments.py)）**。

2026-12-19 读完 [PagedAttention 论文](papers/kv-cache/PagedAttention_vLLM_Efficient_Memory_Management_2023.pdf)，整理公众号稿件[《现代大模型推理引擎的底座：拆解 vLLM 与 PagedAttention》](phase3-training/paged-attention-wechat/README.md)。结合 7 张论文原图和[连续分配示意图](phase3-training/paged-attention-wechat/fig-03-cn.png)复习显存碎片、分页管理、写时复制和推理吞吐量。另有[微信排版预览](phase3-training/paged-attention-wechat/index.html)和 [Word 版](phase3-training/paged-attention-wechat/PagedAttention.docx)。

2026-12-15 按「宁缺毋滥、聚焦源头级工作与训推系统/核心后训练主线」原则精简论文学习计划：移出 34 篇增量改进、大厂实证报告、历史过渡及偏离主线论文；[小米 MiMiMo 论文](papers/notes/mimimo_looped_lm_2026.md)在精读完 §1–§4.1（整块循环 + 共享路由专家 + 重复数据自正则化）后改为粗读速览 §4.2–§7，全篇正文收官。精选清单见 [papers/README.md](papers/README.md)。

跨层 KV 共享的背景资料已备好，可按需查阅 [YOCO 原文](papers/kv-cache/You_Only_Cache_Once_YOCO_2024.pdf)、[中文教程](papers/notes/yoco_2024.md)和 [NumPy 实验](phase3-training/yoco_numpy_demo.py)。

2026-12-12 整理订阅号文章[《什么是 DeepSeek-R1》](phase4-deepseek-reasoning/r1-wechat/README.md)。从一个编程例子介绍推理模型的工作方式、训练过程、评测结果和蒸馏模型。更多推导和实验细节见 [R1 精读长稿](phase4-deepseek-reasoning/r1-wechat/deep-dive.md)。

最近一次基础复习（2026-12-05）手算了交叉熵和困惑度。下次先用新例子复查 logits 与标签的形状，再接 LoRA。详细记录见 [learning-progress.md](learning-progress.md)。

## 项目结构

```
llm-learning/
├── phase0-math/                     # 第 0 阶段：矩阵运算补强（按需复习）
│   ├── 01_vectors_and_axes.py            # 向量、形状、axis、广播
│   ├── 02_matmul_and_shapes.py           # 矩阵乘法、@ / einsum、batched matmul
│   ├── 03_reshape_transpose_split.py     # reshape / transpose / split / 多头切分
│   ├── 04_matrix_calculus.py             # 线性层求导、softmax 雅可比、数值梯度校验
│   ├── 0X_*_self_write.py                # 每课配套自写练习
│   ├── reset_exercises_0X.py             # 每课配套重置脚本
│   └── README.md
│
├── phase1-foundations/              # 第一阶段：深度学习基础
│   ├── 01_numpy_basics.py               # 张量运算、矩阵乘法、Softmax
│   ├── 01_numpy_basics_self_write.py     # ↳ 自写练习（8 个 TODO）
│   ├── 02_gradient_descent.py            # 损失函数、梯度、参数更新
│   ├── 02_gradient_descent_self_write.py # ↳ 自写练习（6 个 TODO）
│   ├── 03_neural_network.py              # 前向/反向传播、激活函数
│   ├── 03_neural_network_self_write.py   # ↳ 自写练习（7 个 TODO）
│   ├── 04_optimizers.py                  # SGD/Momentum/RMSprop/Adam/AdamW、内存代价、Adafactor
│   ├── 04_optimizers_self_write.py       # ↳ 自写练习（6 个 TODO）
│   ├── reset_exercises_01.py             # 重置第 1 课练习
│   ├── reset_exercises_02.py             # 重置第 2 课练习
│   ├── reset_exercises_03.py             # 重置第 3 课练习
│   ├── reset_exercises_04.py             # 重置第 4 课练习
│   └── README.md                         # 第一阶段详细指南
│
├── phase2-transformer/              # 第二阶段：Transformer 架构
│   ├── 01_word_embeddings.py             # 词嵌入、位置编码
│   ├── 01_word_embeddings_self_write.py  # ↳ 自写练习（第 1 课）
│   ├── 02_self_attention.py              # Q/K/V、注意力分数、掩码
│   ├── 02_self_attention_self_write.py   # ↳ 自写练习（第 2 课，8 个 TODO）
│   ├── 03_multi_head_attention.py        # 多头注意力、残差连接、LayerNorm
│   ├── 03_multi_head_attention_self_write.py # ↳ 自写练习（第 3 课，9 个 TODO）
│   ├── 04_transformer_block.py           # 完整 Transformer Block
│   ├── 04_transformer_block_self_write.py # ↳ 自写练习（第 4 课，9 个 TODO）
│   ├── 05_gpt_from_scratch.py            # 从零搭建 GPT，文本生成
│   ├── 05_gpt_from_scratch_self_write.py # ↳ 自写练习（第 5 课，12 个 TODO，PyTorch）
│   ├── 06_scaling_laws.py                # Scaling Law、C≈6ND、Chinchilla compute-optimal
│   ├── reset_exercises_0X.py             # 每课配套重置脚本（01–05，二刷用）
│   └── README.md
│
├── phase3-training/                 # 第三阶段：训练与微调（训练流程已并入 PyTorch 专项）
│   ├── 01_lora.py                        # LoRA 低秩微调
│   ├── 01_lora_self_write.py             # ↳ 自写练习（6 个 TODO，✅ 已完成）
│   ├── 02_quantization.py                # 模型量化 (INT8/INT4)
│   ├── 03_rlhf.py                        # RLHF / DPO 人类偏好对齐
│   ├── 04_inference_optimization.py      # KV Cache、采样策略、投机解码
│   ├── 04_gpu_experiments.py             # 真实 GPU(4060) 推理基准与显存峰值实验
│   ├── kv_cache_numpy_demo.py            # 纯 NumPy 最小 KV Cache 对照演示
│   ├── yoco_numpy_demo.py                # YOCO 跨层共享 KV 与首个 token 的预测
│   └── README.md
│
├── phase4-deepseek-reasoning/        # 第四阶段：DeepSeek 与推理优化
│   ├── README.md                         # DeepSeek、MLA/MoE、推理服务、GRPO/R1、测试时计算
│   ├── benchmark_questions.md            # 本地推理优化与 reasoning budget 固定题库
│   └── video_courses.md                  # 第四阶段视频课程材料清单
│
├── phase5-agent-architecture/        # 第五阶段：Agent 架构与 Agent 基础设施
│   ├── README.md                         # 10 课：Agent Loop/Tool/规划/记忆/RAG/Runtime/沙箱/并发缓存/观测/Multi-Agent
│   ├── 01_minimal_agent_loop.py          # 最小 agent loop（observe→think→act + 终止条件）
│   ├── 02_tool_calling.py                # tool 注册表、dispatcher、参数校验、错误回灌
│   └── 03_agent_runtime.py               # run/step、checkpoint/resume、trace 与成本报告
│
├── papers/                          # 论文库（2026-12-15 已按「宁缺毋滥」原则精简学习计划）
│   ├── core-transformers/                # Transformer / GPT / BERT / InstructGPT 主线经典
│   ├── kv-cache/                         # KV Cache 推理优化（MQA/GQA/YOCO/PagedAttention/FlashAttention）
│   ├── distributed-training/             # 分布式训练与显存切分（ZeRO / FSDP）
│   ├── performance-engineering/           # 性能估算、测量、访存与热点优化方法（Performance Hints）
│   ├── scaling-laws/                     # 规模定律与大 Batch 训练论文（Kaplan / Chinchilla / Large-Batch）
│   ├── deepseek/                         # DeepSeek MoE / V2(MLA) / V3(DualPipe/FP8/MTP) / Math(GRPO) / R1
│   ├── efficient-training/               # PPO / DPO / QLoRA / Yue RLVR 核心后训练与微调论文
│   ├── frontier-ai-2024-2025.md          # DeepSeek 与核心后训练 / 微调精选清单（7 篇）
│   ├── notes/                            # 论文精读笔记
│   └── README.md                         # 精选论文学习计划（已移出的历史 PDF 目录保留作冷归档）
│
├── karpathy-best-resources.md       # Karpathy 精选文章/视频与学习路径
├── github-copilot-claude-code.md    # GitHub Copilot + Claude Code 配置指南
├── llm-interview-questions.md       # 大模型面试题整理（含精修参考答案）
├── harness-engineering-li-hongyi.md # 李宏毅《Harness Engineering》视频总结
├── learning-progress.md             # 个人学习进度记录
│
├── attention_paper_prerequisites.md # 读论文的前置知识清单
├── requirements.txt
└── README.md                        # ← 你正在看的文件
```

## 学习路线

```
第 0 阶段 (4课, 按需)        第一阶段 (4课)            第二阶段 (6课)             第三阶段 (5课)             第四阶段 (8课)
矩阵运算补强            →  NumPy/梯度/网络/优化器  →  Attention/Transformer/GPT/Scaling Law  →  LoRA/量化/RLHF/推理优化  →  DeepSeek/推理优化
   形状与反向                  基础数学                   核心架构                                    工业实践
   🚧 第 1 课进行中            ✅ 已完成三课，新增第4课优化器  ✅ 6 课全部完成（GPT/Scaling Law）        ✅ LoRA/量化 self_write 🚧 RLHF/推理课    后续进阶

                                          ┈┈┈→  第五阶段 (10课)：Agent 架构与 Agent 基础设施
                                                 Agent Loop/Tool/规划/记忆/RAG + Runtime/沙箱/并发缓存/观测/Multi-Agent
                                                 应用范式 + Agent infra 均衡 · 课程已搭好待学
```

> **phase0-math 不是必经环节**：当你在 phase1/phase2 遇到形状或求导卡壳时回来跑对应那节即可。

## 快速开始

```bash
# 1. 克隆项目
git clone https://github.com/boblee0717/llm-learning.git
cd llm-learning

# 2. 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装依赖
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

# 4. 从第一课开始
python3 phase1-foundations/01_numpy_basics.py
```

## 每课的学习方式

每课包含 **主课文件** 和 **自写练习** 两部分（第一阶段已全部配备，第二阶段已开始配备）：

| 步骤 | 做什么 | 目的 |
|------|--------|------|
| 1 | 运行主课脚本，看输出 | 建立整体印象 |
| 2 | 逐段阅读代码，理解原理 | 搞懂"为什么" |
| 3 | 打开自写练习，按 TODO 从前往后填 | 亲手实现加深理解 |
| 4 | 每完成一个 TODO 就运行一次 | 利用校验系统即时纠错 |
| 5 | 全部通过后做 5 分钟复盘 | 写下"本课 3 个关键结论" |

### 练习重置

做完想再练一遍？每课都有重置脚本：

```bash
python3 phase1-foundations/reset_exercises_01.py   # 重置第 1 课
python3 phase1-foundations/reset_exercises_02.py   # 重置第 2 课
python3 phase1-foundations/reset_exercises_03.py   # 重置第 3 课
```

## 课程总览

### 第 0 阶段：矩阵运算补强（按需复习，4 课）

| 课程 | 主课文件 | 自写练习 | 核心内容 |
|------|----------|----------|----------|
| 第 1 课 | `01_vectors_and_axes.py` | `01_vectors_and_axes_self_write.py` | 向量、形状、`axis` / `keepdims`、广播规则 |
| 第 2 课 | `02_matmul_and_shapes.py` | `02_matmul_and_shapes_self_write.py` | 矩阵乘法两种解读、`@` / `einsum`、batched matmul |
| 第 3 课 | `03_reshape_transpose_split.py` | `03_reshape_transpose_split_self_write.py` | reshape / transpose / split、多头注意力切分 |
| 第 4 课 | `04_matrix_calculus.py` | `04_matrix_calculus_self_write.py` | 线性层反向传播、softmax 雅可比、数值梯度校验 |

> 详见 [phase0-math/README.md](phase0-math/README.md)

### 第一阶段：深度学习基础（已完成搭建）

| 课程 | 主课文件 | 自写练习 | 核心内容 |
|------|----------|----------|----------|
| 第 1 课 | `01_numpy_basics.py` | `01_numpy_basics_self_write.py` | 张量运算、矩阵乘法、Softmax、广播 |
| 第 2 课 | `02_gradient_descent.py` | `02_gradient_descent_self_write.py` | MSE 损失、梯度计算、参数更新、学习率实验 |
| 第 3 课 | `03_neural_network.py` | `03_neural_network_self_write.py` | ReLU/Sigmoid、前向传播、反向传播、XOR 分类 |
| 第 4 课 | `04_optimizers.py` | `04_optimizers_self_write.py` | SGD/Momentum/RMSprop/Adam/AdamW、优化器内存代价、Adafactor |

> 详见 [phase1-foundations/README.md](phase1-foundations/README.md)

### 第二阶段：Transformer 架构（6 课全部完成）

| 课程 | 主课文件 | 自写练习 | 核心内容 |
|------|----------|----------|----------|
| 第 1 课 | `01_word_embeddings.py` | `01_word_embeddings_self_write.py` | 词嵌入、位置编码 |
| 第 2 课 | `02_self_attention.py` | `02_self_attention_self_write.py` | Q/K/V、注意力分数、因果掩码 |
| 第 3 课 | `03_multi_head_attention.py` | `03_multi_head_attention_self_write.py` | 多头注意力、残差连接、LayerNorm |
| 第 4 课 | `04_transformer_block.py` | `04_transformer_block_self_write.py` | 完整 Transformer Block、FFN |
| 第 5 课 | `05_gpt_from_scratch.py` | `05_gpt_from_scratch_self_write.py` | 完整 GPT 模型、文本生成（12 个 TODO，PyTorch） |
| 第 6 课 | `06_scaling_laws.py` | — | Scaling Law、`C≈6ND`、Chinchilla compute-optimal、Chinchilla 之后 |

> 详见 [phase2-transformer/README.md](phase2-transformer/README.md)

### 第三阶段：训练与微调

> 原「训练流程」课已删除（并入 `pytorch-essentials/` 第 4/5/6/8 课），其余课已重命名为 01-04。

| 课程 | 文件 | 核心内容 |
|------|------|----------|
| 第 1 课 | `01_lora.py` | LoRA 低秩微调（二刷已关课：self_write 6/6 重填） |
| 第 2 课 | `02_quantization.py` | 模型量化（二刷进行中：Part 1–4 已读，self_write 4/6 重填） |
| 第 3 课 | `03_rlhf.py` | RLHF / DPO 人类偏好对齐 |
| 第 4 课 | `04_inference_optimization.py` | KV Cache、采样策略、投机解码（🚧 Part 1–2 已精读，PagedAttention 论文已读完） |
| 第 5 课（待补） | 分布式训练专题 | DP/TP/PP、ZeRO、FSDP |

> 详见 [phase3-training/README.md](phase3-training/README.md)

### 第四阶段：DeepSeek 与推理优化

| 课程 | 主题 | 核心内容 |
|------|------|----------|
| 第 1 课 | DeepSeek 总览 | MoE、MLA、GRPO、MTP、蒸馏的整体地图 |
| 第 2 课 | MoE 与激活参数 | routed experts、shared experts、负载均衡、active params |
| 第 3 课 | MLA 与 KV Cache 压缩 | MHA/GQA/MLA 对比、长上下文 KV Cache 估算 |
| 第 4 课 | Attention Kernel 与长上下文 | FlashAttention、稀疏注意力、DeepSeek-V4 DSA |
| 第 5 课 | Serving Runtime | vLLM、SGLang、TensorRT-LLM、PagedAttention、continuous batching |
| 第 6 课 | 解码加速 | Speculative Decoding、draft model、DeepSeek-V3 MTP |
| 第 7 课 | 推理能力后训练 | DeepSeekMath、GRPO、R1-Zero、cold start、RL reasoning（[什么是 DeepSeek-R1](phase4-deepseek-reasoning/r1-wechat/README.md) · [论文精读](phase4-deepseek-reasoning/r1-wechat/deep-dive.md)） |
| 第 8 课 | 蒸馏与测试时计算 | reasoning distillation、self-consistency、budgeted thinking、评测 |

> 详见 [phase4-deepseek-reasoning/README.md](phase4-deepseek-reasoning/README.md)

### 第五阶段：Agent 架构与 Agent 基础设施（课程已搭建，待学习）

应用范式与基础设施均衡，配套零依赖可运行脚本（`FakeLLM` 跑通骨架，无需 GPU/网络/API key）。

| 课程 | 主题 | 核心内容 | 配套代码 |
|------|------|----------|----------|
| 第 1 课 | Agent 总览与 Agent Loop | ReAct、agent loop、终止条件 | `01_minimal_agent_loop.py` |
| 第 2 课 | Tool Use / Function Calling | tool schema、parse/dispatch、错误回灌 | `02_tool_calling.py` |
| 第 3 课 | 规划与反思 | Plan-and-Execute、Reflexion、self-critique | — |
| 第 4 课 | 记忆系统 | short/long-term memory、向量检索、压缩 | — |
| 第 5 课 | RAG 与上下文工程 | chunking、retrieval、context assembly、context rot | — |
| 第 6 课 | Agent Runtime 与状态管理 | run/step、checkpoint/resume、durable execution | `03_agent_runtime.py` |
| 第 7 课 | 工具沙箱与安全 | sandbox、权限边界、超时、prompt injection、人审 | — |
| 第 8 课 | 并发、调度与上下文复用 | continuous batching、prefix/KV cache 复用、限流 | — |
| 第 9 课 | 可观测性、评测与成本 | tracing、span、token/latency/cost、agent eval | — |
| 第 10 课 | Multi-Agent 编排与框架对比 | orchestrator-worker、handoff、LangGraph/AutoGen 等 | — |

> 详见 [phase5-agent-architecture/README.md](phase5-agent-architecture/README.md)

### 核心论文（宁缺毋滥精选）

只保留**源头级 / 改格局**或强绑定**训推系统、推理优化、KV Cache、并行调度、核心后训练**主线的论文：

| 论文 | 年份 | 一句话概括 |
|------|------|-----------|
| Attention Is All You Need | 2017 | Transformer 开山之作，现代大模型架构总源头 |
| GPT-1 / BERT / GPT-2 / GPT-3 | 2018–2020 | 预训练迁移、双向编码器、Decoder-only 语言模型与 In-context Learning 源头经典 |
| Scaling Laws for Neural Language Models | 2020 | 揭示 loss 随 $N$/$D$/$C$ 呈幂律下降的规律 |
| Chinchilla（Training Compute-Optimal LLMs） | 2022 | 修正 Kaplan：$N$ 和 $D$ 按约 1:20 同步扩展，重塑预训练算力配比 |
| An Empirical Model of Large-Batch Training | 2018 | critical batch size 与 gradient noise scale 源头，数据并行扩 batch 的理论上限 |
| FlashAttention | 2022 | IO-aware tiling + online softmax，不落地注意力矩阵，改写 GPU 训推性能格局 |
| [PagedAttention（vLLM）](phase3-training/paged-attention-wechat/README.md) | 2023 | 按需分块管理 KV Cache，减少预留和碎片，支持共享前缀（已读完，已整理公众号稿件） |
| MQA / GQA | 2019 / 2023 | 架构级 KV Cache 压缩鼻祖与现代开源大模型默认分组 KV 方案 |
| [You Only Cache Once（YOCO）](papers/notes/yoco_2024.md) | 2024 | 跨层 KV 共享源头（已备中文教程与[NumPy 实验](phase3-training/yoco_numpy_demo.py)，按需速览） |
| Performance Hints（Jeff Dean & Sanjay Ghemawat） | 2023/2025 | 先估算再 profile 的顶级性能工程方法论，直指访存局部性与批量摊薄 |
| ZeRO（Rajbhandari et al.） | 2020 | 将优化器状态/梯度/参数沿 $N$ 卡切成 $1/N$，分布式训练显存切分与 FSDP 鼻祖 |
| DeepSeekMoE / V2 / V3 | 2024 | 细粒度+共享专家、MLA 潜变量 KV 压缩、FP8 训练、DualPipe 与 MTP 训推系统标杆（🚧 V2 精读中：已通 §2.1.1–§2.1.2 与矩阵吸收 ①，待续吸收 ② 与 §2.1.3 解耦 RoPE） |
| InstructGPT / PPO / DPO | 2017–2023 | 核心后训练对齐三件套：策略比率裁剪、三段式 RLHF 落地与离线偏好解析简化 |
| DeepSeekMath（GRPO） / DeepSeek-R1 | 2024–2025 | 无 Critic 组内相对优势（GRPO）与可验证规则奖励 RLVR 范式（R1 ✅ 已精读收官） |
| Yue et al.（RLVR 推理边界） | 2025 | 大预算 `pass@k` 反方对照：检验 RLVR 究竟是学会新能力还是放大已有路径 |
| QLoRA | 2023 | NF4 + 双重量化 + 分页优化器，改写单卡微调显存上限（已备逐句笔记，按需查阅） |

> 详见 [papers/README.md](papers/README.md) 和 [papers/frontier-ai-2024-2025.md](papers/frontier-ai-2024-2025.md)

### 推荐外部资源

如果你希望配合本项目学习一条高质量主线，建议从 Karpathy 的内容开始：

- [karpathy-best-resources.md](karpathy-best-resources.md)（项目内整理：优先级、推荐理由、建议顺序）
- [github-copilot-claude-code.md](github-copilot-claude-code.md)（用 Copilot 订阅跑 Claude Code 的配置步骤）
- [harness-engineering-li-hongyi.md](harness-engineering-li-hongyi.md)（李宏毅 2026 Spring《Harness Engineering：有时候语言模型不是不够聪明，只是没有人类好好引导》视频精华笔记，含 Gemma 小实验、agents.md 地图论、Ralph Loop、Lifelong Agent 等案例）

## 面试复习

- [llm-interview-questions.md](llm-interview-questions.md)：大模型面试题整理（含精修参考答案），覆盖**应用开发一/二面、LLM 基础面、进阶面、微调与领域训练面**共 5 大板块 80+ 题，配有显存估算、解码策略速查表和「一页纸」速记。

## 依赖

- Python 3.8+
- NumPy + Matplotlib（第一阶段）
- PyTorch + tiktoken（第二、三阶段）

## 学完后你将理解

- 为什么大模型训练需要大量 GPU（本质是大规模矩阵运算）
- 梯度下降、前向传播、反向传播到底在做什么
- Transformer 为什么能取代 RNN/LSTM
- GPT 和 BERT 的本质区别（Decoder vs Encoder）
- LoRA、量化、RLHF 等工业实践背后的原理
- 从 GPT 到 ChatGPT 经历了哪些关键步骤
- DeepSeek 系列中的 MoE、MLA、GRPO、R1 推理后训练和现代推理服务优化
