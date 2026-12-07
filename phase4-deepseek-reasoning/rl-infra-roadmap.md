# DeepSeek-R1 与 RL 训推系统延伸路线（从 `llm-systems-lab` 迁入）

> **来源与去重说明（2026-12-07 迁移）**：本路线原登记于 `llm-systems-lab/course/extras/r1-rl-infra/`（原额外专题 15–22）。为让 `llm-systems-lab` 专注纯推理框架，整组 R1 与 RL 相关内容已统一归口至本目录。
>
> - **R1 训练管线、GRPO 组内优势、长度偏置与 Dr.GRPO**（原 15–16）已由本目录现成教程完整覆盖，请直接阅读：
>   - 实战教程：[推理后训练实战课：R1、GRPO、RLVR 评测与 DPO](rl-reasoning-tutorial.md)
>   - 四篇论文对读：[推理后训练：四篇论文对读](rl-reasoning-reading-guide.md)
> - 本文档保留剩余的 **6 篇 RL 训推系统工程延伸专题（按一次 RL Step 的系统瓶颈链拆解）** 与 **RL 训练健康度仪表盘骨架**，供学完上面原理篇后按需展开。

---

## 一、RL 训推系统瓶颈链（6 篇延伸专题，待按需展开）

> Rollout 长尾屏障（S1）→ 重要性比率：数据变旧与训推不一致（S2）→ MoE 路由翻转与 Routing Replay（S3）→ Colocated 显存时间线与权重同步（S4）→ Verifier 沙箱高并发隔离调度（S5）→ 长思维链在线服务与 Test-Time Scaling（S6）

| 编号 | 主题 | 单篇唯一核心未知数 | Go / 分布式类比 | 本地零依赖玩具实验设计 | 参考实现与证据边界 |
|---|---|---|---|---|---|
| **S1**（原 17） | **Rollout 长尾与同步屏障** | 同步 RL Step 的 Straggler 气泡、Partial Rollout、Abort 偏差与 1-to-$G$ 前缀共享 | `errgroup.Wait()` 等最慢 goroutine / BSP 同步屏障 | 纯 Python（固定种子）：对数正态生成 512 条长度（上限 32K），对照**静态同步** vs **Partial Rollout 截断续跑** vs **超采样 1.25x 后 Abort** 的 GPU 利用率、前缀复用节省与长样本缺失偏差 | Partial Rollout 来自 Kimi k1.5，可中断/Staleness 来自 AReaL，异步实现见 slime/veRL |
| **S2**（原 18） | **重要性比率：数据变旧与训推不一致** | 比率 $\pi_{\text{train}} / \pi_{\text{rollout}}$ 把 Staleness 与精度/内核漂移统一起来（Clip-Higher、TIS） | 读到旧版本缓存；Clip 与 TIS 是对过旧读的截断 | 纯 Python：`struct` 做 fp32→bf16 截断算 logprob 漂移；打印 **Clip-Higher 反直觉表**；对比 TIS 截断前后梯度方差；进阶可在 4060 实测 vLLM vs HF 跨 batch 差异 | PPO Clip 公开算法；Clip-Higher（DAPO）、TIS、LM head FP32（MiniMax-M1）为第三方公开方案 |
| **S3**（原 19） | **MoE 路由翻转与 Routing Replay** | 离散 Top-K 把连续微小误差放大为换专家跳变与 `expert_id` 回传重放 | 一致性哈希节点边界：微小偏移直接落到另一台机器 | 纯 Python：8 专家 Top-2 玩具模型叠加 bf16 噪声或小步更新 $\delta$，统计翻转率与输出误差放大倍数，强制 replay 推理侧 `expert_id` 观察误差回落，并估算回传通信账单 | GSPO（Qwen）与 R3 为公开论文；DeepSeek-V3.2 Keep Routing/Mask 需回读原文核实 |
| **S4**（原 20） | **Colocated 权重同步：显存时间线与 Resharding** | 同一份权重在训练布局（FSDP）与推理布局（TP/EP）间切换显存峰值、`sleep mode` 与 `gloo` 重分片 | 同一批机器滚动切角色 + 范围分片重排为哈希分片 | 纯 Python 算 7B 放 8 卡共存 vs `sleep mode` 切换显存峰值；Mac `torch.distributed(gloo)` 2–4 进程做扁平分片 all-gather 再切片成列并行，估算落盘加载 vs 内存直传耗时 | veRL（HybridFlow/3D-HybridEngine）、vLLM sleep/wake_up、OpenRLHF NCCL broadcast、slime、checkpoint-engine 均为开源实现 |
| **S5**（原 21） | **Verifier 沙箱的高并发隔离调度（Go 实现）** | 关键路径上不可信代码执行服务的隔离与超时调度（超时策略如何改写优势函数） | Go worker pool / semaphore / `context.WithTimeout` + 隔离栈（rlimit / cgroups v2 / seccomp / nsjail / gVisor / Firecracker） | Go 零依赖：512 条 rollout × 10 单测（对数正态 + 1% 死循环），对比**不设超时 / 超时记 0 / 超时丢弃**的 p50/p99 耗时与组内优势扭曲度；进阶加 hedged request 与题目配额 | R1 论文公开代码奖励由编译器与单测判定；SandboxFusion 为开源实现；Mac 仅演示进程级超时与资源限制 |
| **S6**（原 22） | **长思维链在线服务与 Test-Time Scaling** | 重尾输出下的在线 KV 峰值（MLA vs GQA）、PD 配比翻转与 Thinking Budget 控制 | 长尾慢请求与短请求混部时的内存抢占治理 | 纯 Python：核对 config 理论对比 V3 MLA vs 70B GQA 在 32K 下的单请求 KV 体积；模拟短对话 + 长思考混部抢占与 Thinking Budget 截断 | 结合 DeepSeek Open Infra 公开架构与模型 config 核对 |

---

## 二、贯穿全系列的累积产物：「RL 训练健康度仪表盘」骨架

每学完对应原理或系统专题，回填下表对应行（指标公式、正常区间/异常曲线形态与第一排查动作），即可形成一份完整的 RL 训练排障清单：

| 来源模块 | 监控指标 | 反映什么系统/算法问题 | 异常形态与第一排查动作（随课回填） |
|---|---|---|---|
| [RL 实战课](rl-reasoning-tutorial.md) | 组奖励均值与标准差（`group_reward_mean / std`）、零优势组占比、有效梯度 Token 占比 | 基线有效性、难度匹配度、Rollout 算力利用率与长度偏置 | *待结合实战课回填* |
| S1 | Rollout GPU 利用率、样本陈旧度分布（`staleness`） | 长尾 Straggler 气泡与异步策略滞后程度 | *待完成 S1 后回填* |
| S2 | `clip_fraction`、训推 `logprob` KL、重要性比率 p99 | 熵塌缩与隐性 off-policy 数值漂移 | *待完成 S2 后回填* |
| S3 | MoE 路由翻转率（`router_flip_rate`） | 离散 Top-K 引发的训推专家分叉程度 | *待完成 S3 后回填* |
| S4 | 权重同步耗时、模式切换显存峰值 | Colocated 切换开销与 OOM 风险边界 | *待完成 S4 后回填* |
| S5 | Verifier 沙箱 p99 延迟、超时率 | 关键路径阻塞与超时策略导致的优势偏移 | *待完成 S5 后回填* |
| S6 | 在线长尾 KV 峰值、TTFAT（首有效答案延迟） | 长思维链在线服务容量边界与体验瓶颈 | *待完成 S6 后回填* |
