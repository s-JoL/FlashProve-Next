# FlashProve-Next

> **后续研究 → [FlashProve-Serve](https://github.com/s-JoL/FlashProve-Serve)** · [中文介绍](https://s-jol.github.io/FlashProve-Serve/zh.html) · [对比签名回复](https://s-jol.github.io/FlashProve-Serve/compare.html#Q06) · [阅读新论文](https://s-jol.github.io/FlashProve-Serve/paper.pdf)
>
> FlashProve-Serve 研究面向大模型 API 的可验证推理基础设施。交付与审计协议和具体模型解耦，客户可以保存签名回复，事后选择要核验的请求，并在本地验证。这里保留的是对执行轨迹做抽样检查的 FlashProve-Next。[Next 论文（arXiv v2）](https://arxiv.org/abs/2611.33741v2) · [原版演示](https://s-jol.github.io/FlashProve-Next/#verify)

> **Independent personal research project by Liang Song; not affiliated with or endorsed by
> Anthropic. FlashProve is © Anthropic PBC.**
> 本项目是宋亮（Liang Song）的独立个人研究，与 Anthropic 无隶属关系，也未获其背书。FlashProve 版权归 Anthropic PBC 所有。

Version 2.0.0 · 研究性系统 · 作者：宋亮（Liang Song） ·
[![License](https://img.shields.io/badge/License-Apache_2.0-slategray)](LICENSE)
[![Lean 4](https://img.shields.io/badge/Lean_4.29.1-37_模块_·_998_条审计声明-2563eb)](lean/STATEMENTS.html)
· [English](README.md) · 简体中文

## 它做什么

面向生产级大模型 API 的可验证推理：线上 vLLM 继续运行原生浮点与块量化权重（`bf16`、`fp8`、`mxfp4`），不改推理内核，客户端无需权重即可在普通 CPU 或浏览器里独立验证。

- **承诺（Commit）**：每次发布模型时，服务商把检查点全部张量哈希进一棵加盐 Merkle 树，公布 32 字节的 `model_id`。承诺静态可复用，不随请求次数耗尽。
- **出证（Prove）**：在 `post_commit` 主模式下，每条回复附带 595 字节回执（`C_pre`）。客户端随后发回随机挑战，后台 GPU 对抽中的计算单元产出定长 `8 MiB` 的 `FPN2` 证明。
- **验证（Verify）**：零权重、零显卡。下表三份统一电路证明实测 Rust **359–366 ms**、WebAssembly（`wasmtime`）**527–597 ms**（已入库收据中全部 24 份诚实证明汇总为 Rust **283–391 ms**、WASM **485–631 ms**）。仓库里附带一份真实的 `Qwen3-4B` 证明，可以[在笔记本上直接验证](#在你本机试一下无需-gpu无需权重)；浏览器里也能离线运行 WebAssembly 验证器，验证内置的 8 MiB 演示证明（[打开浏览器验证页](docs/index.html)；`node core/wasm/test_demo_bundle.mjs` 实测稳态约 `10 ms`、首次约 `33 ms`）。

**两个模型族的三个检查点（`Qwen3` 稠密 BF16、`Qwen3` FP8 MoE、`gpt-oss` MXFP4 MoE）共用已发布的统一电路根（`circuit_root = 9baa4dc2…`）。** 统一三模型基准使用本仓库自带的 Python 证明器（收据逐模型记录 `prover_engine = "python"`；[收据](benchmarks/prover/results/c3_python_honest_3fam_rtx6000d.json)），单张 RTX 6000D，开发档抽查预算 **`8 + 8 + 8`**（注意力 / FFN-MoE / 输出头；注意力与 FFN 各拆成 4 次提示段 + 4 次解码段），上下文档位 **128–256 词元**（`P256`）：

| 模型 | 精度与架构 | 核对入树标量 | 在线 `C_pre` 留存 | 轨迹构建 + 见证 | 出证阶段 | Rust / WASM / Python 验证 |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-4B` | 原生 `bf16` 稠密 | 40.2 亿 | 57.8% | 3.9 s + 0.1 s | 50.1 s | 359 ms / 593 ms / 2.48 s |
| `gpt-oss-20b` | 原生 `mxfp4` MoE（32 专家 top-4、SWA、Sinks） | 119.6 亿 | 59.5% | 10.0 s + 50.5 s | 114.2 s | 364 ms / 527 ms / 2.46 s |
| `Qwen3-30B-A3B-FP8` | 原生 `fp8` 块缩放 MoE（128 专家 top-8） | 305.3 亿 | **43.7%** | 11.0 s + 30.7 s | 92.8 s | 366 ms / 597 ms / 2.46 s |

“轨迹构建”（`trace_build_s`）由采集到的页重建完整执行轨迹，并核对其根与在线 `C_pre` 一致；“见证”（`witness_s`）组装陈述与见证；“出证阶段”（`prove_s`）只计证明器本身。三个模型共用同一份 `7.6 MiB` 电路描述符与定长 `8 MiB` 容器。作为明文复用的粗检，三份证明头部之后没有任何共同的对齐非零 64 字节块；这只是经验性检查，不构成零知识证据。同一电路上更早的一次运行（[收据](benchmarks/prover/results/c3_unified_multifamily_rtx6000d.json)）未记录证明引擎，其诚实证明耗时已由上表取代，该收据仍是下文 MoE 作弊结果的来源。每份收据对应的电路与代码版本见 [REVIEW.md](REVIEW.md#4-receipt-provenance)。

**能证明什么**：100% 检查点标量绑定进 `model_id`；在客户端挑战抽中的位置与子层单元上，事先承诺的执行轨迹与承诺权重（整数化版本，误差在固定容差带内）一致，覆盖从请求词元到可见回复的完整链路。权重、架构、隐藏系统提示词和隐藏思维链均做掩码隐藏。
**不能证明什么**：回复词元是怎么采样选出来的。抽查机制下局部作弊及部分落在粗容差带内的量化降级可能漏检（下方如实记录了 `Qwen3-4B` FFN 投影上已观察到的 `int4` 逃逸）。Lean 机检的是关系 2 验证器的形式化模型（在 12 个向量用例上与独立 Python 验证器交叉核对）以及带显式前提的条件可靠性与掩码归约，没有形式化证明 Python 电路编译器正确编码了模型计算。

![协议流程：承诺、推理、挑战、出证、验证](docs/figures/fig1_system_protocol.svg)

![开启证明采集后的线上吞吐](docs/figures/fig5_vllm_throughput.svg)

## 在你本机试一下（无需 GPU、无需权重）

**浏览器离线验证（10 秒）：**

```bash
python3 -m http.server -d docs 8000    # 打开 http://localhost:8000，在浏览器里用 WASM 验证 8 MiB FPN2 演示证明
```

**命令行验证一份真实的 `Qwen3-4B` 证明（约 1 分钟）：**

```bash
pip install numpy
cargo build --release --manifest-path core/Cargo.toml --bin fpn-verify
python3 demo/verify_real_llm_bundle.py   # 输出 "ALL REAL QWEN3-4B BUNDLE CHECKS PASSED!"
python3 demo/run_v1_relation2_demo.py    # 参考夹具输出 "ALL v1.0 RELATION-2 CHECKS PASSED!"
```

[`demo/real_llm_bundle/`](demo/real_llm_bundle) 中是一份诚实的 8 MiB `FPN2` 证明，对应一次 `Qwen3-4B`（40.2 亿 `bf16` 标量）请求，由 Python 证明器在已发布的统一电路上生成，并附 7.6 MiB 电路描述符、公开输入与陈述（压缩后共 4.5 MiB）。脚本从原始字节重新计算 `circuit_root` 与 `stmt_digest`，依次用 Rust 命令行、独立 Python 验证器和随仓库发布的 WebAssembly 模块（需 Node.js 18 及以上）验证该证明，并确认改动证明中 1 个字节、或钉扎错误的 `stmt_digest` 都会被拒收。在 Apple M1 笔记本上，Rust 与 WebAssembly 每次检查约 0.2–0.4 s，Python 约 2 s。浏览器演示与 `run_v1_relation2_demo.py` 则在 64 行参考电路上检验同一套 `FPN2` 线格式与钉扎校验。完整测试、WASM 构建、Lean 检查与 GPU 复现命令见 [Getting started](guide/getting-started.md)（英文）。

## 能抓住哪些作弊

![焊合电路，以及各类作弊在哪里露馅](docs/figures/fig2_welded_circuit.svg)

主要结果均跑在已发布的**统一电路**（`9baa4dc2…`）上：以 `Qwen3-4B` 为目标、`Qwen3-0.6B` 为冒充者的 14 项稠密作弊矩阵（[收据](benchmarks/prover/results/c1_unified_qwen3_4b_rtx6000d.json)，Python 证明器），以及较早一次统一三模型运行中的 MoE 作弊。每项只做一次试验，说明的是约束确实会触发，而不是检出率。

| 服务商试图 | 基准 | Rust / WASM / Python 三端拒收 |
|---|---|---|
| 换成别的模型或检查点（`Qwen3-0.6B` 冒充 `Qwen3-4B`、同形状检查点替换、跨模型族冒充） | 统一稠密矩阵 + 统一三模型 | 3 / 3 |
| 把 `Qwen3-4B` 某一类投影（`k`、`v`、`o`、`up`、`down`）在所有层降成 `int4` | 统一稠密矩阵 | **4 / 5**：`k`、`v`、`o`、`up` 被拒；**`down_proj` 被接受**（见下） |
| 跳过中间一半层，或驱逐前一半提示 KV 缓存 | 统一稠密矩阵 | 2 / 2 |
| 偷换隐藏系统提示词、使用非规范缓存缩放，或向 RMSNorm 填充行注入非零值 | 统一稠密矩阵 | 3 / 3 |
| 出证后改动请求或回复词元 | 统一稠密矩阵 | 2 / 2 |
| 把 MoE 后半段专家降成 `int4`（`gpt-oss-20b`、`Qwen3-30B-A3B-FP8`） | 统一三模型 | 2 / 2 |
| 把激活专家数减半（`top-4 → top-2`、`top-8 → top-4`） | 统一三模型 | 2 / 2 |
| 去掉注意力 Sinks（`gpt-oss-20b`）或篡改 FP8 `scale_inv` 块缩放（`30B`） | 统一三模型 | 2 / 2 |
| 只把单个尾专家降成 `int4`（`Qwen3-30B-A3B-FP8` 第 127 号专家） | 统一三模型 | 8 次挑战命中 2 次；诚实证明器 2 次均拒；测试的 1 份伪造证明被三端拒收 |
| 伪造严格 JSON Schema 回复 | 线上 vLLM HTTP（较早的统一电路版本） | 1 / 1 |

合计：统一稠密矩阵 14 项拒收 **13 项**；统一三模型运行拒收全部 **7 项** MoE、FP8 与 Sinks 作弊，以及跨模型族冒充。在更早的**统一前稠密电路**（`9ac99547…`，单独采集稠密层 `gate`/`up` 输出）上，同样 14 项作弊以 `Qwen3-0.6B` 为目标全部被拒，包括全部 5 项单投影 `int4`（[收据](benchmarks/prover/results/c1_full_model_rtx6000d.json)）；该电路已不在代码树中。

**请按抽查来理解这份保证，并留意已观察到的逃逸。** 每份证明检查所有位置的词嵌入，而注意力、FFN/MoE 和输出头按随机抽查覆盖：

- **已观察到的 `Qwen3-4B` `int4` FFN 逃逸**：统一电路不单独采集稠密层 `gate`/`up` 输出，FFN 数值按粗 `i14` 容差带检查。统一稠密矩阵中，`down_proj` 降 `int4` 产生的伪造证明在 8 次 FFN 抽查下被三端验证器**接受**。较早统一电路版本上的配套分析（[收据](benchmarks/prover/results/c1_int4_ffn_detectability_rtx6000d.json)）记录了 1 次被接受的 `up_proj` 伪造：`up_proj` 降 `int4` 仅使约 3.7% 的激活坐标超出容差带（坏块比例 `σ ≈ 0.20 < 1/2`），估计 8 抽漏检概率为 `16.51%`，84 抽为 `6.13 × 10^-9`。同一分析对 `down_proj` 的 8 抽漏检估计只有 `2.2 × 10^-5`，但它注明并未精确建模 `down_proj` 的残差容差；这次实际逃逸说明该估计不成立，统一电路上 `down_proj` 的漏检率尚未刻画。
- **局部缺陷实际面对的抽查次数**：`8 + 8 + 8` 开发档里，注意力与 FFN 各自只有 4 次提示段抽查和 4 次解码段抽查。只落在其中一个分层的缺陷只面对 `m = 4` 次抽查：坏块比例 `σ = 50%` 时漏检概率为 `(1/2)^4 = 6.25%`（[漏检表](guide/known-limits.md#local-cheats-under-spot-checking)）。
- **条件半坏界与 `NI` 实测的区分**：对于独立后置挑战（`post_commit`）的固定承诺，假设抽中坏块必拒，每池 42 次均匀抽查（`84 + 84 + 42` 抽查、`Q = 128`）在 `σ ≥ 1/2` 时的理论漏检界为单池 `≤ 2^-42`（合并 `≤ 2^-40`）。另外，内存 / NI / 4k 基准在该抽样规模下实测的 `Qwen3-4B` `42.4 s` 出证跑的是**非交互 `NI` 模式（`challenge_mode = 0`）**，不宣称抗第一方研磨（防第一方作弊须使用 `post_commit`）。
- **采样层未验证**：持有权重的服务商可以先用小模型写好回复，再让承诺模型对这段文本做一次前向计算来通过证明。完整局限见 [Known limits](guide/known-limits.md)。

## 哪些内容保密

![公开数据与隐藏数据的边界](docs/figures/fig3_zk_boundary.svg)

除标准商业 API 原本返回的字段、32 字节加盐锚点与公开容量档位外，不主动泄露其他信息。`Qwen3-4B`（稠密）、`gpt-oss-20b`（MXFP4 MoE）和 `Qwen3-30B-A3B-FP8`（FP8 MoE）编译出相同的 `circuit_root` 与定长 `8 MiB` 容器，因此描述符本身不透露证明来自哪种架构。多轮隐藏思维链封装在定长 8,192 字节的加密 `state_blob` 中。目前**尚无机器检查的完整证明**表明具体证明器输出字节可以端到端无秘密模拟，详见 [Zero knowledge](guide/zero-knowledge.md)。

## 代价（RTX 6000D 实测）

| 项目 | 实测值 | 收据 |
|---|---|---|
| 线上 HTTP 吞吐留存（`Qwen3-4B`，开启完整 CUDA Graph） | **50.3%**（`945.7` 中的 `476.1 tok/s`；进程内 `C_pre` 为 `57.9%`） | [线上 vLLM HTTP 收据](benchmarks/prover/results/c2_live_vllm_closed_loop_rtx6000d.json) |
| 进程内在线 `C_pre` 留存（`gpt-oss-20b` / `Qwen3-30B-A3B-FP8`） | **59.5%** / **43.7%**（30B 低于 50% 目标，计划在 v2.1 优化） | [统一三模型收据](benchmarks/prover/results/c3_python_honest_3fam_rtx6000d.json) |
| 每条回复增加的传输量（`post_commit`） | `595 B` 回执（无状态 `631 B`）；多轮加密 `state_blob` `8,192 B` | 线上 vLLM HTTP 收据 |
| 单条证明出证阶段（`8 MiB`，Python 证明器） | `45.2–51.9 s`（`Qwen3-4B` 线上 HTTP）；`50.1 s` / `114.2 s` / `92.8 s`（`4B` / `20B` / `30B` 统一三模型，此前轨迹构建与见证分别为 `4.0 s` / `60.5 s` / `41.7 s`）；`37.4 s`，此前轨迹承诺 `43.8 s`（`Qwen3-0.6B` 4k 上下文） | 线上 HTTP、统一三模型、[内存 / NI / 4k](benchmarks/prover/results/c4_batch_ni_longctx_rtx6000d.json) 收据 |
| 主机内存（按实测口径分列） | `24.1 GiB` 进程树 PSS（`Qwen3-4B`，`B = 16`）；`23.7 / 41.6 / 38.0 GiB` RSS（`4B` / `20B` / `30B` 统一三模型）；`52.0 GiB` RSS（`4B`，统一前稠密作弊矩阵） | 上述收据与[稠密作弊矩阵收据](benchmarks/prover/results/c1_full_model_rtx6000d.json) |
| 出证阶段与批次均摊推理耗时之比（`Qwen3-4B`，线上 HTTP） | **334–383 倍**（`45.2–51.9 s` 对比 `1.083 s / 8` 条请求，理论折算，不含见证准备） | [Performance](guide/performance.md) |

收据中的证明器显存峰值取自 `torch.cuda.max_memory_allocated()`，只统计 PyTorch 分配器。出证耗时和 `30B` 在线 `C_pre` 开销是 v2.0 离大规模落地最主要的两处瓶颈。

![验证耗时、传输体积与出证开销](docs/figures/fig6_verify_and_proof.svg)

## 与 FlashProve 的比较

[FlashProve](https://assets.claude.com/8e1d181a83015078581c92d896757041713f0160.pdf)（Anthropic 技术报告；协议与 Lean 专著 *FlashProve: Hash-Based Proofs of LLM Inference at 400 Billion Parameters*，v0.16.0）是与本项目最接近的已有系统，也是本项目的参照。两者回答的问题不同，并且在多个维度上 FlashProve 领先。

| | FlashProve v0.16.0 | FlashProve-Next v2.0 |
|---|---|---|
| 被证明的模型 | 4000 亿参数整数化 MoE（Llama 4 Maverick 结构），1,024 词元上下文 | 最多 305 亿标量（`Qwen3-4B`、`gpt-oss-20b`、`Qwen3-30B-A3B-FP8`），128–256 词元档位；`Qwen3-0.6B` 另有一次 4k 运行 |
| 覆盖方式 | 被证明前向的每一层 | 所有位置的词嵌入；注意力、FFN/MoE 与输出头按抽查覆盖（此处为 `8 + 8 + 8`） |
| 回复词元 | 验证选词：贪心精确匹配，或面向浮点 vLLM 服务设计的 `clipped-gap` 策略（其文档说明 `clipped-gap` 尚未在训练好的模型上作为单一服务在线运行过） | v2.0 不验证 |
| 推理引擎 | 证明整数化模型；线上词元须与其一致或满足 `clipped-gap` 限值 | 线上 vLLM、完整 CUDA Graph、原样加载原生 `bf16` / `fp8` / `mxfp4` 检查点 |
| 出证成本 | 单张 H100 约 110 prefill tok/s；约为 stock vLLM 单卡 prefill 的 71–94 倍（C++/CUDA，计算值） | 批次均摊推理耗时的 334–383 倍（Python 证明器，出证阶段，RTX 6000D） |
| 验证 | 约 18.8 MB 证明，C++ 单线程约 21 s | 8 MiB 证明，Rust 0.28–0.39 s、WASM 0.49–0.63 s（亦可在浏览器运行） |
| 形式化保证 | 对其 Lean 验证器机检了可靠性，并对其编译后的协议机检了完备性与零知识 | 关系 2 验证器的 Lean 模型及条件可靠性与掩码归约；编译器降级经测试、未经证明 |
| 权重承诺 | 叶表在固定批数后需更换 | 静态承诺，打开不消耗 |
| 对客户端公开 | 架构与各维度公开 | 稠密与 MoE 共用一个电路，架构隐藏；隐藏提示词与思维链保密 |

**FlashProve-Next 落后的地方**：规模（300 亿对 4000 亿）、覆盖（抽查对逐层全量）、回复选词（v2.0 不验证）、出证成本（Python 证明器 334–383 倍对 C++/CUDA 约 71–94 倍），以及形式化结论的强度（带未闭合前提的条件归约，对比直接针对验证器本身的可靠性定理）。

**不同之处**：它与线上 vLLM 服务并行出证，原样运行原生检查点并开启完整 CUDA Graph；权重承诺不会耗尽；一个电路同时覆盖稠密与 MoE，隐藏架构，隐藏提示词与思维链保密；验证器为零依赖的 Rust 或浏览器 WebAssembly，单份证明亚秒级完成。这些取舍与 FlashProve 互补，而非替代。更完整的比较见 [Spec 08](specs/08-related-work.md)，其中把 v2.0 实测结果与目标设计分开列出。

## 机器检查到哪一步

Lean 4.29.1 共检查 **37 个模块、998 条经公理审计的声明**（0 `sorry`、禁 `native_decide`、仅标准三公理）：其中 **33 个模块、903 条声明**支撑已部署的 v2.0 系统，**4 个独立的 v2.1 协议模块、95 条声明**（`StratifiedDaily`、`FoldGemmSoundness`、`L2SketchOrRelBox`、`VariantASampling`）尚未接入电路。已部署部分包括 sumcheck、LogUp 与抽查界，上分块 Reed–Solomon 与因果多轮掩码（`MaskJoint`），关系 1–5 的可执行字节精化（`Fpn2Rel2`–`Fpn2Rel5`；其中关系 2 验证器是在 12 个向量用例上与独立 Python 验证器交叉核对的形式化模型），以及带显式前提的条件可靠性与模拟器定理（`Fpn2EndToEnd`）。Python 电路编译器到上述谓词的降级由逐列扰动与删行变异测试保障，尚未在 Lean 中证明。可在 [`lean/STATEMENTS.html`](lean/STATEMENTS.html) 左右对照阅读说明与源码。

## 下一步路线（v2.1）

v2.0 先固定一个可复现的基线版本。计划中的 v2.1 重点针对 [Known limits](guide/known-limits.md) 中列出的四处缺口：

1. **Rust/CUDA 证明引擎与 GPU 批处理**：把热路径上的 Python 移除，压缩单条出证耗时并实现多请求批处理摊薄。
2. **细网格逐格相对盒 + 分层日常档 / 全量审计档**：堵住粗容差带下的 `int4`/`int8` 逃逸，并在审计档覆盖单 token 与单 FP8 块篡改。
3. **采样层电路闭环**：在不改推理引擎前提下压低次选词元替换绕过率，并提供规范整数头严格档。
4. **在线采集重构**：零拷贝页池、零 GIL 通知与设备端流式海绵检查点，目标将线上吞吐留存推向 `≥ 85–90%`。

## 更多资料

| 位置 | 内容 |
|---|---|
| [`docs/index.html`](docs/index.html) | 浏览器离线 WebAssembly 验证交互页与项目概览 |
| [`guide/`](guide/README.md) | 英文短篇导读：原理、证明范围、零知识、部署、性能、已知局限 |
| [`paper/main.pdf`](paper/main.pdf) | 技术报告（PDF，所有数据图直接由 JSON 收据生成） |
| [`lean/STATEMENTS.html`](lean/STATEMENTS.html)、[`lean/THEOREM.md`](lean/THEOREM.md) | 定理陈述、文字解读与显式前提清单 |
| [`specs/`](specs/README.zh-CN.md) | 目标协议设计规范（`01`–`10`）与已实装的 `FPN2` 线格式（`11`） |
| [`benchmarks/`](benchmarks) | 全部实测数字对应的 JSON 收据 |
| [`core/`](core)、[`core/wasm/`](core/wasm)、[`verifier/python/`](verifier/python)、[`prover/`](prover)、[`serve/`](serve)、[`integrations/vllm/`](integrations/vllm) | Rust 验证器、WASM 构建、Python 参考、证明器、采集层、vLLM 服务 |

## 许可证

Apache 2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。本项目尚未经过独立安全审计。必须保密的权重，不要依赖本代码来保护。
