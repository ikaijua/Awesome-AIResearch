<div align="center">

# Awesome AI Research — AI 行业技术演进 Roadmap

**精选塑造现代人工智能行业技术路线的里程碑论文，提供复现算力成本与数据量参考、优质中文学习资源，以及按领域整理的开源项目索引。**

[English](README.md) | **简体中文**

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

</div>

---

## 项目定位与结构

为了让主页保持高信噪比、清晰呈现行业脉络，本仓库采用**双层结构**：

1. **主 README（本页）**——**仅收录重要的行业 Roadmap 里程碑论文**：精选 50 篇定义范式转移的核心论文，新增**复现算力成本与数据规模**参考与**中文优质学习资源**（含李沐、李宏毅讲解视频及开源中文教程）。
2. **扩展研究与开源索引（`docs/zh/`）**——按细分领域归档的开源项目、工程框架、评测基准、数据集、细分论文与学习资源。

---

## 扩展文档导航

如需查阅各细分领域的开源项目、工具框架、数据集、评测榜单和专项研究，请浏览对应分类文档：

| 分类 | 收录内容 | 中文版 | English |
| --- | --- | --- | --- |
| **LLM、Agent、RAG 与基础设施** | AI Agent、RAG、分布式训练框架、大模型评测基准、数据集与数据清洗、摘要与学习平台 | [llm-agents-infra.md](docs/zh/llm-agents-infra.md) | [English](docs/en/llm-agents-infra.md) |
| **多模态、视觉与视频理解** | 多模态大模型、视觉语言模型、视频理解、目标检测与分割、OCR、3D 姿态与手语 | [multimodal-vision.md](docs/zh/multimodal-vision.md) | [English](docs/en/multimodal-vision.md) |
| **图像与视频生成** | 图像生成与编辑、视频生成、说话人脸/数字人、虚拟试穿、画质增强与超分辨率 | [image-video-generation.md](docs/zh/image-video-generation.md) | [English](docs/en/image-video-generation.md) |
| **音频、语音与音乐** | 文本转语音（TTS）、视觉语音处理与 AI 音乐生成 | [audio-speech-music.md](docs/zh/audio-speech-music.md) | [English](docs/en/audio-speech-music.md) |
| **机器人、具身智能、3D 与前沿** | 机器人与具身智能、空间智能、NeRF、3D Gaussian Splatting、3D 生成与脑机接口 | [robotics-3d-frontier.md](docs/zh/robotics-3d-frontier.md) | [English](docs/en/robotics-3d-frontier.md) |

---

## AI 行业技术演进全景图

```mermaid
flowchart LR
    T["2017 Transformer"] --> S["2020-2022 规模化预训练\nGPT-3 / Scaling Laws / Chinchilla"]
    S --> A["2022-2025 对齐与推理演进\nInstructGPT / CoT / DPO / DeepSeek-R1 / Qwen3"]
    S --> AG["2020-2025 检索与智能体\nRAG / ReAct / Toolformer / SWE-bench / GraphRAG"]
    T --> MM["2020-2024 多模态与视觉基座\nViT / CLIP / SAM / LLaVA / Gemini / SAM 2"]
    T --> GM["2020-2025 生成式媒体\nDDPM / LDM / DiT / Flow Matching / Sora / Wan"]
    MM --> EM["2020-2025 3D、世界模型与具身智能\nNeRF / 3DGS / RT-2 / pi0 / Cosmos / V-JEPA 2"]
    GM --> EM
```

> **复现成本阅读说明：**
> - **原论文训练**：按论文披露的硬件规模/GPU 小时数折算的云算力成本与完整训练数据量。
> - **测试/复现**：个人或实验室验证核心结论、微调开源权重或小规模复现所需的低成本配置参考。
>
> **顶级中文系统学习入口：** [李沐《深度学习论文精读》汇总](https://github.com/mli/paper-reading) · [李宏毅 NTU《机器学习 2025》](https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php) · [李宏毅《生成式 AI 导论 2024》](https://speech.ee.ntu.edu.tw/~hylee/genai/2024-spring.php) · [动手学深度学习 (D2L 中文版)](https://zh.d2l.ai/) · [Datawhale Happy-LLM](https://github.com/datawhalechina/happy-llm) · [Datawhale LeeDL 笔记](https://github.com/datawhalechina/leedl-tutorial)

### 目录

- [1. 基础架构与 Scaling Laws](#1-基础架构与-scaling-laws)
- [2. 对齐、后训练与推理演进](#2-对齐后训练与推理演进)
- [3. 检索增强、工具调用与 AI Agent](#3-检索增强工具调用与-ai-agent)
- [4. 多模态与视觉基础模型](#4-多模态与视觉基础模型)
- [5. 生成式媒体：图像、视频与语音](#5-生成式媒体图像视频与语音)
- [6. 3D、世界模型与具身智能](#6-3d世界模型与具身智能)

---

## 1. 基础架构与 Scaling Laws

*奠定现代基础模型底座的架构突破与规模化规律。*

| 年份 | 论文 | 行业里程碑意义 | 复现算力成本与数据 | 学习资源 |
| --- | --- | --- | --- | --- |
| 2017 | [**Attention Is All You Need**](https://arxiv.org/abs/1706.03762) (Transformer)<br>*Google* | 以自注意力机制取代循环结构，确立了现代 AI 的统一骨干架构。 | **原论文训练：** 8× P100 约 3.5 天（约 $500）· WMT 450 万句对<br>**测试/复现：** 单张消费级 GPU（<$5）小语料可完整跑通 | · [李沐精读 (B站)](https://www.bilibili.com/video/BV1pu411o7BE)<br>· [李宏毅 2024 精讲](https://youtu.be/uhNsUCb2fJI)<br>· [动手学深度学习](https://zh.d2l.ai/) |
| 2018 | [**BERT**](https://arxiv.org/abs/1810.04805)<br>*Google* | 普及了“大规模预训练 + 下游微调”的现代 NLP 范式。 | **原论文训练：** 16–64 块 TPU v3 约 4 天（约 $7K）· 33 亿词（BooksCorpus + Wiki）<br>**测试/复现：** 单卡 GPU（<$10）可完成下游微调或小模型 MLM | · [李沐精读 (B站)](https://www.bilibili.com/video/BV1PL411M7eQ)<br>· [李宏毅 BERT 简介](https://youtu.be/gh0hewYkjgo)<br>· [动手学深度学习](https://zh.d2l.ai/) |
| 2020 | [**Scaling Laws for Neural Language Models**](https://arxiv.org/abs/2001.08361)<br>*OpenAI* | 揭示模型性能随算力、数据量与参数规模呈可预测幂律提升的规律。 | **原论文训练：** 跨规模多轮实验至 1.5B（约 $50K–$100K）· WebText2（22B tokens）<br>**测试/复现：** 1–8 卡 GPU（约 $100–$1K）可复现 10M–300M 拟合曲线 | · [李宏毅：LLM 预训练修练史](https://youtu.be/cCpErV7To2o)<br>· [Datawhale Happy-LLM](https://github.com/datawhalechina/happy-llm) |
| 2020 | [**GPT-3**](https://arxiv.org/abs/2005.14165)<br>*OpenAI* | 在 175B 规模下展现涌现的上下文学习能力（In-Context Learning），无需更新参数即可完成少样本任务。 | **原论文训练：** 约 3.14e23 FLOPs（估算约 $4M–$5M）· 300B tokens<br>**测试/复现：** 单卡 GPU（<$5）从零复现迷你 GPT 架构 | · [李沐 GPT 系列精读 (B站)](https://www.bilibili.com/video/BV1AF411b7xQ)<br>· [李宏毅：GPT 的野望](https://youtu.be/WY_E0Sd4K80)<br>· [Datawhale Tiny-Universe](https://github.com/datawhalechina/tiny-universe) |
| 2021 | [**Switch Transformers**](https://arxiv.org/abs/2101.03961)<br>*Google* | 证明稀疏混合专家（MoE）架构可在单 Token 计算量不变的前提下扩展至万亿参数。 | **原论文训练：** 32–256 核 TPU（1.6T 达数万美元）· C4（750GB）<br>**测试/复现：** 1–4 卡 GPU（约 $20）可复现小型 8 专家 MoE | · [李宏毅 ML 2025 课程主页](https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php)<br>· [Datawhale Happy-LLM](https://github.com/datawhalechina/happy-llm) |
| 2022 | [**Chinchilla**](https://arxiv.org/abs/2203.15556)<br>*DeepMind* | 指出早期大模型训练数据严重不足，确立算力最优的参数与数据配比法则（约 20 tokens/参数）。 | **原论文训练：** 400+ 模型扫描 + 70B 训练（估算 $2M+）· 1.4T tokens<br>**测试/复现：** 4–8 卡 GPU（约 $200）可在 <1B 规模验证 isoFLOP 曲线 | · [李宏毅：80 分钟了解 LLM](https://youtu.be/wG8-IUtqu-s)<br>· [Datawhale Happy-LLM](https://github.com/datawhalechina/happy-llm) |
| 2022 | [**FlashAttention**](https://arxiv.org/abs/2205.14135)<br>*Stanford* | 通过 GPU SRAM 感知的分块计算实现高速精确注意力，极大突破长上下文训练瓶颈。 | **原论文训练：** 1–8× A100（约 $100–$1K）· GPT-2 / LRA 基准<br>**测试/复现：** 单张 Ampere/Hopper GPU（<$5）即可实测显存与加速比 | · [官方仓库](https://github.com/Dao-AILab/flash-attention)<br>· [李宏毅：模型内部加速技术](https://youtu.be/Xnil63UDW2o) |
| 2023 | [**LLaMA**](https://arxiv.org/abs/2302.13971)<br>*Meta* | 以更充分的数据训练出高效开放权重模型，全面引爆开源大模型生态。 | **原论文训练（65B）：** 2,048× A100-80GB 训练 21 天（约 100 万 GPU 时，估算 $2M–$3M）· 1.4T tokens<br>**测试/复现：** 单张 24GB 显存 GPU 即可部署或微调 7B/8B 权重 | · [李沐 Llama 3.1 精读系列 (B站)](https://www.bilibili.com/video/BV1WM4m1y7Uh)<br>· [李宏毅：LLaMA 时代的开始](https://youtu.be/Q9cNkUPXUB8)<br>· [Datawhale Self-LLM](https://github.com/datawhalechina/self-llm) |
| 2023 | [**Mamba**](https://arxiv.org/abs/2312.00752)<br>*CMU / Princeton* | 提出选择性状态空间模型（SSM），确立线性复杂度长序列建模与混合架构的重要路线。 | **原论文训练（2.8B）：** 约 8× A100 数周（估算 $20K–$50K）· 300B tokens（The Pile）<br>**测试/复现：** 单卡 GPU（<$10）可训练 130M 模型或对比推理吞吐 | · [李宏毅 2025：Mamba 原理剖析](https://youtu.be/gjsdVi90yQo)<br>· [官方仓库](https://github.com/state-spaces/mamba) |
| 2024 | [**DeepSeek-V3 Technical Report**](https://arxiv.org/abs/2412.19437)<br>*DeepSeek* | 结合 MLA、无辅助损失负载均衡、多 Token 预测与 FP8 训练，以极低训练成本实现 671B 开源 MoE 第一梯队水准。 | **原论文训练：** 278.8 万 H800 GPU 时（约 $558 万）· 14.8T tokens<br>**测试/复现：** 8× H200 或云 API 实测完整版；单机 1–8 卡可复现小规模 MLA/MoE | · [官方仓库](https://github.com/deepseek-ai/DeepSeek-V3)<br>· [李宏毅：多卡训练大型模型](https://youtu.be/mpuRca2UZtI)<br>· [vLLM 部署](https://github.com/vllm-project/vllm) |

---

## 2. 对齐、后训练与推理演进

*将“下一个 Token 预测器”转化为人类可用、安全对齐且具备深度思考能力的推理模型。*

| 年份 | 论文 | 行业里程碑意义 | 复现算力成本与数据 | 学习资源 |
| --- | --- | --- | --- | --- |
| 2021 | [**LoRA**](https://arxiv.org/abs/2106.09685)<br>*Microsoft* | 开创低秩自适应参数高效微调（PEFT），使大模型在消费级显卡上微调成为现实。 | **原论文训练：** 1–8× V100/A100（<$100）· GLUE / E2E / WikiSQL<br>**测试/复现：** 单张 16–24GB GPU（<$2）即可 LoRA 微调 7B–8B 模型 | · [李宏毅：低资源微调复刻 ChatGPT](https://youtu.be/rK_rZFew1yc)<br>· [LLaMA-Factory 中文微调框架](https://github.com/hiyouga/LLaMA-Factory)<br>· [Datawhale Self-LLM](https://github.com/datawhalechina/self-llm) |
| 2022 | [**Chain-of-Thought Prompting**](https://arxiv.org/abs/2201.11903)<br>*Google* | 证明引导模型输出中间推理步骤（思维链）能显著激发复杂数学与逻辑推理能力。 | **原论文测试：** 仅推理/提示词评测（<$20 API 成本）· GSM8K / SVAMP / BBH 少样本<br>**测试/复现：** 任意主流 LLM API 或本地 7B+ 模型即可验证 | · [李宏毅：Prompting 与思维链](https://youtu.be/A3Yx35KrSN0)<br>· [Datawhale Hugging-LLM](https://github.com/datawhalechina/hugging-llm) |
| 2022 | [**InstructGPT (RLHF)**](https://arxiv.org/abs/2203.02155)<br>*OpenAI* | 确立 SFT + RLHF 后训练范式，奠定 ChatGPT 及现代对话助手的核心技术路线。 | **原论文训练（175B）：** 约 60× A100 天后训练（约 $10K+ 另加人工标注）· 1.3 万 SFT + 3.3 万 RM + 3.1 万 PPO<br>**测试/复现：** 1–4× A100（<$50）可在 1B–7B 模型跑通 RLHF | · [李沐精读 (B站)](https://www.bilibili.com/video/BV1hd4y187CR)<br>· [李宏毅 2024 第8讲：RLHF](https://youtu.be/v12IKvF6Cj8)<br>· [Datawhale 蘑菇书 Easy-RL](https://github.com/datawhalechina/easy-rl) |
| 2022 | [**Constitutional AI**](https://arxiv.org/abs/2212.08073)<br>*Anthropic* | 开创基于显式原则的自我批评与 RLAIF（AI 反馈强化学习），推动安全对齐规模化。 | **原论文训练（52B）：** 大规模集群后训练 · 约 18 万条 AI 自我批评与偏好数据<br>**测试/复现：** 1–4 卡 GPU + LLM 裁判 API（<$50）可在 7B 模型复现 RLAIF | · [李宏毅 2025：预训练与对齐](https://youtu.be/Ozos6M1JtIE)<br>· [李宏毅：大模型安全性](https://youtu.be/MSnvknLywUc) |
| 2023 | [**DPO**](https://arxiv.org/abs/2305.18290)<br>*Stanford* | 用简洁稳定的闭式偏好优化损失替代复杂 RLHF/PPO 流程，成为开源对齐主流方案。 | **原论文训练（6B）：** 4–8× A100 数小时（<$100）· IMDb / Anthropic HH / TL;DR（1 万–16 万偏好对）<br>**测试/复现：** 单张 24GB GPU（<$5）用 QLoRA + LLaMA-Factory 即可跑通 | · [李宏毅 2025：后训练与遗忘](https://youtu.be/Z6b5-77EfGk)<br>· [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) |
| 2024 | [**Scaling LLM Test-Time Compute**](https://arxiv.org/abs/2408.03314)<br>*UC Berkeley / DeepMind* | 系统形式化“测试时计算扩展”范式：按难度动态分配推理算力比单纯增大参数更高效。 | **原论文训练：** PRM 训练 + 大规模采样推理（估算 $5K–$20K）· MATH / GSM8K<br>**测试/复现：** 单卡 GPU（<$20）可在 7B 模型复现 Best-of-N / 束搜索 | · [李宏毅 2025：推理能力评测](https://youtu.be/s266BzGNKKc)<br>· [李宏毅 2025：缩短思考链](https://youtu.be/ip3XnTpcxoA) |
| 2025 | [**DeepSeek-R1**](https://arxiv.org/abs/2501.12948)<br>*DeepSeek* | 证明纯强化学习（GRPO）即可涌现自我验证与长链反思推理，并通过开源蒸馏普及推理模型。 | **原论文训练（671B）：** 基于 V3 底座 + 大规模 RL（后训练估算 $100K–$500K+）· 80 万 SFT + RL 题目<br>**测试/复现：** 1–8× A100（<$100）可通过 Open-R1 在 1.5B–7B 复现 GRPO | · [李宏毅 2025：DeepSeek-R1 深度思考原理](https://youtu.be/bJFtcwLSNxI)<br>· [官方仓库](https://github.com/deepseek-ai/DeepSeek-R1)<br>· [Open-R1 开源复现](https://github.com/huggingface/open-r1) |
| 2025 | [**Qwen3 Technical Report**](https://arxiv.org/abs/2505.09388)<br>*Alibaba Qwen* | 在单一模型族内融合思考/非思考双模式与可配置思考预算，推动混合推理成为行业新范式。 | **原论文训练（最高 235B MoE）：** 前沿万卡级集群（数百万美元级）· 36T 多语种 tokens<br>**测试/复现：** 单张 8–24GB GPU 即可本地运行或微调 Qwen3-0.6B–14B | · [Qwen3 官方中文博客](https://qwenlm.github.io/zh/blog/qwen3/)<br>· [官方仓库](https://github.com/QwenLM/Qwen3)<br>· [Datawhale Self-LLM](https://github.com/datawhalechina/self-llm) |

---

## 3. 检索增强、工具调用与 AI Agent

*让模型走出静态对话，连接外部知识、工具 API、长期记忆与真实软件工程环境。*

| 年份 | 论文 | 行业里程碑意义 | 复现算力成本与数据 | 学习资源 |
| --- | --- | --- | --- | --- |
| 2020 | [**RAG**](https://arxiv.org/abs/2005.11401)<br>*Meta / UCL / NYU* | 正式确立检索增强生成（RAG）架构，为大模型接入实时与私有知识库奠定基础。 | **原论文训练：** 8× V100 约 1–2 天（约 $200）· 2,100 万维基百科分块 + QA 数据集<br>**测试/复现：** CPU 或单卡 GPU（<$5）用向量库 + 任意 LLM 即可搭建 | · [Datawhale LLM-Universe（RAG 实战）](https://github.com/datawhalechina/llm-universe)<br>· [Datawhale Tiny-Universe](https://github.com/datawhalechina/tiny-universe) |
| 2022 | [**ReAct**](https://arxiv.org/abs/2210.03629)<br>*Princeton / Google* | 提出“思考-行动-观察”交替循环，成为现代 AI Agent 框架的核心设计模式。 | **原论文测试：** 仅提示词与工具交互评测（<$20 API 成本）· HotpotQA / Fever / ALFWorld<br>**测试/复现：** 任意 LLM API + 搜索/工具脚本即可复现 | · [李宏毅 2025：一堂课搞懂 AI Agent](https://youtu.be/M2Yg1kwPpts)<br>· [Datawhale Hello-Agents](https://github.com/datawhalechina/hello-agents) |
| 2023 | [**Toolformer**](https://arxiv.org/abs/2302.04761)<br>*Meta* | 展示语言模型可通过自监督方式自主学习何时以及如何调用外部 API 与工具。 | **原论文训练（6.7B）：** 8× A100 约 1–2 天（约 $300–$500）· CCNet 子集 + 自生成 API 调用轨迹<br>**测试/复现：** 单张 A100（<$20）可在 7B 模型上微调工具调用数据 | · [李宏毅：能使用工具的 AI（Toolformer）](https://youtu.be/ZID220t_MpI)<br>· [Datawhale Hello-Agents](https://github.com/datawhalechina/hello-agents) |
| 2023 | [**Generative Agents**](https://arxiv.org/abs/2304.03442)<br>*Stanford / Google* | 提出“记忆流 + 反思 + 规划”的智能体认知架构，深刻影响后续自主 Agent 系统设计。 | **原论文测试：** 纯 API 成本（25 个智能体模拟 2 天约 $1,000）<br>**测试/复现：** 本地 7B/8B 模型或 <$5 API 即可运行 2–3 个智能体沙盒 | · [李宏毅：AI 虚拟村庄解析](https://youtu.be/G44Lkj7XDsA)<br>· [官方仓库](https://github.com/joonspk-research/generative_agents)<br>· [Datawhale Hello-Agents](https://github.com/datawhalechina/hello-agents) |
| 2023 | [**SWE-bench**](https://arxiv.org/abs/2310.06770)<br>*Princeton* | 建立真实软件工程任务评测北极星基准，驱动 Coding Agent 技术高速演进。 | **原论文评测：** Docker 主机（16+ CPU、120GB+ 磁盘）+ LLM API（Verified 500 题约 $50–$500）<br>**测试/复现：** 开源评测套件免费，抽测 10–50 题仅需 <$10 | · [官方仓库](https://github.com/SWE-bench/SWE-bench)<br>· [李宏毅 2024 第9讲：AI Agent](https://youtu.be/bJZTJ7MjYqg) |
| 2024 | [**GraphRAG**](https://arxiv.org/abs/2404.16130)<br>*Microsoft* | 将 RAG 从局部切片检索扩展到基于知识图谱与社区摘要的全局语料级推理。 | **原论文测试：** 建图索引与问答 API 成本（每 100 万 token 语料约 $5–$50）<br>**测试/复现：** 本地模型或 <$5 API 在示例文档集即可跑通 | · [官方仓库](https://github.com/microsoft/graphrag)<br>· [Datawhale LLM-Universe](https://github.com/datawhalechina/llm-universe) |

---

## 4. 多模态与视觉基础模型

*打通图像、文本、音频与视频，迈向通用的开放世界感知与多模态理解。*

| 年份 | 论文 | 行业里程碑意义 | 复现算力成本与数据 | 学习资源 |
| --- | --- | --- | --- | --- |
| 2020 | [**ViT**](https://arxiv.org/abs/2010.11929)<br>*Google* | 将纯 Transformer 引入计算机视觉，实现视觉与语言模型架构的大一统。 | **原论文训练（ViT-H/14）：** 2,500 TPUv3 核·天（约 $20K–$30K）· JFT-300M + ImageNet<br>**测试/复现：** 单卡 GPU（<$10）可在 CIFAR/ImageNet 上训练或微调 ViT-Tiny/Base | · [李沐精读 (B站)](https://www.bilibili.com/video/BV15P4y137jb)<br>· [动手学深度学习](https://zh.d2l.ai/) |
| 2021 | [**CLIP**](https://arxiv.org/abs/2103.00020)<br>*OpenAI* | 通过图文对比学习对齐视觉与语言表征空间，成为多模态理解与文生图模型的核心基石。 | **原论文训练（ViT-L/14）：** 256× V100 训练 12 天（约 $100K–$150K）· 4 亿图文对（WIT）<br>**测试/复现：** 单卡 GPU（<$20）可做零样本评测或小规模 OpenCLIP 训练 | · [李沐精读 (B站)](https://www.bilibili.com/video/BV1SL4y1s7LQ)<br>· [李沐 CLIP 改进串讲 (B站)](https://www.bilibili.com/video/BV1FV4y1p7Lm) |
| 2022 | [**Flamingo**](https://arxiv.org/abs/2204.14198)<br>*DeepMind* | 证明冻结视觉编码器与语言模型可高效桥接，实现图文交错少样本学习。 | **原论文训练（80B）：** 1,536× TPUv4 训练 15 天（估算 $500K+）· M3W（4,300 万网页）+ 18 亿图文对<br>**测试/复现：** 4–8× A100（约 $500）可用 OpenFlamingo 3B/9B 复现 | · [李沐论文精读汇总](https://github.com/mli/paper-reading)<br>· [DeepMind 官方解读](https://deepmind.google/discover/blog/tackling-multiple-tasks-with-a-single-visual-language-model/) |
| 2023 | [**GPT-4 Technical Report**](https://arxiv.org/abs/2303.08774)<br>*OpenAI* | 标志通用多模态大模型在复杂推理与专业考试能力上实现跨代跃升。 | **原论文训练：** 未公开超算集群（业内估算 >$50M–$100M、>10T tokens）<br>**测试/复现：** 闭源模型，仅支持 API 评测对比 | · [李沐精读 (B站)](https://www.bilibili.com/video/BV1vM4y1U7b5)<br>· [李宏毅：GPT-4 能力解析](https://youtu.be/kslijcrYizE) |
| 2023 | [**Segment Anything (SAM)**](https://arxiv.org/abs/2304.02643)<br>*Meta* | 提出可提示图像分割基础模型与数据引擎，实现零样本通用视觉分割。 | **原论文训练：** 256× A100 训练 68 小时（约 1.7 万 GPU 时，约 $35K）· SA-1B（1,100 万图、11 亿掩码）<br>**测试/复现：** 单张 8–16GB GPU（免费）即可零样本推理或 LoRA 适配 | · [官方仓库](https://github.com/facebookresearch/segment-anything)<br>· [Meta 官方博客](https://ai.meta.com/blog/segment-anything-foundation-model-image-segmentation/) |
| 2023 | [**LLaVA**](https://arxiv.org/abs/2304.08485)<br>*UW-Madison / Microsoft* | 以简洁可复现的视觉指令微调方案引爆开源视觉语言模型（VLM）浪潮。 | **原论文训练（13B）：** 8× A100-80GB 约 14 小时（约 $200–$300）· 59.5 万预训练 + 15.8 万指令对<br>**测试/复现：** 单张 24GB GPU（<$20）可完成 7B 版本 LoRA 微调 | · [官方仓库](https://github.com/haotian-liu/LLaVA)<br>· [Datawhale Self-LLM](https://github.com/datawhalechina/self-llm) |
| 2023 | [**Gemini**](https://arxiv.org/abs/2312.11805)<br>*Google DeepMind* | 展示了从预训练阶段原生统一文本、图像、音频、视频与代码的多模态架构路线。 | **原论文训练：** 未公开 TPUv4/v5e 前沿集群（估算 $10M–$100M+）· 私有原生多模态语料<br>**测试/复现：** 闭源模型，仅支持 API 评测对比 | · [Google DeepMind 官方介绍](https://deepmind.google/technologies/gemini/)<br>· [李宏毅 GenAI 2024 课程](https://speech.ee.ntu.edu.tw/~hylee/genai/2024-spring.php) |
| 2024 | [**SAM 2**](https://arxiv.org/abs/2408.00714)<br>*Meta* | 通过流式记忆库 Transformer 统一图像与视频目标分割追踪。 | **原论文训练：** 256× A100 训练 108 小时（约 2.76 万 GPU 时，约 $55K）· SA-V（5.1 万视频、60 万+掩码轨迹）+ SA-1B<br>**测试/复现：** 单张 12–24GB GPU（免费）即可实时视频分割推理 | · [官方仓库](https://github.com/facebookresearch/sam2)<br>· [Meta 官方博客](https://ai.meta.com/blog/segment-anything-2/) |

---

## 5. 生成式媒体：图像、视频与语音

*从扩散模型到 DiT、Flow Matching、视频世界模拟器与神经语音合成的技术演进。*

| 年份 | 论文 | 行业里程碑意义 | 复现算力成本与数据 | 学习资源 |
| --- | --- | --- | --- | --- |
| 2020 | [**DDPM**](https://arxiv.org/abs/2006.11239)<br>*UC Berkeley* | 开启现代扩散生成模型浪潮，在生成质量与训练稳定性上全面超越 GAN。 | **原论文训练：** 8 核 TPUv3 约 10 小时–2 天（约 $100–$500）· CIFAR-10 / CelebA-HQ / LSUN<br>**测试/复现：** 单张消费级 GPU（<$5）可在 MNIST/CIFAR-10 完整复现 | · [李宏毅：Diffusion 原理浅谈](https://youtu.be/azBugJzmz-o)<br>· [李宏毅：Diffusion 数学剖析 (1/4)](https://youtu.be/ifCDXFdeaaM)<br>· [李沐 DALL·E 2 精读 (B站)](https://www.bilibili.com/video/BV17r4y1u77B) |
| 2021 | [**Latent Diffusion / Stable Diffusion**](https://arxiv.org/abs/2112.10752)<br>*LMU Munich / Runway* | 将扩散过程迁移至压缩潜空间，大幅降低算力门槛，引爆开源 AIGC 生态。 | **原论文训练（SD 1.4）：** 约 15 万 A100 GPU 时（约 $300K–$600K）· LAION-2B / Aesthetics<br>**测试/复现：** 单张 8–16GB GPU（<$5）即可推理或 DreamBooth/LoRA 微调 | · [李宏毅：SD / DALL-E 共同套路](https://youtu.be/JbfcAaBT66U)<br>· [官方仓库](https://github.com/CompVis/latent-diffusion) |
| 2022 | [**Flow Matching**](https://arxiv.org/abs/2210.02747)<br>*Meta / Weizmann* | 提出无需模拟的连续归一化流训练范式，以更直的生成轨迹成为新一代生成模型主流基座。 | **原论文训练：** 8–32× V100/A100（约 $500–$3K）· CIFAR-10 / ImageNet-128<br>**测试/复现：** 单卡 GPU（<$5）用 TorchCFM 可复现 2D/CIFAR-10 实验 | · [李宏毅：经典影像生成方法导读 (Flow/Diffusion)](https://youtu.be/OYN_GvAqv-A)<br>· [TorchCFM 教程仓库](https://github.com/atong01/conditional-flow-matching) |
| 2022 | [**Whisper**](https://arxiv.org/abs/2212.04356)<br>*OpenAI* | 证明互联网规模弱监督预训练可获得极强鲁棒性的多语种零样本语音识别模型。 | **原论文训练（Large）：** 多节点 A100 集群（估算 $50K–$150K）· 68 万小时多语种语音<br>**测试/复现：** 普通 CPU 或单卡 GPU（免费）即可推理与 LoRA 微调 | · [官方仓库](https://github.com/openai/whisper)<br>· [李宏毅 2025：语音大模型](https://youtu.be/gkAyqoQkOSk) |
| 2022 | [**DiT**](https://arxiv.org/abs/2212.09748)<br>*UC Berkeley / NYU* | 用可扩展的 Transformer 取代扩散模型中的 U-Net，奠定现代文生图与视频生成架构蓝图。 | **原论文训练（DiT-XL/2）：** 8× A100 约 2 周（约 $5K–$10K）· ImageNet-1K（128 万张图）<br>**测试/复现：** 单卡 GPU（<$20）可在小数据集训练 DiT-S/B | · [官方仓库](https://github.com/facebookresearch/DiT)<br>· [李宏毅：图像与视频生成原理](https://youtu.be/5H2bVEmYDNg) |
| 2023 | [**VALL-E**](https://arxiv.org/abs/2301.02111)<br>*Microsoft* | 将语音合成重构为离散音频 Token 语言建模，开创 3 秒零样本声音克隆范式。 | **原论文训练：** 16× V100 约 1–2 周（估算 $5K–$10K）· 6 万小时英文语音（LibriLight）<br>**测试/复现：** 1–4 卡 GPU（约 $50）可在 LibriTTS（585h）复现社区开源版 | · [李宏毅：GPT-4o 与语音 Token 思路](https://youtu.be/CgQ3lUOpXgc)<br>· [李宏毅 2025：语音专题](https://youtu.be/gkAyqoQkOSk) |
| 2023 | [**ControlNet**](https://arxiv.org/abs/2302.05543)<br>*Stanford* | 为预训练文生图模型引入精准空间条件控制（姿态、深度、边缘等），推动 AIGC 走向工业化生产。 | **原论文训练（大规模）：** 约 600 A100 GPU 时（约 $1.2K）· 300 万图文对（中小任务 5–20 万对）<br>**测试/复现：** 单张 RTX 3090/4090（<$20）在 1–5 万条件图对即可训练 | · [官方仓库](https://github.com/lllyasviel/ControlNet)<br>· [李宏毅 GenAI 2024 课程](https://speech.ee.ntu.edu.tw/~hylee/genai/2024-spring.php) |
| 2024 | [**Sora Technical Report**](https://openai.com/index/video-generation-models-as-world-simulators/)<br>*OpenAI* | 展示时空 Patch DiT 规模化扩展可涌现连贯长视频与物理世界模拟能力。 | **原论文训练：** 未公开超大规模集群（业内估算 $10M+、千万级视频片段）<br>**测试/复现：** 闭源模型，可通过开源 DiT 视频模型（如 Wan2.1）学习复现 | · [李沐 Sora 精读 (B站)](https://www.bilibili.com/video/BV1VdcxesEAt)<br>· [李宏毅：Sora 背后原理](https://youtu.be/5H2bVEmYDNg) |
| 2024 | [**Stable Diffusion 3 (MMDiT)**](https://arxiv.org/abs/2403.03206)<br>*Stability AI* | 融合 Rectified Flow 与多模态扩散 Transformer（MMDiT），显著提升文字渲染与复杂提示遵循能力。 | **原论文训练（8B）：** 大规模 H100/A100 集群（估算 $1M+）· 10 亿+图像与合成标注<br>**测试/复现：** 单张 16–24GB GPU（免费权重）即可推理或 LoRA 微调 | · [Stability AI 官方解读](https://stability.ai/news/stable-diffusion-3-research-paper)<br>· [李宏毅：Flow 与生成策略](https://youtu.be/QbwQR9sjWbs) |
| 2025 | [**Wan2.1**](https://arxiv.org/abs/2503.20314)<br>*Alibaba* | 推出开源大规模 DiT 视频生成模型家族，兼顾消费级显卡可用性与前沿生成质量。 | **原论文训练（14B）：** 千卡级以上 GPU 集群（数百万美元级）· 十亿级清洗视频/图像数据<br>**测试/复现：** 单张 8–24GB 消费级 GPU（免费）即可本地运行 1.3B 开源模型 | · [官方仓库（含中文文档）](https://github.com/Wan-Video/Wan2.1) |

---

## 6. 3D、世界模型与具身智能

*将智能从二维屏幕延伸至三维空间、交互式世界模拟与物理机器人控制。*

| 年份 | 论文 | 行业里程碑意义 | 复现算力成本与数据 | 学习资源 |
| --- | --- | --- | --- | --- |
| 2020 | [**NeRF**](https://arxiv.org/abs/2003.08934)<br>*UC Berkeley / Google / UCSD* | 以连续神经辐射场重塑 3D 场景表征与逼真新视角合成范式。 | **原论文训练（单场景）：** 1× V100 训练 1–2 天（约 $30）· 20–100 张多视角照片<br>**测试/复现：** 单张消费级 GPU（<$1，数分钟）用 Nerfstudio 即可复现 | · [官方仓库](https://github.com/bmild/nerf)<br>· [Nerfstudio 教程文档](https://docs.nerf.studio/) |
| 2023 | [**RT-2**](https://arxiv.org/abs/2307.15818)<br>*Google DeepMind* | 正式提出视觉-语言-动作（VLA）模型范式，将互联网语义知识直接迁移至端到端机器人控制。 | **原论文训练（55B）：** 大规模 TPU 集群联合微调 PaLI-X · 13 万条真机轨迹（13 台机器人 17 个月）+ 网页 VLM 数据<br>**测试/复现：** 闭源模型，可用 OpenVLA / LeRobot 复现 VLA 路线 | · [DeepMind 官方博客](https://deepmind.google/discover/blog/rt-2-new-model-translates-vision-and-language-into-action/)<br>· [HF LeRobot 机器人框架](https://github.com/huggingface/lerobot) |
| 2023 | [**3D Gaussian Splatting (3DGS)**](https://arxiv.org/abs/2308.04079)<br>*Inria* | 以显式可微 3D 高斯替代耗时体渲染，实现高保真实时 3D 场景渲染。 | **原论文训练（单场景）：** 1× A6000/RTX 3090 训练 5–40 分钟（<$1）· 50–300 张带位姿照片<br>**测试/复现：** 单张 12GB+ GPU（免费）用手机视频 + COLMAP 即可重建 | · [官方仓库](https://github.com/graphdeco-inria/gaussian-splatting)<br>· [Awesome 3DGS 资源合集](https://github.com/MrNeRF/awesome-3D-gaussian-splatting) |
| 2024 | [**Genie**](https://arxiv.org/abs/2402.15391)<br>*Google DeepMind* | 开创从无标注互联网视频无监督学习动作可控交互式世界模型的范式。 | **原论文训练（11B）：** 256× TPUv5p 训练数周（估算 $500K+）· 20 万小时 2D 游戏视频<br>**测试/复现：** 闭源模型，社区小规模开源实现可在 1–8× A100 验证 | · [DeepMind 世界模型博客](https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/)<br>· [李宏毅：与生成视频互动](https://youtu.be/OYN_GvAqv-A) |
| 2024 | [**OpenVLA**](https://arxiv.org/abs/2406.09246)<br>*Stanford / UC Berkeley / TRI* | 确立开源 7B VLA 标杆基线，大幅降低通用机器人策略微调与研究门槛。 | **原论文训练（7B）：** 64× A100 训练 14 天（约 2.15 万 GPU 时，约 $40K–$50K）· 97 万条机器人轨迹（Open X-Embodiment）<br>**测试/复现：** 单张 A100/RTX 4090（<$10）用 50–200 条演示即可 LoRA 微调 | · [官方仓库](https://github.com/openvla/openvla)<br>· [HF LeRobot 教程](https://github.com/huggingface/lerobot) |
| 2024 | [**π0**](https://arxiv.org/abs/2410.24164)<br>*Physical Intelligence* | 结合预训练 VLM 与 Flow Matching 动作专家，实现高频率、流畅的通用灵巧操作控制。 | **原论文训练（3B）：** 多节点大规模集群 · 1 万+小时跨本体机器人演示（7 种机器人平台）<br>**测试/复现：** 单张 24GB+ GPU（<$20）可通过官方 `openpi` 微调开源权重 | · [官方仓库 (`openpi`)](https://github.com/Physical-Intelligence/openpi)<br>· [Physical Intelligence 官方博客](https://www.physicalintelligence.company/blog/pi0) |
| 2025 | [**Cosmos**](https://arxiv.org/abs/2501.03575)<br>*NVIDIA* | 开放面向物理 AI 与机器人的世界基础模型平台与视频分词器，服务仿真训练与闭环规划。 | **原论文训练：** 10,000× H100 集群训练约 3 个月（千万美元级）· 2,000 万小时清洗视频（1 亿片段）<br>**测试/复现：** 单张 H100/A100-80GB（免费权重）即可本地推理与后训练 | · [NVIDIA Cosmos 官方仓库](https://github.com/NVIDIA/Cosmos)<br>· [Cosmos-Predict1](https://github.com/nvidia-cosmos/cosmos-predict1) |
| 2025 | [**V-JEPA 2**](https://arxiv.org/abs/2506.09985)<br>*Meta FAIR / Mila* | 验证潜空间自监督视频世界模型可实现零样本物理预测与机器人操作规划。 | **原论文训练：** 大规模 H100 集群预训练 · 100 万+小时视频 + 不足 62 小时机器人交互数据微调动作头<br>**测试/复现：** 单张 A100/H100（<$20）可做零样本物理规划与动作头适配 | · [官方仓库](https://github.com/facebookresearch/vjepa2)<br>· [Meta 官方博客](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) |

---

## Star History

[![Star 历史记录](https://api.star-history.com/svg?repos=ikaijua/Awesome-AIResearch&type=Date)](https://star-history.com/#ikaijua/Awesome-AIResearch&Date)

<a href="https://www.buymeacoffee.com/AwesomeAITools" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/default-orange.png" alt="Buy Me A Coffee" height="41" width="174"></a>

如果您喜欢这个项目，可以赞赏一下支持我们，谢谢您的支持！

<img src="https://github.com/ikaijua/Awesome-AITools/assets/126046795/76df3881-cf88-4767-96e0-157a2bb8f585" width="20%" height="20%" />
