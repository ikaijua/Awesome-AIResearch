<div align="center">

# Awesome AI Research — AI 行业技术演进 Roadmap

**精选塑造现代人工智能行业技术路线的里程碑论文，并提供按领域整理的开源项目与扩展研究索引。**

[English](README.md) | **简体中文**

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

</div>

---

## 项目定位与结构

为了让主页保持高信噪比、清晰呈现行业脉络，本仓库采用**双层结构**：

1. **主 README（本页）**——**仅收录重要的行业 Roadmap 里程碑论文**：按技术演进主线精选定义范式转移的核心论文，覆盖基础架构与 Scaling Law、对齐与推理、检索与 Agent、多模态视觉、生成式媒体、3D/世界模型与具身智能六大方向。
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

| 年份 | 论文 | 机构 | 行业里程碑意义 | 论文链接 |
| --- | --- | --- | --- | --- |
| 2017 | **Attention Is All You Need** (Transformer) | Google | 以自注意力机制取代循环结构，确立了现代 AI 的统一骨干架构。 | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| 2018 | **BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding** | Google | 普及了“大规模预训练 + 下游微调”的现代 NLP 范式。 | [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) |
| 2020 | **Scaling Laws for Neural Language Models** | OpenAI | 揭示模型性能随算力、数据量与参数规模呈可预测幂律提升的规律。 | [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) |
| 2020 | **Language Models are Few-Shot Learners** (GPT-3) | OpenAI | 在 175B 规模下展现涌现的上下文学习能力（In-Context Learning），无需更新参数即可完成少样本任务。 | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) |
| 2021 | **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity** | Google | 证明稀疏混合专家（MoE）架构可在单 Token 计算量不变的前提下扩展至万亿参数。 | [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) |
| 2022 | **Training Compute-Optimal Large Language Models** (Chinchilla) | DeepMind | 指出早期大模型训练数据严重不足，确立算力最优的参数与数据配比法则。 | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) |
| 2022 | **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** | Stanford | 通过 GPU SRAM 感知的分块计算实现高速精确注意力，极大突破长上下文训练瓶颈。 | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) |
| 2023 | **LLaMA: Open and Efficient Foundation Language Models** | Meta | 以更充分的数据训练出高效开放权重模型，全面引爆开源大模型生态。 | [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) |
| 2023 | **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** | CMU / Princeton | 提出选择性状态空间模型（SSM），确立线性复杂度长序列建模与混合架构的重要路线。 | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) |
| 2024 | **DeepSeek-V3 Technical Report** | DeepSeek | 结合 MLA、无辅助损失负载均衡、多 Token 预测与 FP8 训练，以极低训练成本实现 671B 开源 MoE 第一梯队水准。 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |

---

## 2. 对齐、后训练与推理演进

*将“下一个 Token 预测器”转化为人类可用、安全对齐且具备深度思考能力的推理模型。*

| 年份 | 论文 | 机构 | 行业里程碑意义 | 论文链接 |
| --- | --- | --- | --- | --- |
| 2021 | **LoRA: Low-Rank Adaptation of Large Language Models** | Microsoft | 开创低秩自适应参数高效微调（PEFT），使大模型在消费级显卡上微调成为现实。 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |
| 2022 | **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models** | Google | 证明引导模型输出中间推理步骤（思维链）能显著激发复杂数学与逻辑推理能力。 | [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) |
| 2022 | **Training language models to follow instructions with human feedback** (InstructGPT) | OpenAI | 确立 SFT + RLHF 后训练范式，奠定 ChatGPT 及现代对话助手的核心技术路线。 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) |
| 2022 | **Constitutional AI: Harmlessness from AI Feedback** | Anthropic | 开创基于显式原则的自我批评与 RLAIF（AI 反馈强化学习），推动安全对齐规模化。 | [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) |
| 2023 | **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** (DPO) | Stanford | 用简洁稳定的闭式偏好优化损失替代复杂 RLHF/PPO 流程，成为开源对齐主流方案。 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 2024 | **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters** | UC Berkeley / DeepMind | 系统形式化“测试时计算扩展（Test-Time Compute）”范式：按难度动态分配推理算力比单纯增大参数更高效。 | [arXiv:2408.03314](https://arxiv.org/abs/2408.03314) |
| 2025 | **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** | DeepSeek | 证明纯强化学习（GRPO）即可涌现自我验证与长链反思推理，并通过开源蒸馏普及推理模型。 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| 2025 | **Qwen3 Technical Report** | Alibaba Qwen | 在单一模型族内融合思考/非思考双模式与可配置思考预算，推动混合推理成为行业新范式。 | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) |

---

## 3. 检索增强、工具调用与 AI Agent

*让模型走出静态对话，连接外部知识、工具 API、长期记忆与真实软件工程环境。*

| 年份 | 论文 | 机构 | 行业里程碑意义 | 论文链接 |
| --- | --- | --- | --- | --- |
| 2020 | **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** (RAG) | Meta / UCL / NYU | 正式确立检索增强生成（RAG）架构，为大模型接入实时与私有知识库奠定基础。 | [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) |
| 2022 | **ReAct: Synergizing Reasoning and Acting in Language Models** | Princeton / Google | 提出“思考-行动-观察”交替循环，成为现代 AI Agent 框架的核心设计模式。 | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) |
| 2023 | **Toolformer: Language Models Can Teach Themselves to Use Tools** | Meta | 展示语言模型可通过自监督方式自主学习何时以及如何调用外部 API 与工具。 | [arXiv:2302.04761](https://arxiv.org/abs/2302.04761) |
| 2023 | **Generative Agents: Interactive Simulacra of Human Behavior** | Stanford / Google | 提出“记忆流 + 反思 + 规划”的智能体认知架构，深刻影响后续自主 Agent 系统设计。 | [arXiv:2304.03442](https://arxiv.org/abs/2304.03442) |
| 2023 | **SWE-bench: Can Language Models Resolve Real-World GitHub Issues?** | Princeton | 建立真实软件工程任务评测北极星基准，驱动 Coding Agent 技术高速演进。 | [arXiv:2310.06770](https://arxiv.org/abs/2310.06770) |
| 2024 | **From Local to Global: A Graph RAG Approach to Query-Focused Summarization** (GraphRAG) | Microsoft | 将 RAG 从局部切片检索扩展到基于知识图谱与社区摘要的全局语料级推理。 | [arXiv:2404.16130](https://arxiv.org/abs/2404.16130) |

---

## 4. 多模态与视觉基础模型

*打通图像、文本、音频与视频，迈向通用的开放世界感知与多模态理解。*

| 年份 | 论文 | 机构 | 行业里程碑意义 | 论文链接 |
| --- | --- | --- | --- | --- |
| 2020 | **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale** (ViT) | Google | 将纯 Transformer 引入计算机视觉，实现视觉与语言模型架构的大一统。 | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) |
| 2021 | **Learning Transferable Visual Models From Natural Language Supervision** (CLIP) | OpenAI | 通过图文对比学习对齐视觉与语言表征空间，成为多模态理解与文生图模型的核心基石。 | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) |
| 2022 | **Flamingo: a Visual Language Model for Few-Shot Learning** | DeepMind | 证明冻结视觉编码器与语言模型可高效桥接，实现图文交错少样本学习。 | [arXiv:2204.14198](https://arxiv.org/abs/2204.14198) |
| 2023 | **GPT-4 Technical Report** | OpenAI | 标志通用多模态大模型在复杂推理与专业考试能力上实现跨代跃升。 | [arXiv:2303.08774](https://arxiv.org/abs/2303.08774) |
| 2023 | **Segment Anything** (SAM) | Meta | 提出可提示图像分割基础模型与数据引擎，实现零样本通用视觉分割。 | [arXiv:2304.02643](https://arxiv.org/abs/2304.02643) |
| 2023 | **Visual Instruction Tuning** (LLaVA) | UW-Madison / Microsoft | 以简洁可复现的视觉指令微调方案引爆开源视觉语言模型（VLM）浪潮。 | [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) |
| 2023 | **Gemini: A Family of Highly Capable Multimodal Models** | Google DeepMind | 展示了从预训练阶段原生统一文本、图像、音频、视频与代码的多模态架构路线。 | [arXiv:2312.11805](https://arxiv.org/abs/2312.11805) |
| 2024 | **SAM 2: Segment Anything in Images and Videos** | Meta | 通过流式记忆库 Transformer 统一图像与视频目标分割追踪。 | [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) |

---

## 5. 生成式媒体：图像、视频与语音

*从扩散模型到 DiT、Flow Matching、视频世界模拟器与神经语音合成的技术演进。*

| 年份 | 论文 | 机构 | 行业里程碑意义 | 论文链接 |
| --- | --- | --- | --- | --- |
| 2020 | **Denoising Diffusion Probabilistic Models** (DDPM) | UC Berkeley | 开启现代扩散生成模型浪潮，在生成质量与训练稳定性上全面超越 GAN。 | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) |
| 2021 | **High-Resolution Image Synthesis with Latent Diffusion Models** (LDM / Stable Diffusion) | LMU Munich / Runway | 将扩散过程迁移至压缩潜空间，大幅降低算力门槛，引爆开源 AIGC 生态。 | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) |
| 2022 | **Flow Matching for Generative Modeling** | Meta / Weizmann | 提出无需模拟的连续归一化流训练范式，以更直的生成轨迹成为新一代生成模型主流基座。 | [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) |
| 2022 | **Robust Speech Recognition via Large-Scale Weak Supervision** (Whisper) | OpenAI | 证明互联网规模弱监督预训练可获得极强鲁棒性的多语种零样本语音识别模型。 | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| 2022 | **Scalable Diffusion Models with Transformers** (DiT) | UC Berkeley / NYU | 用可扩展的 Transformer 取代扩散模型中的 U-Net，奠定现代文生图与视频生成架构蓝图。 | [arXiv:2212.09748](https://arxiv.org/abs/2212.09748) |
| 2023 | **Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers** (VALL-E) | Microsoft | 将语音合成重构为离散音频 Token 语言建模，开创 3 秒零样本声音克隆范式。 | [arXiv:2301.02111](https://arxiv.org/abs/2301.02111) |
| 2023 | **Adding Conditional Control to Text-to-Image Diffusion Models** (ControlNet) | Stanford | 为预训练文生图模型引入精准空间条件控制（姿态、深度、边缘等），推动 AIGC 走向工业化生产。 | [arXiv:2302.05543](https://arxiv.org/abs/2302.05543) |
| 2024 | **Video Generation Models as World Simulators** (Sora Technical Report) | OpenAI | 展示时空 Patch DiT 规模化扩展可涌现连贯长视频与物理世界模拟能力。 | [Technical Report](https://openai.com/index/video-generation-models-as-world-simulators/) |
| 2024 | **Scaling Rectified Flow Transformers for High-Resolution Image Synthesis** (SD3 / MMDiT) | Stability AI | 融合 Rectified Flow 与多模态扩散 Transformer（MMDiT），显著提升文字渲染与复杂提示遵循能力。 | [arXiv:2403.03206](https://arxiv.org/abs/2403.03206) |
| 2025 | **Wan: Open and Advanced Large-Scale Video Generative Models** (Wan2.1) | Alibaba | 推出开源大规模 DiT 视频生成模型家族，兼顾消费级显卡可用性与前沿生成质量。 | [arXiv:2503.20314](https://arxiv.org/abs/2503.20314) |

---

## 6. 3D、世界模型与具身智能

*将智能从二维屏幕延伸至三维空间、交互式世界模拟与物理机器人控制。*

| 年份 | 论文 | 机构 | 行业里程碑意义 | 论文链接 |
| --- | --- | --- | --- | --- |
| 2020 | **NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis** | UC Berkeley / Google / UCSD | 以连续神经辐射场重塑 3D 场景表征与逼真新视角合成范式。 | [arXiv:2003.08934](https://arxiv.org/abs/2003.08934) |
| 2023 | **RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control** | Google DeepMind | 正式提出视觉-语言-动作（VLA）模型范式，将互联网语义知识直接迁移至端到端机器人控制。 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 2023 | **3D Gaussian Splatting for Real-Time Radiance Field Rendering** (3DGS) | Inria | 以显式可微 3D 高斯替代耗时体渲染，实现高保真实时 3D 场景渲染。 | [arXiv:2308.04079](https://arxiv.org/abs/2308.04079) |
| 2024 | **Genie: Generative Interactive Environments** | Google DeepMind | 开创从无标注互联网视频无监督学习动作可控交互式世界模型的范式。 | [arXiv:2402.15391](https://arxiv.org/abs/2402.15391) |
| 2024 | **OpenVLA: An Open-Source Vision-Language-Action Model** | Stanford / UC Berkeley / TRI | 确立开源 7B VLA 标杆基线，大幅降低通用机器人策略微调与研究门槛。 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 2024 | **π0: A Vision-Language-Action Flow Model for General Robot Control** | Physical Intelligence | 结合预训练 VLM 与 Flow Matching 动作专家，实现高频率、流畅的通用灵巧操作控制。 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 2025 | **Cosmos World Foundation Model Platform for Physical AI** | NVIDIA | 开放面向物理 AI 与机器人的世界基础模型平台与视频分词器，服务仿真训练与闭环规划。 | [arXiv:2501.03575](https://arxiv.org/abs/2501.03575) |
| 2025 | **V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning** | Meta FAIR / Mila | 验证潜空间自监督视频世界模型可实现零样本物理预测与机器人操作规划。 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |

---

## Star History

[![Star 历史记录](https://api.star-history.com/svg?repos=ikaijua/Awesome-AIResearch&type=Date)](https://star-history.com/#ikaijua/Awesome-AIResearch&Date)

<a href="https://www.buymeacoffee.com/AwesomeAITools" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/default-orange.png" alt="Buy Me A Coffee" height="41" width="174"></a>

如果您喜欢这个项目，可以赞赏一下支持我们，谢谢您的支持！

<img src="https://github.com/ikaijua/Awesome-AITools/assets/126046795/76df3881-cf88-4767-96e0-157a2bb8f585" width="20%" height="20%" />
