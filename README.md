<div align="center">

# Awesome AI Research — Industry Roadmap

**A curated roadmap of landmark papers that shaped modern AI, paired with categorized open-source research collections.**

**English** | [简体中文](README_ZH.md)

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

</div>

---

## About This Repository

To keep the main page high-signal and easy to follow, this repository is organized into two layers:

1. **Main README (this page)** — **Core AI Industry Roadmap Papers only**: the paradigm-defining milestone papers that trace how modern AI evolved across architectures, post-training & reasoning, agents, multimodality, generative media, and physical/embodied AI.
2. **Extended Research Collections (`docs/en/`)** — Categorized indexes of open-source implementations, research projects, datasets, benchmarks, toolkits, and learning resources across every subfield.

---

## Extended Collections

Looking for open-source projects, benchmarks, toolkits, or specialized subfield papers? Browse the categorized docs:

| Category | Description | English | 中文 |
| --- | --- | --- | --- |
| **LLM, Agents, RAG & Infrastructure** | AI Agents, RAG, distributed training frameworks, LLM benchmarks, datasets, data cleaning & learning platforms | [llm-agents-infra.md](docs/en/llm-agents-infra.md) | [中文版](docs/zh/llm-agents-infra.md) |
| **Multimodal, Vision & Video Understanding** | Multimodal LLMs, vision-language models, video understanding, detection/segmentation, OCR, 3D pose & sign language | [multimodal-vision.md](docs/en/multimodal-vision.md) | [中文版](docs/zh/multimodal-vision.md) |
| **Image & Video Generation** | Image generation/editing, video synthesis, talking face avatars, virtual try-on, restoration & super-resolution | [image-video-generation.md](docs/en/image-video-generation.md) | [中文版](docs/zh/image-video-generation.md) |
| **Audio, Speech & Music** | Text-to-Speech (TTS), visual speech processing & AI music generation | [audio-speech-music.md](docs/en/audio-speech-music.md) | [中文版](docs/zh/audio-speech-music.md) |
| **Robotics, Embodied AI, 3D & Frontier** | Robotics & embodied AI, spatial intelligence, NeRF, 3D Gaussian Splatting, 3D generation & Brain-Computer Interface | [robotics-3d-frontier.md](docs/en/robotics-3d-frontier.md) | [中文版](docs/zh/robotics-3d-frontier.md) |

---

## AI Industry Technology Roadmap

```mermaid
flowchart LR
    T["2017 Transformer"] --> S["2020-2022 Scaling & Pre-training\nGPT-3 / Scaling Laws / Chinchilla"]
    S --> A["2022-2025 Alignment & Reasoning\nInstructGPT / CoT / DPO / DeepSeek-R1 / Qwen3"]
    S --> AG["2020-2025 Retrieval & Agents\nRAG / ReAct / Toolformer / SWE-bench / GraphRAG"]
    T --> MM["2020-2024 Multimodal & Vision\nViT / CLIP / SAM / LLaVA / Gemini / SAM 2"]
    T --> GM["2020-2025 Generative Media\nDDPM / LDM / DiT / Flow Matching / Sora / Wan"]
    MM --> EM["2020-2025 3D, World Models & Embodied AI\nNeRF / 3DGS / RT-2 / pi0 / Cosmos / V-JEPA 2"]
    GM --> EM
```

### Table of Contents

- [1. Foundation Architectures & Scaling Laws](#1-foundation-architectures--scaling-laws)
- [2. Alignment, Post-Training & Reasoning](#2-alignment-post-training--reasoning)
- [3. Retrieval, Tool Use & AI Agents](#3-retrieval-tool-use--ai-agents)
- [4. Multimodal & Vision Foundation Models](#4-multimodal--vision-foundation-models)
- [5. Generative Media: Image, Video & Speech](#5-generative-media-image-video--speech)
- [6. 3D, World Models & Embodied AI](#6-3d-world-models--embodied-ai)

---

## 1. Foundation Architectures & Scaling Laws

*The architectural breakthroughs and scaling principles that enabled frontier foundation models.*

| Year | Paper | Organization | Milestone Significance | Paper |
| --- | --- | --- | --- | --- |
| 2017 | **Attention Is All You Need** (Transformer) | Google | Replaced recurrence with self-attention, establishing the universal backbone of modern AI. | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| 2018 | **BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding** | Google | Popularized the "pre-train once, fine-tune everywhere" paradigm across NLP. | [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) |
| 2020 | **Scaling Laws for Neural Language Models** | OpenAI | Revealed predictable power-law gains across compute, dataset size, and model parameters. | [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) |
| 2020 | **Language Models are Few-Shot Learners** (GPT-3) | OpenAI | Demonstrated emergent in-context learning at 175B scale without gradient updates. | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) |
| 2021 | **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity** | Google | Proved sparse Mixture-of-Experts (MoE) can scale parameter capacity at constant per-token FLOPs. | [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) |
| 2022 | **Training Compute-Optimal Large Language Models** (Chinchilla) | DeepMind | Showed earlier LLMs were undertrained and established compute-optimal token-to-parameter scaling. | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) |
| 2022 | **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** | Stanford | Unlocked fast exact attention and long-context training via GPU SRAM-aware tiling. | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) |
| 2023 | **LLaMA: Open and Efficient Foundation Language Models** | Meta | Ignited the open-weights LLM ecosystem with inference-efficient, heavily trained models. | [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) |
| 2023 | **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** | CMU / Princeton | Established selective State Space Models (SSMs) as a linear-time alternative/hybrid to attention. | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) |
| 2024 | **DeepSeek-V3 Technical Report** | DeepSeek | Demonstrated frontier-class 671B MoE performance at low training cost via MLA, auxiliary-loss-free routing, MTP, and FP8 training. | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |

---

## 2. Alignment, Post-Training & Reasoning

*Transforming base next-token predictors into helpful, aligned assistants and deep reasoning models.*

| Year | Paper | Organization | Milestone Significance | Paper |
| --- | --- | --- | --- | --- |
| 2021 | **LoRA: Low-Rank Adaptation of Large Language Models** | Microsoft | Made parameter-efficient fine-tuning (PEFT) practical on commodity hardware. | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |
| 2022 | **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models** | Google | Showed intermediate reasoning steps dramatically unlock multi-step math, logic, and symbolic reasoning. | [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) |
| 2022 | **Training language models to follow instructions with human feedback** (InstructGPT) | OpenAI | Established the SFT + RLHF post-training recipe behind ChatGPT and modern assistants. | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) |
| 2022 | **Constitutional AI: Harmlessness from AI Feedback** | Anthropic | Pioneered principle-guided self-critique and RLAIF for scalable safety alignment. | [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) |
| 2023 | **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** (DPO) | Stanford | Replaced complex RLHF/PPO pipelines with a simple, stable closed-form preference loss. | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 2024 | **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters** | UC Berkeley / DeepMind | Formalized the inference-time scaling paradigm: allocating adaptive compute at test time beats parameter scaling alone. | [arXiv:2408.03314](https://arxiv.org/abs/2408.03314) |
| 2025 | **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** | DeepSeek | Showed emergent self-verification and long-chain reasoning via pure RL (GRPO) and open distillation. | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| 2025 | **Qwen3 Technical Report** | Alibaba Qwen | Unified hybrid thinking / non-thinking modes with configurable reasoning budgets inside a single open model family. | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) |

---

## 3. Retrieval, Tool Use & AI Agents

*Connecting models to external knowledge, tools, memory, and real-world software environments.*

| Year | Paper | Organization | Milestone Significance | Paper |
| --- | --- | --- | --- | --- |
| 2020 | **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** (RAG) | Meta / UCL / NYU | Defined the Retrieval-Augmented Generation architecture that grounds LLMs in external knowledge bases. | [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) |
| 2022 | **ReAct: Synergizing Reasoning and Acting in Language Models** | Princeton / Google | Introduced the interleaved Thought-Action-Observation loop that underpins modern AI agent frameworks. | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) |
| 2023 | **Toolformer: Language Models Can Teach Themselves to Use Tools** | Meta | Demonstrated self-supervised learning of when and how to invoke external APIs and tools. | [arXiv:2302.04761](https://arxiv.org/abs/2302.04761) |
| 2023 | **Generative Agents: Interactive Simulacra of Human Behavior** | Stanford / Google | Pioneered the Memory Stream + Reflection + Planning cognitive architecture for autonomous agents. | [arXiv:2304.03442](https://arxiv.org/abs/2304.03442) |
| 2023 | **SWE-bench: Can Language Models Resolve Real-World GitHub Issues?** | Princeton | Established the industry north-star benchmark for autonomous software engineering agents. | [arXiv:2310.06770](https://arxiv.org/abs/2310.06770) |
| 2024 | **From Local to Global: A Graph RAG Approach to Query-Focused Summarization** (GraphRAG) | Microsoft | Extended RAG from local chunk lookup to graph-structured corpus-wide reasoning and summarization. | [arXiv:2404.16130](https://arxiv.org/abs/2404.16130) |

---

## 4. Multimodal & Vision Foundation Models

*Unifying vision, text, audio, and video into general-purpose perception and reasoning models.*

| Year | Paper | Organization | Milestone Significance | Paper |
| --- | --- | --- | --- | --- |
| 2020 | **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale** (ViT) | Google | Brought pure Transformers to computer vision, unifying vision and language architectures. | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) |
| 2021 | **Learning Transferable Visual Models From Natural Language Supervision** (CLIP) | OpenAI | Aligned image and text spaces via contrastive pre-training, becoming the backbone of multimodal & generative AI. | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) |
| 2022 | **Flamingo: a Visual Language Model for Few-Shot Learning** | DeepMind | Showed frozen vision encoders and LLMs can be bridged for interleaved multimodal few-shot learning. | [arXiv:2204.14198](https://arxiv.org/abs/2204.14198) |
| 2023 | **GPT-4 Technical Report** | OpenAI | Marked the industry leap to frontier-scale multimodal reasoning across professional and academic tasks. | [arXiv:2303.08774](https://arxiv.org/abs/2303.08774) |
| 2023 | **Segment Anything** (SAM) | Meta | Introduced promptable foundation models and data engines for zero-shot image segmentation. | [arXiv:2304.02643](https://arxiv.org/abs/2304.02643) |
| 2023 | **Visual Instruction Tuning** (LLaVA) | UW-Madison / Microsoft | Created the clean, reproducible recipe that catalyzed the open-source Vision-Language Model boom. | [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) |
| 2023 | **Gemini: A Family of Highly Capable Multimodal Models** | Google DeepMind | Demonstrated natively multimodal pre-training across text, image, audio, video, and code from the ground up. | [arXiv:2312.11805](https://arxiv.org/abs/2312.11805) |
| 2024 | **SAM 2: Segment Anything in Images and Videos** | Meta | Unified image and streaming video object segmentation via a memory-bank transformer architecture. | [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) |

---

## 5. Generative Media: Image, Video & Speech

*From Denoising Diffusion to DiT, Flow Matching, Video World Simulators, and Neural Speech.*

| Year | Paper | Organization | Milestone Significance | Paper |
| --- | --- | --- | --- | --- |
| 2020 | **Denoising Diffusion Probabilistic Models** (DDPM) | UC Berkeley | Launched the modern diffusion modeling wave, overtaking GANs in fidelity and stability. | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) |
| 2021 | **High-Resolution Image Synthesis with Latent Diffusion Models** (LDM / Stable Diffusion) | LMU Munich / Runway | Moved diffusion into compressed latent space, making high-res image generation accessible worldwide. | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) |
| 2022 | **Flow Matching for Generative Modeling** | Meta / Weizmann | Introduced simulation-free continuous normalizing flows with straighter trajectories, now standard in SOTA media models. | [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) |
| 2022 | **Robust Speech Recognition via Large-Scale Weak Supervision** (Whisper) | OpenAI | Proved web-scale weakly supervised training yields robust multilingual zero-shot ASR. | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| 2022 | **Scalable Diffusion Models with Transformers** (DiT) | UC Berkeley / NYU | Replaced U-Nets with scalable Transformers in diffusion, forming the blueprint for modern video & image generators. | [arXiv:2212.09748](https://arxiv.org/abs/2212.09748) |
| 2023 | **Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers** (VALL-E) | Microsoft | Reframed TTS as discrete audio-token language modeling, enabling 3-second zero-shot voice cloning. | [arXiv:2301.02111](https://arxiv.org/abs/2301.02111) |
| 2023 | **Adding Conditional Control to Text-to-Image Diffusion Models** (ControlNet) | Stanford | Unlocked precise spatial conditioning (pose, depth, edges) for production diffusion workflows. | [arXiv:2302.05543](https://arxiv.org/abs/2302.05543) |
| 2024 | **Video Generation Models as World Simulators** (Sora Technical Report) | OpenAI | Demonstrated spacetime-patch DiT scaling for coherent, physics-aware long video synthesis. | [Technical Report](https://openai.com/index/video-generation-models-as-world-simulators/) |
| 2024 | **Scaling Rectified Flow Transformers for High-Resolution Image Synthesis** (SD3 / MMDiT) | Stability AI | Combined Rectified Flow with Multimodal Diffusion Transformers (MMDiT) for superior text rendering and prompt following. | [arXiv:2403.03206](https://arxiv.org/abs/2403.03206) |
| 2025 | **Wan: Open and Advanced Large-Scale Video Generative Models** (Wan2.1) | Alibaba | Delivered an open-weights DiT video generation foundation suite bridging consumer GPUs to frontier quality. | [arXiv:2503.20314](https://arxiv.org/abs/2503.20314) |

---

## 6. 3D, World Models & Embodied AI

*Extending intelligence into 3D geometry, interactive simulation, and physical robotic control.*

| Year | Paper | Organization | Milestone Significance | Paper |
| --- | --- | --- | --- | --- |
| 2020 | **NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis** | UC Berkeley / Google / UCSD | Revolutionized 3D scene representation and photorealistic novel-view synthesis via continuous neural fields. | [arXiv:2003.08934](https://arxiv.org/abs/2003.08934) |
| 2023 | **RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control** | Google DeepMind | Coined Vision-Language-Action (VLA) models, unifying web semantic knowledge with end-to-end robot action tokens. | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 2023 | **3D Gaussian Splatting for Real-Time Radiance Field Rendering** (3DGS) | Inria | Replaced slow ray-marching with explicit differentiable 3D Gaussians for real-time high-fidelity 3D rendering. | [arXiv:2308.04079](https://arxiv.org/abs/2308.04079) |
| 2024 | **Genie: Generative Interactive Environments** | Google DeepMind | Introduced unsupervised action-controllable generative world models learned directly from unlabeled internet video. | [arXiv:2402.15391](https://arxiv.org/abs/2402.15391) |
| 2024 | **OpenVLA: An Open-Source Vision-Language-Action Model** | Stanford / UC Berkeley / TRI | Established the leading open-source 7B VLA baseline trained on diverse real-world robot manipulation data. | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 2024 | **π0: A Vision-Language-Action Flow Model for General Robot Control** | Physical Intelligence | Combined pre-trained VLMs with Flow Matching action experts for smooth, high-frequency dexterous manipulation. | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 2025 | **Cosmos World Foundation Model Platform for Physical AI** | NVIDIA | Released an open platform of physics-aware world foundation models and tokenizers for robotics & autonomous systems. | [arXiv:2501.03575](https://arxiv.org/abs/2501.03575) |
| 2025 | **V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning** | Meta FAIR / Mila | Showed latent-space self-supervised video world models enable zero-shot physical prediction and robotic planning. | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |

---

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=ikaijua/Awesome-AIResearch&type=Date)](https://star-history.com/#ikaijua/Awesome-AIResearch&Date)

<a href="https://www.buymeacoffee.com/AwesomeAITools" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/default-orange.png" alt="Buy Me A Coffee" height="41" width="174"></a>

If you find this project helpful, feel free to support us — thank you!

<img src="https://github.com/ikaijua/Awesome-AITools/assets/126046795/76df3881-cf88-4767-96e0-157a2bb8f585" width="20%" height="20%" />
