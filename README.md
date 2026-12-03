<div align="center">

# Awesome AI Research — Industry Roadmap

**A curated roadmap of landmark papers that shaped modern AI — with reproduction compute/data estimates, English learning resources, and categorized open-source collections.**

**English** | [简体中文](README_ZH.md)

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

</div>

---

## About This Repository

To keep the main page high-signal and easy to follow, this repository is organized into two layers:

1. **Main README (this page)** — **Core AI Industry Roadmap Papers only**: 50 paradigm-defining milestone papers tracing how modern AI evolved, complete with **reproduction compute/cost & data scale** and **curated English learning resources**.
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

> **Reproduction Cost Legend:**
> - **Full**: Hardware, cloud-equivalent cost estimate (based on reported GPU/TPU hours), and dataset scale required to train from scratch as in the paper.
> - **Test / Repro**: Practical lower-cost setup to test, fine-tune, or reproduce core findings at small scale (or via open weights / APIs).
>
> **Top English Learning Hubs:** [Andrej Karpathy — Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI) · [Stanford CS336 (LM from Scratch)](https://stanford-cs336.github.io/spring2025/) · [Stanford CS224N](https://web.stanford.edu/class/cs224n/) · [Stanford CS231N](https://cs231n.stanford.edu/) · [Lilian Weng's Lil'Log](https://lilianweng.github.io/) · [MIT 6.S184 (Flow & Diffusion)](https://diffusion.csail.mit.edu/) · [Hugging Face Courses](https://huggingface.co/learn/nlp-course/chapter1/1)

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

| Year | Paper | Milestone Significance | Compute & Data (Repro) | Learning Resources |
| --- | --- | --- | --- | --- |
| 2017 | [**Attention Is All You Need**](https://arxiv.org/abs/1706.03762) (Transformer)<br>*Google* | Replaced recurrence with self-attention, establishing the universal backbone of modern AI. | **Full:** 8× P100, 3.5d (~$500) · WMT 4.5M pairs<br>**Repro:** 1× consumer GPU (<$5) on small corpus | · [3Blue1Brown Video](https://www.youtube.com/watch?v=eMlx5fFNoYc)<br>· [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)<br>· [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) |
| 2018 | [**BERT**](https://arxiv.org/abs/1810.04805)<br>*Google* | Popularized the "pre-train once, fine-tune everywhere" paradigm across NLP. | **Full:** 16–64 TPU v3, 4d (~$7K) · 3.3B words (BooksCorpus + Wiki)<br>**Repro:** 1× GPU (<$10) for fine-tuning / small MLM | · [The Illustrated BERT](https://jalammar.github.io/illustrated-bert/)<br>· [HF NLP Course](https://huggingface.co/learn/nlp-course/chapter1/1)<br>· [Stanford CS224N](https://web.stanford.edu/class/cs224n/) |
| 2020 | [**Scaling Laws for Neural Language Models**](https://arxiv.org/abs/2001.08361)<br>*OpenAI* | Revealed predictable power-law gains across compute, dataset size, and model parameters. | **Full:** Multi-run sweep up to 1.5B (~$50K–$100K) · WebText2 (22B tokens)<br>**Repro:** 1–8× GPUs (~$100–$1K) for 10M–300M scaling curves | · [Stanford CS336](https://stanford-cs336.github.io/spring2025/)<br>· [Karpathy: Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI) |
| 2020 | [**GPT-3: Language Models are Few-Shot Learners**](https://arxiv.org/abs/2005.14165)<br>*OpenAI* | Demonstrated emergent in-context learning at 175B scale without gradient updates. | **Full:** ~3.14e23 FLOPs (~$4M–$5M est.) · 300B tokens<br>**Repro:** 1× GPU (<$5) to build nanoGPT from scratch | · [Karpathy: Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)<br>· [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) |
| 2021 | [**Switch Transformers**](https://arxiv.org/abs/2101.03961)<br>*Google* | Proved sparse Mixture-of-Experts (MoE) can scale parameter capacity at constant per-token FLOPs. | **Full:** 32–256 TPU cores (tens of $K for 1.6T) · C4 (750GB)<br>**Repro:** 1–4× GPUs (~$20) for small 8-expert MoE | · [HF Blog: Mixture of Experts Explained](https://huggingface.co/blog/moe)<br>· [Stanford CS336](https://stanford-cs336.github.io/spring2025/) |
| 2022 | [**Chinchilla: Compute-Optimal LLMs**](https://arxiv.org/abs/2203.15556)<br>*DeepMind* | Showed earlier LLMs were undertrained and established compute-optimal token-to-parameter scaling (~20 tokens/param). | **Full:** 400+ models + 70B run (~$2M+ est.) · 1.4T tokens (MassiveText)<br>**Repro:** 4–8× GPUs (~$200) for isoFLOP curves at <1B scale | · [DeepMind Official Blog](https://deepmind.google/discover/blog/an-empirical-analysis-of-compute-optimal-large-language-model-training/)<br>· [Stanford CS336](https://stanford-cs336.github.io/spring2025/) |
| 2022 | [**FlashAttention**](https://arxiv.org/abs/2205.14135)<br>*Stanford* | Unlocked fast exact attention and long-context training via GPU SRAM-aware tiling. | **Full:** 1–8× A100 (~$100–$1K) · GPT-2 / LRA benchmarks<br>**Repro:** 1× Ampere/Hopper GPU (<$5) to benchmark kernels | · [Official Repo](https://github.com/Dao-AILab/flash-attention)<br>· [Stanford CS336](https://stanford-cs336.github.io/spring2025/) |
| 2023 | [**LLaMA**](https://arxiv.org/abs/2302.13971)<br>*Meta* | Ignited the open-weights LLM ecosystem with inference-efficient, heavily trained models. | **Full (65B):** 2,048× A100-80GB, 21d (~1M GPU-hrs, ~$2M–$3M) · 1.4T tokens<br>**Repro:** 1× 24GB GPU to run/fine-tune 7B/8B open weights | · [Official Repo](https://github.com/meta-llama/llama)<br>· [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) |
| 2023 | [**Mamba**](https://arxiv.org/abs/2312.00752)<br>*CMU / Princeton* | Established selective State Space Models (SSMs) as a linear-time alternative/hybrid to attention. | **Full (2.8B):** ~8× A100 weeks (~$20K–$50K) · 300B tokens (The Pile)<br>**Repro:** 1× GPU (<$10) for 130M model or inference benchmark | · [Official Repo](https://github.com/state-spaces/mamba)<br>· [Lil'Log: Transformer Family v2](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) |
| 2024 | [**DeepSeek-V3 Technical Report**](https://arxiv.org/abs/2412.19437)<br>*DeepSeek* | Demonstrated frontier-class 671B MoE performance at low training cost via MLA, auxiliary-loss-free routing, MTP, and FP8 training. | **Full:** 2.788M H800 GPU-hrs (~$5.58M) · 14.8T tokens<br>**Repro:** 8× H200 / cloud API for inference; 1–8× GPU for small MLA/MoE tests | · [Official Repo](https://github.com/deepseek-ai/DeepSeek-V3)<br>· [vLLM Inference](https://github.com/vllm-project/vllm) |

---

## 2. Alignment, Post-Training & Reasoning

*Transforming base next-token predictors into helpful, aligned assistants and deep reasoning models.*

| Year | Paper | Milestone Significance | Compute & Data (Repro) | Learning Resources |
| --- | --- | --- | --- | --- |
| 2021 | [**LoRA**](https://arxiv.org/abs/2106.09685)<br>*Microsoft* | Made parameter-efficient fine-tuning (PEFT) practical on commodity hardware. | **Full:** 1–8× V100/A100 (<$100) · GLUE / E2E / WikiSQL<br>**Repro:** 1× 16–24GB GPU (<$2) to LoRA fine-tune 7B–8B LLMs | · [Official Repo](https://github.com/microsoft/LoRA)<br>· [HF PEFT LoRA Guide](https://huggingface.co/docs/peft/conceptual_guides/lora)<br>· [Sebastian Raschka Tips](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) |
| 2022 | [**Chain-of-Thought Prompting**](https://arxiv.org/abs/2201.11903)<br>*Google* | Showed intermediate reasoning steps dramatically unlock multi-step math, logic, and symbolic reasoning. | **Full / Test:** Inference/prompting only (<$20 API cost) · GSM8K, SVAMP, BBH (few-shot)<br>**Repro:** Any LLM API or local 7B+ model | · [Google Research Blog](https://research.google/blog/language-models-perform-reasoning-via-chain-of-thought/)<br>· [Lil'Log: Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) |
| 2022 | [**InstructGPT (RLHF)**](https://arxiv.org/abs/2203.02155)<br>*OpenAI* | Established the SFT + RLHF post-training recipe behind ChatGPT and modern assistants. | **Full (175B):** ~60× A100 days post-training (~$10K+ plus human labeling) · 13K SFT + 33K RM + 31K PPO prompts<br>**Repro:** 1–4× A100 (<$50) on 1B–7B models via TRL | · [OpenAI Official Blog](https://openai.com/index/instruction-following/)<br>· [HF Blog: Illustrating RLHF](https://huggingface.co/blog/rlhf)<br>· [Karpathy: Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI) |
| 2022 | [**Constitutional AI**](https://arxiv.org/abs/2212.08073)<br>*Anthropic* | Pioneered principle-guided self-critique and RLAIF for scalable safety alignment. | **Full (52B):** Large cluster post-training · ~180K AI-generated critique/preference pairs<br>**Repro:** 1–4× GPUs + LLM judge API (<$50) on 7B models | · [Anthropic Research Blog](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)<br>· [HF Blog: Illustrating RLHF](https://huggingface.co/blog/rlhf) |
| 2023 | [**DPO**](https://arxiv.org/abs/2305.18290)<br>*Stanford* | Replaced complex RLHF/PPO pipelines with a simple, stable closed-form preference loss. | **Full (6B):** 4–8× A100, several hours (<$100) · IMDb / Anthropic HH / TL;DR (~10K–160K pairs)<br>**Repro:** 1× 24GB GPU (<$5) with QLoRA + TRL DPOTrainer | · [HF Blog: Fine-tune Llama with DPO](https://huggingface.co/blog/dpo-trl)<br>· [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) |
| 2024 | [**Scaling LLM Test-Time Compute**](https://arxiv.org/abs/2408.03314)<br>*UC Berkeley / DeepMind* | Formalized inference-time scaling: allocating adaptive compute at test time beats parameter scaling alone. | **Full:** Inference + PRM training on PaLM 2-S (~$5K–$20K est.) · MATH / GSM8K<br>**Repro:** 1× GPU (<$20) using Best-of-N / Beam Search on 7B models | · [HF Blog: Scaling Test-Time Compute](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute) |
| 2025 | [**DeepSeek-R1**](https://arxiv.org/abs/2501.12948)<br>*DeepSeek* | Showed emergent self-verification and long-chain reasoning via pure RL (GRPO) and open distillation. | **Full (671B):** Built on V3 + large-scale RL (~$100K–$500K+ post-train est.) · 800K SFT + RL prompts<br>**Repro:** 1–8× A100 (<$100) for 1.5B–7B GRPO via Open-R1 | · [Official Repo](https://github.com/deepseek-ai/DeepSeek-R1)<br>· [HF Open-R1](https://github.com/huggingface/open-r1)<br>· [Sebastian Raschka: Reasoning LLMs](https://sebastianraschka.com/blog/2025/understanding-reasoning-llms.html) |
| 2025 | [**Qwen3 Technical Report**](https://arxiv.org/abs/2505.09388)<br>*Alibaba Qwen* | Unified hybrid thinking / non-thinking modes with configurable reasoning budgets inside a single open model family. | **Full (up to 235B MoE):** Frontier cluster ($M-scale) · 36T multilingual tokens<br>**Repro:** 1× 8–24GB GPU to run/fine-tune Qwen3-0.6B–14B open weights | · [Official Repo](https://github.com/QwenLM/Qwen3)<br>· [Qwen3 Official Blog](https://qwenlm.github.io/blog/qwen3/) |

---

## 3. Retrieval, Tool Use & AI Agents

*Connecting models to external knowledge, tools, memory, and real-world software environments.*

| Year | Paper | Milestone Significance | Compute & Data (Repro) | Learning Resources |
| --- | --- | --- | --- | --- |
| 2020 | [**RAG**](https://arxiv.org/abs/2005.11401)<br>*Meta / UCL / NYU* | Defined the Retrieval-Augmented Generation architecture that grounds LLMs in external knowledge bases. | **Full:** 8× V100, ~1–2d (~$200) · 21M Wikipedia chunks + QA datasets<br>**Repro:** CPU or 1× GPU (<$5) with FAISS + any LLM | · [Meta AI Official Blog](https://ai.meta.com/blog/retrieval-augmented-generation-streamlining-the-creation-of-intelligent-natural-language-processing-models/)<br>· [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/) |
| 2022 | [**ReAct**](https://arxiv.org/abs/2210.03629)<br>*Princeton / Google* | Introduced the interleaved Thought-Action-Observation loop that underpins modern AI agent frameworks. | **Full / Test:** Inference/prompting only (<$20 API cost) · HotpotQA, Fever, ALFWorld, WebShop<br>**Repro:** Any LLM API + Wikipedia/tool harness | · [Project Page](https://react-lm.github.io/)<br>· [Lil'Log: LLM Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)<br>· [HF Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) |
| 2023 | [**Toolformer**](https://arxiv.org/abs/2302.04761)<br>*Meta* | Demonstrated self-supervised learning of when and how to invoke external APIs and tools. | **Full (6.7B):** 8× A100, ~1–2d (~$300–$500) · CCNet subset + self-generated API traces<br>**Repro:** 1× A100 (<$20) fine-tuning 7B model on tool traces | · [Lil'Log: LLM Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)<br>· [HF Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) |
| 2023 | [**Generative Agents**](https://arxiv.org/abs/2304.03442)<br>*Stanford / Google* | Pioneered the Memory Stream + Reflection + Planning cognitive architecture for autonomous agents. | **Full / Test:** API-only (~$1K for 25 agents × 2 sim days on GPT-3.5)<br>**Repro:** Local 7B/8B LLM or <$5 API for 2–3 agents | · [Official Repo](https://github.com/joonspk-research/generative_agents)<br>· [Lil'Log: LLM Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) |
| 2023 | [**SWE-bench**](https://arxiv.org/abs/2310.06770)<br>*Princeton* | Established the industry north-star benchmark for autonomous software engineering agents. | **Full / Eval:** Docker host (16+ CPU, 120GB+ disk) + LLM API ($50–$500 per 500-task Verified run)<br>**Repro:** Free harness + small subset (10–50 tasks, <$10) | · [Official Repo](https://github.com/SWE-bench/SWE-bench)<br>· [HF Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) |
| 2024 | [**GraphRAG**](https://arxiv.org/abs/2404.16130)<br>*Microsoft* | Extended RAG from local chunk lookup to graph-structured corpus-wide reasoning and summarization. | **Full / Test:** Indexing + query API cost (~$5–$50 per 1M-token corpus on GPT-4o-mini)<br>**Repro:** Local LLM or <$5 API on sample dataset | · [Official Repo](https://github.com/microsoft/graphrag)<br>· [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/) |

---

## 4. Multimodal & Vision Foundation Models

*Unifying vision, text, audio, and video into general-purpose perception and reasoning models.*

| Year | Paper | Milestone Significance | Compute & Data (Repro) | Learning Resources |
| --- | --- | --- | --- | --- |
| 2020 | [**ViT**](https://arxiv.org/abs/2010.11929)<br>*Google* | Brought pure Transformers to computer vision, unifying vision and language architectures. | **Full (ViT-H/14):** 2.5K TPUv3 core-days (~$20K–$30K) · JFT-300M + ImageNet<br>**Repro:** 1× GPU (<$10) to train/fine-tune ViT-Tiny/Base on CIFAR/ImageNet | · [Google Research Blog](https://research.google/blog/transformers-for-image-recognition-at-scale/)<br>· [Stanford CS231N](https://cs231n.stanford.edu/)<br>· [HF Computer Vision Course](https://huggingface.co/learn/computer-vision-course/unit0/welcome/welcome) |
| 2021 | [**CLIP**](https://arxiv.org/abs/2103.00020)<br>*OpenAI* | Aligned image and text spaces via contrastive pre-training, becoming the backbone of multimodal & generative AI. | **Full (ViT-L/14):** 256× V100, 12d (~$100K–$150K) · 400M image-text pairs (WIT)<br>**Repro:** 1× GPU (<$20) for zero-shot eval or small OpenCLIP training | · [OpenAI Official Blog](https://openai.com/index/clip/)<br>· [Stanford CS231N](https://cs231n.stanford.edu/) |
| 2022 | [**Flamingo**](https://arxiv.org/abs/2204.14198)<br>*DeepMind* | Showed frozen vision encoders and LLMs can be bridged for interleaved multimodal few-shot learning. | **Full (80B):** 1,536× TPUv4, 15d (~$500K+ est.) · M3W (43M web pages) + 1.8B image-text pairs<br>**Repro:** 4–8× A100 (~$500) via OpenFlamingo 3B/9B | · [DeepMind Official Blog](https://deepmind.google/discover/blog/tackling-multiple-tasks-with-a-single-visual-language-model/)<br>· [HF Computer Vision Course](https://huggingface.co/learn/computer-vision-course/unit0/welcome/welcome) |
| 2023 | [**GPT-4 Technical Report**](https://arxiv.org/abs/2303.08774)<br>*OpenAI* | Marked the industry leap to frontier-scale multimodal reasoning across professional and academic tasks. | **Full:** Undisclosed frontier cluster (est. >$50M–$100M, >10T tokens)<br>**Repro:** Closed weights; API evaluation only | · [OpenAI GPT-4 Research](https://openai.com/index/gpt-4-research/)<br>· [Karpathy: Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI) |
| 2023 | [**Segment Anything (SAM)**](https://arxiv.org/abs/2304.02643)<br>*Meta* | Introduced promptable foundation models and data engines for zero-shot image segmentation. | **Full:** 256× A100, 68h (~17K GPU-hrs, ~$35K) · SA-1B (11M images, 1.1B masks)<br>**Repro:** 1× 8–16GB GPU (free) for zero-shot inference / LoRA fine-tune | · [Official Repo](https://github.com/facebookresearch/segment-anything)<br>· [Meta AI Official Blog](https://ai.meta.com/blog/segment-anything-foundation-model-image-segmentation/) |
| 2023 | [**LLaVA**](https://arxiv.org/abs/2304.08485)<br>*UW-Madison / Microsoft* | Created the clean, reproducible recipe that catalyzed the open-source Vision-Language Model boom. | **Full (13B):** 8× A100-80GB, ~14h (~$200–$300) · 595K pretrain + 158K instruct pairs<br>**Repro:** 1× 24GB GPU (<$20) for 7B LoRA training | · [Official Repo](https://github.com/haotian-liu/LLaVA)<br>· [Stanford CS231N](https://cs231n.stanford.edu/) |
| 2023 | [**Gemini**](https://arxiv.org/abs/2312.11805)<br>*Google DeepMind* | Demonstrated natively multimodal pre-training across text, image, audio, video, and code from the ground up. | **Full:** Undisclosed TPUv4/v5e frontier cluster ($10M–$100M+ est.) · proprietary multimodal corpus<br>**Repro:** Closed weights; API evaluation only | · [Google DeepMind Gemini](https://deepmind.google/technologies/gemini/) |
| 2024 | [**SAM 2**](https://arxiv.org/abs/2408.00714)<br>*Meta* | Unified image and streaming video object segmentation via a memory-bank transformer architecture. | **Full:** 256× A100, 108h (~27.6K GPU-hrs, ~$55K) · SA-V (51K videos, 600K+ masklets) + SA-1B<br>**Repro:** 1× 12–24GB GPU (free) for real-time video inference | · [Official Repo](https://github.com/facebookresearch/sam2)<br>· [Meta AI Official Blog](https://ai.meta.com/blog/segment-anything-2/) |

---

## 5. Generative Media: Image, Video & Speech

*From Denoising Diffusion to DiT, Flow Matching, Video World Simulators, and Neural Speech.*

| Year | Paper | Milestone Significance | Compute & Data (Repro) | Learning Resources |
| --- | --- | --- | --- | --- |
| 2020 | [**DDPM**](https://arxiv.org/abs/2006.11239)<br>*UC Berkeley* | Launched the modern diffusion modeling wave, overtaking GANs in fidelity and stability. | **Full:** 8× TPUv3 cores, ~10h–2d (~$100–$500) · CIFAR-10 / CelebA-HQ / LSUN<br>**Repro:** 1× consumer GPU (<$5) on MNIST/CIFAR-10 | · [Lil'Log: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)<br>· [HF Diffusion Models Class](https://github.com/huggingface/diffusion-models-class)<br>· [MIT 6.S184](https://diffusion.csail.mit.edu/) |
| 2021 | [**Latent Diffusion / Stable Diffusion**](https://arxiv.org/abs/2112.10752)<br>*LMU Munich / Runway* | Moved diffusion into compressed latent space, making high-res image generation accessible worldwide. | **Full (SD 1.4):** ~150K A100 GPU-hrs (~$300K–$600K) · LAION-2B / Aesthetics<br>**Repro:** 1× 8–16GB GPU (<$5) for inference or DreamBooth/LoRA | · [The Illustrated Stable Diffusion](https://jalammar.github.io/illustrated-stable-diffusion/)<br>· [Official Repo](https://github.com/CompVis/latent-diffusion)<br>· [HF Diffusion Models Class](https://github.com/huggingface/diffusion-models-class) |
| 2022 | [**Flow Matching**](https://arxiv.org/abs/2210.02747)<br>*Meta / Weizmann* | Introduced simulation-free continuous normalizing flows with straighter trajectories, now standard in SOTA media models. | **Full:** 8–32× V100/A100 (~$500–$3K) · CIFAR-10 / ImageNet-128<br>**Repro:** 1× GPU (<$5) on 2D/CIFAR-10 via TorchCFM | · [MIT 6.S184: Flow Matching & Diffusion](https://diffusion.csail.mit.edu/)<br>· [TorchCFM Tutorial Repo](https://github.com/atong01/conditional-flow-matching) |
| 2022 | [**Whisper**](https://arxiv.org/abs/2212.04356)<br>*OpenAI* | Proved web-scale weakly supervised training yields robust multilingual zero-shot ASR. | **Full (Large):** Multi-node A100 cluster (~$50K–$150K est.) · 680K hours multilingual audio<br>**Repro:** 1× CPU/GPU (free) for inference or LoRA fine-tuning | · [Official Repo](https://github.com/openai/whisper)<br>· [HF Audio Course](https://huggingface.co/learn/audio-course/chapter1/introduction) |
| 2022 | [**DiT**](https://arxiv.org/abs/2212.09748)<br>*UC Berkeley / NYU* | Replaced U-Nets with scalable Transformers in diffusion, forming the blueprint for modern video & image generators. | **Full (DiT-XL/2):** 8× A100, ~2 weeks (~$5K–$10K) · ImageNet-1K (1.28M images)<br>**Repro:** 1× GPU (<$20) for DiT-S/B on small datasets | · [Official Repo](https://github.com/facebookresearch/DiT)<br>· [MIT 6.S184](https://diffusion.csail.mit.edu/) |
| 2023 | [**VALL-E**](https://arxiv.org/abs/2301.02111)<br>*Microsoft* | Reframed TTS as discrete audio-token language modeling, enabling 3-second zero-shot voice cloning. | **Full:** 16× V100, ~1–2 weeks (~$5K–$10K est.) · 60K hours English speech (LibriLight)<br>**Repro:** 1–4× GPU (~$50) on LibriTTS (585h) via open repos | · [HF Audio Course](https://huggingface.co/learn/audio-course/chapter1/introduction) |
| 2023 | [**ControlNet**](https://arxiv.org/abs/2302.05543)<br>*Stanford* | Unlocked precise spatial conditioning (pose, depth, edges) for production diffusion workflows. | **Full (large):** ~600 A100 GPU-hrs (~$1.2K) · 3M image-caption pairs (50K–200K for smaller tasks)<br>**Repro:** 1× RTX 3090/4090 (<$20) on 10K–50K condition pairs | · [Official Repo](https://github.com/lllyasviel/ControlNet)<br>· [HF Diffusion Models Class](https://github.com/huggingface/diffusion-models-class) |
| 2024 | [**Sora Technical Report**](https://openai.com/index/video-generation-models-as-world-simulators/)<br>*OpenAI* | Demonstrated spacetime-patch DiT scaling for coherent, physics-aware long video synthesis. | **Full:** Undisclosed frontier cluster (est. $10M+, tens of millions of videos)<br>**Repro:** Closed weights; study architecture via open DiT video repos (e.g., Wan2.1) | · [MIT 6.S184](https://diffusion.csail.mit.edu/)<br>· [DiT Official Repo](https://github.com/facebookresearch/DiT)<br>· [Wan2.1 Open DiT](https://github.com/Wan-Video/Wan2.1) |
| 2024 | [**Stable Diffusion 3 (MMDiT)**](https://arxiv.org/abs/2403.03206)<br>*Stability AI* | Combined Rectified Flow with Multimodal Diffusion Transformers (MMDiT) for superior text rendering and prompt following. | **Full (8B):** Large multi-node H100/A100 cluster (~$1M+ est.) · 1B+ images + synthetic captions<br>**Repro:** 1× 16–24GB GPU (free) for open-weights inference / LoRA | · [Stability AI Research Blog](https://stability.ai/news/stable-diffusion-3-research-paper)<br>· [MIT 6.S184](https://diffusion.csail.mit.edu/) |
| 2025 | [**Wan2.1**](https://arxiv.org/abs/2503.20314)<br>*Alibaba* | Delivered an open-weights DiT video generation foundation suite bridging consumer GPUs to frontier quality. | **Full (14B):** Frontier GPU cluster ($M-scale) · billion-scale curated video/image corpus<br>**Repro:** 1× 8–24GB GPU (free) to run open 1.3B model locally | · [Official Repo](https://github.com/Wan-Video/Wan2.1) |

---

## 6. 3D, World Models & Embodied AI

*Extending intelligence into 3D geometry, interactive simulation, and physical robotic control.*

| Year | Paper | Milestone Significance | Compute & Data (Repro) | Learning Resources |
| --- | --- | --- | --- | --- |
| 2020 | [**NeRF**](https://arxiv.org/abs/2003.08934)<br>*UC Berkeley / Google / UCSD* | Revolutionized 3D scene representation and photorealistic novel-view synthesis via continuous neural fields. | **Full (per scene):** 1× V100, 1–2d (~$30) · 20–100 multi-view photos<br>**Repro:** 1× consumer GPU (<$1, minutes) via Nerfstudio | · [Official Repo](https://github.com/bmild/nerf)<br>· [Nerfstudio Docs](https://docs.nerf.studio/) |
| 2023 | [**RT-2**](https://arxiv.org/abs/2307.15818)<br>*Google DeepMind* | Coined Vision-Language-Action (VLA) models, unifying web semantic knowledge with end-to-end robot action tokens. | **Full (55B):** Large TPU cluster (co-finetuned on PaLI-X) · 130K robot demos (13 robots, 17 mos) + web VLM data<br>**Repro:** Closed weights; reproduce VLA paradigm via OpenVLA / LeRobot | · [DeepMind Official Blog](https://deepmind.google/discover/blog/rt-2-new-model-translates-vision-and-language-into-action/)<br>· [HF LeRobot](https://github.com/huggingface/lerobot) |
| 2023 | [**3D Gaussian Splatting (3DGS)**](https://arxiv.org/abs/2308.04079)<br>*Inria* | Replaced slow ray-marching with explicit differentiable 3D Gaussians for real-time high-fidelity 3D rendering. | **Full (per scene):** 1× A6000/RTX 3090, 5–40 min (<$1) · 50–300 posed photos<br>**Repro:** 1× 12GB+ GPU (free) with smartphone video + COLMAP | · [Official Repo](https://github.com/graphdeco-inria/gaussian-splatting)<br>· [Awesome 3DGS Guide](https://github.com/MrNeRF/awesome-3D-gaussian-splatting) |
| 2024 | [**Genie**](https://arxiv.org/abs/2402.15391)<br>*Google DeepMind* | Introduced unsupervised action-controllable generative world models learned directly from unlabeled internet video. | **Full (11B):** 256× TPUv5p, ~weeks (~$500K+ est.) · 200K hours 2D platformer videos<br>**Repro:** Closed weights; small-scale open reimplementations run on 1–8× A100 | · [DeepMind Genie World Model Blog](https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/) |
| 2024 | [**OpenVLA**](https://arxiv.org/abs/2406.09246)<br>*Stanford / UC Berkeley / TRI* | Established the leading open-source 7B VLA baseline trained on diverse real-world robot manipulation data. | **Full (7B):** 64× A100, 14d (~21.5K GPU-hrs, ~$40K–$50K) · 970K trajectories (Open X-Embodiment)<br>**Repro:** 1× A100/RTX 4090 (<$10) for LoRA fine-tune on 50–200 demos | · [Official Repo](https://github.com/openvla/openvla)<br>· [HF LeRobot](https://github.com/huggingface/lerobot) |
| 2024 | [**π0**](https://arxiv.org/abs/2410.24164)<br>*Physical Intelligence* | Combined pre-trained VLMs with Flow Matching action experts for smooth, high-frequency dexterous manipulation. | **Full (3B):** Large multi-node cluster · 10K+ hours cross-embodiment robot demos (7 platforms)<br>**Repro:** 1× 24GB+ GPU (<$20) to fine-tune open weights via `openpi` | · [Official Repo (`openpi`)](https://github.com/Physical-Intelligence/openpi)<br>· [Physical Intelligence Blog](https://www.physicalintelligence.company/blog/pi0) |
| 2025 | [**Cosmos**](https://arxiv.org/abs/2501.03575)<br>*NVIDIA* | Released an open platform of physics-aware world foundation models and tokenizers for robotics & autonomous systems. | **Full:** 10,000× H100 cluster (~3 mos, $10M+ scale) · 20M hours curated video (100M clips)<br>**Repro:** 1× H100/A100-80GB (free weights) for inference & post-training | · [NVIDIA Cosmos Repo](https://github.com/NVIDIA/Cosmos)<br>· [Cosmos-Predict1 Repo](https://github.com/nvidia-cosmos/cosmos-predict1) |
| 2025 | [**V-JEPA 2**](https://arxiv.org/abs/2506.09985)<br>*Meta FAIR / Mila* | Showed latent-space self-supervised video world models enable zero-shot physical prediction and robotic planning. | **Full:** Large H100 cluster pre-training · 1M+ hours internet video + <62h robot data for AC head<br>**Repro:** 1× A100/H100 (<$20) for zero-shot planning / AC adaptation | · [Official Repo](https://github.com/facebookresearch/vjepa2)<br>· [Meta AI Official Blog](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) |

---

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=ikaijua/Awesome-AIResearch&type=Date)](https://star-history.com/#ikaijua/Awesome-AIResearch&Date)

<a href="https://www.buymeacoffee.com/AwesomeAITools" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/default-orange.png" alt="Buy Me A Coffee" height="41" width="174"></a>

If you find this project helpful, feel free to support us — thank you!

<img src="https://github.com/ikaijua/Awesome-AITools/assets/126046795/76df3881-cf88-4767-96e0-157a2bb8f585" width="20%" height="20%" />
