# 音频、语音与音乐

[← 返回主 Roadmap](../../README_ZH.md) | [English Version](../en/audio-speech-music.md)

收录文本转语音（TTS）、视觉语音处理以及 AI 音乐生成方向的开源模型与研究论文。

---

## 文本转语音（TTS）

| 名称 | 简介 | 链接 | 发布时间 |
| --- | --- | --- | --- |
| F5-TTS | 上海交通大学推出的基于 Flow Matching 的流畅高保真语音合成模型。 | [GitHub](https://github.com/SWivid/F5-TTS) ![GitHub Repo stars](https://img.shields.io/github/stars/SWivid/F5-TTS?style=social) | 2024 |
| SparkAudio/Spark-TTS | 基于大语言模型与单流解耦语音 Token 的高效 TTS 模型。[在线演示](https://huggingface.co/spaces/Mobvoi/Offical-Spark-TTS) | [GitHub](https://github.com/SparkAudio/Spark-TTS) ![GitHub Repo stars](https://img.shields.io/github/stars/SparkAudio/Spark-TTS?style=social) | 2025 |
| fishaudio/fish-speech | 新一代开源多语种语音合成方案。[在线演示](https://fish.audio/) | [GitHub](https://github.com/fishaudio/fish-speech) ![GitHub Repo stars](https://img.shields.io/github/stars/fishaudio/fish-speech?style=social) | 2024 |
| VoiceCraft | 基于 Token 填充的神经编解码语言模型，仅需数秒参考音频即可在真实野外音频上实现 SOTA 语音编辑与零样本 TTS。 | [GitHub](https://github.com/jasonppy/VoiceCraft) ![GitHub Repo stars](https://img.shields.io/github/stars/jasonppy/VoiceCraft?style=social) | 2024 |
| Mega-TTS 2 | 浙江大学与字节跳动联合推出的零样本音色克隆语音合成模型。[论文](https://arxiv.org/abs/2307.07218) | [项目主页](https://boostprompt.github.io/boostprompt/) | 2024 |
| NaturalSpeech 3 | 微软亚洲研究院推出的基于分解编解码器与扩散模型的零样本语音合成系统。[论文](https://arxiv.org/abs/2403.03100) | [项目主页](https://speechresearch.github.io/naturalspeech3/) | 2024 |
| BASE TTS | 亚马逊在 10 万小时公开语音数据上训练的超大规模高自然度 TTS 模型。[论文](https://arxiv.org/abs/2402.08093) | [项目主页](https://amazon-ltts-paper.com/) | 2024 |
| metavoice-src | 面向类人高表现力语音的基础 TTS 模型，支持 30 秒参考音频零样本克隆。 | [GitHub](https://github.com/metavoiceio/metavoice-src) ![GitHub Repo stars](https://img.shields.io/github/stars/metavoiceio/metavoice-src?style=social) | 2024 |
| Bark | Suno 开源的多语种生成式音频/语音合成模型。[在线演示](https://huggingface.co/spaces/suno/bark) · [论文](https://arxiv.org/abs/2209.03143) | [GitHub](https://github.com/suno-ai/bark) ![GitHub Repo stars](https://img.shields.io/github/stars/suno-ai/bark?style=social) | 2023 |
| XTTS | Coqui 开源的多语种声音克隆 TTS 模型。[在线演示](https://huggingface.co/spaces/coqui/xtts) | [GitHub](https://github.com/coqui-ai/TTS) ![GitHub Repo stars](https://img.shields.io/github/stars/coqui-ai/TTS?style=social) | 2021 |
| OpenVoice | 支持中英双语的即时声音克隆模型。[在线演示](https://huggingface.co/spaces/myshell-ai/OpenVoice) · [论文](https://arxiv.org/abs/2312.01479) | [GitHub](https://github.com/myshell-ai/OpenVoice) ![GitHub Repo stars](https://img.shields.io/github/stars/myshell-ai/OpenVoice?style=social) | 2023 |
| TorToiSe TTS | 高表现力英文语音合成模型。[在线演示](https://huggingface.co/spaces/Manmay/tortoise-tts) · [论文](https://arxiv.org/abs/2305.07243) | [GitHub](https://github.com/neonbjb/tortoise-tts) ![GitHub Repo stars](https://img.shields.io/github/stars/neonbjb/tortoise-tts?style=social) | 2022 |
| GPT-SoVITS | 社区广受欢迎的多语种少样本声音转换与语音合成开源工具。 | [GitHub](https://github.com/RVC-Boss/GPT-SoVITS) ![GitHub Repo stars](https://img.shields.io/github/stars/RVC-Boss/GPT-SoVITS?style=social) | 2024 |
| EmotiVoice | 网易有道开源的中英双语、支持情感提示词控制的多音色语音合成引擎。 | [GitHub](https://github.com/netease-youdao/EmotiVoice) ![GitHub Repo stars](https://img.shields.io/github/stars/netease-youdao/EmotiVoice?style=social) | 2023 |
| MeloTTS | MyShell.ai 开源的高质量多语种 TTS 库，支持中、英、西、法、日、韩语。 | [GitHub](https://github.com/myshell-ai/MeloTTS) ![GitHub Repo stars](https://img.shields.io/github/stars/myshell-ai/MeloTTS?style=social) | 2024 |
| Tacotron 2 | Google 经典英文神经语音合成模型。[论文](https://arxiv.org/abs/1712.05884) · [项目页](https://google.github.io/tacotron/publications/tacotron2/) | [NVIDIA 实现](https://github.com/NVIDIA/tacotron2) ![GitHub Repo stars](https://img.shields.io/github/stars/NVIDIA/tacotron2?style=social) | 2018 |
| Silero | 轻量级多语种（英、德、西等）离线语音合成模型。 | [GitHub](https://github.com/snakers4/silero-models) ![GitHub Repo stars](https://img.shields.io/github/stars/snakers4/silero-models?style=social) | 2020 |
| StyleTTS 2 | 基于风格扩散与对抗训练达到人类自然度水准的英文 TTS。[在线演示](https://huggingface.co/spaces/styletts2/styletts2) · [论文](https://arxiv.org/abs/2306.07691) | [GitHub](https://github.com/yl4579/StyleTTS2) ![GitHub Repo stars](https://img.shields.io/github/stars/yl4579/StyleTTS2?style=social) | 2023 |
| Amphion | OpenMMLab 开源的音频、音乐与语音生成统一工具箱。[在线演示](https://huggingface.co/amphion) · [论文](https://arxiv.org/abs/2312.09911) | [GitHub](https://github.com/open-mmlab/Amphion) ![GitHub Repo stars](https://img.shields.io/github/stars/open-mmlab/Amphion?style=social) | 2023 |
| VALL-E | 微软提出的神经编解码语言模型零样本 TTS。[论文](https://arxiv.org/abs/2301.02111) | [非官方实现](https://github.com/enhuiz/vall-e) ![GitHub Repo stars](https://img.shields.io/github/stars/enhuiz/vall-e?style=social) | 2023 |
| Piper | 快速、支持本地部署的多语种神经语音合成系统。 | [GitHub](https://github.com/rhasspy/piper) ![GitHub Repo stars](https://img.shields.io/github/stars/rhasspy/piper?style=social) | 2023 |
| WhisperSpeech | 基于反向 Whisper 架构构建的开源 TTS 系统（支持英文、波兰语）。[Colab 演示](https://colab.research.google.com/github/collabora/WhisperSpeech/blob/8168a30f26627fcd15076d10c85d9e33c52204cf/Inference%20example.ipynb) | [GitHub](https://github.com/collabora/WhisperSpeech) ![GitHub Repo stars](https://img.shields.io/github/stars/collabora/WhisperSpeech?style=social) | 2023 |
| HierSpeech++ | 支持韩英双语的高表现力零样本 TTS。[在线演示](https://huggingface.co/spaces/LeeSangHoon/HierSpeech_TTS) · [论文](https://arxiv.org/abs/2311.12454) | [GitHub](https://github.com/sh-lee-prml/HierSpeechpp) ![GitHub Repo stars](https://img.shields.io/github/stars/sh-lee-prml/HierSpeechpp?style=social) | 2023 |
| Glow-TTS | 基于生成流模型的英文语音合成系统。[在线演示](https://jaywalnut310.github.io/glow-tts-demo/index.html) · [论文](https://arxiv.org/abs/2005.11129) | [GitHub](https://github.com/jaywalnut310/glow-tts) ![GitHub Repo stars](https://img.shields.io/github/stars/jaywalnut310/glow-tts?style=social) | 2020 |
| xVASynth | 面向游戏配音与多语种语音生成的合成工具。[演示](https://store.steampowered.com/app/1765720/xVASynth/) · [论文](https://arxiv.org/abs/2009.14153) | [GitHub](https://github.com/DanRuta/xVA-Synth) ![GitHub Repo stars](https://img.shields.io/github/stars/DanRuta/xVA-Synth?style=social) | 2023 |
| IMS-Toucan | 支持超多语种的开源 TTS 工具包。[在线演示](https://huggingface.co/spaces/Flux9665/IMS-Toucan) · [论文](https://arxiv.org/abs/2206.12229) | [GitHub](https://github.com/DigitalPhonetics/IMS-Toucan) ![GitHub Repo stars](https://img.shields.io/github/stars/DigitalPhonetics/IMS-Toucan?style=social) | 2023 |
| Matcha-TTS | 基于条件 Flow Matching 的快速英文 TTS 模型。[在线演示](https://huggingface.co/spaces/shivammehta25/Matcha-TTS) · [论文](https://arxiv.org/abs/2309.03199) | [GitHub](https://github.com/shivammehta25/Matcha-TTS) ![GitHub Repo stars](https://img.shields.io/github/stars/shivammehta25/Matcha-TTS?style=social) | 2023 |
| RAD-TTS | NVIDIA 开源的基于并行流模型与鲁棒对齐学习的英文 TTS。[论文](https://openreview.net/pdf?id=0NQwnnwAORi) | [GitHub](https://github.com/NVIDIA/radtts) ![GitHub Repo stars](https://img.shields.io/github/stars/NVIDIA/radtts?style=social) | 2022 |
| MahaTTS | 支持英文与印度语系的开源语音合成模型。[Colab 演示](https://colab.research.google.com/drive/1qkZz2km-PX75P0f6mUb2y5e-uzub27NW?usp=sharing) | [GitHub](https://github.com/dubverse-ai/MahaTTS) ![GitHub Repo stars](https://img.shields.io/github/stars/dubverse-ai/MahaTTS?style=social) | 2023 |
| Neural-HMM TTS | 结合神经隐马尔可夫模型的英文 TTS。[在线演示](https://shivammehta25.github.io/Neural-HMM/) · [论文](https://arxiv.org/abs/2108.13320) | [GitHub](https://github.com/shivammehta25/Neural-HMM) ![GitHub Repo stars](https://img.shields.io/github/stars/shivammehta25/Neural-HMM?style=social) | 2021 |
| pflowTTS | 快速提示词流匹配英文 TTS 模型。[论文](https://openreview.net/pdf?id=zNA7u7wtIN) | [非官方实现](https://github.com/p0p4k/pflowtts_pytorch) ![GitHub Repo stars](https://img.shields.io/github/stars/p0p4k/pflowtts_pytorch?style=social) | 2023 |
| Pheme | 轻量级高实时性英文对话 TTS 模型。[在线演示](https://huggingface.co/spaces/PolyAI/pheme) · [论文](https://arxiv.org/abs/2401.02839) | [GitHub](https://github.com/PolyAI-LDN/pheme) ![GitHub Repo stars](https://img.shields.io/github/stars/PolyAI-LDN/pheme?style=social) | 2024 |
| TTTS | 中文语音合成开源项目。[Colab 演示](https://colab.research.google.com/github/adelacvg/ttts/blob/master/demo.ipynb) | [GitHub](https://github.com/adelacvg/ttts) ![GitHub Repo stars](https://img.shields.io/github/stars/adelacvg/ttts?style=social) | 2023 |
| VITS / MMS-TTS | 融合条件变分自编码器与对抗学习的端到端语音合成模型。[在线演示](https://huggingface.co/spaces/kakao-enterprise/vits) · [论文](https://arxiv.org/abs/2106.06103) | [Transformers 实现](https://github.com/huggingface/transformers/tree/7142bdfa90a3526cfbed7483ede3afbef7b63939/src/transformers/models/vits) | 2021 |
| OverFlow TTS | 结合神经 HMM 与归一化流的英文 TTS 模型。[在线演示](https://shivammehta25.github.io/OverFlow/) · [论文](https://arxiv.org/abs/2211.06892) | [GitHub](https://github.com/shivammehta25/OverFlow) ![GitHub Repo stars](https://img.shields.io/github/stars/shivammehta25/OverFlow?style=social) | 2022 |

## 视觉语音处理（Visual Speech Processing）

| 名称 | 简介 | 链接 | 发布时间 |
| --- | --- | --- | --- |
| sally-sh/vsp-llm | 结合大语言模型的视觉语音处理（唇语理解与语音翻译）。[论文](https://arxiv.org/abs/2402.15151v1) | [GitHub](https://github.com/sally-sh/vsp-llm) ![GitHub Repo stars](https://img.shields.io/github/stars/sally-sh/vsp-llm?style=social) | 2024 |

## AI 音乐生成

| 名称 | 简介 | 链接 | 发布时间 |
| --- | --- | --- | --- |
| StemGen | 字节跳动推出的能够“倾听”现有音轨并生成伴奏分轨的音乐生成模型。 | [项目主页](https://julian-parker.github.io/stemgen/) | 2023 |
