# 模型目录

[English](README.md)

训练好的 ONNX 唤醒词 / 关键词识别模型。

## 基线 (R0) 与误触发优化版 (R1)

每个生产关键词都以一对模型发布，文件后缀标明版本：

| 后缀 | 版本 | 说明 |
|:----:|------|------|
| `_r0` | **基线 (baseline)** | 第一版模型，未做误触发优化。召回余量略高，但误触发远多于优化版。用于前后对比，以及在您的硬件上觉得优化版难唤醒时的退路。 |
| `_r1` | **误触发优化版** | 用该词自己的误触发语料挖掘难负样本重训：**误触发减少约 89–99%，召回与基线相差不到 1 个百分点**。**正式产品请用这个版本。** |

文件无 `_r0`/`_r1` 后缀的（如 `manbo.onnx`、v9.3 `multi_*.zip`）是早于成对发布惯例的早期演示模型，属基线。下文表格沿用同一约定：*(优化版)* = R1，*(基线)* = R0，*(多关键词, R0)* = 尚未优化的多关键词包。实测前后对比数据见[误触发优化对比表](#误触发优化对比模型)。

## 共享模型

`melspectrogram.onnx` 是通用音频预处理模块 —— **已随仓库提供**，无需额外下载。

## 演示模型

来自 [voicute.com](https://www.voicute.com) 的当前模型：

### 中文 (`zh/`)

| 关键词 | 模型文件 | 版本 |
|--------|---------|:---:|
| 曼波 | `manbo.onnx` | v9.3 |
| 曼波 (语音定制) | `manbo_voice_model.onnx` | v9.3-voice |
| 你好电脑 | `nihaodiannao.onnx` | v9.3 |
| 开始播放 | `kaishibofang.onnx` | v9.3 |
| 来福 | `laifu.onnx` | v9.3 |
| 咕咕嘎嘎 | `gugugaga.onnx` | v9.3 |
| 你好小娜 (优化版) | `nihaoxiaona_r1.onnx` | v12.0 |
| 你好小娜 (基线) | `nihaoxiaona_r0.onnx` | v12.0 |
| 小娜 / 你好小娜 / 小娜小娜 (多关键词) | `multi_xiaona_v9.3.zip` | v9.3-multi |
| 播放控制指令 ×10 (多关键词) | `multi_commands_v9.3.zip` | v9.3-multi |

> **语音定制版 (voice)**: 标准 TTS 基础上加入真人录音加权训练，误触发率比标准版低约 17%，对特定用户发音习惯识别更稳。

> 自定义模型可在 [voicute.com](https://www.voicute.com) 定制。当前支持语言：**中文、英语、法语、德语、日语、西班牙语、印地语**。

### 英语 (`en/`)

| 关键词 | 模型文件 | 版本 |
|--------|---------|:---:|
| Hey Jarvis (优化版) | `heyjarvis_r1.onnx` | v12.0 |
| Hey Jarvis / Jarvis / Hi Jarvis (多关键词) | `multi_jarvis_v9.3.zip` | v9.3-multi |
| Hey Friday | `hey_friday.onnx` | v9.3 |

### 日语 (`ja/`)

| 关键词 | 模型文件 | 版本 |
|--------|---------|:---:|
| みらい (优化版) | `mirai_r1.onnx` | v12.0 |

### 德语 (`de/`)

| 关键词 | 模型文件 | 版本 |
|--------|---------|:---:|
| Apfelstrudel (优化版) | `apfelstrudel_r1.onnx` | v12.0 |
| Martina / Tina / Hey Tina (多关键词) | `multi_martina_v9.3.zip` | v9.3-multi |

### 法语 (`fr/`)

| 关键词 | 模型文件 | 版本 |
|--------|---------|:---:|
| Salut Nova (优化版) | `salutnova_r1.onnx` | v12.0 |
| Monsieur Sadin | `monsieur_sadin.onnx` | v9.3 |
| Croissant | `croissant.onnx` | v9.3 |
| Lumière rouge / bleue / verte / blanche (多关键词, R0) | `multi_N4_f97a7e_v10.0.zip` | v10.0-multi |

### 西班牙语 (`es/`)

| 关键词 | 模型文件 | 版本 |
|--------|---------|:---:|
| Hola Orion (优化版) | `Hola Orion_v12.0_basic_r1.zip` | v12.0 |
| Hola Orion (基线) | `Hola Orion_v12.0_basic.zip` | v12.0 |
| Luz roja / azul / verde / blanca (多关键词, R0) | `multi_N4_990ee7_v10.0.zip` | v10.0-multi |

### 印地语 (`hi/`)

| 关键词 | 模型文件 | 版本 |
|--------|---------|:---:|
| हैलो तारक (优化版) | `हैलो तारक_v12.0_basic_r1.zip` | v12.0 |
| हैलो तारक (基线) | `हैलो तारक_v12.0_basic.zip` | v12.0 |
| लाल / नीली / हरी / सफ़ेद बत्ती (多关键词, R0) | `multi_N4_8a1d43_v10.0.zip` | v10.0-multi |

## 演示模型召回率

（Azure TTS 留出集，400 条 × 多种语速/音调/音量；滑动窗口峰值检测）

| 关键词 | 语言 | 召回率 |
|---------|:---:|:------:|
| 你好小娜（优化版） | 中文 | 100% |
| Hey Jarvis（优化版） | 英文 | 99.0% |
| Salut Nova（优化版） | 法语 | 100% |
| Apfelstrudel（优化版） | 德语 | 98.5% |
| みらい（优化版） | 日语 | 100% |
| 小娜（优化版） | 中文 | 98.3% |
| 豆包豆包（优化版） | 中文 | 100% |
| Hola Orion（优化版） | 西班牙语 | 99.3% |
| हैलो तारक（优化版） | 印地语 | 99.3% |
| Hey Robot | 英文 | 100% |
| サクラ (Sakura) | 日语 | 100% |
| Apfelstrudel（基础版） | 德语 | 99.4% |
| Monsieur Sadin | 法语 | 100% |
| Croissant | 法语 | 90.3% |

> 标注「（优化版）」的行为误触发优化版模型（难负样本挖掘重训，见下）；未标注的行为基础版演示模型。

> 近 20 个已训练关键词（5 种语言）实测：召回率 90.3%–100%，均值 98.8%，20/20 ≥ 90%。

> 加入 5 条用户录音做语音增强训练后，真人召回可达 90%+。

## 误触发优化对比模型

七个支持语言的生产关键词优化前后模型对（当前均为 **v12.0** 重训）。每对用该词交付时的**词标语料**（同语言 Common Voice 朗读语音 + 音乐 + 家用噪声/静音，训练留出；时长见行内标注），裸模型、阈值 0.5、40ms 滑窗、按触发文件计；另附开启引擎 L1 连续帧门后的同语料复测列：

| 关键词 | 语言 | 语料 | 优化前 (基线) | 优化后 (优化版) | 优化前 → 后 (次/小时) | 降幅 | +L1 误触发 (cons 2 / 3) | 召回变化 | +L1 召回 (cons 2 / 3) |
|--------|:---:|---:|---------|---------|---:|---:|:---:|---|:---:|
| 你好小娜 (v12) | 中文 | 32.3h | `nihaoxiaona_r0.onnx` | `nihaoxiaona_r1.onnx` | 79.6 → 4.3 | −94.5% | **2.7 / 1.8** | 100% → 100% | 100 / 100 |
| Hey Jarvis (v12) | 英语 | 48.6h | `heyjarvis_r0.onnx` | `heyjarvis_r1.onnx` | 110.3 → 1.7 | −98.5% | **0.7 / 0.5** | 100% → 100% | 100 / 100 |
| Salut Nova (v12) | 法语 | 38.9h | `salutnova_r0.onnx` | `salutnova_r1.onnx` | 151.3 → 2.0 | −98.7% | **1.1 / 0.8** | 100% → 100% | 98.3 / 94.8 |
| Apfelstrudel (v12) | 德语 | 40.7h | `apfelstrudel_r0.onnx` | `apfelstrudel_r1.onnx` | 178.4 → 3.7 | −97.9% | **1.9 / 0.7** | 99.0% → 98.5% | 98.5 / 98.5 |
| みらい (v12) | 日语 | 28.4h | `mirai_r0.onnx` | `mirai_r1.onnx` | 85.2 → 6.0 | −92.9% | **3.3 / 1.7** | 100% → 100% | 100 / 96.5 |
| Hola Orion (v12) | 西班牙语 | 37.1h | `Hola Orion_v12.0_basic.zip` | `Hola Orion_v12.0_basic_r1.zip` | 237.3 → 4.3 | −98.2% | **2.4 / 1.1** | 99.8% → 99.8% | 100 / 99.3 |
| हैलो तारक (v12) | 印地语 | 34.8h | `हैलो तारक_v12.0_basic.zip` | `हैलो तारक_v12.0_basic_r1.zip` | 114.0 → 4.3 | −96.3% | **2.3 / 1.4** | 100% → 99.8% | 100 / 100 |

> **+L1 误触发** = 同一个优化版模型开启引擎 L1 连续帧确认门（连续 N 个滑窗过阈才触发，容忍 2 帧间隙）后，用与裸口径完全相同的留出语料和滑窗分数回放复测——可与裸口径直接叠加。出厂默认：你好小娜 cons=2，其余词 cons=3。Android/Web 引擎的 L1 恒开，该列更接近真实部署体验。
>
> **+L1 召回** = TTS 召回（与交付报告同一批 400 条排序正样本），每条按真实麦克风流式回放（2 秒前置静音 + 语音 + 1 秒尾静音，40ms 窗口节奏）。L1 用少量召回换现场安静度：本批 8 词实测中多数词 cons=3 只掉 ≤1pp，Salut Nova 与 みらい 最多掉 5.3pp / 3.5pp。两档 cons 均按词公布，集成者可在 阈值 × cons_frames 网格上自选工作点——两者都只是 `model_info.json` 配置值，无需重训。⚠️ **开启 L1、上调阈值或 cons 都可能降低唤醒率**：请按实际使用情况决定 L1 是否开启与参数取值；若反馈"难唤醒"，优先下调 cons，其次下调阈值。

> 可自行验证：分别加载基线与优化版，播放音乐或视频——基线频繁误触发，优化版保持安静。**基线仅作对比，正式使用请选优化版。**
> 误触发优化（难负样本挖掘重训）已在全部 **7 种支持语言**上完成生产验证。

> **误触发优化版**：关键词模型训练完成后，一键启动优化——训练好的模型自动扫描负样本语料，
> 找出自己会误判为唤醒词的片段（难负样本）回流重训。模型从自己的错误中学习，
> **无需用户上报任何误触发录音**，召回不受影响（上表：单轮降幅 93%–99%）。

**如何使用误触发优化**：关键词训练完成后，在听词(Voicute)控制台里操作：

```text
我的模型 → 进入关键词控制台 → 负样本扫描 → 全量重训 → 下载误触发优化版（R1）
```

下载到的误触发优化版（R1）模型，加载方式与基础版完全一致（同样的 `model_info.json` 和推理代码，无需改任何代码），下载后照常离线使用。

优化完成后，控制台会列出本轮生成的多个候选模型，各自的误触发率、TTS 召回、真人召回一目了然，可直接在线试听或下载 ONNX / TFLite：

![误触发优化控制台 — 已训练模型对比（示例：Hey Jarvis，误触发 ↓97.3%，真人召回 10/10）](../screenshot-console-zh.png)

> 注：控制台页面的「每小时误触发」为平台内部抽样口径；上文表格为交付口径（留出语料按触发文件计数）。同一模型、两种量法，绝对数值略有差异，降幅趋势一致。

## ESP32 / TFLite 演示包 (优化版单关键词)

每个压缩包含 INT8 TFLite 骨干网络 + 匹配的浮点 MultiProto 头 (`head.h`) + `model_info.json`（mel 配置与阈值），即 ESP32 SDK 所需的全部文件。**与上面列出的优化版 ONNX 模型来自同一个训练 checkpoint**，因此 ESP32 上跑的模型与 Android/Web/Python 的 ONNX 演示行为一致。

| 目录 | 压缩包 | 关键词 | 识别窗 |
|:---:|---------|---------|:---:|
| `en/` | `heyjarvis_r1_tflite.zip` | Hey Jarvis | 150 帧 (1.532 s) |
| `zh/` | `nihaoxiaona_r1_tflite.zip` | 你好小娜 | 150 帧 (1.532 s) |
| `de/` | `apfelstrudel_r1_tflite.zip` | Apfelstrudel | 150 帧 (1.532 s) |
| `fr/` | `salutnova_r1_tflite.zip` | Salut Nova | 150 帧 (1.532 s) |
| `ja/` | `mirai_r1_tflite.zip` | みらい | 98 帧 (1.012 s) |
| `es/` | `hola_orion_r1_tflite.zip` | Hola Orion | 150 帧 (1.532 s) |
| `hi/` | `hallo_tarak_r1_tflite.zip` | हैलो तारक | 150 帧 (1.532 s) |

```text
<word>_r1_tflite.zip
├── <word>.tflite      INT8 骨干网络, NHWC 输入 [1, mel_time, 1, 32] (~104 KB, w1.5)
├── head.h             浮点 MultiProto 头 (K=5) + mel 配置宏定义
└── model_info.json    mel_time、layout、阈值 —— 固件必须与之匹配
```

**`.tflite` 和 `head.h` 必须成对更换** —— 头部的校准常数与骨干网络配套。`KWS_MEL_TIME`（及 tensor arena）按 `model_info.json` 里的窗口设置；不匹配会在加载时快速失败。德语板上验证过的演示模型（`Hallo Lumo`、多关键词 `Licht …`）已随 `de/` 目录中的上述包一并提供。集成指南：[Arduino 路线](../esp32/arduino/Voicute/README.md) · [ESP-IDF 路线](../esp32/idf/voicute/README.md)。

### 基线版（优化前）ESP32 包

`_r0_tflite.zip` 是同样这些词的**基线模型**（召回余量略高、误触发更高），与上面的 `*_r0.onnx` / `*_v12.0_basic.zip` 同一 checkpoint 导出。产品追求安静选 R1 包；觉得 R1 难唤醒就换 R0 包。ZIP 结构相同，各语言窗口长度相同。

| 目录 | 压缩包 | 关键词 | 识别窗 |
|:---:|---------|---------|:---:|
| `en/` | `heyjarvis_r0_tflite.zip` | Hey Jarvis | 150 帧 (1.532 s) |
| `zh/` | `nihaoxiaona_r0_tflite.zip` | 你好小娜 | 150 帧 (1.532 s) |
| `de/` | `apfelstrudel_r0_tflite.zip` | Apfelstrudel | 150 帧 (1.532 s) |
| `fr/` | `salutnova_r0_tflite.zip` | Salut Nova | 150 帧 (1.532 s) |
| `ja/` | `mirai_r0_tflite.zip` | みらい | 98 帧 (1.012 s) |
| `es/` | `hola_orion_r0_tflite.zip` | Hola Orion | 150 帧 (1.532 s) |
| `hi/` | `hallo_tarak_r0_tflite.zip` | हैलो तारक | 150 帧 (1.532 s) |

## 多关键词演示包

一个模型识别 N 个关键词——单次推理输出全部关键词的概率，每新增一个词只增加约 0.8KB。压缩包**直接加载即可，无需解压**（Python / Web 引擎自动识别 ZIP 格式）：

```python
engine.load('models/zh/multi_commands_v9.3.zip', 'models/melspectrogram.onnx')
```

**多唤醒词** —— 一个唤醒词的多种叫法收进同一个模型：

| 目录 | 压缩包 | 关键词 | 大小 |
|:---:|---------|---------|:---:|
| `zh/` | `multi_xiaona_v9.3.zip` | 小娜 · 你好小娜 · 小娜小娜 | 135 KB |
| `en/` | `multi_jarvis_v9.3.zip` | Hey Jarvis · Jarvis · Hi Jarvis | 135 KB |
| `de/` | `multi_martina_v9.3.zip` | Martina · Tina · Hey Tina | 135 KB |

**语音控制** —— 十条播放器指令装进一个模型：

| 目录 | 压缩包 | 关键词 | 大小 |
|:---:|---------|---------|:---:|
| `zh/` | `multi_commands_v9.3.zip` | 播放 · 暂停 · 下一首 · 上一首 · 开始播放 · 停止播放 · 声音大一点 · 声音小一点 · 静音 · 继续播放 | 167 KB |

**灯控** —— 每种语言一个模型，四个颜色指令：

| 目录 | 压缩包 | 关键词 | 大小 |
|:---:|---------|---------|:---:|
| `es/` | `multi_N4_990ee7_v10.0.zip` | Luz roja · Luz azul · Luz verde · Luz blanca | 139 KB |
| `fr/` | `multi_N4_f97a7e_v10.0.zip` | Lumière rouge · Lumière bleue · Lumière verte · Lumière blanche | 140 KB |
| `hi/` | `multi_N4_8a1d43_v10.0.zip` | लाल बत्ती · नीली बत्ती · हरी बत्ती · सफ़ेद बत्ती | 140 KB |

> 所有**多关键词演示包都是基线 (R0) 模型**——尚未走误触发优化流程。优化流程（负样本扫描 → 全量重训）**同样支持多关键词模型**，可以按同样方式产出这些包的优化版（单关键词优化版已可对照，见上方对比表）。

## 使用方法

### 多关键词 (单模型, 推荐)

一个 ONNX 模型单次推理输出 N 个关键词的概率。模型大小：2–10 词 130–167 KB。支持 Android / Web / Python。可加载的示例见上方演示包。

```json
{
  "model_type": "multi_keyword",
  "keywords": ["hey friday", "turn on light"],
  "model_file": "model.onnx",
  "mel_time": 98,
  "n_mels": 32,
  "cons_frames": 2
}
```

### 单关键词 (旧式)

```json
{
  "wake_word": "hey friday",
  "model_file": "model.onnx",
  "emb_frames": 1,
  "cons_frames": 3
}
```

## 版本历史

| 版本 | 主要更新 |
|:---:|---------|
| v12.0 | w1.5 网络扩容（全管线切换）、训练音色可选、五签抽签 + 三道门；七语言演示对全部重训换装 |
| v11.0 | 召回安全软带 (shell-bands) 实验版 |
| v10.0 | 长词自适应识别窗, +35% 语速覆盖 |
| v9.3 | 优化误唤醒率 |
| v9.2 | 扩展训练数据 |
| v9.1 | 增强远场识别 |
| v9.0 | Causal TCN 新架构 |

> 七语言对比演示（你好小娜 / Hey Jarvis / Salut Nova / Apfelstrudel / みらい / Hola Orion / हैलो तारक）已全部为 v12.0，识别窗按词自动选定（98 或 150 帧，见 ESP32 包表格）。其余演示模型（曼波、Hey Friday、多关键词包等）仍为 v9.3/v10.0；引擎端自动兼容各窗长。

