# onnx-wakeword — Trainable Offline Voice Control: Wake Word + Command Words

![Enter a keyword, get an offline voice-control model — Voicute](og-image-en.png)

[中文文档](README_CN.md)

`KWS` · `Keyword Spotting` · `Wake Word` · `Custom Wake Word` · `Custom Voice Commands` · `Custom Keyword Spotting` · `Voice Control` · `Command Recognition` · `ONNX` · `ESP32` · `Android` · `Home Assistant` · `Wyoming` · `Offline` · `Privacy-First` · `Open Source`

> **100% offline · No audio upload · Train in 10 languages · ~102KB INT8 model · ESP32 / Android / Python / Web**

## onnx-wakeword is an open-source, fully offline voice-control engine — a trainable wake word plus your own command words

A complete voice interface is **two stages**, and this repo covers both with one pipeline:

```text
① Wake word  "Hola Orion"        →  device wakes, listens for commands
② Commands   "Luz roja / azul…"  →  one model, N command words, each fires its own action
```

Both stages are **keyword models you define**: a wake phrase, device controls ("声音大一点", "Licht aus"), media commands ("下一首"), light colors — any words, any language, trained from text + TTS in ~30 minutes.

The complete runtime path — audio preprocessing, Mel feature extraction, model execution, matched-head evaluation, and detection logic:

```text
Audio → Mel features → Keyword TCN model → Matched classification/prototype head → Detection logic → Result
```

Designed for keyword models built on a **causal temporal convolutional network (Causal TCN)** with a matched classification or prototype-based head. Training pipeline fully self-developed.

- ONNX runtimes for **Python, Web, and Android**, plus an optimized INT8 TFLite runtime for **ESP32-S3**
- Runs on browser, desktop (Linux / Windows / macOS), Android, ESP32, and Home Assistant (Raspberry Pi uses the same Python path — expected to work, not yet hardware-verified)
- **100% local inference — no audio is ever uploaded**, no API calls, no telemetry
- Demo models in `models/` (10 languages — wake words, multi wake-word variants, and command-word packs) let you test the full pipeline at zero cost
- **Working wake + command demos on real hardware**: ESP32-S3 drives an LED by voice — "Hola Orion" → "Luz roja/azul/verde/blanca" ([Spanish](esp32/arduino/Voicute/examples/HMI_DevKit_WakeCmd_ES/)), "Oi Luana" → "Luz vermelha/azul/verde/branca" ([Portuguese](esp32/arduino/Voicute/examples/HMI_DevKit_WakeCmd_PT/)), "みらい" → "赤い/青い/緑の/白いライト" ([Japanese](esp32/arduino/Voicute/examples/HMI_DevKit_WakeCmd_JA/)), "Hallo Lumo" → "Licht rot/blau/grün/weiß" ([German](esp32/arduino/Voicute/examples/HMI_DevKit_WakeCmd/))

## How to Get a Wake Word / Command-Word Model

The fastest path is training online at [voicute.com](https://www.voicute.com/?utm_source=github&utm_medium=readme&utm_content=readme_en):

1. **Enter one or more keywords** — a wake phrase, command words, or both; training data is generated with TTS, **no recordings required** (~30 min per keyword); you get a single-keyword or multi-keyword model
2. *(Optional)* **Upload a few real recordings** — improves generalization to real speakers
3. *(Optional)* **One-click auto hard-negative mining** — the trained model finds its own false triggers in a negative corpus and retrains: **−89% to −99% false triggers, recall preserved**
4. **Download `model.zip`** — load it offline on any platform above

Supported languages: Chinese, English, German, French, Japanese, Spanish, Hindi, Portuguese, Russian, and Italian — more languages coming. No API calls, no subscription after download; see [voicute.com](https://www.voicute.com/pricing?utm_source=github&utm_medium=readme&utm_content=pricing_en) for licensing.

---

## Quick Links

| Platform | Directory | Entry Point |
|----------|-----------|-------------|
| **Web** | [`web/`](web/) | `wakeword.js` → `VoicuteWakeWord.create()` |
| **Python** | [`python/`](python/) — Linux / Windows / macOS / Raspberry Pi | `pip install onnx-wakeword` → `WakeWordEngine()` |
| **Android** | [`android/`](android/) | `WakeWordEngine.java` |
| **ESP32** | [`esp32/`](esp32/) | ESP-IDF component |
| **Home Assistant** | [`wyoming/`](wyoming/) | `wyoming_voicute.py` → Wyoming protocol |

---

## Training & Deployment

onnx-wakeword is a two-part system: custom keyword models trained online, then a fully offline runtime.

1. [Train your own keyword](https://www.voicute.com/?utm_source=github&utm_medium=readme&utm_content=train_en) — enter any wake word (Chinese, English, Japanese, French, German, Spanish, Hindi, Portuguese, Russian, or Italian), platform generates TTS training data and trains the Causal TCN model (~30 min). Download the result.
2. Download the resulting `model.zip`, load it on any supported platform — browser, desktop, Android, ESP32, Home Assistant.

Your trained model runs completely offline from this point on — no API calls, no monthly fees, no telemetry. **Your audio never leaves your device during inference.** For testing before you generate a custom keyword, run the demo models included in `models/` (中文 / English / Deutsch / Français / Español / हिन्दी / Português / Русский / Italiano) using the same pipeline at zero cost.

---

## Features

- **Tiny models** — ~50K parameters (v12 w1.5): ~231KB ONNX / ~102KB INT8, fits ESP32-S3 flash
- **Multi-keyword** — detect 2–10+ keywords with a single model
- **Multi-language** — Chinese, English, Japanese, French, German, Spanish, Hindi, Portuguese, Russian, and Italian
- **5-layer anti-false-trigger** — consecutive frames, peak/background ratio, cooldown, burst detection, energy jump
- **ZIP packaging** — distribute model + config as a single file
- **Home Assistant** — native Wyoming protocol service, Docker image, and HA add-on

---

## Performance

Tested on **v9.3 models** (inference rows); the bundled demo models are now **v12.0 (w1.5)**.

| Metric | Value |
|--------|-------|
| Model size — v12 (bundled) | ~231KB (FP32 ONNX) / ~102KB (INT8 TFLite) |
| Model size — v9.3 (legacy) | ~128KB (FP32 ONNX) / ~66KB (INT8 TFLite) |
| Desktop inference | <5ms / frame |
| ESP32-S3 TFLite Invoke | ~51ms / frame (v9.3, live AFE demo) · **~98ms / window** (v12 w1.5 mt150, dual-core kernels, real-time) |

The isolated `Invoke()` baseline is about 39.5–40.2 ms; the published ~51 ms figure includes the live ESP-SR AFE pipeline and its scheduling/cache contention.

### Recall

**How accurate are Voicute wake words?** Across 20 recently trained keywords (5 languages), held-out Azure TTS recall is **90.3%–100%, mean 98.8%, 20/20 ≥ 90%** (400 samples per keyword × varied speed/pitch/volume, sliding-window peak detection). With 5 user recordings added during training, real-voice recall reaches **90%+** — stable recall across retrains is what makes the false-trigger optimization below safe to ship.

Per-demo-model recall numbers: [models/README — Demo model recall](models/README.md#demo-model-recall). The optimized-edition evaluation below is measured on each keyword's delivery holdout corpus.

### False-trigger optimization

**False-trigger optimization: before vs after** (each keyword measured on its own held-out negative corpus — same-language Common Voice read speech + music + household noise/silence, held out from training; bare model, threshold 0.5, 40ms sliding window, counted per triggered file):

| Keyword | Corpus | Before (triggers/h) | After (triggers/h) | Reduction | +L1 (cons 2 / 3) | Recall | +L1 recall (cons 2 / 3) |
|---------|---:|---:|---:|---:|:---:|---|:---:|
| 你好小娜 (v12) | 32.3h | 79.6 | 4.3 | −94.5% | **2.7 / 1.8** | 100% → 100% | 100 / 100 |
| Hey Jarvis (v12) | 48.6h | 110.3 | 1.7 | −98.5% | **0.7 / 0.5** | 100% → 100% | 100 / 100 |
| Salut Nova (v12) | 38.9h | 151.3 | 2.0 | −98.7% | **1.1 / 0.8** | 100% → 100% | 98.3 / 94.8 |
| Apfelstrudel (v12) | 40.7h | 178.4 | 3.7 | −97.9% | **1.9 / 0.7** | 99.0% → 98.5% | 98.5 / 98.5 |
| みらい (v12) | 28.4h | 85.2 | 6.0 | −92.9% | **3.3 / 1.7** | 100% → 100% | 100 / 96.5 |
| Hola Orion (v12) | 37.1h | 237.3 | 4.3 | −98.2% | **2.4 / 1.1** | 99.8% → 99.8% | 100 / 99.3 |
| हैलो तारक (v12) | 34.8h | 114.0 | 4.3 | −96.3% | **2.3 / 1.4** | 100% → 99.8% | 100 / 100 |
| Oi Luana (v12) | 27.3h | 132.5 | 5.7 | −95.7% | **2.9 / 1.1** | 100% → 99.2% | 99.2 / 99.0 |
| Привет Луна (v12) | 29.4h | 153.0 | 7.6 | −95.0% | **3.7 / 2.5** | 96.2% → 99.5% | 98.0 / 96.5 |
| Ciao Luna (v12) | 34.6h | 75.2 | 0.8 | −98.9% | **0.5 / 0.3** | 100% → 100% | 100 / 100 |

> Numbers above are measured on **keyword-specific held-out corpora** (same-language Common Voice read speech + music + noise/silence, held out from training) — deliberately realistic mixtures, close to **worst case**. On clean public read speech (AISHELL-1, 5000-clip sample; legacy measurement on the previous-generation 你好小娜) the optimized model drops to **0.8 triggers/hour** (baseline: 35.5).

> The **Before / After** columns are bare-model numbers (detection layers off). The **+L1** columns replay the same optimized models with the engine's L1 consecutive-frames gate (2-frame gap tolerance) on the identical corpora and identical sliding-window scores — Android/Web engines run L1 always-on, so those numbers are closer to deployed behavior; at cons=3 every pair lands at **≤2.6 triggers/hour**. Recall under L1 is measured with each utterance replayed live-mic-style (2 s lead-in silence + speech + 1 s tail). ⚠️ **Enabling L1 — or raising the threshold / cons_frames — can reduce wake rate** (worst observed: Salut Nova −5.3 pp, みらい −3.5 pp, Привет Луна −3.0 pp at cons=3; all other keywords ≤1 pp). Pick the operating point that fits your actual usage; both are `model_info.json` config values, no retraining needed.

> **False-trigger optimized edition**: once a keyword model is trained, one click starts the optimization — the trained model scans its negative audio corpus, finds the segments it wrongly scores as wake words (hard negatives), and retrains with them. The model learns from its own mistakes; **no user-reported audio is required**, and recall is preserved (−93% to −99% in a single round, table above).

**How to use false-trigger optimization**: after your keyword finishes training, open the Voicute console and follow:

```text
My Models → open the keyword console → Negative scan → Full retrain → download the optimized (R1) model
```

The downloaded optimized (R1) model loads exactly like the base model (same `model_info.json` and runtime code — no code changes needed) and runs fully offline as usual.

Once optimization finishes, the console lists this round's candidate models with their false-trigger rate, TTS recall and real-voice recall side by side — listen online or download ONNX / TFLite straight from the row:

![False-trigger optimization console — trained-model comparison (example: Hey Jarvis, −97.3% false triggers, 10/10 real-voice recall)](screenshot-console-en.png)

> Note: the console's "false triggers/hour" figures use the platform's internal sampling ruler; the table above uses the delivery ruler (per-file counts on held-out audio). Same models, two rulers — absolute values differ slightly, reduction trends match.

Comparison model pairs included in this repo (`models/<lang>/`):

| Keyword | Language | Baseline (`*_r0.onnx`) | Optimized (`*_r1.onnx`) |
|---------|:-------:|---------|---------|
| 你好小娜 | ZH | `nihaoxiaona_r0.onnx` | `nihaoxiaona_r1.onnx` |
| Hey Jarvis | EN | `heyjarvis_r0.onnx` | `heyjarvis_r1.onnx` |
| Salut Nova | FR | `salutnova_r0.onnx` | `salutnova_r1.onnx` |
| Apfelstrudel | DE | `apfelstrudel_r0.onnx` | `apfelstrudel_r1.onnx` |
| みらい | JA | `mirai_r0.onnx` | `mirai_r1.onnx` |
| Hola Orion | ES | `Hola Orion_v12.0_basic.zip` | `Hola Orion_v12.0_basic_r1.zip` |
| हैलो तारक | HI | `हैलो तारक_v12.0_basic.zip` | `हैलो तारक_v12.0_basic_r1.zip` |
| Oi Luana | PT | `Oi Luana_v12.0_basic.zip` | `Oi Luana_v12.0_basic_r1.zip` |
| Привет Луна | RU | `Привет Луна_v12.0_basic.zip` | `Привет Луна_v12.0_basic_r1.zip` |
| Ciao Luna | IT | `Ciao Luna_v12.0_basic.zip` | `Ciao Luna_v12.0_basic_r1.zip` |

> False-trigger optimization is production-verified on **all ten supported languages** (Chinese, English, Japanese, French, German, Spanish, Hindi, Portuguese, Russian, Italian); the optimization flow (negative scan + full retrain) takes ~40–80 minutes in practice.

> Training takes ~30 minutes per keyword. Currently supports Chinese, English, Japanese, French, German, Spanish, Hindi, Portuguese, Russian, and Italian (10 languages).

---

## Multi-keyword Models

**One model recognizes multiple keywords**: a single inference outputs the probabilities of all keywords at once — no need to run a separate model per keyword. All keywords share one backbone; each extra keyword adds only ~0.8KB of head weights. A 3-keyword model is ~135KB, and even a 10-command model is only ~167KB.

### Multi wake word

Multiple ways of saying the same wake word, packed into one model — every variant wakes the device:

| Package | Keywords |
|---------|---------|
| `models/zh/multi_xiaona_v9.3.zip` | 小娜 · 你好小娜 · 小娜小娜 |
| `models/en/multi_jarvis_v9.3.zip` | Hey Jarvis · Jarvis · Hi Jarvis |
| `models/de/multi_martina_v9.3.zip` | Martina · Tina · Hey Tina |

### Voice control

Ten media commands in a single model:

| Package | Keywords |
|---------|---------|
| `models/zh/multi_commands_v9.3.zip` | 播放 · 暂停 · 下一首 · 上一首 · 开始播放 · 停止播放 · 声音大一点 · 声音小一点 · 静音 · 继续播放 |

Four light-control commands, one model per language:

| Package | Keywords |
|---------|---------|
| `models/es/multi_N4_990ee7_v10.0.zip` | Luz roja · Luz azul · Luz verde · Luz blanca |
| `models/fr/multi_N4_f97a7e_v10.0.zip` | Lumière rouge · Lumière bleue · Lumière verte · Lumière blanche |
| `models/hi/multi_N4_8a1d43_v10.0.zip` | लाल बत्ती · नीली बत्ती · हरी बत्ती · सफ़ेद बत्ती |
| `models/pt/multi_N4_3c889a_v12.0.zip` | Luz vermelha · Luz azul · Luz verde · Luz branca |
| `models/ru/multi_N4_c44d07_v12.0.zip` | Красный свет · Синий свет · Зелёный свет · Белый свет |
| `models/it/multi_N4_ed9708_v12.0.zip` | Luce rossa · Luce blu · Luce verde · Luce bianca |

> All multi-keyword demo packages are **baseline (R0) models** — they have not gone through the false-trigger optimization flow yet. The optimization flow (negative scan → full retrain) **supports multi-keyword models too**, so an optimized edition of these packages can be generated the same way; single-keyword optimized editions are available in `models/<lang>/` (see the pairs table above).

ZIP packages load **directly, no extraction needed** (Python and Web engines detect ZIP automatically):

```python
engine.load('models/zh/multi_commands_v9.3.zip', 'models/melspectrogram.onnx')
```

The callback returns the matched keyword and its confidence (see the per-platform examples in Usage below). Custom multi-keyword models are trained at [voicute.com](https://www.voicute.com/?utm_source=github&utm_medium=readme&utm_content=readme_en).

---

## Models

onnx-wakeword is an inference-only open-source project. A compatible keyword model and its matched classification head are required at runtime. Custom models are trained online at [voicute.com](https://www.voicute.com/?utm_source=github&utm_medium=readme&utm_content=readme_en). See the Training & Deployment section above for the full workflow.

### Model files

You need two files:

| File | Purpose |
|------|---------|
| `melspectrogram.onnx` | Audio → mel spectrogram (provided in this repo) |
| `your_model.onnx` | A compatible keyword inference model |

Plus a `model_info.json`:

```json
{
  "model_type": "multi_keyword",
  "keywords": ["Hey Friday"],
  "model_file": "hey_friday.onnx",
  "mel_time": 98,
  "cons_frames": 3,
  "n_mels": 32
}
```

Multi-keyword:

```json
{
  "model_type": "multi_keyword",
  "keywords": ["turn on light", "turn off light", "volume up"],
  "model_file": "commands.onnx",
  "mel_time": 98,
  "cons_frames": 3,
  "n_mels": 32
}
```

Multi-keyword demo models are included in `models/` — see the **Multi-keyword Models** section above.

> **`mel_time`** is the model's input window in mel frames: 98 ≈ 1.0 s, 150 ≈ 1.5 s, 200 ≈ 2.0 s. Since v10.0 it is auto-selected at training time to cover each wake word's speech tail (long words get larger windows). Engines read it from `model_info.json` — no manual configuration needed. The bundled v12 demo pairs use 98 or 150 depending on word length (see models/README tables).

---

## Usage

### Web

```html
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"></script>
<script src="wakeword.js"></script>
<script>
  const engine = VoicuteWakeWord.create();
  await engine.load('model_info.json', 'melspectrogram.onnx');  // also supports ZIP
  engine.set_L1(true);
  await engine.start((word, prob) => {
    console.log(`Detected: ${word} (${(prob*100).toFixed(0)}%)`);
  });
</script>
```

### Python

**pip install (recommended):**

```bash
pip install onnx-wakeword                 # core inference (numpy + onnxruntime)
pip install "onnx-wakeword[audio]"        # + pyaudio, for microphone streaming
```

```python
from onnx_wakeword import WakeWordEngine, get_demo_model

engine = WakeWordEngine()
engine.load(*get_demo_model())   # bundled "Hey Jarvis" demo model
engine.set_L1(True)
engine.start(lambda word, prob, info: print(f'Detected: {word} ({prob:.0%})'))

# Your own model — just the keyword export; melspectrogram ships in the wheel:
engine.load('/path/to/model_info.json')
```

CLI demo: `onnx-wakeword-demo` (microphone) or `onnx-wakeword-demo --wav speech.wav` (offline, no mic needed). Full package docs: [`python/README.md`](python/README.md).

**From the repo (no pip):**

```python
from wakeword_engine import WakeWordEngine

engine = WakeWordEngine()
engine.load('models/model_info.json', 'models/melspectrogram.onnx')
engine.set_L1(True)
engine.start(lambda word, prob, info: print(f'Detected: {word}'))
```

**Mic test:** `python mic_test.py` (default model: xiaona/小娜). Models are searched in `models/zh/`, `models/en/`, etc. Use `--path /full/path/to/model.onnx` to specify a custom model file directly, or `--model manbo` for another built-in keyword.

### Android

```java
WakeWordEngine engine = new WakeWordEngine(context);
engine.load("model_info.json", "melspectrogram.onnx");
DetectionResult result = engine.process(audioChunk);
```

### Home Assistant (Wyoming)

A [Wyoming protocol](https://github.com/rhasspy/wyoming) service is included, so Home Assistant can use onnx-wakeword as a native wake-word engine — no add-on required, and it works on every HA install type (HAOS / Supervised / Container / Core).

**1. Run the service (Docker):**

```bash
docker run -d --name voicute-wakeword --restart unless-stopped --network host \
  -v /path/to/your/models:/models \
  voicute/voicute-wyoming:latest \
  --model-info /models/model_info.json --mel /app/models/melspectrogram.onnx
```

`melspectrogram.onnx` is bundled in the image — mount only your `model_info.json` + keyword `.onnx`.

**2. Add it to Home Assistant:**

Settings → Devices & services → Add Integration → **Wyoming Protocol** → host `IP` + port `10400`.

**3. Select the wake word** in Settings → Voice assistants → your assistant → Wake word.

Full guide (live-mic test, docker-compose, Home Assistant add-on): [`wyoming/README.md`](wyoming/README.md). Prefer a tutorial with screenshots and a browser-based wake word test? See [Train a custom wake word for Home Assistant](https://www.voicute.com/articles/home-assistant-wake-word.html?utm_source=github&utm_medium=readme&utm_content=ha_article_en).

---

## Anti-False-Trigger Layers

5 independent layers. Enable progressively:

| Layer | Default | Purpose |
|:-----:|:-------:|---------|
| L1 | **ON** | Consecutive frames — filters transient clicks/noise |
| L3 | OFF | 1.5s cooldown — prevents duplicate triggers |
| L5 | OFF | Energy jump — blocks video/music playback |
| L2 | OFF | Peak/background ratio — prevents silence hallucination |
| L4 | OFF | Burst detection — blocks audio feedback loops |

> **Recommended:** Start with L1 only. Add L3 if double-triggering. Add L5 for noisy environments. L2/L4 rarely needed since v9.3.

---

## Repository Structure

```
onnx-wakeword/
├── android/     # Android (Java, ONNX Runtime)
├── web/         # Web — any modern browser (JavaScript, ONNX Runtime Web)
├── python/      # Linux / Windows / macOS / Raspberry Pi (Python, ONNX Runtime)
├── esp32/       # ESP32-S3 / ESP32-P4 (ESP-IDF, INT8 TFLite)
├── wyoming/     # Home Assistant — Wyoming protocol service (Docker: x86 / NAS / Raspberry Pi)
├── ha-addon/    # Home Assistant add-on
├── Dockerfile   # Docker image (voicute/voicute-wyoming)
└── models/      # Demo models, multi-keyword packages, false-trigger optimization pairs
```

---

## Version

**v12.0 (2026-11)** — Wider w1.5 backbone across the full training pipeline; per-task voice selection; 5-draw lottery + triple-gate delivery. All seven demo pairs retrained (−93% to −99% false triggers, recall within ≤1.5 pp).

**v10.0 (2026-09)** — Adaptive recognition window for long wake words, +35% speaking-rate coverage.

**v9.3 (2026-06)** — Multi-keyword support, English keywords, false-trigger improvements.

See [models/README.md](models/README.md) for model changelog.

---

## License

This project is licensed under the [MIT License](LICENSE).
Copyright © 2026 Voicute. Custom model *training* is a separate hosted service at voicute.com — the inference engine itself is fully open source. Licensing & pricing: [voicute.com/pricing](https://www.voicute.com/pricing?utm_source=github&utm_medium=readme&utm_content=pricing_en).
