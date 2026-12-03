# Arduino 封装 (Voicute)

ESP32-S3 唤醒词推理的 Arduino 库，封装 `esp32/idf/voicute` 推理 SDK。

- 库本体: [Voicute/](Voicute/)（含 vendored TFLM/esp-nn/esp-dsp）
- 设计与喂料契约: 见 [Voicute/README.md](Voicute/README.md)

## 快速开始（验证顺序）

1. Arduino IDE / arduino-cli 装 esp32 core (3.x)，板型 ESP32S3 Dev Module
2. 打开 `Voicute/examples/Doubaodoubao_Synthetic`，编译烧录 —— 无麦即可，
   串口 115200 看 prob/mel/invoke 耗时，验证全链路
3. 接 INMP441（SCK=4, WS=5, SD=6, L/R=GND），跑 `INMP441_Wake` 实测唤醒

## 换自己的模型

```bash
python Voicute/tools/tflite_to_header.py 导出包/xxx.tflite model_xxx.h
# 把导出包里的 head.h 存到 sketch 目录的 voicute_head.h（库经 __has_include
# 自动优先加载它，未提供时回落内置的 heads/doubaodoubao.h）
# sketch 里换成 beginEmbedded(xxx_tflite, XXX_MODEL_LEN, "词名")
```

## 推理延迟自查（v1.1.0 起含快速内核）

串口每帧打印 mel/invoke 耗时。ESP32-S3 @240MHz 下 w1.5 mt150 模型：

| invoke 读数 | 判定 |
|---|---|
| ≈ 97 ms | 修复版（空洞 dw 快速内核 + 1x1 双核接缝，实时） |
| ≈ 150 ms | 旧库快照——快速内核缺失，DS-TCN dilation 块走了参考实现 |

v1.1.0（2026-11-26, commit `0cd497e`）同时把 arena 提到 96KB（w1.5 需 ~80KB，
旧 64KB 会加载失败）。`library.properties` 里看版本号；从仓库整包重新拉取即可升级。
