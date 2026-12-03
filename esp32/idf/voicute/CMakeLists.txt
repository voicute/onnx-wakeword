idf_component_register(
    SRCS
        "model_loader.cpp"
        "recognizer.cpp"
        "mel_extractor.c"
        "detect_logic.c"
    INCLUDE_DIRS "."
    REQUIRES spiffs esp_timer espressif__esp-tflite-micro espressif__esp-nn espressif__esp-dsp
)

# ---- perf patch replay -------------------------------------------------------
# perf_patches/ carries whole-file replacements for the two dependency
# components (1x1 dual-core seam + fast dilated dw; see 0cd497e / d4bfca8,
# IDF A/B 41.1 vs 70.7 ms). `idf.py set-target/reconfigure` re-downloads
# managed_components and wipes them — re-copy on EVERY configure, byte-
# compared against the canonical copy (marker tests miss stale half-patched
# files; the 11-26 IDF port shipped exactly such a file). Baseline:
# esp-tflite-micro 1.4.1, esp-nn 1.4.1 (both pinned in idf_component.yml).
set(_voicute_perf "${CMAKE_CURRENT_LIST_DIR}/perf_patches")

idf_component_get_property(_stm_dir espressif__esp-tflite-micro COMPONENT_DIR)
set(_stm_file "${_stm_dir}/tensorflow/lite/micro/kernels/esp_nn/depthwise_conv.cc")
if(EXISTS "${_stm_file}")
    file(READ "${_stm_file}" _stm_content)
    file(READ "${_voicute_perf}/depthwise_conv.cc" _stm_want)
    if(NOT _stm_content STREQUAL _stm_want)
        file(COPY "${_voicute_perf}/depthwise_conv.cc"
             DESTINATION "${_stm_dir}/tensorflow/lite/micro/kernels/esp_nn")
        message(STATUS "[voicute] perf-patch: esp-tflite-micro depthwise_conv.cc re-applied")
    endif()
endif()

idf_component_get_property(_nn_dir espressif__esp-nn COMPONENT_DIR)
set(_nn_file "${_nn_dir}/src/convolution/esp_nn_conv_esp32s3.c")
if(EXISTS "${_nn_file}")
    file(READ "${_nn_file}" _nn_content)
    file(READ "${_voicute_perf}/esp_nn_conv_esp32s3.c" _nn_want)
    if(NOT _nn_content STREQUAL _nn_want)
        file(COPY "${_voicute_perf}/esp_nn_conv_esp32s3.c"
             DESTINATION "${_nn_dir}/src/convolution")
        message(STATUS "[voicute] perf-patch: esp-nn esp_nn_conv_esp32s3.c re-applied")
    endif()
endif()
