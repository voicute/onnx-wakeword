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
# files; the 11-26 IDF port shipped exactly such a file).
# VERSION-GATED: patches are written against esp-tflite-micro 1.4.1 /
# esp-nn 1.4.1. Any other version keeps the stock file and prints a WARNING
# (whole-file replacement of an unvalidated version risks compile breaks —
# e.g. the minimal example's lock resolving esp-nn 1.4.2). Pin matching
# versions in idf_component.yml; regenerate perf_patches when moving baseline.
set(_voicute_perf "${CMAKE_CURRENT_LIST_DIR}/perf_patches")

function(_voicute_replay_perf_patch comp want src rel_dir)
    idf_component_get_property(_dir ${comp} COMPONENT_DIR)
    set(_file "${_dir}/${rel_dir}/${src}")
    if(NOT EXISTS "${_file}" OR NOT EXISTS "${_dir}/idf_component.yml")
        return()
    endif()
    file(READ "${_dir}/idf_component.yml" _yml)
    # top-level version only (nested dependency "version:" lines start indented)
    string(REGEX MATCH "(^|\n)version:[ \t]*[\"']?([0-9][0-9.]*)" _m "${_yml}")
    set(_ver "${CMAKE_MATCH_2}")
    if(NOT _ver STREQUAL want)
        message(WARNING "[voicute] perf-patch: ${comp} version ${_ver} != patched baseline ${want}; "
                "stock file kept (inference ~1.5x slower). Pin ${want} or regenerate perf_patches/.")
        return()
    endif()
    file(READ "${_file}" _cur)
    file(READ "${_voicute_perf}/${src}" _want_content)
    if(NOT _cur STREQUAL _want_content)
        file(COPY "${_voicute_perf}/${src}" DESTINATION "${_dir}/${rel_dir}")
        message(STATUS "[voicute] perf-patch: ${comp}/${src} re-applied")
    endif()
endfunction()

_voicute_replay_perf_patch(espressif__esp-tflite-micro 1.4.1 depthwise_conv.cc
    "tensorflow/lite/micro/kernels/esp_nn")
_voicute_replay_perf_patch(espressif__esp-nn 1.4.1 esp_nn_conv_esp32s3.c
    "src/convolution")
