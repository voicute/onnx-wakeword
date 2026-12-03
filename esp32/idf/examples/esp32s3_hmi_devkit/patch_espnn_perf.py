"""Re-apply the ESP32-S3 inference perf patches into managed_components.

PRIMARY mechanism: the voicute component's CMakeLists re-applies both patches
on every configure (byte-compared against the canonical copies). This script
is the manual fallback (e.g. after hand-deleting managed_components, or for
tooling that reads the files without running cmake).

Two upstream component files carry voicute-only optimizations for the
Causal DS-TCN INT8 model (invoke 149.5 -> 97.6 ms on w1.5/mt150):

  1. espressif__esp-nn/src/convolution/esp_nn_conv_esp32s3.c
     -> 1x1 pointwise dual-core seam (fix 1 in commit 0cd497e)
  2. espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/esp_nn/depthwise_conv.cc
     -> fast causal dilated dw kernel, ~35 cyc/elem vs ~3000 reference (fix 2)

Canonical patched copies live in ../../voicute/perf_patches/ (shipped with
the component). Idempotent: byte-identical targets are left alone.

Expected component versions: espressif/esp-nn 1.4.1,
espressif/esp-tflite-micro 1.4.1. Other versions get a loud warning (the
wholesale file copies may not match the surrounding APIs).
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF_DIR = os.path.normpath(os.path.join(HERE, '..', '..', 'voicute', 'perf_patches'))

TARGETS = [
    # (canonical copy, destination under managed_components/, patch marker, expected version)
    ('esp_nn_conv_esp32s3.c',
     os.path.join('managed_components', 'espressif__esp-nn',
                  'src', 'convolution', 'esp_nn_conv_esp32s3.c'),
     'esp_nn_conv_s8_mult8_1x1_oc_panel',
     '1.4.1'),
    ('depthwise_conv.cc',
     os.path.join('managed_components', 'espressif__esp-tflite-micro',
                  'tensorflow', 'lite', 'micro', 'kernels', 'esp_nn',
                  'depthwise_conv.cc'),
     'fast_dilated_dw_3x1_s8',
     '1.4.1'),
]


def component_version(managed_dir):
    yml = os.path.join(managed_dir, 'idf_component.yml')
    try:
        with open(yml, encoding='utf-8') as f:
            m = re.search(r'^version:\s*[\'"]?([\w.\-]+)', f.read(), re.M)
        return m.group(1) if m else '?'
    except OSError:
        return '?'


def main():
    os.chdir(HERE)
    rc = 0
    for src, dst, marker, want_ver in TARGETS:
        comp_dir = dst.split(os.sep)[0] + os.sep + dst.split(os.sep)[1]
        src_path = os.path.join(PERF_DIR, src)
        if not os.path.isdir(comp_dir):
            print('[Voicute] perf-patch: %s NOT FOUND - component not downloaded yet.' % comp_dir)
            print('[Voicute]             Run `idf.py set-target esp32s3` first, then re-run this script.')
            rc = 1
            continue
        ver = component_version(comp_dir)
        if ver != want_ver:
            print('[Voicute] perf-patch: WARNING %s version %s != expected %s - file is copied'
                  % (comp_dir, ver, want_ver))
            print('[Voicute]             wholesale; verify it still compiles (perf may regress).')
        # Byte-compare against the canonical copy: identical -> skip. Anything
        # else (stock re-download, stale half-patched file) -> overwrite.
        with open(src_path, 'r', encoding='utf-8') as f:
            data = f.read()
        try:
            with open(dst, 'r', encoding='utf-8') as f:
                if f.read() == data:
                    print('[Voicute] perf-patch: %s up to date, skipped' % dst)
                    continue
        except OSError:
            pass
        with open(dst, 'w', encoding='utf-8', newline='\n') as f:
            f.write(data)
        print('[Voicute] perf-patch: applied %s -> %s' % (src, dst))
    if rc == 0:
        print('[Voicute] perf patches in place (dw fast kernel + 1x1 seam).')
    return rc


if __name__ == '__main__':
    sys.exit(main())
