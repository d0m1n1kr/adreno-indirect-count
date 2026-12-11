#!/usr/bin/env bash
# Installs the APK, turns the validation layer on for it, runs it and prints
# its output from logcat. Leaves the GPU debug settings as they were.
set -euo pipefail
cd "$(dirname "$0")"
package=io.github.d0m1n1kr.adrenoindirectcount
adb install -r out/adreno-indirect-count.apk >/dev/null

before=$(for s in enable_gpu_debug_layers gpu_debug_app gpu_debug_layers; do adb shell settings get global $s; done)
restore() {
    set -- $before
    for s in enable_gpu_debug_layers gpu_debug_app gpu_debug_layers; do
        if [ "$1" = null ]; then adb shell settings delete global $s >/dev/null; else adb shell settings put global $s "$1"; fi
        shift
    done
}
trap restore EXIT
adb shell settings put global enable_gpu_debug_layers 1
adb shell settings put global gpu_debug_app $package
adb shell settings put global gpu_debug_layers VK_LAYER_KHRONOS_validation

adb logcat -c
adb shell am force-stop $package
adb shell am start -n $package/android.app.NativeActivity >/dev/null
for _ in $(seq 120); do
    sleep 2
    adb logcat -d -s adreno-indirect-count:I | grep -q ' done$' && break
done
adb logcat -d -s adreno-indirect-count:I | sed -E 's/^.*adreno-indirect-count: //' | grep -v '^-----'
