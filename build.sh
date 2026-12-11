#!/usr/bin/env bash
# Builds the repro for arm64 Android:
#
#   target/aarch64-linux-android/release/adreno-indirect-count   executable, for adb shell
#   out/adreno-indirect-count.apk                                 NativeActivity, debuggable,
#                                                                 with the Khronos validation layer
#
# Needs: rustup target aarch64-linux-android, ANDROID_NDK_HOME, ANDROID_HOME
# (build-tools and a platform, for the APK), curl, tar, zip, keytool.
# ./build.sh --no-apk builds only the executable (no ANDROID_HOME needed).
set -euo pipefail
cd "$(dirname "$0")"

: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the NDK}"
api=29
host=$(ls "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt | head -1)
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android$api-clang"
cargo build --release --target aarch64-linux-android
echo "target/aarch64-linux-android/release/adreno-indirect-count"
[ "${1:-}" = "--no-apk" ] && exit 0

: "${ANDROID_HOME:?set ANDROID_HOME to the Android SDK}"
build_tools=$(ls -d "$ANDROID_HOME"/build-tools/* | sort -V | tail -1)
platform=$(ls -d "$ANDROID_HOME"/platforms/android-* | sort -V | tail -1)
out=out
mkdir -p "$out"

# The Khronos validation layer, from the Vulkan-ValidationLayers releases.
vvl_version=1.4.363.1
vvl=$out/android-binaries-$vvl_version
if [ ! -f "$vvl/arm64-v8a/libVkLayer_khronos_validation.so" ]; then
    curl -fL -o "$vvl.tar.gz" \
        "https://github.com/KhronosGroup/Vulkan-ValidationLayers/releases/download/vulkan-sdk-$vvl_version/android-binaries-$vvl_version.tar.gz"
    tar -xzf "$vvl.tar.gz" -C "$out"
fi

staging=$out/apk
rm -rf "$staging" && mkdir -p "$staging/lib/arm64-v8a"
cp target/aarch64-linux-android/release/libadreno_indirect_count.so "$staging/lib/arm64-v8a/"
cp "$vvl/arm64-v8a/libVkLayer_khronos_validation.so" "$staging/lib/arm64-v8a/"

# Debuggable: Android loads layers from a debuggable app's own libraries.
"$build_tools/aapt2" link -o "$out/unaligned.apk" --debug-mode \
    --manifest android/AndroidManifest.xml -I "$platform/android.jar"
(cd "$staging" && zip -q -r ../unaligned.apk lib)
"$build_tools/zipalign" -f -p 4 "$out/unaligned.apk" "$out/unsigned.apk"
keystore=${ANDROID_KEYSTORE:-$HOME/.android/debug.keystore}
if [ ! -f "$keystore" ]; then
    keytool -genkeypair -keystore "$keystore" -storepass android -alias androiddebugkey \
        -keypass android -keyalg RSA -validity 10000 -dname "CN=Android Debug,O=Android,C=US"
fi
"$build_tools/apksigner" sign --ks "$keystore" --ks-pass pass:android \
    --out "$out/adreno-indirect-count.apk" "$out/unsigned.apk"
rm -f "$out/unaligned.apk" "$out/unsigned.apk"
echo "$out/adreno-indirect-count.apk"
