#!/usr/bin/env bash
# Builds the wgpu test for arm64 Android, with stock wgpu-hal 30.0.2 or, with
# --patched, with wgpu-hal-adreno-indirect-count.patch applied:
#
#   ./build.sh            -> target/stock/aarch64-linux-android/release/wgpu-indirect-count
#   ./build.sh --patched  -> target/patched/aarch64-linux-android/release/wgpu-indirect-count
#
# Needs: rustup target aarch64-linux-android, ANDROID_NDK_HOME, curl, tar, patch.
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the NDK}"
host=$(ls "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt | head -1)
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android29-clang"

if [ "${1:-}" = "--patched" ]; then
    hal=vendor/wgpu-hal-30.0.2
    if [ ! -d "$hal" ]; then
        mkdir -p vendor
        curl -fsSL https://static.crates.io/crates/wgpu-hal/wgpu-hal-30.0.2.crate | tar -xz -C vendor
        (cd "$hal" && patch -p2 < ../../wgpu-hal-adreno-indirect-count.patch)
    fi
    CARGO_TARGET_DIR=target/patched cargo build --release --target aarch64-linux-android \
        --config "patch.crates-io.wgpu-hal.path=\"$hal\""
    echo target/patched/aarch64-linux-android/release/wgpu-indirect-count
else
    CARGO_TARGET_DIR=target/stock cargo build --release --target aarch64-linux-android
    echo target/stock/aarch64-linux-android/release/wgpu-indirect-count
fi
