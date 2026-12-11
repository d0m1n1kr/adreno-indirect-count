# vkCmdDrawIndexedIndirectCount reads a stale count across command buffers (Adreno 740, Meta Quest 3)

A minimal Vulkan program, no engine. On the Adreno 740 of a Meta Quest 3,
`vkCmdDrawIndexedIndirectCount` reads its count buffer before a compute
shader's earlier write to it is available. This happens when the pipeline
barrier that orders the two ends one command buffer and the draw is in the
next command buffer of the same `vkQueueSubmit`. The draw then uses the count
as reset to 0 and draws nothing.

Pipeline barriers apply across command buffers in submission order, so the
draw must see the written count. Engines that record barriers into a command
buffer of their own hit this. [wgpu](https://github.com/gfx-rs/wgpu) does, and
through it [Bevy](https://bevy.org)'s GPU-driven rendering (GPU culling with
`multi_draw_indexed_indirect_count`): meshes go missing in some frames,
depending on how long the compute work takes.

A test of the same fault through wgpu, and a tested workaround for
wgpu-hal, are in [`wgpu/`](wgpu/README.md).

## Device

- Meta Quest 3, build `oculus/eureka/eureka:14/UP1A.231005.007.A1/53145330033300520:user`
  (Horizon OS 210, runtime Oculus 210.164.0)
- `Adreno (TM) 740 (5143:43050b00)`, Vulkan 1.3.295, driverVersion `0x80345009`
- Driver: `Qualcomm Technologies Inc. Adreno Vulkan Driver`, Driver Build:
  `810c66ceb7, Idb4ff819d7, 1782305085`, Date: 06/24/26, Compiler Version:
  `E031.50.14.00`

## What each frame does

0. barrier `DRAW_INDIRECT|COMPUTE_SHADER`/`SHADER_WRITE` → `COMPUTE_SHADER`/`SHADER_READ|SHADER_WRITE`
   (after the previous frame)
1. compute `reset`: `count = 0`
2. barrier `COMPUTE_SHADER`/`SHADER_WRITE` → `COMPUTE_SHADER`/`SHADER_READ|SHADER_WRITE`
3. compute `build`: loops `spin` times (`spin` is read from a buffer), then
   `slot = atomicAdd(count, 1)` and writes the arguments of one indexed draw,
   a triangle that covers the 4×4 target
4. barrier `COMPUTE_SHADER`/`SHADER_WRITE` → `DRAW_INDIRECT`/`INDIRECT_COMMAND_READ`
   on the count and argument buffers
5. render pass: clear to black, `vkCmdDrawIndexedIndirectCount(maxDrawCount = 1)`,
   fragment shader writes red
6. copy one pixel to a host-visible buffer; wait for a fence; red = drawn

Each variant runs 200 frames. **Expected: every frame red.** All of it is in
[`src/lib.rs`](src/lib.rs).

## Result

Full output: [`out/quest3.txt`](out/quest3.txt) (run with `adb shell`) and
[`out/quest3-validation.txt`](out/quest3-validation.txt) (the APK, under the
validation layer). Frames without the draw, of 200:

| command buffers per frame (one `vkQueueSubmit`) | spin 0 | spin 1000 | spin 1000, global barrier `ALL_COMMANDS`/`MEMORY_WRITE` → `ALL_COMMANDS`/`MEMORY_READ\|MEMORY_WRITE` | spin 1000, `vkCmdDrawIndexedIndirect` (no count) |
| --- | --- | --- | --- | --- |
| one: [1–6] | 0 | 0 | 0 | 0 |
| [1–3] [4–6]: barrier at the start of the draw's command buffer | 0 | 0 | 0 | 0 |
| **[1–4] [5–6]: barrier at the end of the compute's command buffer** | 0 | **200** | **200** | 0 |
| **[1–3] [4] [5–6]: the barrier in a command buffer of its own** | 0 | **200** | **200** | 0 |

- The same happens with frames submitted back to back, without waiting for
  each: 200 of 200.
- Only the **count** is read early. Without a count, the arguments are written
  just as late and are read correctly.
- No barrier helps once it ends a command buffer, not even a global
  `ALL_COMMANDS` memory barrier.
- With a short compute shader (spin 0) the count happens to be ready in time.

### Validation

Under `VK_LAYER_KHRONOS_validation` 1.4.363.1, the variants above produce **no
message**. The layer runs with core and synchronization validation, and with
the layer settings `syncval_shader_accesses_heuristic` and
`syncval_full_validation` on. Every message is shown, with
`enable_message_limit` off.

As a check that the layer would see a missing barrier, the program then runs
two frames that are invalid on purpose:

| check | the layer reports |
| --- | --- |
| 1: no barrier between the compute write and the draw | `SYNC-HAZARD-READ-AFTER-WRITE`: `vkCmdDrawIndexedIndirectCount reads draw count …, which was previously written by vkCmdDispatch` |
| 2: a `vkCmdFillBuffer` of the count buffer with no barrier after it | `SYNC-HAZARD-WRITE-AFTER-WRITE`: `vkCmdDispatch … writes to VkBuffer …, which was previously written by vkCmdFillBuffer` |

Without `syncval_shader_accesses_heuristic` the layer does not track what the
compute shaders write. Check 1 then passes without a message, and the
variants would pass whatever their barriers. With it, the layer found a
missing write-after-write dependency between frames in an earlier version of
this program (step 0 above).

### Workarounds

These draw in every frame:

- Record the barrier at the start of the draw's command buffer.
- Record a `vkCmdCopyBuffer` from the count buffer to a scratch buffer (after a
  barrier to `TRANSFER`), together with the final barrier, in a command buffer
  of its own: 0 of 200 (last variant). Recorded instead at the end of the
  compute's command buffer, it helps only partly: about 40 of 200 frames still
  lose the draw.
- Submit compute and draw in separate `vkQueueSubmit`s.

## Build and run

Needs Rust (2024 edition) with the `aarch64-linux-android` target, the Android
NDK, and the Android SDK (build-tools and a platform) for the APK.

```sh
rustup target add aarch64-linux-android
export ANDROID_NDK_HOME=/path/to/ndk ANDROID_HOME=/path/to/sdk
./build.sh            # the executable and out/adreno-indirect-count.apk
./build.sh --no-apk   # only the executable
```

**As a plain executable**, no validation:

```sh
adb push target/aarch64-linux-android/release/adreno-indirect-count /data/local/tmp/
adb shell /data/local/tmp/adreno-indirect-count
```

**As an APK with the validation layer**: `build.sh` downloads the layer's
Android binaries from the Vulkan-ValidationLayers releases and packs the layer
into a debuggable APK, a NativeActivity without Java code.

```sh
./run-apk.sh
```

The script installs the APK and turns the layer on for it (the global settings
`enable_gpu_debug_layers`, `gpu_debug_app`, `gpu_debug_layers`). It then starts
the APK, prints its output from logcat (tag `adreno-indirect-count`), and puts
the settings back as they were. The program enables synchronization
validation itself, through `VK_EXT_layer_settings` and
`VK_EXT_validation_features`. On the headset it shows as a panel for a few
seconds and closes.

The shaders are WGSL in `src/lib.rs`, turned into SPIR-V at start-up with
[naga](https://crates.io/crates/naga). The Vulkan calls are made directly with
[ash](https://crates.io/crates/ash).

## Not tried

- Other Adreno GPUs and other drivers.
- `vkCmdDrawIndirectCount` (non-indexed) and `vkCmdDispatchIndirect`.
