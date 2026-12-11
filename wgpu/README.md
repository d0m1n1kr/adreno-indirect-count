# The fault through wgpu, and a wgpu-hal workaround

wgpu-core records the barriers of a render pass in a command buffer of their
own, "(wgpu internal) Pre Pass", placed before the pass's command buffer. That
is the layout in which the Adreno 740 driver ignores the barrier for the count
of an indirect count draw (see the [main README](../README.md)). So every wgpu
app that draws with `multi_draw_indexed_indirect_count`, from counts written by
a compute pass, loses draws on a Quest 3.

This program shows it through wgpu 30.0.2. Each frame, in one command encoder:

1. a compute pass resets the count;
2. a second compute pass loops `spin` times, then writes one draw's count and
   arguments;
3. a render pass draws them indirectly.

One pixel is read back per frame; red means drawn. Frames are submitted back
to back.

## The workaround

[`wgpu-hal-adreno-indirect-count.patch`](wgpu-hal-adreno-indirect-count.patch)
applies to wgpu-hal 30.0.2. On Qualcomm GPUs it sets a new workaround flag.
With that flag, `begin_render_pass` emits a global barrier before
`vkCmdBeginRenderPass`, inside the pass's own command buffer:

- from `COMPUTE_SHADER | TRANSFER` (`SHADER_WRITE | TRANSFER_WRITE`)
- to `DRAW_INDIRECT` (`INDIRECT_COMMAND_READ`)

## Result on the Quest 3

Frames without the draw, of 120. Outputs: [`out/quest3-stock.txt`](out/quest3-stock.txt),
[`out/quest3-patched.txt`](out/quest3-patched.txt).

| draw | `VALIDATION_INDIRECT_CALL` | spin | stock wgpu-hal | patched |
| --- | --- | --- | --- | --- |
| `multi_draw_indexed_indirect_count` | off | 0 | 0 | 0 |
| `multi_draw_indexed_indirect_count` | off | 1000 | **120** | **0** |
| `multi_draw_indexed_indirect_count` | on | 1000 | **120** | **0** |
| `draw_indexed_indirect` | off | 1000 | 0 | 0 |
| `draw_indexed_indirect` | on | 0 | 120 | 120 |
| `draw_indexed_indirect` | on | 1000 | 120 | 120 |

The patch fixes the count draws.

The last two rows are a **separate fault**: with `VALIDATION_INDIRECT_CALL`
(on by default), `draw_indexed_indirect` draws nothing at all. This happens
even with a trivial compute pass, and the patch does not change it. It is not
narrowed down further.

The patch was also tried in a Bevy 0.20.1 app with GPU culling and two eye
cameras, with no other workaround. The cube was read back every 45 frames, 75
times per run:

- stock wgpu-hal: missing in 49 and in 59 of 75;
- patched: missing in 0, 1, 0 and 1 of 75. Each 1 was the first readback,
  while pipelines were still compiling.

The barrier is emitted for every render pass on Qualcomm, not only for passes
that draw indirectly. Limiting it to those would need wgpu-core to tell
wgpu-hal.

## Build and run

```sh
export ANDROID_NDK_HOME=/path/to/ndk
./build.sh             # stock wgpu-hal
./build.sh --patched   # downloads wgpu-hal 30.0.2 from crates.io, applies the patch
adb push target/stock/aarch64-linux-android/release/wgpu-indirect-count /data/local/tmp/
adb shell /data/local/tmp/wgpu-indirect-count
```
