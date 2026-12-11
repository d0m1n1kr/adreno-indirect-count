//! The Adreno 740 indirect-count fault through wgpu. Each frame, in one
//! command encoder: a compute pass resets the count, a second one loops `spin`
//! times and then writes one draw's count and arguments, and a render pass
//! draws them indirectly. One pixel is read back per frame; red means drawn.
//!
//! Built with stock wgpu-hal 30.0.2, or with wgpu-hal-adreno-indirect-count.patch
//! (see build.sh).
use wgpu::util::DeviceExt;

const FRAMES: usize = 120;

const SHADERS: &str = r#"
@group(0) @binding(0) var<storage, read_write> count: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@group(0) @binding(2) var<storage, read> spin: array<u32>;

@compute @workgroup_size(1) fn reset() { atomicStore(&count[0], 0u); }

@compute @workgroup_size(1) fn build() {
    var acc = 1u;
    for (var i = 0u; i < spin[0]; i++) { acc = acc * 1664525u + 1013904223u; }
    let slot = atomicAdd(&count[0], 1u);
    let at = slot * 5u;
    args[at + 0u] = select(3u, 4u, acc == 12345u);
    args[at + 1u] = 1u;
    args[at + 2u] = 0u;
    args[at + 3u] = 0u;
    args[at + 4u] = 0u;
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(p[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }
"#;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Draw {
    Count,
    NoCount,
}

fn run(validation: bool, draw: Draw, spin: u32) -> usize {
    let flags = if validation {
        wgpu::InstanceFlags::empty() | wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL
    } else {
        wgpu::InstanceFlags::empty()
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        flags,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
        ..Default::default()
    }))
    .expect("device");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(SHADERS.into()),
    });
    let compute = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let reset = compute("reset");
    let build = compute("build");
    let render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT;
    let buffer = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let count = buffer(16, usage);
    let args = buffer(64, usage);
    let spin_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &spin.to_le_bytes(),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0u16, 1, 2, 0]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>(),
        usage: wgpu::BufferUsages::INDEX,
    });
    let group = |pipeline: &wgpu::ComputePipeline, with_spin: bool| {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: count.as_entire_binding(),
        }];
        if with_spin {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: args.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: spin_buf.as_entire_binding(),
            });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    };
    let reset_group = group(&reset, false);
    let build_group = group(&build, true);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let readback = buffer(
        (FRAMES * 256) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );

    for frame in 0..FRAMES {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&reset);
            pass.set_bind_group(0, &reset_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&build);
            pass.set_bind_group(0, &build_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&render);
            pass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint16);
            match draw {
                Draw::Count => pass.multi_draw_indexed_indirect_count(&args, 0, &count, 0, 1),
                Draw::NoCount => pass.draw_indexed_indirect(&args, 0),
            }
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 1, y: 1, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: (frame * 256) as u64,
                    bytes_per_row: None,
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
    }
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    let data = slice.get_mapped_range().expect("mapped");
    (0..FRAMES)
        .filter(|f| data[f * 256..f * 256 + 4] != [255, 0, 0, 255])
        .count()
}

fn main() {
    for (validation, draw, spin) in [
        (false, Draw::Count, 0),
        (false, Draw::Count, 1000),
        (true, Draw::Count, 1000),
        (false, Draw::NoCount, 1000),
        (true, Draw::NoCount, 0),
        (true, Draw::NoCount, 1000),
    ] {
        let missing = run(validation, draw, spin);
        println!(
            "VALIDATION_INDIRECT_CALL {:<5} {:<8} spin {:>4}: frames without the draw {:>3} of {FRAMES}",
            validation,
            format!("{draw:?}"),
            spin,
            missing
        );
    }
}
