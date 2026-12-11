//! Minimal repro: on the Adreno 740 (Meta Quest 3), `vkCmdDrawIndexedIndirectCount`
//! reads its count buffer before a preceding compute shader's write to it is
//! available, when the pipeline barrier that orders the two is at the end of
//! one command buffer and the draw in the next command buffer of the same
//! `vkQueueSubmit`. Barriers apply across command buffers in submission order,
//! so the draw must see the count.
//!
//! Each frame:
//!
//! 1. compute `reset`: count = 0
//! 2. barrier COMPUTE_SHADER/SHADER_WRITE -> COMPUTE_SHADER/SHADER_READ|SHADER_WRITE
//! 3. compute `build`: loops `spin` times (read from a buffer), then
//!    slot = atomicAdd(count, 1) and writes the arguments of one indexed draw,
//!    a triangle covering the 4x4 target
//! 4. barrier COMPUTE_SHADER/SHADER_WRITE -> DRAW_INDIRECT/INDIRECT_COMMAND_READ
//!    on the count and argument buffers
//! 5. render pass: clear to black, vkCmdDrawIndexedIndirectCount (maxDrawCount
//!    1), red
//! 6. copy one pixel to a host-visible buffer
//!
//! Red means the frame drew. Expected: red in every frame of every variant.
//! The variants change where a new command buffer starts (all of a frame's
//! command buffers are submitted in one vkQueueSubmit), the loop count, the
//! barrier and the draw call.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;

use ash::vk;

#[cfg(target_os = "android")]
mod android;

/// Prints a line, and on Android also writes it to logcat (tag
/// `adreno-indirect-count`), where the APK's output goes.
fn say(line: &str) {
    println!("{line}");
    #[cfg(target_os = "android")]
    android::log(line);
}

const FRAMES: usize = 200;
const SIZE: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Barrier {
    /// Buffer memory barriers on the count and argument buffers, COMPUTE_SHADER /
    /// SHADER_WRITE -> DRAW_INDIRECT / INDIRECT_COMMAND_READ (as the spec asks).
    Buffer,
    /// A global memory barrier ALL_COMMANDS / MEMORY_WRITE -> ALL_COMMANDS /
    /// MEMORY_READ | MEMORY_WRITE.
    Full,
    /// No barrier before the draw: invalid. Only run under the validation
    /// layer, to see whether it reports the missing barrier.
    Missing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum DrawCall {
    /// vkCmdDrawIndexedIndirectCount, maxDrawCount 1.
    IndirectCount,
    /// vkCmdDrawIndexedIndirect, drawCount 1 (arguments still written late).
    Indirect,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Split {
    /// One command buffer.
    None,
    /// [compute] [barrier, render pass]
    BeforeBarrier,
    /// [compute, barrier] [render pass]
    AfterBarrier,
    /// [compute] [barrier] [render pass]
    Both,
}

#[derive(Clone, Copy, Debug)]
struct Variant {
    spin: u32,
    barrier: Barrier,
    draw: DrawCall,
    /// After the compute passes: barrier to TRANSFER, vkCmdCopyBuffer of the
    /// count buffer into a scratch buffer nothing reads, barrier TRANSFER ->
    /// DRAW_INDIRECT. The draw still reads the original count buffer.
    copy_count_out: bool,
    /// Submit all frames back to back and wait once at the end (as an app
    /// does), instead of waiting for each frame before submitting the next.
    pipelined: bool,
    /// Where a new command buffer starts; all of a frame's command buffers go
    /// in one vkQueueSubmit. wgpu records barriers into a command buffer of
    /// their own, so it splits before and after the barrier.
    split: Split,
    /// Invalid on purpose, for the checks of the validation layer: a
    /// vkCmdFillBuffer of the count buffer first, with no barrier after it.
    fill_first: bool,
}

const SHADERS: &str = r#"
@group(0) @binding(0) var<storage, read_write> count: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
// The loop count, written by the host, so that the compiler cannot fold the loop.
@group(0) @binding(2) var<storage, read> spin: array<u32>;

@compute @workgroup_size(1) fn reset() {
    atomicStore(&count[0], 0u);
}

@compute @workgroup_size(1) fn build() {
    // Some work before the count is written; the result only feeds a select
    // so that the loop is not removed.
    var acc = 1u;
    for (var i = 0u; i < spin[0]; i++) { acc = acc * 1664525u + 1013904223u; }
    let slot = atomicAdd(&count[0], 1u);
    let at = slot * 5u;
    args[at + 0u] = select(3u, 4u, acc == 12345u); // indexCount
    args[at + 1u] = 1u; // instanceCount
    args[at + 2u] = 0u; // firstIndex
    args[at + 3u] = 0u; // vertexOffset
    args[at + 4u] = 0u; // firstInstance
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(p[i], 0.0, 1.0);
}

@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4(1.0, 0.0, 0.0, 1.0);
}
"#;

fn spirv() -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(SHADERS).expect("WGSL");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("valid shader");
    let mut options = naga::back::spv::Options::default();
    // Plain loads and stores, as a hand-written shader would have them.
    options.bounds_check_policies = naga::proc::BoundsCheckPolicies::default();
    options.flags.remove(naga::back::spv::WriterFlags::DEBUG);
    naga::back::spv::write_vec(&module, &info, &options, None).expect("SPIR-V")
}

struct Gpu {
    _entry: ash::Entry,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
}

/// One boolean setting of the validation layer. (ash's `values` takes bytes and
/// would set valueCount to 4.)
fn bool_setting<'a>(name: &'a CStr, value: &'a [vk::Bool32; 1]) -> vk::LayerSettingEXT<'a> {
    let mut setting = vk::LayerSettingEXT::default()
        .layer_name(c"VK_LAYER_KHRONOS_validation")
        .setting_name(name)
        .ty(vk::LayerSettingTypeEXT::BOOL32);
    setting.value_count = 1;
    setting.p_values = value.as_ptr().cast();
    setting
}

/// Validation messages by message id: how often, and the first text.
static MESSAGES: Mutex<BTreeMap<String, (usize, String)>> = Mutex::new(BTreeMap::new());

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    unsafe {
        let data = &*data;
        let text = |p: *const c_char| {
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        // Keyed by the whole text, so that two hazards of the same kind (one
        // message id) on different commands are both shown.
        let id = format!("{severity:?} {}", text(data.p_message_id_name));
        let key = format!("{id}: {}", text(data.p_message));
        let message = text(data.p_message);
        let mut messages = MESSAGES.lock().unwrap();
        let entry = messages.entry(key).or_insert((0, message.clone()));
        entry.0 += 1;
        if entry.0 == 1 {
            say(&format!("validation: {id}: {message}"));
        }
    }
    vk::FALSE
}

struct Buffer {
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

impl Gpu {
    unsafe fn new() -> Gpu {
        unsafe {
            let entry = ash::Entry::load().expect("libvulkan");
            let app = vk::ApplicationInfo::default()
                .application_name(c"adreno-indirect-count")
                .api_version(vk::API_VERSION_1_2);

            // The validation layer, when the loader has put it in (on Android:
            // a debuggable APK with the layer, and the settings
            // enable_gpu_debug_layers, gpu_debug_app and gpu_debug_layers).
            let layers: Vec<String> = entry
                .enumerate_instance_layer_properties()
                .unwrap_or_default()
                .iter()
                .map(|l| {
                    CStr::from_ptr(l.layer_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            let available: Vec<String> = entry
                .enumerate_instance_extension_properties(None)
                .unwrap_or_default()
                .iter()
                .map(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            let has = |name: &CStr| available.iter().any(|a| a.as_bytes() == name.to_bytes());
            let validation = layers.iter().any(|l| l == "VK_LAYER_KHRONOS_validation")
                && has(ash::ext::debug_utils::NAME);
            let mut extensions = Vec::new();
            if validation {
                extensions.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let settings_available = has(vk::EXT_LAYER_SETTINGS_NAME);
            if settings_available {
                extensions.push(vk::EXT_LAYER_SETTINGS_NAME.as_ptr());
            }
            say(&format!(
                "layers: {layers:?}; validation messages: {}; layer settings: {}",
                if validation {
                    "on"
                } else {
                    "off (no validation layer)"
                },
                if settings_available { "on" } else { "off" },
            ));
            // Core validation plus synchronization validation.
            let on: [vk::Bool32; 1] = [vk::TRUE];
            let off: [vk::Bool32; 1] = [vk::FALSE];
            let settings = [
                bool_setting(c"validate_core", &on),
                bool_setting(c"validate_sync", &on),
                // Every message, not only the first ten of each id.
                bool_setting(c"enable_message_limit", &off),
                // Without it, synchronization validation does not track what the
                // compute shaders write, and misses a missing compute -> draw barrier.
                bool_setting(c"syncval_shader_accesses_heuristic", &on),
                bool_setting(c"syncval_full_validation", &on),
            ];
            let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
            // The same through VK_EXT_validation_features, which older layers read.
            let enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
            let mut features =
                vk::ValidationFeaturesEXT::default().enabled_validation_features(&enables);
            let mut create = vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_extension_names(&extensions);
            if settings_available {
                create = create.push_next(&mut layer_settings);
            }
            if validation {
                create = create.push_next(&mut features);
            }
            let instance = entry.create_instance(&create, None).expect("instance");
            let messenger = validation.then(|| {
                let utils = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let messenger = utils
                    .create_debug_utils_messenger(
                        &vk::DebugUtilsMessengerCreateInfoEXT::default()
                            .message_severity(
                                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                            )
                            .message_type(
                                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
                                    | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                            )
                            .pfn_user_callback(Some(on_message)),
                        None,
                    )
                    .expect("debug messenger");
                (utils, messenger)
            });
            let physical = instance.enumerate_physical_devices().expect("devices")[0];

            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            instance.get_physical_device_properties2(physical, &mut props2);
            let props = props2.properties;
            let name = CStr::from_ptr(props.device_name.as_ptr() as *const c_char);
            let driver_name = CStr::from_ptr(driver.driver_name.as_ptr() as *const c_char);
            let driver_info = CStr::from_ptr(driver.driver_info.as_ptr() as *const c_char);
            say(&format!(
                "device: {} ({:04x}:{:04x}), Vulkan {}.{}.{}, driver {} {} (driverVersion 0x{:08x})",
                name.to_string_lossy(),
                props.vendor_id,
                props.device_id,
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
                driver_name.to_string_lossy(),
                driver_info.to_string_lossy(),
                props.driver_version,
            ));

            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|f| {
                    f.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .expect("graphics+compute queue") as u32;
            let mut features12 =
                vk::PhysicalDeviceVulkan12Features::default().draw_indirect_count(true);
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .push_next(&mut features12),
                    None,
                )
                .expect("device with drawIndirectCount");
            let queue = device.get_device_queue(family, 0);
            let memory = instance.get_physical_device_memory_properties(physical);
            Gpu {
                _entry: entry,
                messenger,
                instance,
                physical,
                device,
                queue,
                family,
                memory,
            }
        }
    }

    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
        (0..self.memory.memory_type_count)
            .find(|&i| {
                bits & (1 << i) != 0
                    && self.memory.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .expect("memory type")
    }

    unsafe fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Buffer {
        unsafe {
            let raw = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .unwrap();
            let req = self.device.get_buffer_memory_requirements(raw);
            let flags = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let memory = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(self.memory_type(req.memory_type_bits, flags)),
                    None,
                )
                .unwrap();
            self.device.bind_buffer_memory(raw, memory, 0).unwrap();
            let mapped = if host {
                self.device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .unwrap() as *mut u8
            } else {
                std::ptr::null_mut()
            };
            Buffer {
                raw,
                memory,
                mapped,
            }
        }
    }
}

/// Runs one variant for FRAMES frames; returns how many frames lack the draw.
unsafe fn run(gpu: &Gpu, v: Variant) -> usize {
    unsafe {
        let d = &gpu.device;
        let code = spirv();
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .unwrap();

        // Buffers.
        let indirect = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let count = gpu.buffer(16, indirect, false);
        let args = gpu.buffer(64, indirect, false);
        let scratch = gpu.buffer(16, vk::BufferUsageFlags::TRANSFER_DST, false);
        let index = gpu.buffer(16, vk::BufferUsageFlags::INDEX_BUFFER, true);
        std::ptr::copy_nonoverlapping([0u16, 1, 2, 0].as_ptr() as *const u8, index.mapped, 8);
        let readback = gpu.buffer(
            (FRAMES * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
        );
        let spin = gpu.buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER, true);
        std::ptr::copy_nonoverlapping(v.spin.to_le_bytes().as_ptr(), spin.mapped, 4);

        // Compute pipelines.
        let bindings = [0, 1, 2].map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let set_layouts = [set_layout];
        let compute_layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            )
            .unwrap();
        let compute = |entry: &CStr| {
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(entry);
            d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(compute_layout)],
                None,
            )
            .unwrap()[0]
        };
        let reset = compute(c"reset");
        let build = compute(c"build");
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }];
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .unwrap();
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&set_layouts),
            )
            .unwrap()[0];
        let infos = [count.raw, args.raw, spin.raw].map(|b| {
            [vk::DescriptorBufferInfo {
                buffer: b,
                offset: 0,
                range: vk::WHOLE_SIZE,
            }]
        });
        let writes = [0, 1, 2].map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[i])
        });
        d.update_descriptor_sets(&writes, &[]);

        // Render target, render pass, graphics pipeline.
        let image = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D {
                        width: SIZE,
                        height: SIZE,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    ),
                None,
            )
            .unwrap();
        let req = d.get_image_memory_requirements(image);
        let image_memory = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(
                        gpu.memory_type(
                            req.memory_type_bits,
                            vk::MemoryPropertyFlags::DEVICE_LOCAL,
                        ),
                    ),
                None,
            )
            .unwrap();
        d.bind_image_memory(image, image_memory, 0).unwrap();
        let color = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(color),
                None,
            )
            .unwrap();
        let attachments = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let color_refs = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs)];
        let dependencies = [
            // The previous frame's copy of the image must have read it.
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(vk::PipelineStageFlags::TRANSFER)
                .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
        ];
        let render_pass = d
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&dependencies),
                None,
            )
            .unwrap();
        let views = [view];
        let framebuffer = d
            .create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&views)
                    .width(SIZE)
                    .height(SIZE)
                    .layers(1),
                None,
            )
            .unwrap();
        let graphics_layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"fs"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: SIZE as f32,
            height: SIZE as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: SIZE,
                height: SIZE,
            },
        }];
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let graphics = d
            .create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&multisample)
                    .color_blend_state(&blend)
                    .layout(graphics_layout)
                    .render_pass(render_pass)
                    .subpass(0)],
                None,
            )
            .unwrap()[0];

        // One command buffer per frame, all alike but for where the pixel goes.
        let command_pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )
            .unwrap();
        let cbs = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(3 * FRAMES as u32),
            )
            .unwrap();
        let parts = match v.split {
            Split::None => 1,
            Split::BeforeBarrier | Split::AfterBarrier => 2,
            Split::Both => 3,
        };
        let next = |cb: vk::CommandBuffer, frame: usize, boundary: Split, used: &mut usize| {
            if !(v.split == boundary || v.split == Split::Both) {
                return cb;
            }
            *used += 1;
            let part = *used;
            d.end_command_buffer(cb).unwrap();
            let next = cbs[frame * 3 + part];
            d.begin_command_buffer(next, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            next
        };
        for frame in 0..FRAMES {
            let cb = cbs[frame * 3];
            let mut used = 0;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            // 0. the previous frame's draw must have read the count and arguments,
            // and its compute writes must be done, before this frame writes them
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)],
                &[],
                &[],
            );

            if v.fill_first {
                // A plain hazard for the check: a fill of the count buffer,
                // then the compute write, no barrier.
                d.cmd_fill_buffer(cb, count.raw, 0, vk::WHOLE_SIZE, 0);
            }
            // 1. reset the count
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, reset);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                compute_layout,
                0,
                &[set],
                &[],
            );
            d.cmd_dispatch(cb, 1, 1, 1);
            // 2. compute -> compute
            let buffer_barrier = |b: vk::Buffer, src: vk::AccessFlags, dst: vk::AccessFlags| {
                vk::BufferMemoryBarrier::default()
                    .buffer(b)
                    .size(vk::WHOLE_SIZE)
                    .src_access_mask(src)
                    .dst_access_mask(dst)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            };
            let rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[
                    buffer_barrier(count.raw, rw, rw),
                    buffer_barrier(args.raw, rw, rw),
                ],
                &[],
            );
            // 3. build the arguments and the count
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, build);
            d.cmd_dispatch(cb, 1, 1, 1);
            // 4. compute -> indirect read
            let cb = next(cb, frame, Split::BeforeBarrier, &mut used);
            if v.copy_count_out {
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[buffer_barrier(
                        count.raw,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    )],
                    &[],
                );
                d.cmd_copy_buffer(
                    cb,
                    count.raw,
                    scratch.raw,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: 16,
                    }],
                );
            }
            match v.barrier {
                Barrier::Missing => {}
                Barrier::Buffer => d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[
                        buffer_barrier(
                            count.raw,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::INDIRECT_COMMAND_READ,
                        ),
                        buffer_barrier(
                            args.raw,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::INDIRECT_COMMAND_READ,
                        ),
                    ],
                    &[],
                ),
                Barrier::Full => d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        )],
                    &[],
                    &[],
                ),
            }
            // 5. draw
            let cb = next(cb, frame, Split::AfterBarrier, &mut used);
            let clear = [vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            }];
            d.cmd_begin_render_pass(
                cb,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(scissors[0])
                    .clear_values(&clear),
                vk::SubpassContents::INLINE,
            );
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, graphics);
            d.cmd_bind_index_buffer(cb, index.raw, 0, vk::IndexType::UINT16);
            match v.draw {
                DrawCall::IndirectCount => {
                    d.cmd_draw_indexed_indirect_count(cb, args.raw, 0, count.raw, 0, 1, 20)
                }
                DrawCall::Indirect => d.cmd_draw_indexed_indirect(cb, args.raw, 0, 1, 20),
            }
            d.cmd_end_render_pass(cb);
            // 6. read one pixel back
            d.cmd_copy_image_to_buffer(
                cb,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.raw,
                &[vk::BufferImageCopy {
                    buffer_offset: (frame * 4) as u64,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: 1, y: 1, z: 0 },
                    image_extent: vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                }],
            );
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
            d.end_command_buffer(cb).unwrap();
        }

        std::ptr::write_bytes(readback.mapped, 0x55, FRAMES * 4);
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        for frame in 0..FRAMES {
            let used = &cbs[frame * 3..frame * 3 + parts];
            let last = frame == FRAMES - 1;
            let signal = if v.pipelined && !last {
                vk::Fence::null()
            } else {
                fence
            };
            d.queue_submit(
                gpu.queue,
                &[vk::SubmitInfo::default().command_buffers(used)],
                signal,
            )
            .unwrap();
            if signal == fence {
                d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                d.reset_fences(&[fence]).unwrap();
            }
        }
        d.queue_wait_idle(gpu.queue).unwrap();
        let (mut missing, mut pattern) = (0, String::new());
        let pixels = std::slice::from_raw_parts(readback.mapped, FRAMES * 4);
        for (frame, px) in pixels.chunks_exact(4).enumerate() {
            let drawn = px == [255, 0, 0, 255];
            if !drawn {
                missing += 1;
            }
            if frame < 40 {
                pattern.push(if drawn { 'X' } else { '.' });
            }
        }
        say(&format!(
            "{}  split {}  spin {:>5}  {:<13}  barrier {:<6}  copy count out {:<5}  frames without the draw: {:>3} of {FRAMES}  {}  first 40: {pattern}",
            if v.pipelined {
                "pipelined"
            } else {
                "waited   "
            },
            format!("{:<14}", format!("{:?}", v.split)),
            v.spin,
            format!("{:?}", v.draw),
            format!("{:?}", v.barrier),
            v.copy_count_out,
            missing,
            if missing == 0 { "OK   " } else { "WRONG" },
        ));

        d.device_wait_idle().unwrap();
        d.destroy_fence(fence, None);
        d.destroy_command_pool(command_pool, None);
        d.destroy_pipeline(graphics, None);
        d.destroy_pipeline(reset, None);
        d.destroy_pipeline(build, None);
        d.destroy_pipeline_layout(graphics_layout, None);
        d.destroy_pipeline_layout(compute_layout, None);
        d.destroy_framebuffer(framebuffer, None);
        d.destroy_render_pass(render_pass, None);
        d.destroy_image_view(view, None);
        d.destroy_image(image, None);
        d.free_memory(image_memory, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        d.destroy_shader_module(module, None);
        for b in [count, args, scratch, index, readback, spin] {
            d.destroy_buffer(b.raw, None);
            d.free_memory(b.memory, None);
        }
        missing
    }
}

/// Prints the validation messages collected so far, and forgets them.
fn report_messages(during: &str, gpu: &Gpu) {
    if gpu.messenger.is_none() {
        return;
    }
    unsafe { gpu.device.device_wait_idle().unwrap() };
    let mut messages = MESSAGES.lock().unwrap();
    say(&format!(
        "validation during {during}: {} kind(s) of message",
        messages.len()
    ));
    for (key, (count, _)) in messages.iter() {
        let short: String = key.lines().next().unwrap_or("").chars().take(260).collect();
        say(&format!("validation: {count:>6} x {short}"));
    }
    messages.clear();
}

/// Runs every variant; returns how many lost draws.
pub fn run_all() -> usize {
    unsafe {
        let gpu = Gpu::new();
        let _ = gpu.physical;
        let mut variants = Vec::new();
        for split in [
            Split::None,
            Split::BeforeBarrier,
            Split::AfterBarrier,
            Split::Both,
        ] {
            let base = Variant {
                spin: 1000,
                barrier: Barrier::Buffer,
                draw: DrawCall::IndirectCount,
                copy_count_out: false,
                pipelined: false,
                split,
                fill_first: false,
            };
            variants.push(Variant { spin: 0, ..base });
            variants.push(base);
            variants.push(Variant {
                barrier: Barrier::Full,
                ..base
            });
            variants.push(Variant {
                draw: DrawCall::Indirect,
                ..base
            });
        }
        // Frames submitted back to back, as an app does: the same.
        variants.push(Variant {
            spin: 1000,
            barrier: Barrier::Buffer,
            draw: DrawCall::IndirectCount,
            copy_count_out: false,
            pipelined: true,
            split: Split::AfterBarrier,
            fill_first: false,
        });
        // A workaround: a copy from the count buffer, recorded with the barrier
        // in the draw's command buffer.
        variants.push(Variant {
            spin: 1000,
            barrier: Barrier::Buffer,
            draw: DrawCall::IndirectCount,
            copy_count_out: true,
            pipelined: false,
            split: Split::Both,
            fill_first: false,
        });
        let mut wrong = 0;
        for v in variants {
            if run(&gpu, v) > 0 {
                wrong += 1;
            }
        }
        say(&format!("{wrong} variant(s) lost draws"));
        report_messages("the variants", &gpu);
        // Under the validation layer, invalid on purpose and not counted above:
        // whether the layer reports a missing barrier.
        if gpu.messenger.is_some() {
            let check = Variant {
                spin: 1000,
                barrier: Barrier::Buffer,
                draw: DrawCall::IndirectCount,
                copy_count_out: false,
                pipelined: false,
                split: Split::None,
                fill_first: false,
            };
            say(
                "check 1 of the validation layer: no barrier between the compute write and the draw",
            );
            run(
                &gpu,
                Variant {
                    barrier: Barrier::Missing,
                    ..check
                },
            );
            report_messages("check 1", &gpu);
            say(
                "check 2 of the validation layer: a fill of the count buffer with no barrier after it",
            );
            run(
                &gpu,
                Variant {
                    fill_first: true,
                    ..check
                },
            );
            report_messages("check 2", &gpu);
        }
        gpu.device.destroy_device(None);
        if let Some((utils, messenger)) = &gpu.messenger {
            utils.destroy_debug_utils_messenger(*messenger, None);
        }
        gpu.instance.destroy_instance(None);
        say("done");
        wrong
    }
}
