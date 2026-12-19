use std::ffi::CStr;

use anyhow::{anyhow, Context, Result};
use ash::vk;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

/// Embedded WGSL compute shaders tuned for AMD RDNA 3 (Radeon 780M / gfx1103) Wave32.
pub const SHADER_MATVEC_F32: &str = include_str!("../../../kernels/vulkan/matvec_f32.wgsl");
pub const SHADER_MATVEC_Q8_0: &str = include_str!("../../../kernels/vulkan/matvec_q8_0.wgsl");
pub const SHADER_MATVEC_Q4_K: &str = include_str!("../../../kernels/vulkan/matvec_q4_k.wgsl");
pub const SHADER_RMSNORM: &str = include_str!("../../../kernels/vulkan/rmsnorm.wgsl");
pub const SHADER_SWIGLU: &str = include_str!("../../../kernels/vulkan/swiglu.wgsl");
pub const SHADER_DELTANET_STEP: &str = include_str!("../../../kernels/vulkan/deltanet_step.wgsl");

/// Compile a WGSL compute shader into SPIR-V words purely in Rust via `naga`.
/// This eliminates any external Vulkan SDK / `glslc` requirement on Windows!
pub fn compile_wgsl_to_spirv(name: &str, wgsl_src: &str) -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(wgsl_src)
        .map_err(|e| anyhow!("WGSL parse failed for {name}: {}", e.emit_to_string(wgsl_src)))?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| anyhow!("WGSL validation failed for {name}: {e:?}"))?;

    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        flags: naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE,
        ..Default::default()
    };

    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .map_err(|e| anyhow!("SPIR-V codegen failed for {name}: {e:?}"))?;

    Ok(words)
}

/// Compiled SPIR-V bytecode bundle for all Hawk-LLM RDNA 3 compute kernels.
pub struct CompiledShaderBundle {
    pub matvec_f32: Vec<u32>,
    pub matvec_q8_0: Vec<u32>,
    pub matvec_q4_k: Vec<u32>,
    pub rmsnorm: Vec<u32>,
    pub swiglu: Vec<u32>,
    pub deltanet_step: Vec<u32>,
}

impl CompiledShaderBundle {
    pub fn compile_all() -> Result<Self> {
        Ok(Self {
            matvec_f32: compile_wgsl_to_spirv("matvec_f32", SHADER_MATVEC_F32)?,
            matvec_q8_0: compile_wgsl_to_spirv("matvec_q8_0", SHADER_MATVEC_Q8_0)?,
            matvec_q4_k: compile_wgsl_to_spirv("matvec_q4_k", SHADER_MATVEC_Q4_K)?,
            rmsnorm: compile_wgsl_to_spirv("rmsnorm", SHADER_RMSNORM)?,
            swiglu: compile_wgsl_to_spirv("swiglu", SHADER_SWIGLU)?,
            deltanet_step: compile_wgsl_to_spirv("deltanet_step", SHADER_DELTANET_STEP)?,
        })
    }
}

/// Capabilities probed on the active Vulkan compute device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VulkanDeviceInfo {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_amd: bool,
    pub is_integrated_apu: bool,
    pub has_uma_zerocopy_heap: bool,
    pub vram_heap_bytes: u64,
    pub shared_gtt_heap_bytes: u64,
    pub compute_queue_family: u32,
    pub max_workgroup_size_x: u32,
    pub subgroup_size: u32,
}

/// Native Vulkan Compute Backend targeting AMD Radeon 780M (RDNA 3 / gfx1103) under Windows & Linux.
/// Dynamically loads `vulkan-1.dll` / `libvulkan.so.1` via `ash::Entry::load()`.
pub struct VulkanRdna3Backend {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    physical_device: vk::PhysicalDevice,
    compute_queue: vk::Queue,
    command_pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout_4: vk::DescriptorSetLayout,
    pipeline_layout_4: vk::PipelineLayout,
    pipeline_matvec_f32: vk::Pipeline,
    pipeline_matvec_q8_0: vk::Pipeline,
    pipeline_matvec_q4_k: vk::Pipeline,
    pub info: VulkanDeviceInfo,
    uma_memory_type_index: u32,
}

// SAFETY: Access to Vulkan command submission is synchronized by caller / mutex at HybridUmaBackend level.
unsafe impl Send for VulkanRdna3Backend {}
unsafe impl Sync for VulkanRdna3Backend {}

impl VulkanRdna3Backend {
    /// Attempt to initialize Vulkan Compute, preferring AMD Radeon 780M (vendor 0x1002).
    /// Returns `Ok(None)` cleanly if no Vulkan ICD / GPU is installed (e.g. headless CI/VM).
    pub fn try_init() -> Result<Option<Self>> {
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(e) => {
                warn!("Vulkan loader not found (CPU AVX-512 fallback will be used): {e}");
                return Ok(None);
            }
        };

        let app_name = c"hawk-llm";
        let engine_name = c"hawk-rdna3";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::make_api_version(0, 1, 2, 0));

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = match unsafe { entry.create_instance(&create_info, None) } {
            Ok(inst) => inst,
            Err(e) => {
                warn!("Vulkan instance creation failed (falling back to CPU): {e:?}");
                return Ok(None);
            }
        };

        let pdevs = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
        if pdevs.is_empty() {
            unsafe { instance.destroy_instance(None) };
            warn!("No Vulkan physical devices detected.");
            return Ok(None);
        }

        // Score devices: strongly prefer AMD (0x1002) Radeon 780M / integrated APU or discrete GPU
        let mut best: Option<(i32, vk::PhysicalDevice, VulkanDeviceInfo, u32)> = None;
        for pdev in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
            let qfams = unsafe { instance.get_physical_device_queue_family_properties(pdev) };

            let Some((q_idx, _)) = qfams
                .iter()
                .enumerate()
                .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };

            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let is_amd = props.vendor_id == 0x1002;
            let is_integrated_apu = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;

            // Detect UMA zero-copy memory type (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT)
            let mut uma_mem_idx = None;
            let mut host_mem_idx = None;
            for i in 0..mem_props.memory_type_count {
                let flags = mem_props.memory_types[i as usize].property_flags;
                if flags.contains(
                    vk::MemoryPropertyFlags::DEVICE_LOCAL
                        | vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT,
                ) && uma_mem_idx.is_none()
                {
                    uma_mem_idx = Some(i);
                }
                if flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                ) && host_mem_idx.is_none()
                {
                    host_mem_idx = Some(i);
                }
            }

            let Some(chosen_mem_idx) = uma_mem_idx.or(host_mem_idx) else {
                continue;
            };

            let mut vram_heap_bytes = 0u64;
            let mut shared_gtt_heap_bytes = 0u64;
            for h in 0..mem_props.memory_heap_count {
                let heap = mem_props.memory_heaps[h as usize];
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    vram_heap_bytes = vram_heap_bytes.max(heap.size);
                } else {
                    shared_gtt_heap_bytes = shared_gtt_heap_bytes.max(heap.size);
                }
            }

            let mut score = 0i32;
            if is_amd {
                score += 100;
            }
            if name.contains("780M") || name.contains("Radeon") {
                score += 50;
            }
            if uma_mem_idx.is_some() {
                score += 30;
            }
            if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                || props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
            {
                score += 20;
            }

            let info = VulkanDeviceInfo {
                device_name: name,
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                is_amd,
                is_integrated_apu,
                has_uma_zerocopy_heap: uma_mem_idx.is_some(),
                vram_heap_bytes,
                shared_gtt_heap_bytes,
                compute_queue_family: q_idx as u32,
                max_workgroup_size_x: props.limits.max_compute_work_group_size[0],
                subgroup_size: if is_amd { 32 } else { 32 },
            };

            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pdev, info, chosen_mem_idx));
            }
        }

        let Some((_, physical_device, info, uma_memory_type_index)) = best else {
            unsafe { instance.destroy_instance(None) };
            return Ok(None);
        };

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(info.compute_queue_family)
            .queue_priorities(&priorities)];
        let device_create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
        let device = unsafe { instance.create_device(physical_device, &device_create_info, None) }
            .context("failed to create Vulkan logical device")?;

        let compute_queue = unsafe { device.get_device_queue(info.compute_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(info.compute_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }?;

        // 4-binding compute layout: uniform params + 3 storage buffers (weights, input, output)
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];

        let ds_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let descriptor_set_layout_4 =
            unsafe { device.create_descriptor_set_layout(&ds_layout_info, None) }?;

        let layouts = [descriptor_set_layout_4];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        let pipeline_layout_4 = unsafe { device.create_pipeline_layout(&pl_info, None) }?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 64,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 192,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(64)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }?;

        let shaders = CompiledShaderBundle::compile_all()?;
        let pipeline_matvec_f32 =
            create_compute_pipeline(&device, pipeline_layout_4, &shaders.matvec_f32)?;
        let pipeline_matvec_q8_0 =
            create_compute_pipeline(&device, pipeline_layout_4, &shaders.matvec_q8_0)?;
        let pipeline_matvec_q4_k =
            create_compute_pipeline(&device, pipeline_layout_4, &shaders.matvec_q4_k)?;

        info!(
            "Vulkan RDNA3 backend active: {} (VRAM={:.2} GiB, GTT={:.2} GiB, UMA zero-copy={})",
            info.device_name,
            info.vram_heap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            info.shared_gtt_heap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            info.has_uma_zerocopy_heap,
        );

        Ok(Some(Self {
            _entry: entry,
            instance,
            device,
            physical_device,
            compute_queue,
            command_pool,
            descriptor_pool,
            descriptor_set_layout_4,
            pipeline_layout_4,
            pipeline_matvec_f32,
            pipeline_matvec_q8_0,
            pipeline_matvec_q4_k,
            info,
            uma_memory_type_index,
        }))
    }

    /// Execute a GPU matrix-vector dispatch on AMD Radeon 780M using UMA zero-copy buffers.
    pub fn matvec_gpu(
        &self,
        ggml_type: hawk_gguf::GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let (pipeline, params_words): (vk::Pipeline, [u32; 4]) = match ggml_type {
            hawk_gguf::GgmlType::F32 => (self.pipeline_matvec_f32, [rows as u32, cols as u32, 0, 0]),
            hawk_gguf::GgmlType::Q8_0 => (
                self.pipeline_matvec_q8_0,
                [rows as u32, cols as u32, (cols / 32) as u32, 0],
            ),
            hawk_gguf::GgmlType::Q4K => (
                self.pipeline_matvec_q4_k,
                [rows as u32, cols as u32, (cols / 256) as u32, 0],
            ),
            other => return Err(anyhow!("Vulkan fast shader not yet bound for {other:?}")),
        };

        let _ = self.physical_device;
        let params_bytes: &[u8] = bytemuck::cast_slice(&params_words);
        let x_bytes: &[u8] = bytemuck::cast_slice(x);
        let out_byte_len = std::mem::size_of_val(out);

        // Pad weight buffer to 4-byte multiple for u32 storage access
        let weight_alloc_len = weight_bytes.len().div_ceil(4) * 4;

        let (buf_p, mem_p) = self.alloc_uma_buffer(
            params_bytes.len(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            Some(params_bytes),
        )?;
        let (buf_w, mem_w) = self.alloc_uma_buffer(
            weight_alloc_len,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Some(weight_bytes),
        )?;
        let (buf_x, mem_x) = self.alloc_uma_buffer(
            x_bytes.len(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Some(x_bytes),
        )?;
        let (buf_o, mem_o) = self.alloc_uma_buffer(
            out_byte_len,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            None,
        )?;

        let layouts = [self.descriptor_set_layout_4];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        let ds = unsafe { self.device.allocate_descriptor_sets(&ds_alloc) }?[0];

        let info_p = [vk::DescriptorBufferInfo::default()
            .buffer(buf_p)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let info_w = [vk::DescriptorBufferInfo::default()
            .buffer(buf_w)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let info_x = [vk::DescriptorBufferInfo::default()
            .buffer(buf_x)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let info_o = [vk::DescriptorBufferInfo::default()
            .buffer(buf_o)
            .offset(0)
            .range(vk::WHOLE_SIZE)];

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&info_p),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info_w),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info_x),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info_o),
        ];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = unsafe { self.device.allocate_command_buffers(&cb_alloc) }?[0];

        unsafe {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cb, &begin)?;
            self.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout_4,
                0,
                &[ds],
                &[],
            );
            self.device.cmd_dispatch(cb, rows as u32, 1, 1);
            self.device.end_command_buffer(cb)?;

            let cbs = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.compute_queue, &submit, vk::Fence::null())?;
            self.device.queue_wait_idle(self.compute_queue)?;

            // Read back directly from coherent UMA memory
            let ptr = self
                .device
                .map_memory(mem_o, 0, out_byte_len as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr() as *mut u8, out_byte_len);
            self.device.unmap_memory(mem_o);

            self.device.free_command_buffers(self.command_pool, &[cb]);
            let _ = self.device.free_descriptor_sets(self.descriptor_pool, &[ds]);
            for (b, m) in [(buf_p, mem_p), (buf_w, mem_w), (buf_x, mem_x), (buf_o, mem_o)] {
                self.device.destroy_buffer(b, None);
                self.device.free_memory(m, None);
            }
        }

        Ok(())
    }

    fn alloc_uma_buffer(
        &self,
        size: usize,
        usage: vk::BufferUsageFlags,
        initial_data: Option<&[u8]>,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let alloc_size = size.max(16) as u64;
        let b_info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&b_info, None) }?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let m_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(self.uma_memory_type_index);
        let memory = unsafe { self.device.allocate_memory(&m_info, None) }?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }?;

        if let Some(src) = initial_data {
            unsafe {
                let ptr = self
                    .device
                    .map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(src.as_ptr(), ptr as *mut u8, src.len());
                self.device.unmap_memory(memory);
            }
        }
        Ok((buffer, memory))
    }
}

impl Drop for VulkanRdna3Backend {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline(self.pipeline_matvec_f32, None);
            self.device.destroy_pipeline(self.pipeline_matvec_q8_0, None);
            self.device.destroy_pipeline(self.pipeline_matvec_q4_k, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout_4, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout_4, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spirv: &[u32],
) -> Result<vk::Pipeline> {
    let sm_info = vk::ShaderModuleCreateInfo::default().code(spirv);
    let module = unsafe { device.create_shader_module(&sm_info, None) }?;
    let entry_name = c"main";
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry_name);
    let cp_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    let pipelines = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) }
        .map_err(|(_, e)| anyhow!("Vulkan compute pipeline creation failed: {e:?}"))?;
    unsafe { device.destroy_shader_module(module, None) };
    Ok(pipelines[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_rdna3_wgsl_shaders_compile_to_valid_spirv() {
        let bundle = CompiledShaderBundle::compile_all().expect("WGSL -> SPIR-V compilation failed");
        for (name, words) in [
            ("matvec_f32", &bundle.matvec_f32),
            ("matvec_q8_0", &bundle.matvec_q8_0),
            ("matvec_q4_k", &bundle.matvec_q4_k),
            ("rmsnorm", &bundle.rmsnorm),
            ("swiglu", &bundle.swiglu),
            ("deltanet_step", &bundle.deltanet_step),
        ] {
            assert!(words.len() > 16, "SPIR-V too small for {name}");
            assert_eq!(words[0], 0x0723_0203, "Invalid SPIR-V magic in {name}");
        }
    }
}
