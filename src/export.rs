//! Vulkan textures whose memory CUDA writes frames into.
//!
//! wgpu has no API to export a texture's memory, so the image is made here
//! through the Vulkan HAL and handed to wgpu, which then owns it.

use ash::vk;
use iced_wgpu::wgpu;
use iced_wgpu::wgpu::hal::vulkan as vk_hal;
use std::os::unix::io::RawFd;

/// A texture and the file descriptor of the memory behind it.
pub(crate) struct ExportedTexture {
    pub texture: vk_hal::Texture,
    /// Opaque file descriptor of the memory; the caller owns it.
    pub fd: RawFd,
    /// Size of the allocation in bytes.
    pub size: u64,
    /// Row pitch of the linear image in bytes.
    pub row_pitch: u64,
}

/// Creates a linear texture with dedicated, exportable memory, so CUDA can map
/// it as a plain buffer, and exports that memory as an opaque fd.
///
/// # Safety
///
/// `desc` must describe a single-sampled 2D colour texture with one mip level
/// and one layer; the texture must not outlive `device`.
pub(crate) unsafe fn create(
    device: &vk_hal::Device,
    desc: &wgpu::hal::TextureDescriptor<'_>,
) -> Result<ExportedTexture, vk::Result> {
    let format = vk_format(desc.format).ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
    if !device
        .enabled_device_extensions()
        .contains(&ash::khr::external_memory_fd::NAME)
    {
        return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
    }
    let raw = device.raw_device();
    let instance = device.shared_instance().raw_instance();

    let mut external = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: desc.size.width,
            height: desc.size.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::LINEAR)
        .usage(
            vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external);
    let image = unsafe { raw.create_image(&info, None) }?;

    let requirements = unsafe { raw.get_image_memory_requirements(image) };
    let properties =
        unsafe { instance.get_physical_device_memory_properties(device.raw_physical_device()) };
    let Some(type_index) = (0..properties.memory_type_count).find(|&i| {
        requirements.memory_type_bits & (1 << i) != 0
            && properties.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }) else {
        unsafe { raw.destroy_image(image, None) };
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    };

    let mut export = vk::ExportMemoryAllocateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(type_index)
        .push_next(&mut export)
        .push_next(&mut dedicated);
    let memory = match unsafe { raw.allocate_memory(&allocate, None) } {
        Ok(memory) => memory,
        Err(e) => {
            unsafe { raw.destroy_image(image, None) };
            return Err(e);
        }
    };
    let free = |e| {
        unsafe {
            raw.free_memory(memory, None);
            raw.destroy_image(image, None);
        }
        e
    };
    unsafe { raw.bind_image_memory(image, memory, 0) }.map_err(free)?;

    let fd_info = vk::MemoryGetFdInfoKHR::default()
        .memory(memory)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    let fd =
        unsafe { ash::khr::external_memory_fd::Device::new(instance, raw).get_memory_fd(&fd_info) }
            .map_err(free)?;

    let layout = unsafe {
        raw.get_image_subresource_layout(
            image,
            vk::ImageSubresource {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                array_layer: 0,
            },
        )
    };

    // wgpu-hal owns the image and its memory from here, and frees both when
    // the texture drops.
    let texture = unsafe {
        device.texture_from_raw(image, desc, None, vk_hal::TextureMemory::Dedicated(memory))
    };
    Ok(ExportedTexture {
        texture,
        fd,
        size: requirements.size,
        row_pitch: layout.row_pitch,
    })
}

/// The Vulkan format of a video plane format.
fn vk_format(format: wgpu::TextureFormat) -> Option<vk::Format> {
    Some(match format {
        wgpu::TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        wgpu::TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
        wgpu::TextureFormat::R16Unorm => vk::Format::R16_UNORM,
        wgpu::TextureFormat::Rg16Unorm => vk::Format::R16G16_UNORM,
        _ => return None,
    })
}
