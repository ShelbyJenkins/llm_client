//! Lmcpp - Vulkan detection
//! ========================
//! Check b13368's prerequisites without creating a logical device.

use ash::vk;

use super::*;

pub struct VulkanErr {
    pub error: LmcppError,
    /// Automatic selection must not hide this behind the CPU. Integrated GPUs alone don't count,
    /// because many older computers have one that is too old for Vulkan.
    pub gpu_expected: bool,
}

impl From<LmcppError> for VulkanErr {
    fn from(error: LmcppError) -> Self {
        Self {
            error,
            gpu_expected: false,
        }
    }
}

impl From<VulkanErr> for LmcppError {
    fn from(error: VulkanErr) -> Self {
        error.error
    }
}

impl ServerBackend {
    pub const VULKAN_PROBE_HINT: &str =
        "Check the Vulkan server, GPU driver and GGML_VK_VISIBLE_DEVICES, or select CPU.";

    fn vulkan_unavailable(reason: impl Into<String>) -> LmcppError {
        LmcppError::BackendUnavailable {
            what: "Vulkan",
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            reason: reason.into(),
        }
    }

    pub fn check_vulkan() -> Result<(), VulkanErr> {
        let probe = VulkanProbe::new()?;
        let instance = &probe.instance;
        // SAFETY: All device handles below belong to this live instance and stay in this scope.
        let mut devices = unsafe { instance.enumerate_physical_devices() }.map_err(|e| {
            Self::vulkan_unavailable(format!("Could not enumerate Vulkan devices: {e}"))
        })?;
        // b13368 uses every explicit index verbatim, bypassing GPU filtering and deduplication.
        let mask = std::env::var_os("GGML_VK_VISIBLE_DEVICES");
        if let Some(indices) = &mask {
            let mut visible = Vec::new();
            let mut ids = Vec::<vk::PhysicalDeviceIDProperties<'_>>::new();
            for index in indices
                .to_string_lossy()
                .replace(',', " ")
                .split_ascii_whitespace()
            {
                let Some(&device) = index.parse::<usize>().ok().and_then(|i| devices.get(i)) else {
                    return Err(Self::vulkan_unavailable(format!(
                        "Invalid index {index:?} in GGML_VK_VISIBLE_DEVICES. Found {} devices.",
                        devices.len()
                    ))
                    .into());
                };
                // Two drivers can expose the same card at different indices.
                let mut id = vk::PhysicalDeviceIDProperties::default();
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
                // SAFETY: The live 1.2 instance owns device and the chain borrows id exclusively.
                unsafe { instance.get_physical_device_properties2(device, &mut props) };
                if ids.iter().any(|old| {
                    old.device_uuid == id.device_uuid
                        || (old.device_luid_valid == vk::TRUE
                            && id.device_luid_valid == vk::TRUE
                            && old.device_luid == id.device_luid)
                }) {
                    return Err(Self::vulkan_unavailable(format!(
                        "Duplicate GPU at index {index:?} in GGML_VK_VISIBLE_DEVICES. List each GPU only once."
                    ))
                    .into());
                }
                ids.push(id);
                visible.push(device);
            }
            devices = visible;
        }
        if devices.is_empty() {
            return Err(Self::vulkan_unavailable(
                "No Vulkan devices are visible. Check the GPU driver and GGML_VK_VISIBLE_DEVICES.",
            )
            .into());
        }

        let mut rejected = Vec::new();
        let mut gpu_expected = false;
        for device in devices {
            // SAFETY: device was enumerated by this instance.
            let props = unsafe { instance.get_physical_device_properties(device) };
            let name = props
                .device_name_as_c_str()
                .unwrap_or(c"unnamed device")
                .to_string_lossy();
            if !matches!(
                props.device_type,
                vk::PhysicalDeviceType::DISCRETE_GPU
                    | vk::PhysicalDeviceType::INTEGRATED_GPU
                    | vk::PhysicalDeviceType::VIRTUAL_GPU
            ) {
                rejected.push(format!("{name} is not a GPU"));
                continue;
            }
            gpu_expected |= props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if props.api_version < vk::API_VERSION_1_2 {
                rejected.push(format!("{name} lacks Vulkan 1.2"));
                continue;
            }

            let mut vk11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk11);
            // SAFETY: This device supports the 1.2 query chain and ash borrows its output exclusively.
            let queues = unsafe {
                instance.get_physical_device_features2(device, &mut features);
                instance.get_physical_device_queue_family_properties(device)
            };
            if vk11.storage_buffer16_bit_access != vk::TRUE {
                rejected.push(format!("{name} lacks 16-bit storage buffer access"));
            } else if !queues
                .iter()
                .any(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                rejected.push(format!("{name} lacks a compute queue"));
            } else if mask.is_none() {
                return Ok(());
            }
        }
        if rejected.is_empty() {
            return Ok(());
        }
        Err(VulkanErr {
            error: Self::vulkan_unavailable(format!(
                "Incompatible Vulkan device selection. {}. Update the GPU driver, check GGML_VK_VISIBLE_DEVICES or select CPU.",
                rejected.join(", ")
            )),
            gpu_expected,
        })
    }
}

struct VulkanProbe {
    instance: ash::Instance,
    _loader: ash::Entry,
}

impl VulkanProbe {
    fn new() -> LmcppResult<Self> {
        // SAFETY: Trust the platform Vulkan loader and retain it through instance destruction.
        let loader = unsafe { ash::Entry::load() }.map_err(|e| {
            ServerBackend::vulkan_unavailable(format!(
                "Could not load Vulkan. Install the Vulkan loader and GPU driver: {e}"
            ))
        })?;
        // SAFETY: The loader is live. A missing version function means Vulkan 1.0.
        let version = unsafe { loader.try_enumerate_instance_version() }
            .map_err(|e| {
                ServerBackend::vulkan_unavailable(format!("Could not query the Vulkan loader: {e}"))
            })?
            .unwrap_or(vk::API_VERSION_1_0);
        if version < vk::API_VERSION_1_2 {
            return Err(ServerBackend::vulkan_unavailable(format!(
                "The loader supports Vulkan {}.{}. Install Vulkan 1.2 or newer.",
                vk::api_version_major(version),
                vk::api_version_minor(version)
            )));
        }

        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: The loader supports 1.2 and info borrows the live application data.
        let instance = unsafe { loader.create_instance(&info, None) }.map_err(|e| {
            ServerBackend::vulkan_unavailable(format!(
                "Could not initialize Vulkan 1.2. Check the installed GPU driver: {e}"
            ))
        })?;
        Ok(Self {
            instance,
            _loader: loader,
        })
    }
}

impl Drop for VulkanProbe {
    fn drop(&mut self) {
        // SAFETY: The probe has no logical devices, owns the instance and used the default allocator.
        unsafe { self.instance.destroy_instance(None) }
    }
}
