use anyhow::{Context, Result};
#[cfg(target_os = "linux")]
use std::sync::{Mutex, MutexGuard, OnceLock};

/// A handle to a wgpu device and its submission queue.
#[derive(Debug, Clone)]
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    /// Selects a native adapter and opens a device with default limits.
    pub fn new() -> Result<Self> {
        #[cfg(not(target_os = "linux"))]
        let instance = wgpu::Instance::default();

        #[cfg(target_os = "linux")]
        let instance = {
            // Workarounds for NVIDIA's Linux driver (580.178.04 on a GB10), where tests running on more
            // than one thread crashed or hung:
            // - One instance for the whole process, never dropped. Dropping the last Vulkan instance
            //   and creating a new one while another thread does the same jumps to a null pointer
            //   inside the driver's `vk_icdNegotiateLoaderICDInterfaceVersion`.
            // - No OpenGL backend. `eglDestroyContext` on one thread while another is in
            //   `vkDestroyDevice` deadlocks inside the driver.
            // - One pipeline compiled at a time (see `compiling`). Creating a device compiles one too.
            static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();

            INSTANCE.get_or_init(|| {
                let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
                descriptor.backends = wgpu::Backends::PRIMARY;
                wgpu::Instance::new(descriptor)
            })
        };
        #[cfg(target_os = "linux")]
        let _compiling = compiling();

        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .context("could not select adapter")?;

        let descriptor = wgpu::DeviceDescriptor {
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .context("could not create device")?;

        Ok(Self::from_wgpu(device, queue))
    }

    /// Wraps an existing wgpu device and its queue.
    ///
    /// Use [`crate::ComputeGraph::encode`] to record a graph into your command
    /// encoder. Submit it before reading the outputs. [`crate::Buffer::raw`]
    /// exposes the full underlying allocation, including any unused capacity.
    pub fn from_wgpu(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self { device, queue }
    }

    /// Returns a reference to the underlying wgpu device.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns a reference to the device's submission queue.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Submit the recorded commands and return the value produced by the callback.
    pub fn submit<R>(&self, record: impl FnOnce(&mut wgpu::CommandEncoder) -> R) -> Result<R> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let result = record(&mut encoder);

        self.queue
            .submit([encoder.finish()])
            .context("queue submission failed")?;

        Ok(result)
    }

    /// Flushes the queue and waits for all previously submitted work to finish.
    pub fn wait(&self) -> Result<()> {
        let index = self
            .queue
            .submit([])
            .context("failed to flush the GPU queue")?;

        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .context("waiting for work failed")?;

        Ok(())
    }
}

/// Held while the driver compiles a pipeline, so that only one thread in the process does.
///
/// Two threads inside `vkCreateComputePipelines` at the same moment, each on its own device,
/// crashed in NVIDIA's Linux driver (580.178.04 on a GB10).
#[cfg(target_os = "linux")]
pub(crate) fn compiling() -> MutexGuard<'static, ()> {
    static COMPILING: Mutex<()> = Mutex::new(());

    COMPILING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn capture_errors<T>(
    device: &wgpu::Device,
    create: impl FnOnce() -> T,
) -> std::result::Result<T, wgpu::Error> {
    use wgpu::ErrorFilter;

    let oom = device.push_error_scope(ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(ErrorFilter::Validation);
    let internal = device.push_error_scope(ErrorFilter::Internal);

    let resource = create();

    let mut error = None;

    for scope in [internal, validation, oom] {
        error = error.or(pollster::block_on(scope.pop()));
    }

    match error {
        Some(err) => Err(err),
        None => Ok(resource),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Buffer;

    #[test]
    fn shared_device_copies_between_buffers() -> Result<()> {
        let gpu = Gpu::new()?;
        let shared = Gpu::from_wgpu(gpu.device().clone(), gpu.queue().clone());

        let source = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;
        let destination = Buffer::<u32>::zeros(&shared, source.len())?;

        shared.submit(|encoder| {
            encoder.copy_buffer_to_buffer(
                source.raw(),
                0,
                destination.raw(),
                0,
                source.raw().size(),
            );
        })?;

        assert_eq!(destination.to_vec()?, [1, 2, 3, 4]);

        Ok(())
    }

    #[test]
    fn wait_flushes_pending_uploads() -> Result<()> {
        let gpu = Gpu::new()?;
        let buffer = Buffer::from_slice(&gpu, &[42i32])?;

        gpu.wait()?;

        assert_eq!(buffer.to_vec()?, [42]);

        Ok(())
    }
}
