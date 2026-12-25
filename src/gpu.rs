use crate::{Buffer, types::StorageType};
use anyhow::{Context, Result};

/// a cloneable handle to a single wgpu device and its submission queue
#[derive(Debug, Clone)]
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    /// selects a native adapter and opens a device with default limits
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();

        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .context("could not select adapter")?;

        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .context("could not create device")?;

        Ok(Self::from_wgpu(device, queue))
    }

    pub fn from_wgpu(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self { device, queue }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn upload<T: StorageType>(&self, values: &[T]) -> Result<Buffer<T>> {
        let buffer = self.allocate(values.len())?;
        buffer.write(values)?;

        Ok(buffer)
    }

    /// Uploads packed bytes. Strings use their UTF-8 bytes.
    pub fn upload_bytes(&self, bytes: impl AsRef<[u8]>) -> Result<Buffer<u8>> {
        self.upload(bytes.as_ref())
    }

    pub fn allocate<T: StorageType>(&self, len: usize) -> Result<Buffer<T>> {
        Buffer::allocate(self, len)
    }

    /// submit the recorded commands and return the value produced by the callback
    pub fn submit<R>(&self, record: impl FnOnce(&mut wgpu::CommandEncoder) -> R) -> Result<R> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let result = record(&mut encoder);

        self.queue
            .submit([encoder.finish()])
            .context("queue submission failed")?;

        Ok(result)
    }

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

    #[test]
    fn upload_bytes_preserves_utf8_and_binary_values() -> Result<()> {
        let gpu = Gpu::new()?;
        assert_eq!(gpu.upload_bytes("é")?.readback()?, [0xc3, 0xa9]);
        assert_eq!(gpu.upload_bytes([0, 128, 255])?.readback()?, [0, 128, 255]);
        Ok(())
    }

    #[test]
    fn shared_device_copies_between_buffers() -> Result<()> {
        let gpu = Gpu::new()?;
        let shared = Gpu::from_wgpu(gpu.device().clone(), gpu.queue().clone());

        let source = gpu.upload(&[1u32, 2, 3, 4])?;
        let destination = shared.allocate::<u32>(source.len())?;

        shared.submit(|encoder| {
            encoder.copy_buffer_to_buffer(
                source.raw(),
                0,
                destination.raw(),
                0,
                source.raw().size(),
            );
        })?;

        assert_eq!(destination.readback()?, [1, 2, 3, 4]);

        Ok(())
    }

    #[test]
    fn wait_flushes_pending_uploads() -> Result<()> {
        let gpu = Gpu::new()?;
        let buffer = gpu.upload(&[42i32])?;

        gpu.wait()?;

        assert_eq!(buffer.readback()?, [42]);

        Ok(())
    }
}
