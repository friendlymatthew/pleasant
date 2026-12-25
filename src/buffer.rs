use anyhow::{Context, Result, ensure};
use std::{marker::PhantomData, sync::mpsc};

use crate::{Gpu, gpu::capture_errors, types::StorageType};
use wgpu::BufferUsages;

/// ```compile_fail
/// use pleasant::Gpu;
/// fn invalid(gpu: &Gpu) {
///     let _ = gpu.allocate::<bool>(4);
/// }
/// ```
#[derive(Debug)]
pub struct Buffer<T: StorageType> {
    gpu: Gpu,
    raw: wgpu::Buffer,
    len: usize,
    marker: PhantomData<T>,
}

impl<T: StorageType> Buffer<T> {
    pub(crate) fn allocate(gpu: &Gpu, len: usize) -> Result<Self> {
        let limits = gpu.device().limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);

        let bytes = len
            .checked_mul(size_of::<T>())
            .context("buffer size overflow")? as u64;

        // Keep empty storage bindable. The logical length still governs all operations.
        let size = bytes
            .max(1)
            .checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            .context("buffer alignment overflow")?;

        ensure!(size <= limit);

        let raw = create_buffer(
            gpu.device(),
            "pleasant storage",
            size,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        )?;

        Ok(Self {
            gpu: gpu.clone(),
            raw,
            len,
            marker: PhantomData,
        })
    }

    pub(crate) fn belongs_to(&self, gpu: &Gpu) -> bool {
        self.gpu.device() == gpu.device()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn raw(&self) -> &wgpu::Buffer {
        &self.raw
    }

    pub fn write(&self, values: &[T]) -> Result<()> {
        ensure!(
            values.len() == self.len,
            "expected {} elements, received {}",
            self.len,
            values.len()
        );

        if !self.is_empty() {
            let bytes = bytemuck::cast_slice(values);
            let aligned = bytes.len() / 4 * 4;
            if aligned != 0 {
                self.gpu
                    .queue()
                    .write_buffer(&self.raw, 0, &bytes[..aligned]);
            }
            if aligned < bytes.len() {
                let mut tail = [0; 4];
                tail[..bytes.len() - aligned].copy_from_slice(&bytes[aligned..]);
                self.gpu
                    .queue()
                    .write_buffer(&self.raw, aligned as u64, &tail);
            }
        }

        Ok(())
    }

    pub fn readback(&self) -> Result<Vec<T>> {
        if self.is_empty() {
            return Ok(Vec::new());
        }

        let device = self.gpu.device();
        let size = self.raw.size();

        let staging = create_buffer(
            device,
            "pleasant readback",
            size,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        )?;

        self.gpu.submit(|encoder| {
            encoder.copy_buffer_to_buffer(&self.raw, 0, &staging, 0, size);
        })?;

        let (tx, rx) = mpsc::channel();

        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });

        device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("waiting for GPU readback failed")?;

        rx.recv()
            .context("readback callback was dropped")?
            .context("could not map the readback buffer")?;

        let mut values = vec![T::zeroed(); self.len];

        bytemuck::cast_slice_mut(&mut values).copy_from_slice(
            &staging
                .get_mapped_range(..)
                .context("could not access the mapped buffer")?[..self.len * size_of::<T>()],
        );

        staging.unmap();

        Ok(values)
    }
}

fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: BufferUsages,
) -> Result<wgpu::Buffer> {
    capture_errors(device, || {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    })
    .with_context(|| format!("failed to allocate {size} bytes for {label}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_buffers_align_only_the_final_word() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..=255u8).chain([0, 255, 1]).collect::<Vec<_>>();
        let bytes = gpu.upload(&values)?;
        assert_eq!(bytes.raw().size(), 260);
        assert_eq!(bytes.readback()?, values);

        let halves = gpu.upload(&[65535u16, 0, 1234])?;
        assert_eq!(halves.raw().size(), 8);
        assert_eq!(halves.readback()?, [65535, 0, 1234]);
        Ok(())
    }
}
