use anyhow::{Context, Result, ensure};
use std::{marker::PhantomData, sync::mpsc};

use crate::{
    Gpu, Stream,
    gpu::capture_errors,
    types::{StorageType, Type},
};
use wgpu::BufferUsages;

/// a fixed-length gpu buffer shared by its handles and compiled graphs
///
/// ```compile_fail,E0277
/// use pleasant::{Buffer, Gpu};
/// fn invalid(gpu: &Gpu) {
///     let _ = Buffer::<bool>::zeros(gpu, 4);
/// }
/// ```
#[derive(Debug, Clone)]
pub struct Buffer<T: StorageType> {
    pub(crate) allocation: Allocation,
    marker: PhantomData<T>,
}

#[derive(Debug, Clone)]
pub(crate) struct Allocation {
    pub(crate) gpu: Gpu,
    pub(crate) raw: wgpu::Buffer,
    pub(crate) len: usize,
    pub(crate) ty: Type,
}

impl Allocation {
    pub(crate) fn typed<T: StorageType>(&self) -> Result<Buffer<T>> {
        ensure!(self.ty == T::TYPE, "unexpected buffer element type");
        Ok(Buffer {
            allocation: self.clone(),
            marker: PhantomData,
        })
    }
}

impl<T: StorageType> Buffer<T> {
    /// start a lazy stream over this buffer
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
    /// let graph = input.iter().map(|x| x + 1).compile()?;
    /// let output = graph.run()?;
    /// assert_eq!(output.to_vec()?, [2, 3]);
    /// input.copy_from_slice(&[4, 5])?;
    /// let output = graph.run()?;
    /// assert_eq!(output.to_vec()?, [5, 6]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn iter(&self) -> Stream<'_, T> {
        Stream::from_buffer(self)
    }

    /// copy a slice into a new gpu buffer
    pub fn from_slice(gpu: &Gpu, values: &[T]) -> Result<Self> {
        let buffer = Self::zeros(gpu, values.len())?;
        buffer.copy_from_slice(values)?;
        Ok(buffer)
    }

    /// create a buffer of the requested length with all elements set to zero
    pub fn zeros(gpu: &Gpu, len: usize) -> Result<Self> {
        let limits = gpu.device().limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);

        let bytes = len
            .checked_mul(size_of::<T>())
            .context("buffer size overflow")? as u64;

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
            allocation: Allocation {
                ty: T::TYPE,
                gpu: gpu.clone(),
                raw,
                len,
            },
            marker: PhantomData,
        })
    }

    pub(crate) fn belongs_to(&self, gpu: &Gpu) -> bool {
        self.allocation.gpu.device() == gpu.device()
    }

    pub fn len(&self) -> usize {
        self.allocation.len
    }

    pub fn is_empty(&self) -> bool {
        self.allocation.len == 0
    }

    pub fn raw(&self) -> &wgpu::Buffer {
        &self.allocation.raw
    }

    /// queue a full replacement of the contents without changing the allocation
    /// the slice length must equal the buffer length
    pub fn copy_from_slice(&self, values: &[T]) -> Result<()> {
        ensure!(
            values.len() == self.allocation.len,
            "expected {} elements, received {}",
            self.allocation.len,
            values.len()
        );

        if !self.is_empty() {
            let bytes = bytemuck::cast_slice(values);
            let aligned = bytes.len() / 4 * 4;
            if aligned != 0 {
                self.allocation.gpu.queue().write_buffer(
                    &self.allocation.raw,
                    0,
                    &bytes[..aligned],
                );
            }
            if aligned < bytes.len() {
                let mut tail = [0; 4];
                tail[..bytes.len() - aligned].copy_from_slice(&bytes[aligned..]);
                self.allocation.gpu.queue().write_buffer(
                    &self.allocation.raw,
                    aligned as u64,
                    &tail,
                );
            }
        }

        Ok(())
    }

    /// copy the contents to a new host vector and wait for the transfer to complete
    pub fn to_vec(&self) -> Result<Vec<T>> {
        if self.is_empty() {
            return Ok(Vec::new());
        }

        let device = self.allocation.gpu.device();
        let size = self.allocation.raw.size();

        let staging = create_buffer(
            device,
            "pleasant readback",
            size,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        )?;

        self.allocation.gpu.submit(|encoder| {
            encoder.copy_buffer_to_buffer(&self.allocation.raw, 0, &staging, 0, size);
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

        let mut values = vec![T::zeroed(); self.allocation.len];

        bytemuck::cast_slice_mut(&mut values).copy_from_slice(
            &staging
                .get_mapped_range(..)
                .context("could not access the mapped buffer")?
                [..self.allocation.len * size_of::<T>()],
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
    fn from_slice_preserves_utf8_and_binary_values() -> Result<()> {
        let gpu = Gpu::new()?;
        assert_eq!(
            Buffer::from_slice(&gpu, "é".as_bytes())?.to_vec()?,
            [0xc3, 0xa9]
        );
        assert_eq!(
            Buffer::from_slice(&gpu, &[0u8, 128, 255])?.to_vec()?,
            [0, 128, 255]
        );
        Ok(())
    }

    #[test]
    fn zeros_and_copy_from_slice_preserve_the_allocation() -> Result<()> {
        let gpu = Gpu::new()?;
        let buffer = Buffer::<u16>::zeros(&gpu, 3)?;
        let shared = buffer.clone();
        assert_eq!(buffer.to_vec()?, [0, 0, 0]);
        buffer.copy_from_slice(&[1, 2, 65535])?;
        assert_eq!(shared.to_vec()?, [1, 2, 65535]);
        assert!(buffer.copy_from_slice(&[4, 5]).is_err());
        assert!(buffer.copy_from_slice(&[4, 5, 6, 7]).is_err());
        assert_eq!(buffer.to_vec()?, [1, 2, 65535]);
        Ok(())
    }

    #[test]
    fn empty_buffers_accept_only_empty_slices() -> Result<()> {
        let gpu = Gpu::new()?;
        let empty = Buffer::<u8>::from_slice(&gpu, &[])?;
        assert!(empty.is_empty());
        empty.copy_from_slice(&[])?;
        assert!(empty.copy_from_slice(&[1]).is_err());
        assert!(empty.to_vec()?.is_empty());
        Ok(())
    }

    #[test]
    fn packed_buffers_align_only_the_final_word() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..=255u8).chain([0, 255, 1]).collect::<Vec<_>>();
        let bytes = Buffer::from_slice(&gpu, &values)?;
        assert_eq!(bytes.raw().size(), 260);
        assert_eq!(bytes.to_vec()?, values);

        let halves = Buffer::from_slice(&gpu, &[65535u16, 0, 1234])?;
        assert_eq!(halves.raw().size(), 8);
        assert_eq!(halves.to_vec()?, [65535, 0, 1234]);
        Ok(())
    }
}
