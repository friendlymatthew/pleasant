use anyhow::{Context, Result, ensure};
use std::{
    marker::PhantomData,
    sync::{Arc, mpsc},
};

use crate::{
    Gpu, Stream,
    gpu::capture_errors,
    types::{StorageType, Type},
};
use wgpu::BufferUsages;

mod sealed {
    pub trait Sealed {}
}

/// Marks a buffer or stream whose length is known on the CPU.
///
/// This is the default length marker for [`Buffer`] and [`Stream`].
#[derive(Debug, Clone, Copy)]
pub struct Fixed;

/// Marks a buffer or stream whose logical length is determined on the GPU.
///
/// [`Stream::filter`] produces a dynamic stream because the number of matches
/// depends on the input values.
///
/// [`Buffer::capacity`] gives the maximum number of elements. [`Buffer::read_len`]
/// waits for the current count. If you also need the values, [`Buffer::to_vec`]
/// transfers the count and data together and returns only the valid elements.
///
/// ```compile_fail,E0599
/// fn length(b: &pleasant::Buffer<u32, pleasant::Dynamic>) {
///     // dynamic buffers expose read_len() instead of len()
///     let _ = b.len();
/// }
/// ```
///
/// ```compile_fail,E0599
/// fn overwrite(b: &pleasant::Buffer<u32, pleasant::Dynamic>) {
///     // only fixed-length buffers support copy_from_slice()
///     let _ = b.copy_from_slice(&[1]);
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Dynamic;

impl sealed::Sealed for Fixed {}
impl sealed::Sealed for Dynamic {}

/// A marker trait describing how a buffer or stream determines its length.
///
/// Operations such as [`Stream::map`] preserve the input marker, either [`Fixed`] or [`Dynamic`].
pub trait Length: sealed::Sealed + Copy + 'static {
    #[doc(hidden)]
    const DYNAMIC: bool;
}

impl Length for Fixed {
    const DYNAMIC: bool = false;
}

impl Length for Dynamic {
    const DYNAMIC: bool = true;
}

#[derive(Debug, Clone)]
pub(crate) struct Allocation {
    pub(crate) gpu: Gpu,
    pub(crate) raw: wgpu::Buffer,
    pub(crate) capacity: usize,
    pub(crate) count: Option<Arc<Buffer<u32>>>,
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

// below this size, copying unused capacity costs less than waiting for the count first
const SINGLE_READBACK_LIMIT: u64 = 1 << 20;

/// A typed allocation in GPU memory.
///
/// Cloned handles and compiled graphs share the same allocation.
///
/// `Buffer<bool>` stores 32 flags per GPU word, starting with the least significant bit.
/// Lengths, indices and host slices always refer to individual flags.
///
/// ```
/// # fn main() -> anyhow::Result<()> {
/// use pleasant::{Buffer, Gpu};
///
/// let gpu = Gpu::new()?;
/// let flags = Buffer::from_slice(&gpu, &[true, false, true])?;
///
/// assert_eq!(flags.len(), 3);
/// assert_eq!(flags.to_vec()?, [true, false, true]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Buffer<T: StorageType, L: Length = Fixed> {
    pub(crate) allocation: Allocation,
    marker: PhantomData<(T, L)>,
}

impl<T: StorageType> Buffer<T> {
    pub(crate) fn with_length<L: Length>(self) -> Result<Buffer<T, L>> {
        ensure!(
            self.allocation.count.is_some() == L::DYNAMIC,
            "unexpected length kind"
        );

        Ok(Buffer {
            allocation: self.allocation,
            marker: PhantomData,
        })
    }

    /// Copy a slice into a new GPU buffer.
    pub fn from_slice(gpu: &Gpu, values: &[T]) -> Result<Self> {
        let buffer = Self::zeros(gpu, values.len())?;
        buffer.copy_from_slice(values)?;
        Ok(buffer)
    }

    /// Create a buffer of the requested length with all elements set to zero.
    pub fn zeros(gpu: &Gpu, len: usize) -> Result<Self> {
        Self::allocate(gpu, len, BufferUsages::empty())
    }

    pub(crate) fn allocate(gpu: &Gpu, len: usize, extra: BufferUsages) -> Result<Self> {
        let limits = gpu.device().limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);

        let size = Self::byte_len(len)?;

        ensure!(size <= limit);

        let raw = create_buffer(
            gpu.device(),
            "pleasant storage",
            size,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST | extra,
        )?;

        Ok(Self {
            allocation: Allocation {
                ty: T::TYPE,
                gpu: gpu.clone(),
                raw,
                capacity: len,
                count: None,
            },
            marker: PhantomData,
        })
    }

    /// Returns the number of elements in the buffer.
    pub fn len(&self) -> usize {
        self.allocation.capacity
    }

    /// Returns `true` if the buffer contains no elements.
    pub fn is_empty(&self) -> bool {
        self.allocation.capacity == 0
    }

    /// Sets all elements to 0.
    pub fn clear(&self) -> Result<()> {
        self.allocation.gpu.submit(|e| {
            e.clear_buffer(self.raw(), 0, None);
        })
    }

    /// Queue a full replacement of the contents without changing the allocation.
    /// The slice length must equal the buffer length.
    pub fn copy_from_slice(&self, values: &[T]) -> Result<()> {
        ensure!(
            values.len() == self.allocation.capacity,
            "expected {} elements, received {}",
            self.allocation.capacity,
            values.len()
        );

        if self.is_empty() {
            return Ok(());
        }

        let bytes = bytemuck::cast_slice::<T, u8>(values);

        if T::TYPE == Type::Bool {
            let mut words = vec![0u32; values.len().div_ceil(32)];

            for (i, &flag) in bytes.iter().enumerate() {
                words[i / 32] |= u32::from(flag) << (i % 32);
            }

            self.allocation
                .gpu
                .queue()
                .write_buffer(self.raw(), 0, bytemuck::cast_slice(&words));
        } else {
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
}

impl<T: StorageType> Buffer<T, Dynamic> {
    /// Read the current element count from the GPU and wait for the transfer.
    pub fn read_len(&self) -> Result<usize> {
        let count = self.allocation.count.as_ref().expect("dynamic length");
        let len = count.to_vec()?[0] as usize;

        ensure!(len <= self.capacity(), "gpu count exceeds capacity");

        Ok(len)
    }
}

impl<T: StorageType, L: Length> Buffer<T, L> {
    // the size of a nonempty allocation, padded to whole words
    fn byte_len(len: usize) -> Result<u64> {
        let bytes = if T::TYPE == Type::Bool {
            len.div_ceil(8)
        } else {
            len.checked_mul(size_of::<T>())
                .context("buffer size overflow")?
        } as u64;

        bytes
            .max(size_of::<T>() as u64)
            .checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            .context("buffer alignment overflow")
    }

    /// The maximum number of elements this allocation can hold.
    pub fn capacity(&self) -> usize {
        self.allocation.capacity
    }

    /// Start a lazy stream over this buffer.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
    ///
    /// let graph = input.iter().map(|x| x + 1).compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [2, 3]);
    ///
    /// input.copy_from_slice(&[4, 5])?;
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [5, 6]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn iter(&self) -> Stream<'_, T, L> {
        Stream::from_buffer(self)
    }

    pub(crate) fn belongs_to(&self, gpu: &Gpu) -> bool {
        self.allocation.gpu.device() == gpu.device()
    }

    /// Access the full allocation, including unspecified data beyond the logical length.
    pub fn raw(&self) -> &wgpu::Buffer {
        &self.allocation.raw
    }

    /// Copy the elements back to the CPU and wait for the transfer.
    ///
    /// Small dynamic buffers transfer their count and full capacity in a single wait.
    /// Larger ones read the count first and then transfer only the live elements.
    pub fn to_vec(&self) -> Result<Vec<T>> {
        if self.capacity() == 0 {
            return Ok(Vec::new());
        }

        match &self.allocation.count {
            Some(count) if self.allocation.raw.size() > SINGLE_READBACK_LIMIT => {
                let len = count.to_vec()?[0] as usize;
                ensure!(len <= self.capacity(), "gpu count exceeds capacity");

                if len == 0 {
                    return Ok(Vec::new());
                }

                self.read(len, None)
            }
            count => self.read(self.capacity(), count.as_deref()),
        }
    }

    // transfer the first elements, of which a count on the GPU may keep fewer
    fn read(&self, len: usize, count: Option<&Buffer<u32>>) -> Result<Vec<T>> {
        let device = self.allocation.gpu.device();
        let size = Self::byte_len(len)?;
        let staging_size = size + if count.is_some() { 4 } else { 0 };

        let staging = create_buffer(
            device,
            "pleasant readback",
            staging_size,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        )?;

        self.allocation.gpu.submit(|encoder| {
            encoder.copy_buffer_to_buffer(&self.allocation.raw, 0, &staging, 0, size);

            if let Some(count) = count {
                encoder.copy_buffer_to_buffer(count.raw(), 0, &staging, size, 4);
            }
        })?;

        map_read(device, &staging)?;

        let values = {
            let bytes = staging
                .get_mapped_range(..)
                .context("could not access the mapped buffer")?;

            let (bytes, suffix) = bytes.split_at(size as usize);
            let len = if suffix.is_empty() {
                len
            } else {
                bytemuck::pod_read_unaligned::<u32>(suffix) as usize
            };

            ensure!(len <= self.capacity(), "gpu count exceeds capacity");

            if T::TYPE == Type::Bool {
                // decode each bit before constructing a rust boolean
                let words = bytemuck::cast_slice::<u8, u32>(bytes);

                (0..len)
                    .map(|i| {
                        let bit = ((words[i / 32] >> (i % 32)) & 1) as u8;

                        bytemuck::checked::cast(bit)
                    })
                    .collect()
            } else {
                bytemuck::checked::cast_slice(&bytes[..len * size_of::<T>()]).to_vec()
            }
        };

        staging.unmap();

        Ok(values)
    }
}

pub(crate) fn map_read(device: &wgpu::Device, staging: &wgpu::Buffer) -> Result<()> {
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

    Ok(())
}

pub(crate) fn create_buffer(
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
    fn dynamic_readback_matches_on_both_sides_of_the_limit() -> Result<()> {
        fn check<T: StorageType + PartialEq + std::fmt::Debug>(
            gpu: &Gpu,
            value: impl Fn(u32) -> T,
        ) -> Result<()> {
            let limit = SINGLE_READBACK_LIMIT as usize;
            let len = |bytes| {
                if T::TYPE == Type::Bool {
                    bytes * 8
                } else {
                    bytes / size_of::<T>()
                }
            };

            for n in [len(limit), len(limit) + 1] {
                let values = (0..n as u32).map(&value).collect::<Vec<_>>();
                let input = Buffer::from_slice(gpu, &values)?;
                let end = Buffer::<u32>::zeros(gpu, 1)?;
                let graph = input
                    .iter()
                    .enumerate()
                    .with_buffer(&end)
                    .filter(|((i, _), end)| i.lt(end.get(0u32).unwrap_or(0)))
                    .map(|((_, value), _)| value)
                    .compile()?;

                for live in [0, 1, 33, n] {
                    end.copy_from_slice(&[live as u32])?;

                    assert_eq!(graph.run()?.to_vec()?, values[..live]);
                }
            }

            Ok(())
        }

        let gpu = Gpu::new()?;

        check(&gpu, |i| i)?;
        check(&gpu, |i| i as u8)?;
        check(&gpu, |i| i as u16)?;
        check(&gpu, |i| i % 3 == 0)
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

    fn words(gpu: &Gpu, flags: &Buffer<bool>) -> Result<Vec<u32>> {
        let words = Buffer::<u32>::zeros(gpu, flags.len().div_ceil(32))?;

        gpu.submit(|encoder| {
            encoder.copy_buffer_to_buffer(flags.raw(), 0, words.raw(), 0, flags.raw().size());
        })?;

        words.to_vec()
    }

    #[test]
    fn host_round_trip_uses_one_bit_per_flag_and_resets_padding() -> Result<()> {
        let gpu = Gpu::new()?;

        for len in [0usize, 1, 7, 8, 31, 32, 33, 63, 64, 65, 8193] {
            let data: Vec<_> = (0..len).map(|i| i % 5 == 0).collect();
            let flags = Buffer::from_slice(&gpu, &data)?;

            assert_eq!(flags.len(), len);
            assert_eq!(flags.raw().size(), 4 * len.div_ceil(32).max(1) as u64);
            assert_eq!(flags.to_vec()?, data);

            flags.copy_from_slice(&vec![false; len])?;

            assert_eq!(flags.to_vec()?, vec![false; len]);
            assert!(flags.copy_from_slice(&vec![true; len + 1]).is_err());
        }

        let flags = Buffer::from_slice(&gpu, &[true; 35])?;

        assert_eq!(words(&gpu, &flags)?, [u32::MAX, 7]);

        let mut data = [false; 35];
        for index in [0, 7, 8, 31, 33] {
            data[index] = true;
        }

        flags.copy_from_slice(&data)?;

        assert_eq!(words(&gpu, &flags)?, [0x8000_0181, 2]);

        Ok(())
    }

    #[test]
    fn predicates_pack_in_one_dispatch_and_replay_into_the_same_buffer() -> Result<()> {
        let gpu = Gpu::new()?;
        let bytes: Vec<_> = (0..8195).map(|i| (i % 127) as u8).collect();
        let input = Buffer::from_slice(&gpu, &bytes)?;
        let flags = Buffer::<bool>::zeros(&gpu, bytes.len())?;

        let graph = input
            .iter()
            .map(|x| x.ge(b'0') & x.le(b'9'))
            .compile_into(&flags)?;

        assert_eq!(graph.dispatch_count(), 1);

        graph.run()?;

        let expected: Vec<_> = bytes.iter().map(u8::is_ascii_digit).collect();

        assert_eq!(flags.to_vec()?, expected);

        input.copy_from_slice(&vec![b'5'; bytes.len()])?;
        graph.run()?;

        assert_eq!(words(&gpu, &flags)?.last(), Some(&7));
        assert_eq!(flags.to_vec()?, vec![true; bytes.len()]);

        Ok(())
    }

    struct All;

    impl crate::Monoid for All {
        type Element = bool;

        fn identity(&self) -> bool {
            true
        }

        fn combine<'a>(
            &self,
            a: crate::Expr<'a, bool>,
            b: crate::Expr<'a, bool>,
        ) -> crate::Expr<'a, bool> {
            a & b
        }
    }

    #[test]
    fn true_identity_does_not_set_padding_bits() -> Result<()> {
        let gpu = Gpu::new()?;

        for len in [0, 1, 1025, 32769] {
            let input = Buffer::from_slice(&gpu, &vec![true; len])?;
            let graph = input.iter().reduce(All).compile()?;
            let output = graph.run()?;

            assert_eq!(words(&gpu, &output)?, [1]);

            if len > 0 {
                let mut flags = vec![true; len];
                flags[len - 1] = false;
                input.copy_from_slice(&flags)?;

                graph.run()?;

                assert_eq!(words(&gpu, &output)?, [0]);
            }
        }

        Ok(())
    }

    #[test]
    fn clear_preserves_the_allocation() -> Result<()> {
        let gpu = Gpu::new()?;
        let buffer = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;
        let shared = buffer.clone();

        buffer.clear()?;
        assert_eq!(shared.to_vec()?, [0, 0, 0, 0]);

        buffer.copy_from_slice(&[5, 6, 7, 8])?;
        assert_eq!(shared.to_vec()?, [5, 6, 7, 8]);

        buffer.clear()?;
        assert_eq!(shared.to_vec()?, [0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn clear_handles_packed_buffers() -> Result<()> {
        let gpu = Gpu::new()?;

        let bytes = Buffer::from_slice(&gpu, &[255u8; 7])?;
        bytes.clear()?;
        assert_eq!(bytes.to_vec()?, [0; 7]);

        let halves = Buffer::from_slice(&gpu, &[65535u16; 3])?;
        halves.clear()?;
        assert_eq!(halves.to_vec()?, [0; 3]);

        let flags = Buffer::from_slice(&gpu, &[true; 33])?;
        flags.clear()?;
        assert_eq!(flags.to_vec()?, [false; 33]);
        assert_eq!(words(&gpu, &flags)?, [0, 0]);
        Ok(())
    }

    #[test]
    fn clear_handles_empty_buffers() -> Result<()> {
        let gpu = Gpu::new()?;
        let buffer = Buffer::<u32>::zeros(&gpu, 0)?;

        buffer.clear()?;
        assert!(buffer.to_vec()?.is_empty());
        Ok(())
    }
}
