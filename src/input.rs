use crate::{
    Buffer, Gpu, StorageType,
    buffer::Allocation,
    graph::Operation,
    source::{ProducerId, Source},
    types::Type,
};
use anyhow::{Result, ensure};
use std::rc::Rc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputBinding {
    Element(Type),
    Buffer(Type),
    DynamicElement(Type),
    DynamicBuffer(Type),
}

impl InputBinding {
    pub(crate) fn dynamic(self) -> bool {
        matches!(self, Self::DynamicElement(_) | Self::DynamicBuffer(_))
    }

    pub(crate) fn element(ty: Type, dynamic: bool) -> Self {
        if dynamic {
            Self::DynamicElement(ty)
        } else {
            Self::Element(ty)
        }
    }

    // lookup arguments pass the logical length to the transform
    pub(crate) fn argument_type(self) -> Type {
        match self {
            Self::Element(ty) | Self::DynamicElement(ty) => ty,
            Self::Buffer(_) | Self::DynamicBuffer(_) => Type::U32,
        }
    }

    pub(crate) fn ty(self) -> Type {
        match self {
            Self::Element(ty)
            | Self::Buffer(ty)
            | Self::DynamicElement(ty)
            | Self::DynamicBuffer(ty) => ty,
        }
    }
}

/// One shader slot and the source that supplies it.
#[derive(Clone)]
pub(crate) struct Input<'a> {
    source: Source<'a>,
    binding: InputBinding,
}

impl<'a> Input<'a> {
    pub(crate) fn element<T: StorageType>(buffer: &'a Buffer<T, impl crate::Length>) -> Self {
        Self::from_source::<T>(Source::Buffer(&buffer.allocation))
    }

    pub(crate) fn from_source<T: StorageType>(source: Source<'a>) -> Self {
        Self {
            source,
            binding: InputBinding::Element(T::TYPE),
        }
    }

    #[track_caller]
    pub(crate) fn deferred<T: StorageType>(
        inputs: Rc<[Self]>,
        operation: impl Operation<T> + 'a,
    ) -> Self {
        Self::from_source::<T>(Source::deferred(
            ProducerId::new(),
            inputs,
            operation,
            std::panic::Location::caller(),
        ))
    }

    pub(crate) fn source(&self) -> &Source<'a> {
        &self.source
    }

    pub(crate) fn binding(&self) -> InputBinding {
        self.binding
    }

    pub(crate) fn lookup<T: StorageType>(source: Source<'a>) -> Self {
        Self {
            source,
            binding: InputBinding::Buffer(T::TYPE),
        }
    }

    pub(crate) fn as_lookup(&self) -> Self {
        Self {
            source: self.source.clone(),
            binding: InputBinding::Buffer(self.binding.ty()),
        }
    }

    /// deduplicates shader inputs and returns their slot index
    pub(crate) fn intern(self, inputs: &mut Vec<Self>) -> usize {
        if let Some(slot) = inputs
            .iter()
            .position(|other| self.binding == other.binding && self.source.same(&other.source))
        {
            return slot;
        }

        inputs.push(self);
        inputs.len() - 1
    }
}

/// A borrowed binding after checking device ownership.
#[derive(Clone, Copy)]
pub struct BoundInput<'a> {
    pub(crate) raw: &'a wgpu::Buffer,
    pub(crate) count: Option<&'a wgpu::Buffer>,
    pub(crate) binding: InputBinding,
    pub(crate) len: usize,
}

impl<'a> BoundInput<'a> {
    pub(crate) fn signature(inputs: &[Self]) -> Vec<InputBinding> {
        inputs.iter().map(|input| input.binding).collect()
    }

    pub(crate) fn new<T: StorageType>(buffer: &'a Buffer<T>) -> Self {
        Self {
            raw: buffer.raw(),
            count: None,
            binding: InputBinding::Element(T::TYPE),
            len: buffer.len(),
        }
    }
}

pub(crate) fn bind<'a>(
    gpu: &Gpu,
    buffers: &'a [(Allocation, InputBinding)],
) -> Result<Vec<BoundInput<'a>>> {
    ensure!(!buffers.is_empty(), "invalid input count");
    let len = buffers[0].0.capacity;
    buffers
        .iter()
        .enumerate()
        .map(|(i, (buffer, binding))| {
            let binding = *binding;
            ensure!(
                buffer.gpu.device() == gpu.device(),
                "input and stream belong to different GPU devices"
            );
            ensure!(
                buffer.ty == binding.ty(),
                "input {i} has an unexpected element type"
            );
            let count = buffer.count.as_ref().map(|value| value.raw());
            let binding = match binding {
                InputBinding::Element(ty) => {
                    ensure!(
                        buffer.capacity == len,
                        "zip requires equal lengths, input {i} has {} elements, expected {len}",
                        buffer.capacity
                    );
                    ensure!(
                        count == buffers[0].0.count.as_ref().map(|value| value.raw()),
                        "dynamic zip requires a shared length source"
                    );

                    // zipped inputs share the first element count
                    InputBinding::element(ty, i == 0 && count.is_some())
                }
                InputBinding::Buffer(ty) if count.is_some() => InputBinding::DynamicBuffer(ty),
                InputBinding::Buffer(_) => {
                    ensure!(
                        buffer.capacity != 0 || (len == 0 && buffers[0].0.count.is_some()),
                        "lookup buffers must be nonempty"
                    );

                    binding
                }
                _ => unreachable!("dynamic slots are assigned during binding"),
            };

            Ok(BoundInput {
                count,
                raw: &buffer.raw,
                binding,
                len: buffer.capacity,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expression, monoid};

    #[test]
    fn resolve_mixed_sources_in_binding_order() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let lookup = Buffer::from_slice(&gpu, &[-7i32])?;
        let mut buffers = [
            (input.allocation.clone(), InputBinding::Element(Type::U32)),
            (lookup.allocation.clone(), InputBinding::Buffer(Type::I32)),
        ];
        let bound = bind(&gpu, &buffers)?;
        assert_eq!(bound[0].raw, input.raw());
        assert_eq!(bound[1].raw, lookup.raw());
        buffers[0].1 = InputBinding::Element(Type::I32);
        assert!(bind(&gpu, &buffers).is_err());
        let indices = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let output = indices
            .with_buffer(&lookup)
            .map(|(i, t)| t.get(i - 1).unwrap_or(0))
            .run()?;
        assert_eq!(output.to_vec()?, [-7, 0]);
        Ok(())
    }

    #[test]
    fn chained_zips_take_flat_buffers_and_reuse_bindings() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
        let b = Buffer::from_slice(&gpu, &[-1i32, 0, 1])?;
        let c = Buffer::from_slice(&gpu, &[1.5f32, 2.5, 3.5])?;
        let output = Buffer::zeros(&gpu, 3)?;

        let pipeline = a
            .iter()
            .map(|x| x * 2)
            .zip(&b.iter())
            .zip(&c.iter())
            .enumerate()
            .map(|(i, ((x, y), z))| y.lt(0).select(z, (x + i).eq(7).select(1.0f32, 0.0f32)));

        let plan = pipeline.compile_into(&output)?;

        assert_eq!(plan.dispatch_count(), 1);

        plan.run()?;

        assert_eq!(output.to_vec()?, [1.5, 1.0, 0.0]);

        b.copy_from_slice(&[1, -1, -1])?;
        gpu.submit(|encoder| plan.encode(encoder))?;

        assert_eq!(output.to_vec()?, [0.0, 2.5, 3.5]);

        Ok(())
    }

    #[test]
    fn zip_checks_every_buffer_before_dispatch() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let b = Buffer::from_slice(&gpu, &[3u32, 4])?;
        let short = Buffer::<u32>::zeros(&gpu, 1)?;
        let empty = Buffer::<u32>::zeros(&gpu, 0)?;
        let other = Buffer::<u32>::zeros(&Gpu::new()?, 2)?;

        fn add<'a>(x: &'a Buffer<u32>, y: &'a Buffer<u32>) -> crate::Stream<'a, u32> {
            x.iter().zip(&y.iter()).map(|(x, y)| x + y)
        }

        for error in [
            add(&a, &short).run().unwrap_err(),
            add(&empty, &b).compile_into(&short).unwrap_err(),
            add(&short, &a).compile_into(&b).unwrap_err(),
        ] {
            assert!(error.to_string().contains("equal lengths"));
        }

        assert!(
            add(&a, &other)
                .run()
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );
        assert!(
            add(&a, &b)
                .compile_into(&b)
                .unwrap_err()
                .to_string()
                .contains("distinct input")
        );
        assert!(add(&a, &b).compile_into(&short).is_err());

        assert_eq!(b.to_vec()?, [3, 4]);
        assert_eq!(add(&a, &a).run()?.to_vec()?, [2, 4]);
        assert!(add(&empty, &empty).run()?.is_empty());

        Ok(())
    }

    #[test]
    fn zipped_dot_product_only_binds_original_inputs_in_first_pass() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = (0..4099u32).map(|i| i % 23).collect::<Vec<_>>();
        let b = (0..4099u32).map(|i| i % 17).collect::<Vec<_>>();
        let expected = a.iter().zip(&b).map(|(x, y)| x * y).sum::<u32>();

        let dot = Expression::<u32>::new()
            .zip::<u32>(1)
            .map(|(x, y)| x * y)
            .reduce(monoid::SumU32);
        let sources = [
            dot.initial_wgsl(vec![
                InputBinding::Element(Type::U32),
                InputBinding::Element(Type::U32),
            ]),
            dot.partial_wgsl(),
        ];

        assert!(sources[0].contains("transform(input[i], input1[i])"));
        assert!(!sources[1].contains("input1"));

        let output = Buffer::zeros(&gpu, 1)?;

        let left = Buffer::from_slice(&gpu, &a)?;
        let right = Buffer::from_slice(&gpu, &b)?;
        left.iter()
            .zip(&right.iter())
            .map(|(x, y)| x * y)
            .reduce(monoid::SumU32)
            .compile_into(&output)?
            .run()?;

        assert_eq!(output.to_vec()?, [expected]);

        let empty = Buffer::<u32>::zeros(&gpu, 0)?;

        assert_eq!(
            empty
                .iter()
                .zip(&empty.iter())
                .map(|(x, y)| x * y)
                .reduce(monoid::SumU32)
                .run()?
                .to_vec()?,
            [0]
        );

        Ok(())
    }

    #[test]
    fn zipped_scans_propagate_offsets_over_multiple_levels() -> Result<()> {
        let gpu = Gpu::new()?;
        let len = 65_539;
        let bytes = (0..len)
            .map(|i| if i % 3 == 0 { 123u32 } else { 125 })
            .collect::<Vec<_>>();
        let states = (0..len).map(|i| (i % 7 == 0) as u32).collect::<Vec<_>>();

        let deltas = Expression::<u32>::new()
            .zip::<u32>(1)
            .map(|(byte, state)| state.eq(0).select(byte.eq(123).select(1i32, -1i32), 0i32));

        let input = Buffer::from_slice(&gpu, &bytes)?;
        let flags = Buffer::from_slice(&gpu, &states)?;

        for (scan, inclusive) in [
            (deltas.inclusive_prefix_scan(monoid::SumI32), true),
            (deltas.exclusive_prefix_scan(monoid::SumI32), false),
        ] {
            let stream = input
                .iter()
                .zip(&flags.iter())
                .map(|(byte, state)| state.eq(0).select(byte.eq(123).select(1i32, -1i32), 0i32));
            let output = if inclusive {
                stream.inclusive_prefix_scan(monoid::SumI32)
            } else {
                stream.exclusive_prefix_scan(monoid::SumI32)
            }
            .run()?
            .to_vec()?;

            assert_eq!(output.len(), len);
            assert!(
                scan.kernels(vec![
                    InputBinding::Element(Type::U32),
                    InputBinding::Element(Type::U32)
                ])
                .into_iter()
                .skip(1)
                .all(|kernel| !kernel.source.contains("input1"))
            );

            let mut depth = 0;

            for i in 0..len {
                let before = depth;
                if states[i] == 0 {
                    depth += if bytes[i] == 123 { 1 } else { -1 };
                }

                assert_eq!(
                    output[i],
                    if inclusive { depth } else { before },
                    "index {i}"
                );
            }
        }

        Ok(())
    }
}
