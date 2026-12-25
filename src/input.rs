use anyhow::{Result, ensure};

use crate::{
    Buffer, Gpu, StorageType,
    shape::Shape,
    types::{GpuType, Type},
};

/// the input element types of a pipeline, in binding order
/// a single input takes a buffer reference. Zipped inputs take a flat tuple
/// of buffer references, even when the mapped values are nested
pub trait InputShape: Shape {
    type Buffers<'a>;

    #[doc(hidden)]
    const TYPES: &'static [Type];

    #[doc(hidden)]
    fn bind<'a>(gpu: &Gpu, buffers: Self::Buffers<'a>) -> Result<impl AsRef<[Input<'a>]>>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    Element,
    Buffer,
}

pub trait InputSlot: Shape {
    type Element: StorageType;
    const KIND: InputKind;
}

impl<T: StorageType> InputSlot for T {
    type Element = T;
    const KIND: InputKind = InputKind::Element;
}

impl<T: StorageType> InputSlot for Buffer<T> {
    type Element = T;
    const KIND: InputKind = InputKind::Buffer;
}

pub trait AppendInput<T: InputSlot>: InputShape {
    type Appended: InputShape;
}

/// a borrowed binding after checking device ownership
#[derive(Clone, Copy)]
pub struct Input<'a> {
    pub(crate) raw: &'a wgpu::Buffer,
    pub(crate) ty: Type,
    pub(crate) len: usize,
    pub(crate) kind: InputKind,
}

impl<'a> Input<'a> {
    pub(crate) fn new<T: StorageType>(buffer: &'a Buffer<T>) -> Self {
        Self {
            raw: buffer.raw(),
            ty: T::TYPE,
            len: buffer.len(),
            kind: InputKind::Element,
        }
    }

    fn bind<T: InputSlot>(gpu: &Gpu, buffer: &'a Buffer<T::Element>) -> Result<Self> {
        ensure!(
            buffer.belongs_to(gpu),
            "input and pipeline belong to different GPU devices"
        );

        ensure!(
            T::KIND != InputKind::Buffer || !buffer.is_empty(),
            "lookup buffers must be nonempty"
        );

        Ok(Self {
            kind: T::KIND,
            ..Self::new(buffer)
        })
    }
}

impl<T: StorageType> InputShape for T {
    type Buffers<'a> = &'a Buffer<T>;

    const TYPES: &'static [Type] = &[T::TYPE];

    fn bind<'a>(gpu: &Gpu, buffer: Self::Buffers<'a>) -> Result<impl AsRef<[Input<'a>]>> {
        Ok([Input::bind::<T>(gpu, buffer)?])
    }
}

impl<T: StorageType, U: InputSlot> AppendInput<U> for T {
    type Appended = (T, U);
}

// generate flat binding tuples up to the same arity as Shape
macro_rules! impl_inputs {
    ($first:ident:$head:ident, $second:ident:$next:ident $(, $rest:ident:$tail:ident)*) => {
        impl<$first: InputSlot, $second: InputSlot, $($rest: InputSlot),*>
            InputShape for ($first, $second, $($rest,)*) {
            type Buffers<'a> = (&'a Buffer<$first::Element>, &'a Buffer<$second::Element>, $(&'a Buffer<$rest::Element>,)*);

            const TYPES: &'static [Type] = &[$first::Element::TYPE, $second::Element::TYPE, $($rest::Element::TYPE,)*];

            fn bind<'a>(gpu: &Gpu, buffers: Self::Buffers<'a>) -> Result<impl AsRef<[Input<'a>]>> {
                let ($head, $next, $($tail,)*) = buffers;
                let bindings = [
                    Input::bind::<$first>(gpu, $head)?,
                    Input::bind::<$second>(gpu, $next)?,
                    $(Input::bind::<$rest>(gpu, $tail)?,)*
                ];

                for (index, input) in bindings.iter().enumerate().skip(1) {
                    ensure!(input.kind == InputKind::Buffer || input.len == bindings[0].len,
                        "zip requires equal lengths, input {index} has {} elements, expected {}",
                        input.len, bindings[0].len);
                }

                Ok(bindings)
            }
        }

        impl_inputs!(@append $first, $second $(, $rest)*);
        impl_inputs!($second:$next $(, $rest:$tail)*);
    };
    (@append $a:ident, $b:ident) => {};
    (@append $a:ident, $b:ident, $($c:ident),+) => {
        impl<$a: InputSlot, $b: InputSlot, $($c: InputSlot),+>
            AppendInput<$a> for ($b, $($c,)+) {
            type Appended = ($b, $($c,)+ $a);
        }
    };
    ($last:ident:$value:ident) => {};
}

impl_inputs!(A:a, B:b, C:c, D:d, E:e, F:f, G:g, H:h, I:i, J:j, K:k, L:l);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pipeline, Sum};

    #[test]
    fn chained_zips_take_flat_buffers_and_reuse_bindings() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = gpu.upload(&[2u32, 3, 4])?;
        let b = gpu.upload(&[-1i32, 0, 1])?;
        let c = gpu.upload(&[1.5f32, 2.5, 3.5])?;
        let output = gpu.allocate(3)?;

        let pipeline = Pipeline::<u32>::new()
            .map(|x| x * 2)
            .zip::<i32>()
            .zip::<f32>()
            .enumerate()
            .map(|(i, ((x, y), z))| y.lt(0).select(z, (x + i).eq(7).select(1.0f32, 0.0f32)));

        let compiled = pipeline.compile(&gpu)?;
        let plan = compiled.prepare((&a, &b, &c), &output)?;

        assert_eq!(plan.dispatch_count(), 1);

        plan.run()?;

        assert_eq!(output.readback()?, [1.5, 1.0, 0.0]);

        b.write(&[1, -1, -1])?;
        gpu.submit(|encoder| plan.encode(encoder))?;

        assert_eq!(output.readback()?, [0.0, 2.5, 3.5]);

        Ok(())
    }

    #[test]
    fn zip_checks_every_buffer_before_dispatch() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = gpu.upload(&[1u32, 2])?;
        let b = gpu.upload(&[3u32, 4])?;
        let short = gpu.allocate::<u32>(1)?;
        let empty = gpu.allocate::<u32>(0)?;
        let other = Gpu::new()?.allocate::<u32>(2)?;

        let add = Pipeline::<u32>::new()
            .zip::<u32>()
            .map(|(x, y)| x + y)
            .compile(&gpu)?;

        for error in [
            add.run((&a, &short)).unwrap_err(),
            add.run_into((&empty, &b), &short).unwrap_err(),
            add.prepare((&short, &a), &b).unwrap_err(),
        ] {
            assert!(error.to_string().contains("equal lengths"));
        }

        assert!(
            add.run((&a, &other))
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );
        assert!(
            add.prepare((&a, &b), &b)
                .unwrap_err()
                .to_string()
                .contains("distinct input")
        );
        assert!(add.prepare((&a, &b), &short).is_err());

        assert_eq!(b.readback()?, [3, 4]);
        assert_eq!(add.run((&a, &a))?.readback()?, [2, 4]);
        assert!(add.run((&empty, &empty))?.is_empty());

        Ok(())
    }

    #[test]
    fn zipped_dot_product_only_binds_original_inputs_in_first_pass() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = (0..4099u32).map(|i| i % 23).collect::<Vec<_>>();
        let b = (0..4099u32).map(|i| i % 17).collect::<Vec<_>>();
        let expected = a.iter().zip(&b).map(|(x, y)| x * y).sum::<u32>();

        let dot = Pipeline::<u32>::new()
            .zip::<u32>()
            .map(|(x, y)| x * y)
            .reduce(Sum)
            .compile(&gpu)?;
        let sources = dot.wgsl().collect::<Vec<_>>();

        assert!(sources[0].contains("transform(input[i], input1[i])"));
        assert!(!sources[1].contains("input1"));

        let output = gpu.allocate(1)?;

        dot.run_into((&gpu.upload(&a)?, &gpu.upload(&b)?), &output)?;

        assert_eq!(output.readback()?, [expected]);

        let empty = gpu.allocate::<u32>(0)?;

        assert_eq!(dot.run((&empty, &empty))?.readback()?, [0]);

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

        let deltas = Pipeline::<u32>::new()
            .zip::<u32>()
            .map(|(byte, state)| state.eq(0).select(byte.eq(123).select(1i32, -1i32), 0i32));

        let input = gpu.upload(&bytes)?;
        let flags = gpu.upload(&states)?;

        for (scan, inclusive) in [
            (deltas.inclusive_prefix_scan(Sum), true),
            (deltas.exclusive_prefix_scan(Sum), false),
        ] {
            let compiled = scan.compile(&gpu)?;
            let output = compiled.run((&input, &flags))?.readback()?;

            assert_eq!(output.len(), len);
            assert!(
                compiled
                    .wgsl()
                    .skip(1)
                    .all(|source| !source.contains("input1"))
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
