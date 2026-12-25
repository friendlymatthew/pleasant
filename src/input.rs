use anyhow::{Result, ensure};

use crate::{
    Buffer, Gpu, StorageType,
    graph::ComputeGraphBuilder,
    ir::NodeId,
    shape::Shape,
    source::Source,
    types::{GpuType, Type},
};

// scalar functions also support symbolic inputs such as bool
pub trait InputSignature: Shape {
    const INPUTS: &'static [InputBinding];
}

impl<T: GpuType> InputSignature for T {
    const INPUTS: &'static [InputBinding] = &[InputBinding::Element(T::TYPE)];
}

/// the input buffers of a pipeline in binding order
/// a single input takes a buffer reference. Zipped inputs take a flat tuple
/// of buffer references, even when the mapped values are nested
pub trait InputShape: InputSignature {
    type Buffers<'a>: Copy;

    #[doc(hidden)]
    type Sources<'a>: Clone;

    /// own the resolved handles while the pipeline borrows them for binding
    #[doc(hidden)]
    type Resolved;

    #[doc(hidden)]
    fn resolve(
        sources: &Self::Sources<'_>,
        builder: &mut ComputeGraphBuilder,
    ) -> Result<Self::Resolved>;

    #[doc(hidden)]
    fn borrow(resolved: &Self::Resolved) -> Self::Buffers<'_>;

    #[doc(hidden)]
    type Appended<T: InputSlot>;

    #[doc(hidden)]
    fn bind<'a>(gpu: &Gpu, buffers: Self::Buffers<'a>) -> Result<impl AsRef<[BoundInput<'a>]>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputBinding {
    Element(Type),
    Buffer(Type),
}

impl InputBinding {
    // lookup arguments pass the logical length to the transform
    pub(crate) fn argument_type(self) -> Type {
        match self {
            Self::Element(ty) => ty,
            Self::Buffer(_) => Type::U32,
        }
    }

    pub(crate) fn ty(self) -> Type {
        match self {
            Self::Element(ty) | Self::Buffer(ty) => ty,
        }
    }
}

pub trait InputSlot: Shape<Ids = NodeId> {
    type Element: StorageType;
    const BINDING: InputBinding;
}

impl<T: StorageType> InputSlot for T {
    type Element = T;
    const BINDING: InputBinding = InputBinding::Element(T::TYPE);
}

impl<T: StorageType> InputSlot for Buffer<T> {
    type Element = T;
    const BINDING: InputBinding = InputBinding::Buffer(T::TYPE);
}

/// a borrowed binding after checking device ownership
#[derive(Clone, Copy)]
pub struct BoundInput<'a> {
    pub(crate) raw: &'a wgpu::Buffer,
    pub(crate) binding: InputBinding,
    pub(crate) len: usize,
}

impl<'a> BoundInput<'a> {
    pub(crate) fn new<T: StorageType>(buffer: &'a Buffer<T>) -> Self {
        Self {
            raw: buffer.raw(),
            binding: T::BINDING,
            len: buffer.len(),
        }
    }

    fn bind<T: InputSlot>(gpu: &Gpu, buffer: &'a Buffer<T::Element>) -> Result<Self> {
        ensure!(
            buffer.belongs_to(gpu),
            "input and pipeline belong to different GPU devices"
        );

        ensure!(
            matches!(T::BINDING, InputBinding::Element(_)) || !buffer.is_empty(),
            "lookup buffers must be nonempty"
        );

        Ok(Self {
            binding: T::BINDING,
            ..Self::new(buffer)
        })
    }
}

impl<T: StorageType> InputShape for T {
    type Buffers<'a> = &'a Buffer<T>;
    type Sources<'a> = Source<'a, T>;
    type Resolved = Buffer<T>;
    type Appended<U: InputSlot> = (T, U);

    fn resolve(
        sources: &Self::Sources<'_>,
        builder: &mut ComputeGraphBuilder,
    ) -> Result<Self::Resolved> {
        builder.resolve(sources)
    }

    fn borrow(resolved: &Self::Resolved) -> Self::Buffers<'_> {
        resolved
    }

    fn bind<'a>(gpu: &Gpu, buffer: Self::Buffers<'a>) -> Result<impl AsRef<[BoundInput<'a>]>> {
        Ok([BoundInput::bind::<T>(gpu, buffer)?])
    }
}

/// concatenate the source tuples without changing the nested shape of mapped values
pub trait ZipInputs<R: InputShape>: InputShape {
    type Joined: InputShape;

    fn join<'a, 'l: 'a, 'r: 'a>(
        left: &Self::Sources<'l>,
        right: &R::Sources<'r>,
    ) -> <Self::Joined as InputShape>::Sources<'a>;
}

pub trait WithBuffer<T: StorageType>: InputShape
where
    Self::Appended<Buffer<T>>: InputShape,
{
    fn append_lookup<'a, 'l: 'a>(
        sources: &Self::Sources<'l>,
        buffer: &'a Buffer<T>,
    ) -> <Self::Appended<Buffer<T>> as InputShape>::Sources<'a>;
}

// store a single source directly and multiple sources in a flat tuple
macro_rules! slots {
    ($one:ident) => { $one };
    ($($slot:ident),+) => { ($($slot,)+) };
}

// each split of a supported input tuple gives one pair of stream signatures
// each side starts with an element and may include lookup buffers in later slots
macro_rules! impl_joins {
    ([$l:ident:$x:ident $(, $ls:ident:$xs:ident)*] $r:ident:$y:ident $(, $rs:ident:$ys:ident)*) => {
        impl<$l: StorageType, $($ls: InputSlot,)* $r: StorageType, $($rs: InputSlot,)*>
            ZipInputs<slots!($r $(, $rs)*)> for slots!($l $(, $ls)*)
        {
            type Joined = ($l, $($ls,)* $r, $($rs,)*);

            fn join<'a, 'l: 'a, 'r: 'a>(
                left: &Self::Sources<'l>,
                right: &<slots!($r $(, $rs)*) as InputShape>::Sources<'r>,
            ) -> <Self::Joined as InputShape>::Sources<'a> {
                let slots!($x $(, $xs)*) = left;
                let slots!($y $(, $ys)*) = right;
                ($x.clone(), $($xs.clone(),)* $y.clone(), $($ys.clone(),)*)
            }
        }
        impl_joins!(@next [$l:$x $(, $ls:$xs)*] $r:$y $(, $rs:$ys)*);
    };
    (@next [$($left:tt)*] $r:ident:$y:ident, $($rest:tt)+) => {
        impl_joins!([$($left)*, $r:$y] $($rest)+);
    };
    (@next [$l:ident:$x:ident $(, $ls:ident:$xs:ident)*] $r:ident:$y:ident) => {
        impl<$l: StorageType, $($ls: InputSlot,)* T: StorageType>
            WithBuffer<T> for slots!($l $(, $ls)*)
        {
            fn append_lookup<'a, 'l: 'a>(
                sources: &Self::Sources<'l>,
                buffer: &'a Buffer<T>,
            ) -> <Self::Appended<Buffer<T>> as InputShape>::Sources<'a> {
                let slots!($x $(, $xs)*) = sources;
                ($x.clone(), $($xs.clone(),)* Source::Buffer(buffer))
            }
        }
    };
}

// generate flat binding tuples up to the same arity as Shape
macro_rules! impl_inputs {
    ($first:ident:$head:ident, $($rest:ident:$tail:ident),+) => {
        impl_joins!([$first:$head] $($rest:$tail),+);

        impl<$first: InputSlot, $($rest: InputSlot),+>
            InputSignature for ($first, $($rest,)+) {
            const INPUTS: &'static [InputBinding] = &[
                $first::BINDING, $($rest::BINDING,)+
            ];
        }

        impl<$first: InputSlot, $($rest: InputSlot),+>
            InputShape for ($first, $($rest,)+) {
            type Buffers<'a> = (&'a Buffer<$first::Element>, $(&'a Buffer<$rest::Element>,)+);
            type Sources<'a> = (
                Source<'a, $first::Element>,
                $(Source<'a, $rest::Element>,)+
            );
            type Resolved = (Buffer<$first::Element>, $(Buffer<$rest::Element>,)+);
            type Appended<T: InputSlot> = ($first, $($rest,)+ T);

            fn resolve(
                sources: &Self::Sources<'_>,
                builder: &mut ComputeGraphBuilder,
            ) -> Result<Self::Resolved> {
                let ($head, $($tail,)+) = sources;
                Ok((builder.resolve($head)?, $(builder.resolve($tail)?,)+))
            }

            fn borrow(resolved: &Self::Resolved) -> Self::Buffers<'_> {
                let ($head, $($tail,)+) = resolved;
                ($head, $($tail,)+)
            }

            fn bind<'a>(gpu: &Gpu, buffers: Self::Buffers<'a>) -> Result<impl AsRef<[BoundInput<'a>]>> {
                let ($head, $($tail,)+) = buffers;

                let bindings = [
                    BoundInput::bind::<$first>(gpu, $head)?,
                    $(BoundInput::bind::<$rest>(gpu, $tail)?,)+
                ];

                for (index, input) in bindings.iter().enumerate().skip(1) {
                    ensure!(
                        matches!(input.binding, InputBinding::Buffer(_)) || input.len == bindings[0].len,
                        "zip requires equal lengths, input {index} has {} elements, expected {}",
                        input.len, bindings[0].len
                    );
                }

                Ok(bindings)
            }
        }

        impl_inputs!($($rest:$tail),+);
    };
    ($last:ident:$value:ident) => {};
}

impl_inputs!(A:a, B:b, C:c, D:d, E:e, F:f, G:g, H:h, I:i, J:j, K:k, L:l);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pipeline, Sum, execution::Commands, source::Producer};

    #[test]
    fn resolve_mixed_sources_in_binding_order() -> Result<()> {
        struct Constant<'a>(&'a Gpu);

        impl Producer<i32> for Constant<'_> {
            fn prepare(&self, builder: &mut ComputeGraphBuilder) -> Result<Buffer<i32>> {
                let output = self.0.allocate(1)?;
                builder.push(Commands::copy_identity(self.0, -7i32, &output)?);
                Ok(output)
            }
        }

        type Inputs = (u32, Buffer<i32>);
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2])?;
        let mut builder = ComputeGraphBuilder::new(&gpu);
        let single = u32::resolve(&Source::Buffer(&input), &mut builder)?;
        let sources = (
            Source::Buffer(u32::borrow(&single)),
            Source::deferred(Constant(&gpu)),
        );
        let resolved = Inputs::resolve(&sources, &mut builder)?;
        let buffers = Inputs::borrow(&resolved);
        Inputs::bind(&gpu, buffers)?;
        let (elements, lookup) = buffers;
        assert_eq!(elements.raw(), input.raw());
        builder.finish().run()?;
        assert_eq!(lookup.readback()?, [-7]);
        Ok(())
    }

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
        let plan = compiled.prepare_into((&a, &b, &c), &output)?;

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
            add.prepare_into((&short, &a), &b).unwrap_err(),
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
            add.prepare_into((&a, &b), &b)
                .unwrap_err()
                .to_string()
                .contains("distinct input")
        );
        assert!(add.prepare_into((&a, &b), &short).is_err());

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
