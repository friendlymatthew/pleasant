use crate::{
    Buffer, ComputeGraph, Dynamic, Expr, Expression, Fixed, Gpu, Length, Monoid, StorageType,
    graph::{ComputeGraphBuilder, Operation},
    input::Input,
    shape::{IntoShape, Shape},
    source::{ProducerId, Source},
    types::Integer,
};
use anyhow::{Result, ensure};
use std::{cell::OnceCell, marker::PhantomData, panic::Location, rc::Rc};

/// A lazy sequence of parallel operations on GPU-resident data.
///
/// An extension trait can work with any input shape that yields the same element type.
///
/// ```
/// use pleasant::{Buffer, Gpu, Stream, monoid::SumF32};
///
/// trait EnergyExt<'a> {
///     fn running_energy(&self) -> Stream<'a, f32>;
/// }
///
/// impl<'a> EnergyExt<'a> for Stream<'a, f32> {
///     fn running_energy(&self) -> Stream<'a, f32> {
///         self.map(|x| x * x).inclusive_prefix_scan(SumF32)
///     }
/// }
///
/// # fn main() -> anyhow::Result<()> {
/// let gpu = Gpu::new()?;
/// let a = Buffer::from_slice(&gpu, &[2.0f32, 4.0, 6.0])?;
/// let b = Buffer::from_slice(&gpu, &[1.0f32, 2.0, 3.0])?;
///
/// let graph = a.iter()
///     .zip(&b.iter())
///     .map(|(x, y)| x - y)
///     .running_energy()
///     .compile()?;
///
/// let energy = graph.run()?;
///
/// assert_eq!(energy.to_vec()?, [1.0, 5.0, 14.0]);
/// # Ok(())
/// # }
/// ```
pub struct Stream<'a, O: Shape, L: Length = Fixed> {
    length: PhantomData<L>,
    gpu: &'a Gpu,
    inputs: Rc<[Input<'a>]>,
    expression: Expression<O>,
    lookup_id: OnceCell<ProducerId>,
    location: &'static Location<'static>,
}

impl<'a, O: Shape, L: Length> Stream<'a, O, L> {
    #[track_caller]
    fn new(gpu: &'a Gpu, inputs: Rc<[Input<'a>]>, expression: Expression<O>) -> Self {
        Self {
            gpu,
            inputs,
            expression,
            lookup_id: OnceCell::new(),
            location: Location::caller(),
            length: PhantomData,
        }
    }

    /// Pair each value with its zero-based position without an extra dispatch.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[3u32, 1, 2])?;
    ///
    /// let graph = input.iter()
    ///     .enumerate()
    ///     .map(|(i, x)| i + x)
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [3, 2, 4]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn enumerate(&self) -> Stream<'a, (u32, O), L>
    where
        O::Ids: Clone,
    {
        Stream::new(self.gpu, self.inputs.clone(), self.expression.enumerate())
    }

    /// Pair two equal-length streams, fusing their pending expressions into the next kernel.
    /// Compilation checks that both streams use the same GPU device and have equal lengths.
    /// Dynamic streams must share the same GPU count source.
    /// Shared sources with the same access mode reuse one binding.
    ///
    /// ```
    /// use pleasant::{Buffer, Gpu};
    /// # fn main() -> anyhow::Result<()> {
    ///
    /// let gpu = Gpu::new()?;
    /// let values = Buffer::from_slice(&gpu, &[2u32, 4, 6])?;
    /// let weights = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
    /// let offsets = Buffer::from_slice(&gpu, &[10u32, 20])?;
    ///
    /// let graph = values.iter()
    ///     .zip(&weights.iter())
    ///     .enumerate()
    ///     .with_buffer(&offsets)
    ///     .map(|((i, (x, w)), table)| x * w + table.get(i).unwrap_or(0u32))
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [12, 28, 18]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn zip<'b, P: Shape>(&self, right: &Stream<'b, P, L>) -> Stream<'b, (O, P), L>
    where
        'a: 'b,
        O::Ids: Clone,
    {
        let mut inputs = self.inputs.to_vec();

        let slots = right
            .inputs
            .iter()
            .cloned()
            .map(|input| input.intern(&mut inputs))
            .collect::<Vec<_>>();

        Stream::new(
            self.gpu,
            inputs.into(),
            self.expression.join(&right.expression, &slots),
        )
    }

    /// Make a buffer available for indexed reads alongside each value.
    /// The lookup buffer may have a different length from the stream.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let indices = Buffer::from_slice(&gpu, &[1u32, 0, 5])?;
    /// let values = Buffer::from_slice(&gpu, &[2.0f32, 4.0])?;
    ///
    /// let graph = indices.iter()
    ///     .with_buffer(&values)
    ///     .map(|(i, table)| table.get(i).unwrap_or(-1.0f32))
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [4.0, 2.0, -1.0]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Buffer;
    ///
    /// fn check(input: &Buffer<i32>, table: &Buffer<u32>) {
    ///     // buffer indices must be u32, but i is i32
    ///     let _ = input.iter().with_buffer(table).map(|(i, b)| b.get(i).unwrap_or(0u32));
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Buffer;
    ///
    /// fn check(input: &Buffer<u32>, table: &Buffer<f32>) {
    ///     // the fallback must match the table element type, f32
    ///     let _ = input.iter().with_buffer(table).map(|(i, b)| b.get(i).unwrap_or(0u32));
    /// }
    /// ```
    #[track_caller]
    pub fn with_buffer<'b, T: StorageType>(
        &self,
        buffer: &'b Buffer<T, impl Length>,
    ) -> Stream<'b, (O, Buffer<T>), L>
    where
        'a: 'b,
        O::Ids: Clone,
    {
        self.with_lookup(Source::Buffer(&buffer.allocation))
    }

    /// Make a stream available for indexed reads, independent of its length.
    /// Fixed lookups must be nonempty and dynamic lookups may have zero live elements.
    ///
    /// Buffers and deferred operations reuse their existing storage.
    /// Pending maps fuse into one materialization shared by all lookups of this stream.
    /// Each compiled graph owns its intermediate buffers and refreshes them on every run.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let values = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
    /// let indices = Buffer::from_slice(&gpu, &[2u32, 0, 5, 2])?;
    ///
    /// let squares = values.iter().map(|x| x * x);
    /// let graph = indices.iter()
    ///     .with_stream(&squares)
    ///     .map(|(i, table)| table.get(i).unwrap_or(99))
    ///     .compile()?;
    ///
    /// assert_eq!(graph.run()?.to_vec()?, [16, 4, 99, 16]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn with_stream<'b, T: StorageType>(
        &self,
        values: &Stream<'b, T, impl Length>,
    ) -> Stream<'b, (O, Buffer<T>), L>
    where
        'a: 'b,
        O::Ids: Clone,
    {
        self.with_lookup(values.lookup_source())
    }

    #[track_caller]
    fn with_lookup<'b, T: StorageType>(&self, source: Source<'b>) -> Stream<'b, (O, Buffer<T>), L>
    where
        'a: 'b,
        O::Ids: Clone,
    {
        let mut inputs = self.inputs.to_vec();
        let slot = Input::lookup::<T>(source).intern(&mut inputs);

        Stream::new(self.gpu, inputs.into(), self.expression.with_buffer(slot))
    }

    /// Transforms each element, keeping intermediate tuples and arrays in the shader.
    ///
    /// In `map(|x| x + 2)`, `x` is a symbolic [`Expr`]. The closure runs when
    /// building the stream and records the addition. The GPU performs it when
    /// the graph runs. Consecutive maps can share a shader.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[3u32, 1, 2])?;
    ///
    /// let graph = input.iter()
    ///     .map(|x| (x, [x, x * x]))
    ///     .map(|(x, [_, square])| x + square)
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [12, 2, 6]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn map<'e, R: IntoShape>(
        &'e self,
        f: impl FnOnce(O::View<'e>) -> R,
    ) -> Stream<'a, R::Shape, L> {
        Stream::new(self.gpu, self.inputs.clone(), self.expression.map(f))
    }

    /// Retains matching elements in input order.
    ///
    /// The resulting stream has [`Dynamic`] length. The GPU tracks the number
    /// of matches so later operations can use it without a CPU readback.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let values = Buffer::from_slice(&gpu, &[1u32, 20, 3, 40])?;
    ///
    /// let graph = values.iter()
    ///     .filter(|x| x.gt(10))
    ///     .map(|x| x * 2)
    ///     .compile()?;
    ///
    /// assert_eq!(graph.run()?.to_vec()?, [40, 80]);
    ///
    /// values.copy_from_slice(&[1, 2, 3, 4])?;
    /// assert!(graph.run()?.to_vec()?.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Call [`enumerate`](Self::enumerate) before filtering to preserve input
    /// positions. Calling it afterwards numbers the matches starting at zero.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let flags = Buffer::from_slice(&gpu, &[false, true, true])?;
    ///
    /// let graph = flags.iter()
    ///     .enumerate()
    ///     .filter(|(_, flag)| flag)
    ///     .map(|(i, _)| i)
    ///     .compile()?;
    ///
    /// assert_eq!(graph.run()?.to_vec()?, [1, 2]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn filter<'e>(
        &'e self,
        predicate: impl FnOnce(O::View<'e>) -> Expr<'e, bool>,
    ) -> Stream<'a, O, Dynamic> {
        let flags = Input::from_source::<bool>(self.map(predicate).lookup_source());
        let positions = Input::deferred(Rc::new([flags]), crate::indices::Indices);
        let mut inputs = vec![positions];

        let slots = self
            .inputs
            .iter()
            .map(|input| {
                let slot = input.as_lookup().intern(&mut inputs);

                (slot, input.binding())
            })
            .collect::<Vec<_>>();

        Stream::new(self.gpu, inputs.into(), self.expression.filtered(&slots))
    }
}

impl<'a, A: StorageType, B: StorageType, L: Length> Stream<'a, (A, B), L> {
    /// Split a pair into two streams in one GPU dispatch.
    ///
    /// Both outputs are written when either stream is used.
    /// Compile the branches together to share the dispatch.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Compile, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
    ///
    /// let (values, flags) = input.iter().map(|x| (x * 2, x.gt(1))).unzip();
    /// let graph = (values, flags).compile()?;
    ///
    /// assert_eq!(graph.dispatch_count(), 1);
    ///
    /// let (values, flags) = graph.run()?;
    ///
    /// assert_eq!(values.to_vec()?, [2, 4, 6]);
    /// assert_eq!(flags.to_vec()?, [false, true, true]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn unzip(&self) -> (Stream<'a, A, L>, Stream<'a, B, L>) {
        let [left, right] = Source::pair(self.inputs.clone(), self.expression.clone());

        (
            Stream::from_source(self.gpu, left),
            Stream::from_source(self.gpu, right),
        )
    }
}

impl<'a, L: Length> Stream<'a, u32, L> {
    /// Read one value per index, preserving order and duplicates.
    ///
    /// Fixed sources must be nonempty and out-of-bounds indices yield the fallback.
    /// Indexed reads share the same materialization as [`Stream::with_stream`].
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let values = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
    /// let indices = Buffer::from_slice(&gpu, &[2u32, 0, 5, 2])?;
    ///
    /// let squares = values.iter().map(|x| x * x);
    /// let graph = indices.iter().gather(&squares, 99).compile()?;
    ///
    /// assert_eq!(graph.run()?.to_vec()?, [16, 4, 99, 16]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn gather<'b, T: StorageType>(
        &self,
        values: &Stream<'b, T, impl Length>,
        fallback: T,
    ) -> Stream<'b, T, L>
    where
        'a: 'b,
    {
        self.with_stream(values)
            .map(|(index, table)| table.get(index).unwrap_or(fallback))
    }
}

impl<'a, T: StorageType + Integer, L: Length> Stream<'a, T, L> {
    /// Convert each integer inside the next shader without a separate dispatch.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu, monoid::SumU32};
    ///
    /// let gpu = Gpu::new()?;
    /// let bytes = Buffer::from_slice(&gpu, &[200u8, 100])?;
    ///
    /// let graph = bytes.iter().cast::<u32>()
    ///     .reduce(SumU32)
    ///     .compile()?;
    ///
    /// assert_eq!(graph.run()?.to_vec()?, [300]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail,E0277
    /// fn invalid(input: &pleasant::Buffer<u32>) {
    ///     // the destination type of Stream::cast must be an integer
    ///     let _ = input.iter().cast::<f32>();
    /// }
    /// ```
    ///
    /// ```compile_fail,E0599
    /// fn invalid(input: &pleasant::Buffer<f32>) {
    ///     // the source type of Expr::cast must be an integer
    ///     let _ = input.iter().map(|x| x.cast::<u32>());
    /// }
    /// ```
    #[track_caller]
    pub fn cast<U: StorageType + Integer>(&self) -> Stream<'a, U, L> {
        self.map(|x| x.cast::<U>())
    }
}

impl<'a, O: StorageType, L: Length> Stream<'a, O, L> {
    #[track_caller]
    fn from_source(gpu: &'a Gpu, source: Source<'a>) -> Self {
        Self::new(
            gpu,
            Rc::new([Input::from_source::<O>(source)]),
            Expression::new(),
        )
    }

    #[track_caller]
    pub(crate) fn from_buffer(buffer: &'a Buffer<O, L>) -> Self {
        Stream::new(
            &buffer.allocation.gpu,
            Rc::new([Input::element(buffer)]),
            Expression::new(),
        )
    }

    fn lookup_source(&self) -> Source<'a> {
        // keep extra inputs for validation even if a map returns its first argument
        if self.expression.is_identity()
            && let [input] = &*self.inputs
        {
            return input.source().clone();
        }

        // only the identity lives on the stream, the allocation belongs to the builder
        let id = *self.lookup_id.get_or_init(ProducerId::new);

        Source::deferred(
            id,
            self.inputs.clone(),
            self.expression.clone(),
            self.location,
        )
    }

    /// Prepare this output in a fresh graph or use [`Compile`] to share work across outputs.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[3u32, 1, 2])?;
    ///
    /// let graph = input.iter().map(|x| x * 2).compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [6, 2, 4]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Predicates produce packed boolean buffers in the same dispatch.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1u32, 34, 2])?;
    ///
    /// let graph = input.iter().map(|x| x.eq(34)).compile()?;
    ///
    /// let flags: Buffer<bool> = graph.run()?;
    ///
    /// assert_eq!(flags.to_vec()?, [false, true, false]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Buffer;
    ///
    /// fn check(input: &Buffer<u32>) {
    ///     // a tuple cannot be stored as a buffer element
    ///     let _ = input.iter().map(|x| (x, x)).compile();
    /// }
    /// ```
    pub fn compile(&self) -> Result<ComputeGraph<Buffer<O, L>>> {
        let mut builder = ComputeGraphBuilder::new(self.gpu);
        let output = self.compile_in(&mut builder, None)?;
        Ok(builder.finish(output))
    }

    fn compile_in(
        &self,
        builder: &mut ComputeGraphBuilder,
        output: Option<&Buffer<O>>,
    ) -> Result<Buffer<O, L>> {
        ensure!(
            self.gpu.device() == builder.gpu().device(),
            "all streams must belong to the same GPU device"
        );

        builder
            .output(
                &self.inputs,
                &self.expression,
                self.lookup_id.get().copied(),
                self.location,
                output,
            )?
            .with_length()
    }

    #[cfg(test)]
    pub(crate) fn run(&self) -> Result<Buffer<O, L>> {
        self.compile()?.run()
    }
}

impl<O: StorageType> Stream<'_, O> {
    /// Prepare a graph that writes into an existing output buffer distinct from all inputs.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
    /// let output = Buffer::from_slice(&gpu, &[0u32, 0])?;
    ///
    /// let graph = input.iter().map(|x| x * 2).compile_into(&output)?;
    ///
    /// graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [2, 4]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Buffer;
    ///
    /// fn check(input: &Buffer<u32>, output: &Buffer<f32>) {
    ///     // the output buffer must hold u32 values to match the stream
    ///     let _ = input.iter().compile_into(output);
    /// }
    /// ```
    ///
    /// ```compile_fail,E0599
    /// fn store(input: pleasant::Stream<'_, u32, pleasant::Dynamic>, output: &pleasant::Buffer<u32>) {
    ///     // only fixed-length streams support compile_into
    ///     let _ = input.compile_into(output);
    /// }
    /// ```
    pub fn compile_into(&self, output: &Buffer<O>) -> Result<ComputeGraph<Buffer<O>>> {
        let mut builder = ComputeGraphBuilder::new(self.gpu);
        let output = self.compile_in(&mut builder, Some(output))?;
        Ok(builder.finish(output))
    }
}

/// Compiles multiple streams into a single compute graph.
///
/// Accepts tuples of two to twelve streams.
///
/// Branches derived from the same scan, reduction, or search reuse its result.
/// Here a single scan supplies both the start offsets and the input to the
/// end-offset calculation.
///
/// ```rust
/// use pleasant::{Buffer, Compile, Gpu, monoid::SumU32};
///
/// # fn main() -> anyhow::Result<()> {
/// # let gpu = Gpu::new()?;
/// let lengths = Buffer::from_slice(&gpu, &[3u32, 1, 4])?;
///
/// let starts = lengths.iter().exclusive_prefix_scan(SumU32);
/// let ends = starts.zip(&lengths.iter()).map(|(start, len)| start + len);
/// let graph = (starts, ends).compile()?;
///
/// let (starts, ends) = graph.run()?;
///
/// assert_eq!(starts.to_vec()?, [0, 3, 4]);
/// assert_eq!(ends.to_vec()?, [3, 4, 8]);
/// # Ok(())
/// # }
/// ```
pub trait Compile {
    /// The output buffers in the same order as the input streams.
    type Output: Clone;

    /// Builds an independent graph for this tuple of streams.
    fn compile(&self) -> Result<ComputeGraph<Self::Output>>;
}

macro_rules! impl_compile {
    ($first:lifetime $out:ident $len:ident $head:ident, $($life:lifetime $o:ident $l:ident $tail:ident),+) => {
        impl<$first, $($life,)+ $out: StorageType, $len: Length, $($o: StorageType, $l: Length,)+>
            Compile for (Stream<$first, $out, $len>, $(Stream<$life, $o, $l>,)+)
        {
            type Output = (Buffer<$out, $len>, $(Buffer<$o, $l>,)+);

            fn compile(&self) -> Result<ComputeGraph<Self::Output>> {
                let ($head, $($tail,)+) = self;
                let mut builder = ComputeGraphBuilder::new($head.gpu);
                let outputs = ($head.compile_in(&mut builder, None)?, $($tail.compile_in(&mut builder, None)?,)+);
                Ok(builder.finish(outputs))
            }
        }
        impl_compile!($($life $o $l $tail),+);
    };
    ($life:lifetime $o:ident $l:ident $tail:ident) => {};
}

impl_compile!(
    'a OA LA a, 'b OB LB b, 'c OC LC c, 'd OD LD d,
    'e OE LE e, 'f OF LF f, 'g OG LG g, 'h OH LH h,
    'i OI LI i, 'j OJ LJ j, 'k OK LK k, 'l OL LL l
);

impl<'a, O: StorageType, L: Length> Stream<'a, O, L> {
    #[track_caller]
    fn defer<T: StorageType, R: Length>(
        &self,
        operation: impl Operation<T> + 'a,
    ) -> Stream<'a, T, R> {
        Stream::new(
            self.gpu,
            Rc::new([Input::deferred(self.inputs.clone(), operation)]),
            Expression::new(),
        )
    }

    /// Return the nearest matching index strictly before each position, or `u32::MAX`.
    ///
    /// The predicate receives a previous value or block summary and the current value.
    /// It must satisfy `p(combine(a, b), x) == (p(a, x) || p(b, x))`.
    /// For example, use [`crate::monoid::MinU32`] with `|prev, curr| prev.lt(curr)` to find
    /// the nearest smaller value (the predicate law is required for correct results).
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[3u32, 1, 2])?;
    ///
    /// let graph = input.iter()
    ///     .find_previous(pleasant::monoid::MinU32, |a, b| a.lt(b))
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [u32::MAX, u32::MAX, 1]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Buffer;
    ///
    /// fn check(input: &Buffer<u32>) {
    ///     // the predicate must return a boolean expression, but a + b produces u32
    ///     let _ = input.iter().find_previous(pleasant::monoid::MinU32, |a, b| a + b);
    /// }
    /// ```
    #[track_caller]
    pub fn find_previous(
        &self,
        monoid: impl Monoid<Element = O>,
        predicate: impl for<'e> FnOnce(Expr<'e, O>, Expr<'e, O>) -> Expr<'e, bool>,
    ) -> Stream<'a, u32, L> {
        self.defer(self.expression.find_previous(monoid, predicate))
    }

    /// Search only at positions where the guard accepts the current value.
    ///
    /// Skipped positions return `u32::MAX` and remain candidates for later searches.
    /// The guard runs once per position before traversal, with no extra dispatch.
    /// The predicate follows the same block summary law as [`Stream::find_previous`].
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu, monoid::MinI32};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1i32, 3, 2, 4])?;
    ///
    /// let graph = input.iter()
    ///     .find_previous_if(MinI32, |x| x.gt(2), |a, b| a.lt(b))
    ///     .compile()?;
    ///
    /// assert_eq!(graph.run()?.to_vec()?, [u32::MAX, 0, u32::MAX, 2]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn find_previous_if(
        &self,
        monoid: impl Monoid<Element = O>,
        guard: impl for<'e> FnOnce(Expr<'e, O>) -> Expr<'e, bool>,
        predicate: impl for<'e> FnOnce(Expr<'e, O>, Expr<'e, O>) -> Expr<'e, bool>,
    ) -> Stream<'a, u32, L> {
        self.defer(self.expression.find_previous(monoid, predicate).when(guard))
    }

    /// Combines the stream into one element, returning the monoid identity for empty inputs.
    ///
    /// The first reduction pass evaluates preceding maps as it loads the input.
    /// In this example, the doubled values never need a separate buffer.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[3u32, 1, 2])?;
    ///
    /// let graph = input.iter()
    ///     .map(|x| x * 2)
    ///     .reduce(pleasant::monoid::SumU32)
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [12]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Buffer;
    ///
    /// fn check(input: &Buffer<f32>) {
    ///     // the stream contains f32 values, but BitOrU32 expects u32
    ///     let _ = input.iter().reduce(pleasant::monoid::BitOrU32);
    /// }
    /// ```
    #[track_caller]
    pub fn reduce(&self, monoid: impl Monoid<Element = O>) -> Stream<'a, O> {
        self.defer(self.expression.reduce(monoid))
    }

    /// Combines elements through the current position.
    ///
    /// For record lengths in bytes, an inclusive sum gives the offset just past
    /// each record. Use [`Self::exclusive_prefix_scan`] for the start offsets.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[3u32, 1, 2])?;
    ///
    /// let graph = input.iter()
    ///     .inclusive_prefix_scan(pleasant::monoid::SumU32)
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [3, 4, 6]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn inclusive_prefix_scan(&self, monoid: impl Monoid<Element = O>) -> Stream<'a, O, L> {
        self.defer(self.expression.inclusive_prefix_scan(monoid))
    }

    /// Combines elements strictly before each position, starting with the monoid identity.
    ///
    /// For record lengths in bytes, an exclusive sum gives each record's start
    /// offset. Use [`Self::inclusive_prefix_scan`] for the end offsets.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[3u32, 1, 2])?;
    ///
    /// let graph = input.iter()
    ///     .exclusive_prefix_scan(pleasant::monoid::SumU32)
    ///     .compile()?;
    ///
    /// let output = graph.run()?;
    ///
    /// assert_eq!(output.to_vec()?, [0, 3, 4]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Buffer;
    ///
    /// fn check(input: &Buffer<f32>) {
    ///     // the stream contains f32 values, but BitXorU32 expects u32
    ///     let _ = input.iter().exclusive_prefix_scan(pleasant::monoid::BitXorU32);
    /// }
    /// ```
    #[track_caller]
    pub fn exclusive_prefix_scan(&self, monoid: impl Monoid<Element = O>) -> Stream<'a, O, L> {
        self.defer(self.expression.exclusive_prefix_scan(monoid))
    }
}

/// Override the reduction strategy for Criterion comparisons.
#[doc(hidden)]
pub fn benchmark_reduction<'a, T: StorageType, M: Monoid<Element = T>>(
    stream: &Stream<'a, T>,
    monoid: M,
    striped_reads: bool,
    sequential_tree: bool,
) -> Stream<'a, T> {
    assert!(M::COMMUTATIVE && T::TYPE.packed_bits().is_none());
    let mut reduction = stream.expression.reduce(monoid);
    reduction.strategy = crate::reduction::ReduceStrategy {
        striped_reads,
        sequential_tree,
    };
    stream.defer(reduction)
}

#[cfg(test)]
mod tests {
    use crate::monoid;

    use super::*;

    #[test]
    fn unzip_shares_classification_and_handles_packed_tails_on_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u32>::zeros(&gpu, 8195)?;
        let pairs = input.iter().map(|x| {
            let shared = x * 7;

            (shared.gt(21), shared.lt(42))
        });

        let kernel = pairs
            .expression
            .unzip_kernel(vec![crate::input::InputBinding::Element(
                crate::types::Type::U32,
            )]);
        assert_eq!(kernel.source.matches(" * 7u").count(), 1);

        let (a, b) = pairs.unzip();
        let graph = (b, a).compile()?;

        assert_eq!(graph.dispatch_count(), 1);

        for offset in [0, 3] {
            let data: Vec<_> = (0..input.len() as u32).map(|i| (i + offset) % 11).collect();
            input.copy_from_slice(&data)?;

            let (b, a) = graph.run()?;

            assert_eq!(a.to_vec()?, data.iter().map(|&x| x > 3).collect::<Vec<_>>());
            assert_eq!(b.to_vec()?, data.iter().map(|&x| x < 6).collect::<Vec<_>>());
        }

        Ok(())
    }

    #[test]
    fn unzip_mixed_packing_preserves_indices_and_lookup_fallbacks() -> Result<()> {
        let gpu = Gpu::new()?;
        let data: Vec<_> = (0..67u8).collect();
        let input = Buffer::from_slice(&gpu, &data)?;
        let table = Buffer::from_slice(&gpu, &[2u16, 5, 7])?;

        let (bytes, words) = input
            .iter()
            .enumerate()
            .with_buffer(&table)
            .map(|((i, byte), t)| (byte + 1, t.get(i).unwrap_or(999)))
            .unzip();
        let graph = (bytes, words).compile()?;

        assert_eq!(graph.dispatch_count(), 1);

        let (bytes, words) = graph.run()?;
        let mut expected = vec![999; data.len()];
        expected[..3].copy_from_slice(&[2, 5, 7]);

        assert_eq!(bytes.to_vec()?, (1..=67u8).collect::<Vec<_>>());
        assert_eq!(words.to_vec()?, expected);

        Ok(())
    }

    #[test]
    fn unzip_dynamic_branches_share_length_and_rejoin_after_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u32>::zeros(&gpu, 65)?;

        let (values, flags) = input
            .iter()
            .filter(|x| x.gt(0))
            .map(|x| (x + 1, x.gt(1)))
            .unzip();
        let joined = values.zip(&flags).map(|(x, flag)| flag.select(x, 0));
        let graph = (joined, values, flags).compile()?;

        // predicate, word scan, scatter, unzip and rejoined map
        assert_eq!(graph.dispatch_count(), 5);

        for n in [65, 0, 33, 1] {
            let mut data = vec![0; input.len()];
            data[..n].fill(2);
            input.copy_from_slice(&data)?;

            let (joined, values, flags) = graph.run()?;

            assert_eq!(values.read_len()?, n);
            assert_eq!(joined.to_vec()?, vec![3; n]);
            assert_eq!(values.to_vec()?, vec![3; n]);
            assert_eq!(flags.to_vec()?, vec![true; n]);
        }

        Ok(())
    }

    #[test]
    fn unzip_supports_structs_independent_graphs_and_destinations() -> Result<()> {
        #[derive(Debug, Clone, Copy, PartialEq, crate::GpuStruct)]
        #[repr(C)]
        struct Entry {
            index: u32,
            value: u32,
        }

        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[3u32, 5])?;
        let output = Buffer::<u32>::zeros(&gpu, 2)?;
        let (entries, values) = input
            .iter()
            .enumerate()
            .map(|(i, x)| (Entry::expr(i, x), x * 2))
            .unzip();

        assert!(values.compile_into(&input).is_err());
        assert!(values.compile_into(&Buffer::zeros(&gpu, 1)?).is_err());

        let first = entries.compile()?;
        let second = values.compile_into(&output)?;
        let entries = first.run()?;

        input.copy_from_slice(&[10, 20])?;
        second.run()?;

        assert_eq!(
            entries.to_vec()?,
            [Entry { index: 0, value: 3 }, Entry { index: 1, value: 5 }]
        );
        assert_eq!(output.to_vec()?, [20, 40]);

        let empty = Buffer::<u32>::zeros(&gpu, 0)?;
        let graph = empty.iter().enumerate().unzip().compile()?;

        assert_eq!(graph.dispatch_count(), 0);

        let (left, right) = graph.run()?;

        assert!(left.is_empty() && right.is_empty());

        Ok(())
    }

    #[test]
    fn integer_casts_match_rust_at_width_and_sign_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;
        macro_rules! check {
            ($values:expr) => {{
                let values = $values;
                let input = Buffer::from_slice(&gpu, &values)?;
                let stream = input.iter();
                let graph = (
                    stream.cast::<u8>(),
                    stream.cast::<u16>(),
                    stream.cast::<u32>(),
                    stream.cast::<i32>(),
                )
                    .compile()?;
                let (bytes, halves, unsigned, signed) = graph.run()?;
                assert_eq!(bytes.to_vec()?, values.map(|x| x as u8));
                assert_eq!(halves.to_vec()?, values.map(|x| x as u16));
                assert_eq!(unsigned.to_vec()?, values.map(|x| x as u32));
                assert_eq!(signed.to_vec()?, values.map(|x| x as i32));
            }};
        }
        check!([0u8, 1, 127, 128, 255]);
        check!([0u16, 255, 256, 32768, 65535]);
        check!([
            0u32,
            255,
            256,
            65535,
            65536,
            0x7fff_ffff,
            0x8000_0000,
            u32::MAX
        ]);
        check!([i32::MIN, -65537, -256, -1, 0, 1, i32::MAX]);
        Ok(())
    }

    #[test]
    fn narrowing_takes_effect_before_fused_arithmetic_and_zip() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = [-1i32, 256, 511, 65537, i32::MIN];
        let input = Buffer::from_slice(&gpu, &values)?;
        let base = Buffer::from_slice(&gpu, &[1000u32; 5])?;
        let narrowed = input.iter().map(|x| (x.cast::<u8>() + 1).cast::<u32>());
        let graph = base.iter().zip(&narrowed).map(|(x, y)| x + y).compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(graph.run()?.to_vec()?, [1000, 1001, 1000, 1002, 1001]);
        Ok(())
    }

    #[test]
    fn widening_fuses_into_reduction_and_replays() -> Result<()> {
        let gpu = Gpu::new()?;
        let bytes = Buffer::from_slice(&gpu, &[255u8, 1, 2])?;
        let graph = bytes
            .iter()
            .cast::<u32>()
            .reduce(monoid::SumU32)
            .compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(graph.run()?.to_vec()?, [258]);
        bytes.copy_from_slice(&[255, 255, 255])?;
        assert_eq!(graph.run()?.to_vec()?, [765]);
        Ok(())
    }

    #[test]
    fn signed_cast_fuses_into_scan_and_identity_cast_reuses_its_output() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, u32::MAX, u32::MAX, 2])?;
        let graph = input
            .iter()
            .cast::<i32>()
            .inclusive_prefix_scan(monoid::SumI32)
            .cast::<i32>()
            .compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(graph.run()?.to_vec()?, [1, 0, -1, 1]);
        Ok(())
    }

    #[test]
    fn zip_remaps_shared_inputs_in_reverse_order() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let b = Buffer::from_slice(&gpu, &[3u32, 4])?;
        let left = a.iter().zip(&b.iter());
        let right = b.iter().zip(&a.iter());
        let joined = left
            .zip(&right)
            .map(|((x, y), (z, w))| x * 1000 + y * 100 + z * 10 + w);
        assert_eq!(joined.inputs.len(), 2);
        assert_eq!(joined.run()?.to_vec()?, [1331, 2442]);
        Ok(())
    }

    #[test]
    fn maps_and_enumeration_share_input_metadata() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let stream = input.iter();
        let mapped = stream.map(|x| x + 1);
        let indexed = mapped.enumerate();
        assert!(Rc::ptr_eq(&stream.inputs, &mapped.inputs));
        assert!(Rc::ptr_eq(&stream.inputs, &indexed.inputs));
        Ok(())
    }

    #[test]
    fn repeated_zips_use_one_element_binding() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let mut values = input.iter();
        for _ in 0..16 {
            values = values.zip(&input.iter()).map(|(x, y)| x + y);
        }
        assert_eq!(values.inputs.len(), 1);
        let graph = values.compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [17, 34]);
        Ok(())
    }

    #[test]
    fn repeated_lookups_share_a_binding_separate_from_element_access() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 0, 3])?;
        let values = input
            .iter()
            .with_buffer(&input)
            .with_buffer(&input)
            .map(|((i, a), b)| i + a.get(i).unwrap_or(10u32) + b.get(i).unwrap_or(20u32));
        assert_eq!(values.inputs.len(), 2);
        assert_eq!(values.run()?.to_vec()?, [1, 2, 33]);
        Ok(())
    }

    #[test]
    fn gather_preserves_order_and_checks_packed_logical_length_on_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = Buffer::from_slice(&gpu, &[10u8, 20, 30])?;
        let indices = Buffer::from_slice(&gpu, &[2u32, 0, 2, 3, u32::MAX])?;

        let graph = indices.iter().gather(&values.iter(), 99).compile()?;
        let output = graph.run()?;

        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(output.to_vec()?, [30, 10, 30, 99, 99]);

        indices.copy_from_slice(&[1, 2, 0, 1, 0])?;
        values.copy_from_slice(&[4, 5, 6])?;
        graph.run()?;

        assert_eq!(output.to_vec()?, [5, 6, 4, 5, 4]);

        Ok(())
    }

    #[test]
    fn gather_shares_a_mapped_source_and_fuses_into_reduction() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
        let indices = Buffer::from_slice(&gpu, &[0u32, 1, 2])?;

        let squares = values.iter().map(|x| x * x);
        let current = indices.iter().gather(&squares, 0);
        let next = indices.iter().map(|i| i + 1).gather(&squares, 1);

        let graph = current
            .zip(&next)
            .map(|(a, b)| a + b)
            .reduce(monoid::SumU32)
            .compile()?;

        // one materialization and one fused reduction
        assert_eq!(graph.dispatch_count(), 2);
        assert_eq!(graph.run()?.to_vec()?, [55]);

        Ok(())
    }

    #[test]
    fn gather_reuses_scan_output_and_accepts_empty_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = Buffer::from_slice(&gpu, &[2i32, -3, 5])?;
        let indices = Buffer::from_slice(&gpu, &[2u32, 0, 1, 3])?;
        let empty = Buffer::<u32>::zeros(&gpu, 0)?;

        let sums = values.iter().inclusive_prefix_scan(monoid::SumI32);
        let selected = indices.iter().gather(&sums, -99);
        let graph = (sums, selected).compile()?;

        assert_eq!(graph.dispatch_count(), 2);

        let (_, output) = graph.run()?;

        assert_eq!(output.to_vec()?, [4, 2, -1, -99]);

        let graph = empty.iter().gather(&values.iter(), 0).compile()?;

        assert_eq!(graph.dispatch_count(), 0);
        assert!(graph.run()?.is_empty());
        assert!(indices.iter().gather(&empty.iter(), 0).compile().is_err());

        Ok(())
    }

    #[test]
    fn with_stream_reuses_buffer_bindings_without_copying() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = Buffer::from_slice(&gpu, &[3u8, 7, 9])?;
        let indices = Buffer::from_slice(&gpu, &[2u32, 0, 3, u32::MAX])?;

        let reads = indices
            .iter()
            .with_stream(&values.iter())
            .with_buffer(&values)
            .map(|((i, a), b)| a.get(i).unwrap_or(1) + b.get(i).unwrap_or(2));

        assert_eq!(reads.inputs.len(), 2);

        let graph = reads.compile()?;

        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(graph.run()?.to_vec()?, [18, 6, 3, 3]);

        Ok(())
    }

    #[test]
    fn with_stream_shares_one_materialization_across_lookups_branches_and_outputs() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let indices = Buffer::from_slice(&gpu, &[2u32, 0, 4, 2])?;

        let values = input.iter().map(|x| x + 1).map(|x| x * x);
        let neighbors = indices
            .iter()
            .with_stream(&values)
            .with_stream(&values)
            .map(|((i, a), b)| a.get(i).unwrap_or(0) + b.get(i + 1).unwrap_or(0));

        assert_eq!(neighbors.inputs.len(), 2);

        let reads = indices
            .iter()
            .with_stream(&values)
            .map(|(i, table)| table.get(i).unwrap_or(table.len()));

        let outputs = (neighbors, values, reads);
        let first = outputs.compile()?;
        let second = outputs.compile()?;

        // one materialization and two consumers, independent of output order
        assert_eq!(first.dispatch_count(), 3);
        assert_eq!(second.dispatch_count(), 3);

        let (pairs, squares, selected) = first.run()?;

        assert_eq!(pairs.to_vec()?, [16, 13, 0, 16]);
        assert_eq!(squares.to_vec()?, [4, 9, 16]);
        assert_eq!(selected.to_vec()?, [16, 4, 3, 16]);

        input.copy_from_slice(&[2, 3, 4])?;
        let (_, other, _) = second.run()?;

        assert_eq!(other.to_vec()?, [9, 16, 25]);
        assert_eq!(squares.to_vec()?, [4, 9, 16]);

        first.run()?;

        assert_eq!(pairs.to_vec()?, [25, 25, 0, 25]);
        assert_eq!(selected.to_vec()?, [25, 9, 3, 25]);

        Ok(())
    }

    #[test]
    fn with_stream_reuses_deferred_outputs_and_distinguishes_mapped_branches() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
        let indices = Buffer::from_slice(&gpu, &[1u32, 2])?;

        let sums = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let total = sums.reduce(monoid::SumU32);
        let left = sums.map(|x| x + 1);
        let right = sums.map(|x| x * 2);

        let reads = indices
            .iter()
            .with_stream(&sums)
            .with_stream(&total)
            .with_stream(&left)
            .with_stream(&right)
            .map(|((((i, a), b), c), d)| {
                a.get(i).unwrap_or(0)
                    + b.get(0).unwrap_or(0)
                    + c.get(i).unwrap_or(0)
                    + d.get(i).unwrap_or(0)
            });

        let graph = (left, sums, total, reads).compile()?;

        // one scan, one reduction, two different maps and one consumer
        assert_eq!(graph.dispatch_count(), 5);

        let (_, _, _, output) = graph.run()?;

        assert_eq!(output.to_vec()?, [37, 53]);

        Ok(())
    }

    #[test]
    fn with_stream_checks_upstream_lengths_devices_and_destination_aliases() -> Result<()> {
        let gpu = Gpu::new()?;
        let other = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[3u32, 4])?;
        let foreign = Buffer::from_slice(&other, &[1u32])?;
        let indices = Buffer::from_slice(&gpu, &[0u32, 1])?;
        let empty = Buffer::<u32>::zeros(&gpu, 0)?;

        let read = |table: &Stream<'_, u32>| {
            indices
                .iter()
                .with_stream(table)
                .map(|(i, values)| values.get(i).unwrap_or(0))
                .compile()
        };

        let invalid = input.iter().zip(&empty.iter()).map(|(x, _)| x);

        assert!(
            read(&invalid)
                .unwrap_err()
                .to_string()
                .contains("equal lengths")
        );
        assert!(
            read(&empty.iter().map(|x| x + 1))
                .unwrap_err()
                .to_string()
                .contains("nonempty")
        );
        assert!(
            read(&foreign.iter().map(|x| x + 1))
                .unwrap_err()
                .to_string()
                .contains("device")
        );

        let lookup = indices
            .iter()
            .with_stream(&input.iter().map(|x| x + 1))
            .map(|(i, values)| values.get(i).unwrap_or(0));

        assert!(
            lookup
                .compile_into(&input)
                .unwrap_err()
                .to_string()
                .contains("distinct input")
        );

        Ok(())
    }

    #[test]
    fn terminal_scan_reuses_the_result_needed_by_a_branch() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let sums = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let graph = (sums.map(|x| x * 2), sums).compile()?;
        assert_eq!(graph.dispatch_count(), 2);
        let (double, total) = graph.run()?;
        assert_eq!(total.to_vec()?, [1, 3]);
        assert_eq!(double.to_vec()?, [2, 6]);
        input.copy_from_slice(&[2, 3])?;
        graph.run()?;
        assert_eq!(total.to_vec()?, [2, 5]);
        assert_eq!(double.to_vec()?, [4, 10]);
        Ok(())
    }

    #[test]
    fn terminal_output_is_cached_for_later_branches() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
        let sums = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let total = sums.reduce(monoid::SumU32);
        let graph = (sums, total).compile()?;

        assert_eq!(graph.dispatch_count(), 2);
        let (prefixes, reduced) = graph.run()?;
        assert_eq!(prefixes.to_vec()?, [2, 5, 9]);
        assert_eq!(reduced.to_vec()?, [16]);
        Ok(())
    }

    #[test]
    fn compile_into_shares_upstream_work_and_keeps_destinations_independent() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let sums = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let total = sums.reduce(monoid::SumU32);
        let maximum = sums.reduce(monoid::MaxU32);
        let result = total
            .zip(&maximum)
            .map(|(a, b)| a + b)
            .reduce(monoid::SumU32);
        let destination = Buffer::zeros(&gpu, 1)?;
        let first = result.compile_into(&destination)?;
        let second = result.compile()?;

        // one scan, two branch reductions and one final reduction
        assert_eq!(first.dispatch_count(), 4);
        assert_eq!(second.dispatch_count(), 4);
        first.run()?;
        assert_eq!(destination.to_vec()?, [16]);
        input.copy_from_slice(&[2, 3, 4])?;
        let other = second.run()?;
        assert_eq!(other.to_vec()?, [25]);
        assert_eq!(destination.to_vec()?, [16]);
        first.run()?;
        assert_eq!(destination.to_vec()?, [25]);
        Ok(())
    }

    #[test]
    fn compile_into_rejects_aliases_across_stages() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let values = input
            .iter()
            .inclusive_prefix_scan(monoid::SumU32)
            .map(|x| x + 1);
        assert!(
            values
                .compile_into(&input)
                .unwrap_err()
                .to_string()
                .contains("distinct input")
        );
        Ok(())
    }

    #[test]
    fn boolean_operators_match_truth_tables() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[0u32, 1, 2, 3])?;
        let flags = input.iter().map(|x| ((x & 2).ne(0), (x & 1).ne(0)));
        let output = flags
            .map(|(a, b)| {
                (a & b).select(1u32, 0)
                    | (a | b).select(2u32, 0)
                    | (a ^ b).select(4u32, 0)
                    | (!a).select(8u32, 0)
            })
            .run()?;
        assert_eq!(output.to_vec()?, [8, 14, 6, 3]);

        let literals = flags
            .map(|(a, b)| ((a & true) | (b ^ true) | false).select(1u32, 0))
            .run()?;
        assert_eq!(literals.to_vec()?, [1, 0, 1, 1]);
        Ok(())
    }

    #[test]
    fn boolean_predicates_fuse_with_zip_and_reduction() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, b"[12, 3,45]")?;
        let previous = Buffer::from_slice(&gpu, b" [12, 3,45")?;
        let graph = input
            .iter()
            .zip(&previous.iter())
            .map(|(byte, prev)| {
                let digit = byte.ge(b'0') & byte.le(b'9');
                let boundary = prev.eq(b'[') | prev.eq(b',') | prev.eq(b' ');
                (boundary & digit).select(1u32, 0)
            })
            .reduce(monoid::SumU32)
            .compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(graph.run()?.to_vec()?, [3]);
        Ok(())
    }

    #[test]
    fn zip_fuses_both_branches_of_one_scan() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let sums = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let a = sums.map(|x| x * 2);
        let b = sums.map(|x| x + 1);
        let joined = a.zip(&b).map(|(x, y)| x + y);
        assert_eq!(joined.inputs.len(), 1);
        let graph = joined.compile()?;

        assert_eq!(graph.dispatch_count(), 2);
        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [4, 10, 19]);

        input.copy_from_slice(&[4, 5, 6])?;
        graph.run()?;
        assert_eq!(output.to_vec()?, [13, 28, 46]);
        Ok(())
    }

    #[test]
    fn zip_remaps_nested_right_values_and_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let b = Buffer::from_slice(&gpu, &[4u32, 5, 6])?;
        let c = Buffer::from_slice(&gpu, &[-1i32, 1, -1])?;
        let d = Buffer::from_slice(&gpu, &[8u32, 9, 10])?;
        let left = a.iter().zip(&b.iter());
        let right = c
            .iter()
            .zip(&d.iter())
            .enumerate()
            .map(|(i, (sign, x))| (sign.lt(0), [x + i, x * 2]));
        let graph = left
            .zip(&right)
            .map(|((a, b), (negative, [x, y]))| a + b + negative.select(x, y))
            .compile()?;

        assert_eq!(graph.dispatch_count(), 1);
        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [13, 25, 21]);
        Ok(())
    }

    #[test]
    fn zipped_lookups_keep_their_own_lengths_and_fallbacks() -> Result<()> {
        let gpu = Gpu::new()?;
        let positions = Buffer::from_slice(&gpu, &[0u32, 2, 1])?;
        let left_table = Buffer::from_slice(&gpu, &[10u32, 20])?;
        let right_table = Buffer::from_slice(&gpu, &[3u32, 4, 5, 6])?;
        let left = positions
            .iter()
            .with_buffer(&left_table)
            .map(|(i, table)| table.get(i).unwrap_or(100u32));
        let right = positions
            .iter()
            .with_buffer(&right_table)
            .map(|(i, table)| table.get(i + 1).unwrap_or(200u32));
        let graph = left.zip(&right).map(|(x, y)| x + y).compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [14, 106, 25]);
        Ok(())
    }

    #[test]
    fn chained_zip_enumerate_and_lookup_feed_a_scan() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let b = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
        let offsets = Buffer::from_slice(&gpu, &[10u32, 20])?;
        let graph = a
            .iter()
            .zip(&b.iter())
            .zip(&a.iter())
            .enumerate()
            .with_buffer(&offsets)
            .map(|((i, ((x, y), z)), table)| x + y + z + table.get(i).unwrap_or(0u32))
            .inclusive_prefix_scan(monoid::SumU32)
            .map(|x| x * 2)
            .compile()?;
        assert_eq!(graph.dispatch_count(), 2);
        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [28, 82, 102]);
        Ok(())
    }

    #[test]
    fn stream_binding_validation() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let short = Buffer::from_slice(&gpu, &[1u32])?;
        let empty = Buffer::<u32>::zeros(&gpu, 0)?;
        let foreign = Buffer::from_slice(&Gpu::new()?, &[1u32, 2])?;
        assert!(
            a.iter()
                .zip(&short.iter())
                .map(|(x, y)| x + y)
                .compile()
                .is_err()
        );
        assert!(
            a.iter()
                .zip(&foreign.iter())
                .map(|(x, y)| x + y)
                .compile()
                .is_err()
        );
        assert!(
            a.iter()
                .with_buffer(&empty)
                .map(|(i, t)| t.get(i).unwrap_or(0u32))
                .compile()
                .is_err()
        );
        let graph = empty
            .iter()
            .zip(&empty.iter())
            .map(|(x, y)| x + y)
            .compile()?;
        assert_eq!(graph.dispatch_count(), 0);
        let output = graph.run()?;
        assert!(output.to_vec()?.is_empty());
        Ok(())
    }

    #[test]
    fn branches_share_one_scan_per_compilation() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let branches = {
            let sums = input.iter().inclusive_prefix_scan(monoid::SumU32);
            (sums.map(|x| x * 2), sums.map(|x| x + 1))
        };
        let first = branches.compile()?;
        let second = branches.compile()?;

        // each graph needs its own scan, followed by two independent maps
        assert_eq!(first.dispatch_count(), 3);
        assert_eq!(second.dispatch_count(), 3);
        let (double, next) = first.run()?;
        assert_eq!(double.to_vec()?, [2, 6, 12]);
        assert_eq!(next.to_vec()?, [2, 4, 7]);

        input.copy_from_slice(&[4, 5, 6])?;
        let (other_double, other_next) = second.run()?;
        assert_eq!(other_double.to_vec()?, [8, 18, 30]);
        assert_eq!(other_next.to_vec()?, [5, 10, 16]);
        assert_eq!(double.to_vec()?, [2, 6, 12]);

        input.copy_from_slice(&[3, 2, 1])?;
        first.run()?;
        assert_eq!(double.to_vec()?, [6, 10, 12]);
        assert_eq!(next.to_vec()?, [4, 6, 7]);
        Ok(())
    }

    #[test]
    fn nested_branches_share_producers_across_output_types() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1i32, 1, -1, -1])?;
        let depths = input.iter().exclusive_prefix_scan(monoid::SumI32);
        let parents = depths.find_previous(monoid::MinI32, |a, b| a.lt(b));
        let graph = (
            depths.map(|x| x + 1),
            parents.map(|x| x.eq(u32::MAX).select(0u32, x)),
            parents.map(|x| x.ne(u32::MAX).select(1u32, 0u32)),
        )
            .compile()?;

        // one scan, one search, three output maps
        assert_eq!(graph.dispatch_count(), 5);
        let (levels, indices, flags) = graph.run()?;
        assert_eq!(levels.to_vec()?, [1i32, 2, 3, 2]);
        assert_eq!(indices.to_vec()?, [0u32, 0, 1, 0]);
        assert_eq!(flags.to_vec()?, [0u32, 1, 1, 1]);
        Ok(())
    }

    #[test]
    fn identical_scan_calls_keep_distinct_bindings_and_outputs() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let first = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let second = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let joined = first.zip(&second).map(|(x, y)| x + y);
        assert_eq!(joined.inputs.len(), 2);

        let graph = (joined, first, second).compile()?;
        assert_eq!(graph.dispatch_count(), 3);
        let (sum, a, b) = graph.run()?;
        assert_ne!(a.raw(), b.raw());
        assert_eq!(sum.to_vec()?, [2, 6, 12]);
        assert_eq!(a.to_vec()?, [1, 3, 6]);
        assert_eq!(b.to_vec()?, [1, 3, 6]);
        Ok(())
    }

    #[test]
    fn separate_scans_are_not_aliased() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2u32, 3, 4])?;
        let sums = input.iter().inclusive_prefix_scan(monoid::SumU32);
        let products = input.iter().inclusive_prefix_scan(monoid::ProductU32);
        let graph = (sums.map(|x| x + 1), products.map(|x| x + 1)).compile()?;
        assert_eq!(graph.dispatch_count(), 4);
        let (a, b) = graph.run()?;
        assert_eq!(a.to_vec()?, [3, 6, 10]);
        assert_eq!(b.to_vec()?, [3, 7, 25]);
        Ok(())
    }

    #[test]
    fn tuple_compilation_rejects_mixed_devices() -> Result<()> {
        let a = Buffer::from_slice(&Gpu::new()?, &[1u32])?;
        let b = Buffer::from_slice(&Gpu::new()?, &[2u32])?;
        let error = (a.iter(), b.iter()).compile().unwrap_err();
        assert!(error.to_string().contains("same GPU device"));
        Ok(())
    }

    #[test]
    fn encoded_tuple_outputs_survive_the_graph() -> Result<()> {
        let gpu = Gpu::new()?;
        let (sums, total) = {
            let input = Buffer::from_slice(&gpu, &[1i32, -2, 4])?;
            let graph = (
                input.iter().inclusive_prefix_scan(monoid::SumI32),
                input.iter().reduce(monoid::SumI32),
            )
                .compile()?;
            gpu.submit(|encoder| graph.encode(encoder))?
        };
        assert_eq!(sums.to_vec()?, [1, -1, 3]);
        assert_eq!(total.to_vec()?, [3]);
        Ok(())
    }

    #[test]
    fn compile_into_leaves_the_destination_untouched_until_run() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2u32, 4])?;
        let destination = Buffer::from_slice(&gpu, &[99u32])?;
        let graph = input
            .iter()
            .reduce(monoid::SumU32)
            .compile_into(&destination)?;
        assert_eq!(destination.to_vec()?, [99]);
        let output = graph.run()?;
        assert_eq!(destination.raw(), output.raw());
        drop(graph);
        assert_eq!(output.to_vec()?, [6]);
        Ok(())
    }

    #[test]
    fn fused_maps_and_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;

        let g = input.iter().map(|x| x * 2).map(|x| x + 1).compile()?;

        assert_eq!(g.dispatch_count(), 1);
        let o = g.run()?;
        assert_eq!(o.to_vec()?, [3, 5, 7]);

        input.copy_from_slice(&[4, 5, 6])?;

        let replayed = g.run()?;
        assert_eq!(o.raw(), replayed.raw());
        assert_eq!(o.to_vec()?, [9, 11, 13]);

        Ok(())
    }

    #[test]
    fn fused_prefix_scan_and_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;

        let graph = input
            .iter()
            .map(|x| x * 2)
            .inclusive_prefix_scan(monoid::SumU32)
            .map(|x| x + 1)
            .compile()?;

        assert_eq!(graph.dispatch_count(), 2);

        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [3, 7, 13]);

        input.copy_from_slice(&[4, 5, 6])?;

        graph.run()?;
        assert_eq!(output.to_vec()?, [9, 19, 31]);

        Ok(())
    }

    #[test]
    fn exclusive_scan_fuses_maps_and_replays() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let graph = input
            .iter()
            .map(|x| x * 2)
            .exclusive_prefix_scan(monoid::SumU32)
            .map(|prefix| prefix + 1)
            .compile()?;

        assert_eq!(graph.dispatch_count(), 2);
        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [1, 3, 7]);

        input.copy_from_slice(&[4, 5, 6])?;
        graph.run()?;
        assert_eq!(output.to_vec()?, [1, 9, 19]);
        Ok(())
    }

    #[test]
    fn exclusive_scan_starts_with_product_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2u32, 3, 5, 7])?;
        let graph = input
            .iter()
            .exclusive_prefix_scan(monoid::ProductU32)
            .compile()?;

        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [1, 2, 6, 30]);
        Ok(())
    }

    #[test]
    fn find_previous_uses_nearest_strict_match_on_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[3i32, -1, 2, 2, 4])?;
        let graph = input
            .iter()
            .find_previous(monoid::MinI32, |prev, curr| prev.lt(curr))
            .compile()?;

        let indices = graph.run()?;
        assert_eq!(indices.to_vec()?, [u32::MAX, u32::MAX, 1, 1, 3]);

        input.copy_from_slice(&[5, 4, 3, 2, 1])?;
        graph.run()?;
        assert_eq!(indices.to_vec()?, [u32::MAX; 5]);
        Ok(())
    }

    #[test]
    fn find_previous_on_exclusive_depths() -> Result<()> {
        let gpu = Gpu::new()?;
        let deltas = Buffer::from_slice(&gpu, &[1i32, 1, -1, 1, 1, -1, -1, -1])?;
        let graph = deltas
            .iter()
            .exclusive_prefix_scan(monoid::SumI32)
            .find_previous(monoid::MinI32, |prev, curr| prev.lt(curr))
            .compile()?;

        let parents = graph.run()?;
        assert_eq!(parents.to_vec()?, [u32::MAX, 0, 1, 0, 3, 4, 3, 0]);
        Ok(())
    }

    #[test]
    fn find_previous_across_blocks_excludes_the_current_flag() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut values = [1u32; 35];
        values[1] = 2;
        values[33] = 2;
        let input = Buffer::from_slice(&gpu, &values)?;
        let graph = input
            .iter()
            .map(|x| x & 2)
            .find_previous(monoid::BitOrU32, |flags, _| flags.ne(0))
            .map(|index| index.eq(u32::MAX).select(0u32, index))
            .compile()?;

        let indices = graph.run()?;
        let mut expected = [1u32; 35];
        expected[..2].fill(0);
        expected[34] = 33;
        assert_eq!(indices.to_vec()?, expected);
        Ok(())
    }

    #[test]
    fn empty_find_previous_has_no_dispatches() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<i32>::zeros(&gpu, 0)?;
        let graph = input
            .iter()
            .find_previous(monoid::MinI32, |prev, curr| prev.lt(curr))
            .compile()?;

        assert_eq!(graph.dispatch_count(), 0);
        let indices = graph.run()?;
        assert!(indices.to_vec()?.is_empty());
        Ok(())
    }

    #[test]
    fn reduction_fuses_input_map_and_replays() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let graph = input
            .iter()
            .map(|x| x * x)
            .reduce(monoid::SumU32)
            .map(|total| total + 1)
            .compile()?;

        // one reduction dispatch and one map over the single result
        assert_eq!(graph.dispatch_count(), 2);
        let output = graph.run()?;
        assert_eq!(output.len(), 1);
        assert_eq!(output.to_vec()?, [15]);

        input.copy_from_slice(&[4, 5, 6])?;
        graph.run()?;
        assert_eq!(output.to_vec()?, [78]);
        Ok(())
    }

    #[test]
    fn reduce_mapped_prefixes() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let graph = input
            .iter()
            .inclusive_prefix_scan(monoid::SumU32)
            .map(|prefix| prefix * prefix)
            .reduce(monoid::SumU32)
            .compile()?;

        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [46]); // 1² + 3² + 6²
        Ok(())
    }

    #[test]
    fn empty_stream_reduces_to_product_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u32>::zeros(&gpu, 0)?;
        let graph = input.iter().reduce(monoid::ProductU32).compile()?;

        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [1]);
        Ok(())
    }

    #[test]
    fn reduction_includes_partial_final_block() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut values = vec![1u32; 65_537];
        values[65_536] = 7;
        let input = Buffer::from_slice(&gpu, &values)?;
        let graph = input.iter().reduce(monoid::SumU32).compile()?;

        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [65_543]);
        Ok(())
    }

    #[test]
    fn packed_zip_and_indexed_reads_use_logical_lengths() -> Result<()> {
        let gpu = Gpu::new()?;
        let data: Vec<_> = (0..35).map(|i| i % 3 == 0).collect();
        let input = Buffer::from_slice(&gpu, &data)?;
        let mask = Buffer::from_slice(&gpu, &[true; 35])?;
        let indices = Buffer::from_slice(&gpu, &[31u32, 32, 33, 34, 35, 36, u32::MAX])?;

        let inverse = input.iter().zip(&mask.iter()).map(|(a, b)| a ^ b);
        let selected = indices.iter().gather(&inverse, true);
        let count = inverse
            .map(|flag| flag.select(1u32, 0))
            .reduce(monoid::SumU32);

        let graph = (inverse, selected, count).compile()?;
        let (flags, gathered, total) = graph.run()?;

        assert_eq!(flags.to_vec()?, data.iter().map(|x| !x).collect::<Vec<_>>());
        assert_eq!(
            gathered.to_vec()?,
            [true, true, false, true, true, true, true]
        );
        assert_eq!(total.to_vec()?, [23]);

        Ok(())
    }
}
