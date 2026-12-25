use anyhow::{Result, ensure};

use crate::{
    Buffer, CompiledPipeline, ComputeGraph, Expr, Gpu, InputShape, Monoid, Pipeline, StorageType,
    graph::ComputeGraphBuilder,
    input::{WithBuffer, ZipInputs},
    shape::{IntoShape, Shape},
    source::{OperationProducer, Source},
};

pub struct Stream<'a, I: InputShape, O: Shape = I> {
    pub(crate) gpu: &'a Gpu,
    pub(crate) inputs: I::Sources<'a>,
    pub(crate) pipeline: Pipeline<I, O>,
}

impl<'a, I: InputShape, O: Shape> Stream<'a, I, O> {
    /// pair each value with its zero-based position without an extra dispatch
    pub fn enumerate(&self) -> Stream<'a, I, (u32, O)>
    where
        O::Ids: Clone,
    {
        Stream {
            gpu: self.gpu,
            inputs: self.inputs.clone(),
            pipeline: self.pipeline.enumerate(),
        }
    }

    /// pair two equal-length streams, fusing their pending expressions into the next kernel
    /// compilation checks that both streams use the same gpu device and have equal lengths
    /// each side keeps its input slots, including shared bindings
    ///
    /// ```
    /// use pleasant::Gpu;
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let values = gpu.upload(&[2u32, 4, 6])?;
    /// let weights = gpu.upload(&[1u32, 2, 3])?;
    /// let offsets = gpu.upload(&[10u32, 20])?;
    /// let (graph, output) = values.iter()
    ///     .zip(&weights.iter())
    ///     .enumerate()
    ///     .with_buffer(&offsets)
    ///     .map(|((i, (x, w)), table)| x * w + table.get(i).unwrap_or(0u32))
    ///     .compile()?;
    /// graph.run()?;
    /// assert_eq!(output.readback()?, [12, 28, 18]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn zip<'b, 'r: 'b, J: InputShape, P: Shape>(
        &self,
        right: &Stream<'r, J, P>,
    ) -> Stream<'b, I::Joined, (O, P)>
    where
        'a: 'b,
        I: ZipInputs<J>,
        O::Ids: Clone,
    {
        Stream {
            gpu: self.gpu,
            inputs: I::join(&self.inputs, &right.inputs),
            pipeline: self.pipeline.join(&right.pipeline),
        }
    }

    /// make a nonempty buffer available for indexed reads alongside each value
    /// the lookup buffer may have a different length from the stream
    pub fn with_buffer<'b, T: StorageType>(
        &self,
        buffer: &'b Buffer<T>,
    ) -> Stream<'b, I::Appended<Buffer<T>>, (O, Buffer<T>)>
    where
        'a: 'b,
        I: WithBuffer<T>,
        I::Appended<Buffer<T>>: InputShape,
        O::Ids: Clone,
    {
        Stream {
            gpu: self.gpu,
            inputs: I::append_lookup(&self.inputs, buffer),
            pipeline: self.pipeline.with_buffer(),
        }
    }

    pub fn map<'e, R: IntoShape>(
        &'e self,
        f: impl FnOnce(O::View<'e>) -> R,
    ) -> Stream<'a, I, R::Shape> {
        Stream {
            gpu: self.gpu,
            inputs: self.inputs.clone(),
            pipeline: self.pipeline.map(f),
        }
    }
}

impl<I: InputShape, O: StorageType> Stream<'_, I, O> {
    /// prepare this output in a fresh graph or use [`Compile`] to share work across outputs
    pub fn compile(&self) -> Result<(ComputeGraph, Buffer<O>)> {
        let mut builder = ComputeGraphBuilder::new(self.gpu);
        let output = self.compile_in(&mut builder)?;
        Ok((builder.finish(), output))
    }

    fn compile_in(&self, builder: &mut ComputeGraphBuilder) -> Result<Buffer<O>> {
        ensure!(
            self.gpu.device() == builder.gpu().device(),
            "all streams must belong to the same GPU device"
        );
        let resolved = I::resolve(&self.inputs, builder)?;
        let compiled = self.pipeline.compile(builder.gpu())?;
        compiled.prepare_in(I::borrow(&resolved), builder)
    }
}

/// compile two to twelve streams together, returning their buffers in tuple order
/// branches derived from the same scan, reduction or search reuse its result
/// each call prepares an independent graph
///
/// ```
/// use pleasant::{Compile, Gpu, Sum};
/// # fn main() -> anyhow::Result<()> {
/// let gpu = Gpu::new()?;
/// let input = gpu.upload(&[1u32, 2, 3])?;
/// let sums = input.iter().inclusive_prefix_scan(Sum);
/// let branches = (sums.map(|x| x * 2), sums.map(|x| x + 1));
/// let (graph, (double, next)) = branches.compile()?;
/// graph.run()?;
/// assert_eq!(double.readback()?, [2, 6, 12]);
/// assert_eq!(next.readback()?, [2, 4, 7]);
/// # Ok(())
/// # }
/// ```
pub trait Compile {
    type Output;

    fn compile(&self) -> Result<(ComputeGraph, Self::Output)>;
}

macro_rules! impl_compile {
    ($first:lifetime $input:ident $out:ident $head:ident, $($life:lifetime $i:ident $o:ident $tail:ident),+) => {
        impl<$first, $($life,)+ $input: InputShape, $out: StorageType, $($i: InputShape, $o: StorageType,)+>
            Compile for (Stream<$first, $input, $out>, $(Stream<$life, $i, $o>,)+)
        {
            type Output = (Buffer<$out>, $(Buffer<$o>,)+);

            fn compile(&self) -> Result<(ComputeGraph, Self::Output)> {
                let ($head, $($tail,)+) = self;
                let mut builder = ComputeGraphBuilder::new($head.gpu);
                let outputs = ($head.compile_in(&mut builder)?, $($tail.compile_in(&mut builder)?,)+);
                Ok((builder.finish(), outputs))
            }
        }
        impl_compile!($($life $i $o $tail),+);
    };
    ($life:lifetime $i:ident $o:ident $tail:ident) => {};
}

impl_compile!(
    'a IA OA a, 'b IB OB b, 'c IC OC c, 'd ID OD d,
    'e IE OE e, 'f IF OF f, 'g IG OG g, 'h IH OH h,
    'i II OI i, 'j IJ OJ j, 'k IK OK k, 'l IL OL l
);

impl<'a, I: InputShape + 'a, O: StorageType> Stream<'a, I, O>
where
    I::Sources<'a>: 'a,
{
    fn defer<T: StorageType>(
        &self,
        compile: impl Fn(&Gpu) -> Result<CompiledPipeline<I, T>> + 'a,
    ) -> Stream<'a, T> {
        let producer = OperationProducer::<I, _> {
            inputs: self.inputs.clone(),
            compile,
        };

        Stream {
            gpu: self.gpu,
            inputs: Source::deferred(producer),
            pipeline: Pipeline::new(),
        }
    }

    /// return the nearest matching index strictly before each position, or `u32::MAX`
    ///
    /// the predicate receives a previous value or block summary and the current value
    /// it must satisfy `p(combine(a, b), x) == (p(a, x) || p(b, x))`
    /// for example, use [`crate::Min`] with `|prev, curr| prev.lt(curr)` to find
    /// the nearest smaller value (see [`Pipeline::find_previous`] for details)
    pub fn find_previous(
        &self,
        monoid: impl Monoid<O>,
        predicate: impl for<'e> FnOnce(Expr<'e, O>, Expr<'e, O>) -> Expr<'e, bool>,
    ) -> Stream<'a, u32> {
        let search = self.pipeline.find_previous(monoid, predicate);
        self.defer(move |gpu| search.compile(gpu))
    }

    /// reduce the stream to one element, using the monoid identity for empty inputs
    /// preceding maps run in the first reduction pass
    pub fn reduce(&self, monoid: impl Monoid<O>) -> Stream<'a, O> {
        let reduction = self.pipeline.reduce(monoid);
        self.defer(move |gpu| reduction.compile(gpu))
    }

    /// combine elements up to and including the current position
    pub fn inclusive_prefix_scan(&self, monoid: impl Monoid<O>) -> Stream<'a, O> {
        let scan = self.pipeline.inclusive_prefix_scan(monoid);
        self.defer(move |gpu| scan.compile(gpu))
    }

    /// combine elements strictly before each position, starting with the monoid identity
    pub fn exclusive_prefix_scan(&self, monoid: impl Monoid<O>) -> Stream<'a, O> {
        let scan = self.pipeline.exclusive_prefix_scan(monoid);
        self.defer(move |gpu| scan.compile(gpu))
    }
}

#[cfg(test)]
mod tests {
    use crate::{BitOr, Min, Product, Sum};

    use super::*;

    #[test]
    fn zip_fuses_both_branches_of_one_scan() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;
        let sums = input.iter().inclusive_prefix_scan(Sum);
        let a = sums.map(|x| x * 2);
        let b = sums.map(|x| x + 1);
        let (graph, output) = a.zip(&b).map(|(x, y)| x + y).compile()?;

        assert_eq!(graph.dispatch_count(), 2);
        graph.run()?;
        assert_eq!(output.readback()?, [4, 10, 19]);

        input.write(&[4, 5, 6])?;
        graph.run()?;
        assert_eq!(output.readback()?, [13, 28, 46]);
        Ok(())
    }

    #[test]
    fn zip_remaps_nested_right_values_and_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = gpu.upload(&[1u32, 2, 3])?;
        let b = gpu.upload(&[4u32, 5, 6])?;
        let c = gpu.upload(&[-1i32, 1, -1])?;
        let d = gpu.upload(&[8u32, 9, 10])?;
        let left = a.iter().zip(&b.iter());
        let right = c
            .iter()
            .zip(&d.iter())
            .enumerate()
            .map(|(i, (sign, x))| (sign.lt(0), [x + i, x * 2]));
        let (graph, output) = left
            .zip(&right)
            .map(|((a, b), (negative, [x, y]))| a + b + negative.select(x, y))
            .compile()?;

        assert_eq!(graph.dispatch_count(), 1);
        graph.run()?;
        assert_eq!(output.readback()?, [13, 25, 21]);
        Ok(())
    }

    #[test]
    fn zipped_lookups_keep_their_own_lengths_and_fallbacks() -> Result<()> {
        let gpu = Gpu::new()?;
        let positions = gpu.upload(&[0u32, 2, 1])?;
        let left_table = gpu.upload(&[10u32, 20])?;
        let right_table = gpu.upload(&[3u32, 4, 5, 6])?;
        let left = positions
            .iter()
            .with_buffer(&left_table)
            .map(|(i, table)| table.get(i).unwrap_or(100u32));
        let right = positions
            .iter()
            .with_buffer(&right_table)
            .map(|(i, table)| table.get(i + 1).unwrap_or(200u32));
        let (graph, output) = left.zip(&right).map(|(x, y)| x + y).compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        graph.run()?;
        assert_eq!(output.readback()?, [14, 106, 25]);
        Ok(())
    }

    #[test]
    fn chained_zip_enumerate_and_lookup_feed_a_scan() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = gpu.upload(&[1u32, 2, 3])?;
        let b = gpu.upload(&[2u32, 3, 4])?;
        let offsets = gpu.upload(&[10u32, 20])?;
        let (graph, output) = a
            .iter()
            .zip(&b.iter())
            .zip(&a.iter())
            .enumerate()
            .with_buffer(&offsets)
            .map(|((i, ((x, y), z)), table)| x + y + z + table.get(i).unwrap_or(0u32))
            .inclusive_prefix_scan(Sum)
            .map(|x| x * 2)
            .compile()?;
        assert_eq!(graph.dispatch_count(), 2);
        graph.run()?;
        assert_eq!(output.readback()?, [28, 82, 102]);
        Ok(())
    }

    #[test]
    fn stream_binding_validation() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = gpu.upload(&[1u32, 2])?;
        let short = gpu.upload(&[1u32])?;
        let empty = gpu.allocate::<u32>(0)?;
        let foreign = Gpu::new()?.upload(&[1u32, 2])?;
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
        let (graph, output) = empty
            .iter()
            .zip(&empty.iter())
            .map(|(x, y)| x + y)
            .compile()?;
        assert_eq!(graph.dispatch_count(), 0);
        graph.run()?;
        assert!(output.readback()?.is_empty());
        Ok(())
    }

    #[test]
    fn branches_share_one_scan_per_compilation() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;
        let branches = {
            let sums = input.iter().inclusive_prefix_scan(Sum);
            (sums.map(|x| x * 2), sums.map(|x| x + 1))
        };
        let (first, (double, next)) = branches.compile()?;
        let (second, (other_double, other_next)) = branches.compile()?;

        // each graph needs its own scan, followed by two independent maps
        assert_eq!(first.dispatch_count(), 3);
        assert_eq!(second.dispatch_count(), 3);
        first.run()?;
        assert_eq!(double.readback()?, [2, 6, 12]);
        assert_eq!(next.readback()?, [2, 4, 7]);

        input.write(&[4, 5, 6])?;
        second.run()?;
        assert_eq!(other_double.readback()?, [8, 18, 30]);
        assert_eq!(other_next.readback()?, [5, 10, 16]);
        assert_eq!(double.readback()?, [2, 6, 12]);

        input.write(&[3, 2, 1])?;
        first.run()?;
        assert_eq!(double.readback()?, [6, 10, 12]);
        assert_eq!(next.readback()?, [4, 6, 7]);
        Ok(())
    }

    #[test]
    fn nested_branches_share_producers_across_output_types() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1i32, 1, -1, -1])?;
        let depths = input.iter().exclusive_prefix_scan(Sum);
        let parents = depths.find_previous(Min, |a, b| a.lt(b));
        let (graph, (levels, indices, flags)) = (
            depths.map(|x| x + 1),
            parents.map(|x| x.eq(u32::MAX).select(0u32, x)),
            parents.map(|x| x.ne(u32::MAX).select(1u32, 0u32)),
        )
            .compile()?;

        // one scan, one search, three output maps
        assert_eq!(graph.dispatch_count(), 5);
        graph.run()?;
        assert_eq!(levels.readback()?, [1i32, 2, 3, 2]);
        assert_eq!(indices.readback()?, [0u32, 0, 1, 0]);
        assert_eq!(flags.readback()?, [0u32, 1, 1, 1]);
        Ok(())
    }

    #[test]
    fn separate_scans_are_not_aliased() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[2u32, 3, 4])?;
        let sums = input.iter().inclusive_prefix_scan(Sum);
        let products = input.iter().inclusive_prefix_scan(Product);
        let (graph, (a, b)) = (sums.map(|x| x + 1), products.map(|x| x + 1)).compile()?;
        assert_eq!(graph.dispatch_count(), 4);
        graph.run()?;
        assert_eq!(a.readback()?, [3, 6, 10]);
        assert_eq!(b.readback()?, [3, 7, 25]);
        Ok(())
    }

    #[test]
    fn tuple_compilation_rejects_mixed_devices() -> Result<()> {
        let a = Gpu::new()?.upload(&[1u32])?;
        let b = Gpu::new()?.upload(&[2u32])?;
        let error = (a.iter(), b.iter()).compile().unwrap_err();
        assert!(error.to_string().contains("same GPU device"));
        Ok(())
    }

    #[test]
    fn fused_maps_and_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;

        let (g, o) = input.iter().map(|x| x * 2).map(|x| x + 1).compile()?;

        assert_eq!(g.dispatch_count(), 1);
        g.run()?;
        assert_eq!(o.readback()?, [3, 5, 7]);

        input.write(&[4, 5, 6])?;

        // replay the graph with the updated input
        g.run()?;
        assert_eq!(o.readback()?, [9, 11, 13]);

        Ok(())
    }

    #[test]
    fn fused_prefix_scan_and_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;

        let (graph, output) = input
            .iter()
            .map(|x| x * 2)
            .inclusive_prefix_scan(Sum)
            .map(|x| x + 1)
            .compile()?;

        assert_eq!(graph.dispatch_count(), 2);

        graph.run()?;
        assert_eq!(output.readback()?, [3, 7, 13]);

        input.write(&[4, 5, 6])?;

        graph.run()?;
        assert_eq!(output.readback()?, [9, 19, 31]);

        Ok(())
    }

    #[test]
    fn exclusive_scan_fuses_maps_and_replays() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;
        let (graph, output) = input
            .iter()
            .map(|x| x * 2)
            .exclusive_prefix_scan(Sum)
            .map(|prefix| prefix + 1)
            .compile()?;

        assert_eq!(graph.dispatch_count(), 2);
        graph.run()?;
        assert_eq!(output.readback()?, [1, 3, 7]);

        input.write(&[4, 5, 6])?;
        graph.run()?;
        assert_eq!(output.readback()?, [1, 9, 19]);
        Ok(())
    }

    #[test]
    fn exclusive_scan_starts_with_product_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[2u32, 3, 5, 7])?;
        let (graph, output) = input.iter().exclusive_prefix_scan(Product).compile()?;

        graph.run()?;
        assert_eq!(output.readback()?, [1, 2, 6, 30]);
        Ok(())
    }

    #[test]
    fn find_previous_uses_nearest_strict_match_on_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[3i32, -1, 2, 2, 4])?;
        let (graph, indices) = input
            .iter()
            .find_previous(Min, |prev, curr| prev.lt(curr))
            .compile()?;

        graph.run()?;
        assert_eq!(indices.readback()?, [u32::MAX, u32::MAX, 1, 1, 3]);

        input.write(&[5, 4, 3, 2, 1])?;
        graph.run()?;
        assert_eq!(indices.readback()?, [u32::MAX; 5]);
        Ok(())
    }

    #[test]
    fn find_previous_on_exclusive_depths() -> Result<()> {
        let gpu = Gpu::new()?;
        let deltas = gpu.upload(&[1i32, 1, -1, 1, 1, -1, -1, -1])?;
        let (graph, parents) = deltas
            .iter()
            .exclusive_prefix_scan(Sum)
            .find_previous(Min, |prev, curr| prev.lt(curr))
            .compile()?;

        graph.run()?;
        assert_eq!(parents.readback()?, [u32::MAX, 0, 1, 0, 3, 4, 3, 0]);
        Ok(())
    }

    #[test]
    fn find_previous_across_blocks_excludes_the_current_flag() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut values = [1u32; 35];
        values[1] = 2;
        values[33] = 2;
        let input = gpu.upload(&values)?;
        let (graph, indices) = input
            .iter()
            .map(|x| x & 2)
            .find_previous(BitOr, |flags, _| flags.ne(0))
            .map(|index| index.eq(u32::MAX).select(0u32, index))
            .compile()?;

        graph.run()?;
        let mut expected = [1u32; 35];
        expected[..2].fill(0);
        expected[34] = 33;
        assert_eq!(indices.readback()?, expected);
        Ok(())
    }

    #[test]
    fn empty_find_previous_has_no_dispatches() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.allocate::<i32>(0)?;
        let (graph, indices) = input
            .iter()
            .find_previous(Min, |prev, curr| prev.lt(curr))
            .compile()?;

        assert_eq!(graph.dispatch_count(), 0);
        graph.run()?;
        assert!(indices.readback()?.is_empty());
        Ok(())
    }

    #[test]
    fn reduction_fuses_input_map_and_replays() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;
        let (graph, output) = input
            .iter()
            .map(|x| x * x)
            .reduce(Sum)
            .map(|total| total + 1)
            .compile()?;

        // one reduction dispatch and one map over the single result
        assert_eq!(graph.dispatch_count(), 2);
        assert_eq!(output.len(), 1);
        graph.run()?;
        assert_eq!(output.readback()?, [15]);

        input.write(&[4, 5, 6])?;
        graph.run()?;
        assert_eq!(output.readback()?, [78]);
        Ok(())
    }

    #[test]
    fn reduce_mapped_prefixes() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;
        let (graph, output) = input
            .iter()
            .inclusive_prefix_scan(Sum)
            .map(|prefix| prefix * prefix)
            .reduce(Sum)
            .compile()?;

        graph.run()?;
        assert_eq!(output.readback()?, [46]); // 1² + 3² + 6²
        Ok(())
    }

    #[test]
    fn empty_stream_reduces_to_product_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.allocate::<u32>(0)?;
        let (graph, output) = input.iter().reduce(Product).compile()?;

        graph.run()?;
        assert_eq!(output.readback()?, [1]);
        Ok(())
    }

    #[test]
    fn reduction_includes_partial_final_block() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut values = vec![1u32; 65_537];
        values[65_536] = 7;
        let input = gpu.upload(&values)?;
        let (graph, output) = input.iter().reduce(Sum).compile()?;

        graph.run()?;
        assert_eq!(output.readback()?, [65_543]);
        Ok(())
    }
}
