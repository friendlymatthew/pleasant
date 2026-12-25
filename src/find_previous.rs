use anyhow::Result;

use crate::{
    CompiledPipeline, Expr, Gpu, InputShape, Monoid, Pipeline, StorageType,
    compiled::CompiledOperation,
    ir::{Graph, NodeId},
    monoid::SymbolicMonoid,
    reduction::ReduceConfig,
    wgsl,
};

// five bits of the index per level cover all u32 indices in seven read bindings
pub(crate) const WIDTH: u32 = 32;
pub(crate) const LEVELS: usize = u32::BITS.div_ceil(WIDTH.ilog2()) as usize;

/// a search over the mapped values of a pipeline
pub struct FindPrevious<I: InputShape, O: StorageType> {
    pipeline: Pipeline<I, O>,
    monoid: SymbolicMonoid<O>,
    predicate: SymbolicPredicate,
}

struct SymbolicPredicate {
    graph: Graph,
    root: NodeId,
}

impl SymbolicPredicate {
    fn new<T: StorageType>(
        predicate: impl for<'a> FnOnce(Expr<'a, T>, Expr<'a, T>) -> Expr<'a, bool>,
    ) -> Self {
        let graph = Graph::new();
        let previous = graph.input::<T>(0);
        let current = graph.input::<T>(1);

        let root = predicate(previous, current).id();

        Self { graph, root }
    }

    fn wgsl(&self) -> String {
        wgsl::emit_function(&self.graph, self.root, "predicate")
    }
}

impl<I: InputShape, O: StorageType> Pipeline<I, O> {
    /// returns the nearest matching index strictly before each position, or `u32::MAX`
    ///
    /// the search kernel uses eight storage bindings for values, summaries and indices
    ///
    /// the predicate receives a previous value or block summary and the current value
    /// for every nonempty pair of blocks with summaries `a` and `b`, it must satisfy
    /// `p(combine(a, b), x) == (p(a, x) || p(b, x))`
    ///
    /// for example, a minimum below the current value proves a smaller value exists
    /// equality with the minimum cannot tell whether a block contains the current value
    ///
    /// the library does not check this law and incompatible predicates can give wrong indices
    ///
    /// ```
    /// use pleasant::{Gpu, Min, Pipeline};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let depths = gpu.upload(&[0i32, 1, 2, 2, 1])?;
    /// let parents = Pipeline::<i32>::new()
    ///     .find_previous(Min, |previous, current| previous.lt(current))
    ///     .compile(&gpu)?;
    ///
    /// assert_eq!(parents.run(&depths)?.readback()?, [u32::MAX, 0, 1, 1, 0]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::{Min, Pipeline};
    /// let _ = Pipeline::<u32>::new().find_previous(Min, |a, b| a + b);
    /// ```
    pub fn find_previous(
        &self,
        monoid: impl Monoid<O>,
        predicate: impl for<'a> FnOnce(Expr<'a, O>, Expr<'a, O>) -> Expr<'a, bool>,
    ) -> FindPrevious<I, O> {
        FindPrevious {
            pipeline: self.clone(),
            monoid: SymbolicMonoid::new(monoid),
            predicate: SymbolicPredicate::new(predicate),
        }
    }
}

impl<I: InputShape, O: StorageType> FindPrevious<I, O> {
    pub fn predicate_wgsl(&self) -> String {
        self.predicate.wgsl()
    }

    pub fn compile(&self, gpu: &Gpu) -> Result<CompiledPipeline<I, u32>> {
        let pipeline = &self.pipeline;
        let transform = (!pipeline.is_identity())
            .then(|| pipeline.kernel().compile(gpu, "pleasant search transform"))
            .transpose()?;

        let config = ReduceConfig {
            workgroup_size: WIDTH,
            items_per_thread: 1,
        };

        let summarize = wgsl::emit_reduce(&self.monoid, None, config);
        let search = wgsl::emit_find_previous::<O>(&self.predicate_wgsl());

        let operation = CompiledOperation::FindPrevious {
            transform,
            summarize: summarize.compile(gpu, "pleasant search summaries")?,
            search: search.compile(gpu, "pleasant find previous")?,
        };

        Ok(CompiledPipeline::new(gpu, operation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BitOr, Max, Min, Sum};

    #[test]
    fn predicate_takes_previous_before_current() {
        let predicate = SymbolicPredicate::new::<i32>(|previous, current| previous.lt(current));

        insta::assert_snapshot!(predicate.wgsl(), @"
        fn predicate(arg0: i32, arg1: i32) -> bool {
            let v2 = arg0 < arg1;
            return v2;
        }
        ");
    }

    #[test]
    fn predicate_keeps_unused_current_argument() {
        let predicate = SymbolicPredicate::new::<u32>(|flags, _| (flags & 2).ne(0));

        insta::assert_snapshot!(predicate.wgsl(), @"
        fn predicate(arg0: u32, arg1: u32) -> bool {
            let v3 = arg0 & 2u;
            let v5 = v3 != 0u;
            return v5;
        }
        ");
    }

    fn reference<T: Copy>(values: &[T], predicate: impl Fn(T, T) -> bool) -> Vec<u32> {
        values
            .iter()
            .enumerate()
            .map(|(i, &current)| {
                values[..i]
                    .iter()
                    .rposition(|&previous| predicate(previous, current))
                    .map_or(u32::MAX, |j| j as u32)
            })
            .collect()
    }

    #[test]
    fn previous_smaller_across_block_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;
        let search = Pipeline::<i32>::new()
            .find_previous(Min, |a, b| a.lt(b))
            .compile(&gpu)?;

        for n in [0, 1, 31, 32, 33, 1023, 1024, 1025, 4097] {
            let values = (0..n)
                .map(|i| (i * 71 + i * i) % 113 - 56)
                .collect::<Vec<i32>>();
            let input = gpu.upload(&values)?;
            let output = gpu.allocate::<u32>(values.len())?;
            let plan = search.prepare_into(&input, &output)?;

            let expected_dispatches = match n {
                0 => 0,
                1..=32 => 1,
                33..=1024 => 2,
                _ => 3,
            };

            assert_eq!(plan.dispatch_count(), expected_dispatches);
            plan.run()?;
            assert_eq!(output.readback()?, reference(&values, |a, b| a < b));
        }

        Ok(())
    }

    #[test]
    fn json_parents_from_exclusive_depths() -> Result<()> {
        let gpu = Gpu::new()?;
        let deltas = gpu.upload(&[1i32, 1, -1, 1, 1, -1, -1, -1])?;
        let depths = gpu.allocate::<i32>(deltas.len())?;
        let parents = gpu.allocate::<u32>(deltas.len())?;

        let scan = Pipeline::<i32>::new()
            .exclusive_prefix_scan(Sum)
            .compile(&gpu)?
            .prepare_into(&deltas, &depths)?;

        let search = Pipeline::<i32>::new()
            .find_previous(Min, |a, b| a.lt(b))
            .compile(&gpu)?
            .prepare_into(&depths, &parents)?;

        gpu.submit(|encoder| {
            scan.encode(encoder);
            search.encode(encoder);
        })?;

        assert_eq!(parents.readback()?, [u32::MAX, 0, 1, 0, 3, 4, 3, 0]);
        Ok(())
    }

    #[test]
    fn distant_flags_and_reused_plan() -> Result<()> {
        let gpu = Gpu::new()?;
        let search = Pipeline::<u32>::new()
            .find_previous(BitOr, |flags, _| (flags & 2).ne(0))
            .compile(&gpu)?;

        let mut values = vec![1u32; 65_539];
        let input = gpu.upload(&values)?;
        let output = gpu.allocate(values.len())?;
        let plan = search.prepare_into(&input, &output)?;

        plan.run()?;
        assert_eq!(output.readback()?, vec![u32::MAX; values.len()]);

        for i in [0, 1, 31, 32, 1023, 32769] {
            values[i] |= 2;
        }

        input.write(&values)?;
        plan.run()?;

        let mut last = u32::MAX;
        for (i, &index) in output.readback()?.iter().enumerate() {
            assert_eq!(index, last, "at index {i}");
            if values[i] & 2 != 0 {
                last = i as u32;
            }
        }

        Ok(())
    }

    #[test]
    fn mapped_zipped_inputs_search_float_values() -> Result<()> {
        let gpu = Gpu::new()?;
        let search = Pipeline::<u32>::new()
            .zip::<f32>()
            .enumerate()
            .map(|(i, (a, b))| i.eq(a).select(b, -1.0))
            .find_previous(Max, |a, b| a.ge(b))
            .compile(&gpu)?;

        let indices = (0..1100u32).map(|i| i & !1).collect::<Vec<_>>();
        let floats = (0..1100).map(|i| (i % 91) as f32).collect::<Vec<_>>();
        let values = floats
            .iter()
            .enumerate()
            .map(|(i, &x)| if i % 2 == 0 { x } else { -1.0 })
            .collect::<Vec<_>>();
        let a = gpu.upload(&indices)?;
        let b = gpu.upload(&floats)?;

        assert_eq!(search.wgsl().len(), 3);
        assert_eq!(
            search.run((&a, &b))?.readback()?,
            reference(&values, |a, b| a >= b)
        );
        assert!(search.run((&a, &gpu.upload(&[1.0f32])?)).is_err());

        Ok(())
    }

    #[test]
    fn packed_u16_search_across_blocks() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..4101)
            .map(|i| (i % 7) as u16 * 10000)
            .collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        let previous = Pipeline::<u16>::new()
            .find_previous(Min, |a, b| a.lt(b))
            .compile(&gpu)?
            .run(&input)?
            .readback()?;
        for (i, &j) in previous.iter().enumerate() {
            assert_eq!(j, if i % 7 == 0 { u32::MAX } else { i as u32 - 1 });
        }
        Ok(())
    }

    #[test]
    fn packed_u8_search_across_levels() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..65539)
            .map(|i| ((i * 37 + i / 29) % 251) as u8)
            .collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        let search = Pipeline::<u8>::new()
            .find_previous(Min, |a, b| a.lt(b))
            .compile(&gpu)?;
        assert!(search.wgsl().all(|s| !s.contains("atomic")));
        let previous = search.run(&input)?.readback()?;
        let mut stack: Vec<usize> = Vec::new();
        for (i, &x) in values.iter().enumerate() {
            while stack.last().is_some_and(|&j| values[j] >= x) {
                stack.pop();
            }
            assert_eq!(
                previous[i],
                stack.last().map_or(u32::MAX, |&j| j as u32),
                "at {i}"
            );
            stack.push(i);
        }
        Ok(())
    }
}
