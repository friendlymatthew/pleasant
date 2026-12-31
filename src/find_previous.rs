use anyhow::Result;

use crate::{
    Buffer, Expr, Expression, Gpu, Monoid, StorageType,
    compiled::Kernel,
    execution::Commands,
    graph::Operation,
    input::{BoundInput, InputBinding},
    ir::{Graph, NodeId},
    monoid::SymbolicMonoid,
    reduction::ReduceConfig,
    wgsl,
};

// five bits of the index per level cover all u32 indices in seven read bindings
pub(crate) const WIDTH: u32 = 32;
pub(crate) const LEVELS: usize = u32::BITS.div_ceil(WIDTH.ilog2()) as usize;

pub(crate) struct FindPrevious<O: StorageType> {
    expression: Expression<O>,
    monoid: SymbolicMonoid<O>,
    predicate: SymbolicPredicate,
    guard: Option<SymbolicPredicate>,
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

impl<O: StorageType> Expression<O> {
    pub fn find_previous(
        &self,
        monoid: impl Monoid<Element = O>,
        predicate: impl for<'a> FnOnce(Expr<'a, O>, Expr<'a, O>) -> Expr<'a, bool>,
    ) -> FindPrevious<O> {
        FindPrevious {
            expression: self.clone(),
            monoid: SymbolicMonoid::new(monoid),
            predicate: SymbolicPredicate::new(predicate),
            guard: None,
        }
    }
}

impl<O: StorageType> FindPrevious<O> {
    pub(crate) fn when(
        mut self,
        guard: impl for<'a> FnOnce(Expr<'a, O>) -> Expr<'a, bool>,
    ) -> Self {
        let graph = Graph::new();
        let current = graph.input::<O>(0);
        let root = guard(current).id();

        self.guard = Some(SymbolicPredicate { graph, root });
        self
    }

    pub fn predicate_wgsl(&self) -> String {
        self.predicate.wgsl()
    }

    fn kernels(&self, inputs: Vec<InputBinding>) -> (Option<Kernel>, Kernel, Kernel) {
        let dynamic = inputs[0].dynamic();
        let transform = (inputs.len() != 1 || !self.expression.is_identity())
            .then(|| self.expression.kernel(inputs));
        let config = ReduceConfig {
            workgroup_size: WIDTH,
            items_per_thread: 1,
        };
        let summarize = wgsl::emit_reduce(&self.monoid, None, config, Default::default());
        let guard = self
            .guard
            .as_ref()
            .map(|g| wgsl::emit_function(&g.graph, g.root, "should_search"));
        let search =
            wgsl::emit_find_previous::<O>(&self.predicate_wgsl(), guard.as_deref(), dynamic);
        (transform, summarize, search)
    }
}

impl<T: StorageType> Operation<u32> for FindPrevious<T> {
    fn name(&self) -> &'static str {
        if self.guard.is_some() {
            "find_previous_if"
        } else {
            "find_previous"
        }
    }

    fn prepare(
        &self,
        gpu: &Gpu,
        input: &[BoundInput<'_>],
        output: &Buffer<u32>,
    ) -> Result<Commands> {
        let (transform, summarize, search) = self.kernels(BoundInput::signature(input));
        let summarize = summarize.compile(gpu, "pleasant search summaries")?;
        let search = search.compile(gpu, "pleasant find previous")?;
        let mut dispatches = Vec::new();
        let len = input[0].len;
        let mapped;
        let values = if let Some(transform) = transform {
            let transform = transform.compile(gpu, "pleasant search transform")?;
            mapped = Buffer::<T>::zeros(gpu, len)?;
            dispatches.push(transform.prepare_dispatch(gpu, input, &mapped)?);
            BoundInput::new(&mapped)
        } else {
            // summaries only queried for complete blocks preceding a valid position
            BoundInput {
                binding: InputBinding::Element(T::TYPE),
                count: None,
                ..input[0]
            }
        };

        // the top level fits in one block and never needs a summary of its own
        let mut levels = Vec::new();
        let mut count = summarize.summary_count(len);

        while count > 1 {
            levels.push(Buffer::<T>::zeros(gpu, count)?);
            count = summarize.summary_count(count);
        }

        // the shader has a fixed layout, so unused levels reuse the first read binding
        let mut bindings = [values; LEVELS];
        for (level, summaries) in levels.iter().enumerate() {
            dispatches.push(summarize.prepare_dispatch(gpu, &[bindings[level]], summaries)?);
            bindings[level + 1] = BoundInput::new(summaries);
        }

        bindings[0].count = input[0].count;
        bindings[0].binding = InputBinding::element(T::TYPE, input[0].count.is_some());

        dispatches.push(search.prepare_dispatch(gpu, &bindings, output)?);

        Ok(Commands::Compute(dispatches))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monoid;
    use crate::types::Type;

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

        for n in [0, 1, 31, 32, 33, 1023, 1024, 1025, 4097] {
            let values = (0..n)
                .map(|i| (i * 71 + i * i) % 113 - 56)
                .collect::<Vec<i32>>();
            let input = Buffer::from_slice(&gpu, &values)?;
            let output = Buffer::<u32>::zeros(&gpu, values.len())?;
            let plan = input
                .iter()
                .find_previous(monoid::MinI32, |a, b| a.lt(b))
                .compile_into(&output)?;

            let expected_dispatches = match n {
                0 => 0,
                1..=32 => 1,
                33..=1024 => 2,
                _ => 3,
            };

            assert_eq!(plan.dispatch_count(), expected_dispatches);
            plan.run()?;
            assert_eq!(output.to_vec()?, reference(&values, |a, b| a < b));
        }

        Ok(())
    }

    #[test]
    fn skipped_queries_still_match_across_summary_levels() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut flags = vec![0u32; 4099];
        flags[31] = 2;
        flags[2048] = 1;
        flags[4098] = 1;

        let input = Buffer::from_slice(&gpu, &flags)?;
        let search = input
            .iter()
            .find_previous_if(
                monoid::BitOrU32,
                |current| (current & 1).ne(0),
                |previous, _| (previous & 2).ne(0),
            )
            .compile()?;
        let unguarded = input
            .iter()
            .find_previous(monoid::BitOrU32, |previous, _| (previous & 2).ne(0))
            .compile()?;

        assert_eq!(search.dispatch_count(), unguarded.dispatch_count());

        let mut expected = vec![u32::MAX; flags.len()];
        expected[2048] = 31;
        expected[4098] = 31;
        assert_eq!(search.run()?.to_vec()?, expected);

        // replay with every query disabled, including positions that matched before
        flags.fill(2);
        input.copy_from_slice(&flags)?;

        assert_eq!(search.run()?.to_vec()?, vec![u32::MAX; flags.len()]);

        Ok(())
    }

    #[test]
    fn guarded_search_uses_transformed_values_and_live_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u8>::zeros(&gpu, 7)?;
        let graph = input
            .iter()
            .filter(|x| x.ne(0))
            .map(|x| x + 1)
            .find_previous_if(monoid::MinU8, |x| x.ge(4), |a, b| a.lt(b))
            .compile()?;

        for values in [
            [0, 2, 3, 0, 1, 2, 4],
            [0; 7],
            [5, 4, 3, 6, 7, 8, 9],
            [3, 1, 2, 3, 0, 0, 0],
        ] {
            input.copy_from_slice(&values)?;

            let live: Vec<_> = values
                .into_iter()
                .filter(|&x| x != 0)
                .map(|x| x + 1)
                .collect();
            let expected = reference(&live, |a, b| b >= 4 && a < b);

            assert_eq!(graph.run()?.to_vec()?, expected);
        }

        Ok(())
    }

    #[test]
    fn json_parents_from_exclusive_depths() -> Result<()> {
        let gpu = Gpu::new()?;
        let deltas = Buffer::from_slice(&gpu, &[1i32, 1, -1, 1, 1, -1, -1, -1])?;
        let depths = Buffer::<i32>::zeros(&gpu, deltas.len())?;
        let parents = Buffer::<u32>::zeros(&gpu, deltas.len())?;

        let scan = deltas
            .iter()
            .exclusive_prefix_scan(monoid::SumI32)
            .compile_into(&depths)?;
        let search = depths
            .iter()
            .find_previous(monoid::MinI32, |a, b| a.lt(b))
            .compile_into(&parents)?;

        gpu.submit(|encoder| {
            scan.encode(encoder);
            search.encode(encoder);
        })?;

        assert_eq!(parents.to_vec()?, [u32::MAX, 0, 1, 0, 3, 4, 3, 0]);
        Ok(())
    }

    #[test]
    fn distant_flags_and_reused_plan() -> Result<()> {
        let gpu = Gpu::new()?;

        let mut values = vec![1u32; 65_539];
        let input = Buffer::from_slice(&gpu, &values)?;
        let output = Buffer::zeros(&gpu, values.len())?;
        let plan = input
            .iter()
            .find_previous(monoid::BitOrU32, |flags, _| (flags & 2).ne(0))
            .compile_into(&output)?;

        plan.run()?;
        assert_eq!(output.to_vec()?, vec![u32::MAX; values.len()]);

        for i in [0, 1, 31, 32, 1023, 32769] {
            values[i] |= 2;
        }

        input.copy_from_slice(&values)?;
        plan.run()?;

        let mut last = u32::MAX;
        for (i, &index) in output.to_vec()?.iter().enumerate() {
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
        let search = Expression::<u32>::new()
            .zip::<f32>(1)
            .enumerate()
            .map(|(i, (a, b))| i.eq(a).select(b, -1.0))
            .find_previous(monoid::MaxF32, |a, b| a.ge(b));

        let indices = (0..1100u32).map(|i| i & !1).collect::<Vec<_>>();
        let floats = (0..1100).map(|i| (i % 91) as f32).collect::<Vec<_>>();
        let values = floats
            .iter()
            .enumerate()
            .map(|(i, &x)| if i % 2 == 0 { x } else { -1.0 })
            .collect::<Vec<_>>();
        let a = Buffer::from_slice(&gpu, &indices)?;
        let b = Buffer::from_slice(&gpu, &floats)?;

        assert!(
            search
                .kernels(vec![
                    InputBinding::Element(Type::U32),
                    InputBinding::Element(Type::F32)
                ])
                .0
                .is_some()
        );
        assert_eq!(
            a.iter()
                .zip(&b.iter())
                .enumerate()
                .map(|(i, (a, b))| i.eq(a).select(b, -1.0))
                .find_previous(monoid::MaxF32, |a, b| a.ge(b))
                .run()?
                .to_vec()?,
            reference(&values, |a, b| a >= b)
        );
        assert!(
            a.iter()
                .zip(&Buffer::from_slice(&gpu, &[1.0f32])?.iter())
                .map(|(_, x)| x)
                .find_previous(monoid::MaxF32, |a, b| a.ge(b))
                .compile()
                .is_err()
        );

        Ok(())
    }

    #[test]
    fn packed_u16_search_across_blocks() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..4101)
            .map(|i| (i % 7) as u16 * 10000)
            .collect::<Vec<_>>();
        let input = Buffer::from_slice(&gpu, &values)?;
        let previous = input
            .iter()
            .find_previous(monoid::MinU16, |a, b| a.lt(b))
            .run()?
            .to_vec()?;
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
        let input = Buffer::from_slice(&gpu, &values)?;
        let search = Expression::<u8>::new().find_previous(monoid::MinU8, |a, b| a.lt(b));
        let (transform, summarize, search) = search.kernels(vec![InputBinding::Element(Type::U8)]);
        assert!(transform.is_none());
        assert!(!summarize.source.contains("atomic"));
        assert!(!search.source.contains("atomic"));
        let previous = input
            .iter()
            .find_previous(monoid::MinU8, |a, b| a.lt(b))
            .run()?
            .to_vec()?;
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

    struct Any;

    impl Monoid for Any {
        type Element = bool;

        fn identity(&self) -> bool {
            false
        }

        fn combine<'a>(&self, a: Expr<'a, bool>, b: Expr<'a, bool>) -> Expr<'a, bool> {
            a | b
        }
    }

    #[test]
    fn packed_boolean_kernels_use_u32_scratch() {
        let flags = Expression::<bool>::new();
        let bindings = || vec![InputBinding::Element(Type::Bool)];
        let [inclusive, totals, _] = flags.inclusive_prefix_scan(Any).kernels(bindings());
        let [exclusive, _, _] = flags.exclusive_prefix_scan(Any).kernels(bindings());
        let reduction = flags.reduce(Any);
        let config = ReduceConfig::default();
        let (_, summaries, _) = flags.find_previous(Any, |flag, _| flag).kernels(bindings());

        for kernel in [
            inclusive,
            exclusive,
            totals,
            reduction.initial_kernel(config, bindings()),
            reduction.partial_kernel(config),
            summaries,
        ] {
            assert!(kernel.source.contains("var<workgroup> scratch: array<u32,"));
        }
    }

    #[test]
    fn packed_search_crosses_summary_words() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut data = vec![false; 4099];

        for i in [1, 32, 1031, 4000] {
            data[i] = true;
        }

        let input = Buffer::from_slice(&gpu, &data)?;
        let graph = input.iter().find_previous(Any, |flag, _| flag).compile()?;
        let result = graph.run()?.to_vec()?;

        let mut previous = u32::MAX;

        for (i, flag) in data.into_iter().enumerate() {
            assert_eq!(result[i], previous, "at {i}");

            if flag {
                previous = i as u32;
            }
        }

        Ok(())
    }
}
