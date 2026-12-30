use crate::{
    Buffer, Expression, Gpu, Monoid, StorageType,
    compiled::{Kernel, checked_element_count},
    execution::Commands,
    graph::Operation,
    input::{BoundInput, InputBinding},
    monoid::SymbolicMonoid,
    wgsl,
};
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReduceConfig {
    pub workgroup_size: u32,
    pub items_per_thread: u32,
}

impl ReduceConfig {
    pub(crate) fn elements_per_block(self) -> u32 {
        let Self {
            workgroup_size,
            items_per_thread,
        } = self;

        assert!(
            workgroup_size.is_power_of_two() && workgroup_size >= 2,
            "workgroup size must be a power of two of at least two"
        );

        checked_element_count(workgroup_size, items_per_thread)
    }
}

impl Default for ReduceConfig {
    fn default() -> Self {
        Self {
            workgroup_size: 256,
            items_per_thread: 4,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ReduceStrategy {
    pub striped_reads: bool,
    pub sequential_tree: bool,
}

pub(crate) struct Reduction<O: StorageType> {
    pub(crate) strategy: ReduceStrategy,
    expression: Expression<O>,
    monoid: SymbolicMonoid<O>,
}

impl<O: StorageType> Expression<O> {
    pub fn reduce<M: Monoid<Element = O>>(&self, monoid: M) -> Reduction<O> {
        // Packed outputs partition a workgroup into independent summaries.
        let reorder = M::COMMUTATIVE && O::TYPE.packed_bits().is_none();
        Reduction {
            strategy: ReduceStrategy {
                // Contiguous per-thread loads won the M5 Pro reduction benchmark.
                striped_reads: false,
                sequential_tree: reorder,
            },
            expression: self.clone(),
            monoid: SymbolicMonoid::new(monoid),
        }
    }
}

impl<O: StorageType> Reduction<O> {
    pub fn identity(&self) -> O {
        self.monoid.identity
    }

    #[cfg(test)]
    pub fn transform_wgsl(&self, inputs: Vec<InputBinding>) -> String {
        self.expression.function_wgsl(inputs)
    }

    #[cfg(test)]
    pub fn combine_wgsl(&self) -> String {
        self.monoid.combine_wgsl()
    }

    pub(crate) fn initial_kernel(&self, config: ReduceConfig, inputs: Vec<InputBinding>) -> Kernel {
        wgsl::emit_reduce(
            &self.monoid,
            Some(self.expression.transform(inputs)),
            config,
            self.strategy,
        )
    }

    pub(crate) fn partial_kernel(&self, config: ReduceConfig) -> Kernel {
        wgsl::emit_reduce(&self.monoid, None, config, self.strategy)
    }

    pub(crate) fn prepare_with_configs(
        &self,
        gpu: &Gpu,
        input: &[BoundInput<'_>],
        output: &Buffer<O>,
        initial: ReduceConfig,
        partial: ReduceConfig,
    ) -> Result<Commands> {
        if input[0].len == 0 {
            return Commands::copy_identity(gpu, self.identity(), output);
        }
        let initial = self
            .initial_kernel(initial, BoundInput::signature(input))
            .compile(gpu, "pleasant initial reduction")?;
        let partial = self
            .partial_kernel(partial)
            .compile(gpu, "pleasant partial reduction")?;
        let mut dispatches = Vec::new();
        let mut previous: Option<Buffer<O>> = None;

        loop {
            let binding;
            let (pass, inputs) = match &previous {
                None => (&initial, input),
                Some(buffer) => {
                    binding = [BoundInput::new(buffer)];
                    (&partial, binding.as_slice())
                }
            };

            let summaries = pass.summary_count(inputs[0].len);

            if summaries == 1 {
                dispatches.push(pass.prepare_dispatch(gpu, inputs, output)?);
                return Ok(Commands::Compute(dispatches));
            }

            let next = Buffer::<O>::zeros(gpu, summaries)?;
            dispatches.push(pass.prepare_dispatch(gpu, inputs, &next)?);
            previous = Some(next);
        }
    }

    #[cfg(test)]
    pub fn initial_wgsl(&self, inputs: Vec<InputBinding>) -> String {
        self.initial_kernel(ReduceConfig::default(), inputs).source
    }

    #[cfg(test)]
    pub fn partial_wgsl(&self) -> String {
        self.partial_kernel(ReduceConfig::default()).source
    }
}

impl<O: StorageType> Operation<O> for Reduction<O> {
    fn name(&self) -> &'static str {
        "reduce"
    }

    fn output_length(&self) -> crate::graph::OutputLength {
        crate::graph::OutputLength::Fixed(1)
    }

    fn prepare(&self, gpu: &Gpu, input: &[BoundInput<'_>], output: &Buffer<O>) -> Result<Commands> {
        let config = ReduceConfig::default();
        self.prepare_with_configs(gpu, input, output, config, config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Type;
    use crate::{Expr, monoid};
    use insta::assert_snapshot;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validated_functions<O: StorageType>(reduction: &Reduction<O>) -> String {
        let source = format!(
            "{}\n{}",
            reduction.transform_wgsl(vec![InputBinding::Element(Type::U32)]),
            reduction.combine_wgsl()
        );

        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&source)));

        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&source)));

        source
    }

    #[test]
    fn enumerate_uses_the_element_index_in_the_initial_pass_only() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..4099u32).map(|i| i % 13).collect::<Vec<_>>();
        let input = Buffer::from_slice(&gpu, &values)?;

        let reduction = Expression::<u32>::new()
            .enumerate()
            .map(|(i, x)| (i + 1) * x)
            .reduce(monoid::SumU32);

        assert!(
            reduction
                .initial_wgsl(vec![InputBinding::Element(Type::U32)])
                .contains("transform(input[i], i)")
        );
        assert!(!reduction.partial_wgsl().contains("transform"));
        assert!(!reduction.combine_wgsl().contains("index"));

        let result = input
            .iter()
            .enumerate()
            .map(|(i, x)| (i + 1) * x)
            .reduce(monoid::SumU32)
            .run()?
            .to_vec()?;
        let expected = values
            .iter()
            .enumerate()
            .map(|(i, x)| (i as u32 + 1) * x)
            .sum::<u32>();

        assert_eq!(result, [expected]);

        Ok(())
    }

    #[test]
    fn mapped_sum_keeps_independent_graphs() {
        let reduction = Expression::<u32>::new()
            .map(|x| x + 1)
            .map(|x| x * 2)
            .reduce(monoid::SumU32);

        assert_eq!(reduction.identity(), 0);

        assert_snapshot!(validated_functions(&reduction), @r"
        fn transform(arg0: u32) -> u32 {
            let v2 = arg0 + 1u;
            let v4 = v2 * 2u;
            return v4;
        }

        fn combine(arg0: u32, arg1: u32) -> u32 {
            let v2 = arg0 + arg1;
            return v2;
        }
        ");
    }

    #[test]
    fn reductions_share_the_transform_and_keep_their_own_monoids() {
        let pipeline = Expression::<u32>::new().map(|x| x.eq(0).select(-1.0f32, 1.0f32));
        let transform = pipeline.function_wgsl(vec![InputBinding::Element(Type::U32)]);

        let product = pipeline.reduce(monoid::ProductF32);
        let maximum = pipeline.reduce(monoid::MaxF32);
        drop(pipeline);

        assert_eq!(
            product.transform_wgsl(vec![InputBinding::Element(Type::U32)]),
            transform
        );
        assert_eq!(
            maximum.transform_wgsl(vec![InputBinding::Element(Type::U32)]),
            transform
        );

        assert_eq!(product.identity(), 1.0);
        assert!(validated_functions(&product).contains("arg0 * arg1"));

        assert_eq!(maximum.identity(), f32::NEG_INFINITY);
        assert!(validated_functions(&maximum).contains("max(arg0, arg1)"));
    }

    #[test]
    fn custom_monoid_preserves_operand_order() {
        struct FirstNonzero;

        impl Monoid for FirstNonzero {
            type Element = u32;

            fn identity(&self) -> u32 {
                0
            }

            fn combine<'a>(&self, lhs: Expr<'a, u32>, rhs: Expr<'a, u32>) -> Expr<'a, u32> {
                lhs.eq(0).select(rhs, lhs)
            }
        }

        let reduction = Expression::<u32>::new().reduce(FirstNonzero);

        assert_eq!(reduction.identity(), 0);

        assert_snapshot!(validated_functions(&reduction), @r"
        fn transform(arg0: u32) -> u32 {
            return arg0;
        }

        fn combine(arg0: u32, arg1: u32) -> u32 {
            let v3 = arg0 == 0u;
            let v4 = select(arg0, arg1, v3);
            return v4;
        }
        ");
    }

    #[test]
    fn packed_u16_reduction_wraps_across_blocks() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..4101)
            .map(|i| (i % 7) as u16 * 10000)
            .collect::<Vec<_>>();
        let input = Buffer::from_slice(&gpu, &values)?;
        let reduction = Expression::<u16>::new().reduce(monoid::SumU16);
        assert!(
            !reduction
                .initial_wgsl(vec![InputBinding::Element(Type::U16)])
                .contains("atomic")
        );
        assert!(!reduction.partial_wgsl().contains("atomic"));
        let sum = values.into_iter().fold(0u16, u16::wrapping_add);
        assert_eq!(input.iter().reduce(monoid::SumU16).run()?.to_vec()?, [sum]);
        Ok(())
    }

    #[test]
    fn packed_u8_reduction_wraps_across_blocks() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..65539)
            .map(|i| ((i * 37 + i / 29) % 251) as u8)
            .collect::<Vec<_>>();
        let input = Buffer::from_slice(&gpu, &values)?;
        let reduction = Expression::<u8>::new().reduce(monoid::SumU8);
        assert!(
            !reduction
                .initial_wgsl(vec![InputBinding::Element(Type::U8)])
                .contains("atomic")
        );
        assert!(!reduction.partial_wgsl().contains("atomic"));
        let sum = values.into_iter().fold(0u8, u8::wrapping_add);
        assert_eq!(input.iter().reduce(monoid::SumU8).run()?.to_vec()?, [sum]);
        Ok(())
    }
}
