use crate::{
    CompiledPipeline, Gpu, InputShape, Monoid, Pipeline, StorageType,
    compiled::{CompiledOperation, Kernel, checked_element_count},
    monoid::SymbolicMonoid,
    wgsl,
};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

#[derive(Clone, Copy, Debug)]
pub(crate) enum ReducePass {
    Initial,
    Partial,
}

/// a symbolic transformation followed by a reduction of its output values
pub struct Reduction<I: InputShape, O: StorageType> {
    pub(crate) pipeline: Pipeline<I, O>,
    monoid: SymbolicMonoid<O>,
}

impl<I: InputShape, O: StorageType> Pipeline<I, O> {
    /// describes a reduction without compiling or submitting GPU work
    ///
    /// ```
    /// use pleasant::{Pipeline, Sum};
    ///
    /// let reduction = Pipeline::<u32>::new().map(|x| x * 2).reduce(Sum);
    ///
    /// assert_eq!(reduction.identity(), 0);
    /// assert!(reduction.transform_wgsl().contains("arg0 * 2u"));
    /// assert!(reduction.combine_wgsl().contains("arg0 + arg1"));
    /// ```
    ///
    /// the monoid must support the mapped output type
    ///
    /// ```compile_fail
    /// use pleasant::{BitOr, Pipeline};
    ///
    /// let _ = Pipeline::<f32>::new().reduce(BitOr);
    /// ```
    pub fn reduce(&self, monoid: impl Monoid<O>) -> Reduction<I, O> {
        Reduction {
            pipeline: self.clone(),
            monoid: SymbolicMonoid::new(monoid),
        }
    }
}

impl<I: InputShape, O: StorageType> Reduction<I, O> {
    pub fn identity(&self) -> O {
        self.monoid.identity
    }

    pub fn transform_wgsl(&self) -> String {
        self.pipeline.function_wgsl()
    }

    pub fn combine_wgsl(&self) -> String {
        self.monoid.combine_wgsl()
    }

    pub(crate) fn kernel(&self, pass: ReducePass, config: ReduceConfig) -> Kernel {
        let transform = match pass {
            ReducePass::Initial => Some(self.pipeline.transform()),
            ReducePass::Partial => None,
        };

        wgsl::emit_reduce(self, transform, config)
    }

    pub fn compile(&self, gpu: &Gpu) -> Result<CompiledPipeline<I, O>> {
        let config = ReduceConfig::default();

        self.compile_with_configs(gpu, config, config)
    }

    pub(crate) fn compile_with_configs(
        &self,
        gpu: &Gpu,
        initial: ReduceConfig,
        partial: ReduceConfig,
    ) -> Result<CompiledPipeline<I, O>> {
        let initial = self.kernel(ReducePass::Initial, initial);
        let partial = self.kernel(ReducePass::Partial, partial);

        let operation = CompiledOperation::Reduce {
            initial: initial.compile(gpu, "pleasant initial reduction")?,
            partial: partial.compile(gpu, "pleasant partial reduction")?,
            identity: self.identity(),
        };

        Ok(CompiledPipeline::new(gpu, operation))
    }

    pub fn initial_wgsl(&self) -> String {
        self.kernel(ReducePass::Initial, ReduceConfig::default())
            .source
    }

    pub fn partial_wgsl(&self) -> String {
        self.kernel(ReducePass::Partial, ReduceConfig::default())
            .source
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Max, Product, Sum};
    use insta::assert_snapshot;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validated_functions<I: InputShape, O: StorageType>(reduction: &Reduction<I, O>) -> String {
        let source = format!(
            "{}\n{}",
            reduction.transform_wgsl(),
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
        let input = gpu.upload(&values)?;

        let reduction = Pipeline::<u32>::new()
            .enumerate()
            .map(|(i, x)| (i + 1) * x)
            .reduce(Sum);

        assert!(reduction.initial_wgsl().contains("transform(input[i], i)"));
        assert!(!reduction.partial_wgsl().contains("transform"));
        assert!(!reduction.combine_wgsl().contains("index"));

        let result = reduction.compile(&gpu)?.run(&input)?.readback()?;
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
        let reduction = Pipeline::<u32>::new()
            .map(|x| x + 1)
            .map(|x| x * 2)
            .reduce(Sum);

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
        let pipeline = Pipeline::<u32>::new().map(|x| x.eq(0).select(-1.0f32, 1.0f32));
        let transform = pipeline.function_wgsl();

        let product = pipeline.reduce(Product);
        let maximum = pipeline.reduce(Max);
        drop(pipeline);

        assert_eq!(product.transform_wgsl(), transform);
        assert_eq!(maximum.transform_wgsl(), transform);

        assert_eq!(product.identity(), 1.0);
        assert!(validated_functions(&product).contains("arg0 * arg1"));

        assert_eq!(maximum.identity(), f32::NEG_INFINITY);
        assert!(validated_functions(&maximum).contains("max(arg0, arg1)"));
    }

    #[test]
    fn custom_monoid_preserves_operand_order() {
        struct FirstNonzero;

        impl Monoid<u32> for FirstNonzero {
            fn identity(&self) -> u32 {
                0
            }

            fn combine<'a>(&self, lhs: Expr<'a, u32>, rhs: Expr<'a, u32>) -> Expr<'a, u32> {
                lhs.eq(0).select(rhs, lhs)
            }
        }

        let reduction = Pipeline::<u32>::new().reduce(FirstNonzero);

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
        let input = gpu.upload(&values)?;
        let reduction = Pipeline::<u16>::new().reduce(Sum).compile(&gpu)?;
        assert!(reduction.wgsl().all(|s| !s.contains("atomic")));
        let sum = values.into_iter().fold(0u16, u16::wrapping_add);
        assert_eq!(reduction.run(&input)?.readback()?, [sum]);
        Ok(())
    }

    #[test]
    fn packed_u8_reduction_wraps_across_blocks() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..65539)
            .map(|i| ((i * 37 + i / 29) % 251) as u8)
            .collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        let reduction = Pipeline::<u8>::new().reduce(Sum).compile(&gpu)?;
        assert!(reduction.wgsl().all(|s| !s.contains("atomic")));
        let sum = values.into_iter().fold(0u8, u8::wrapping_add);
        assert_eq!(reduction.run(&input)?.readback()?, [sum]);
        Ok(())
    }
}
