use crate::{
    CompiledPipeline, Gpu, InputShape, Monoid, Pipeline, StorageType, compiled::CompiledOperation,
    monoid::SymbolicMonoid, wgsl,
};
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefixScanKind {
    Inclusive,
    Exclusive,
}

pub struct PrefixScan<I: InputShape, O: StorageType> {
    pipeline: Pipeline<I, O>,
    monoid: SymbolicMonoid<O>,
    kind: PrefixScanKind,
}

impl<I: InputShape, O: StorageType> Pipeline<I, O> {
    /// includes the current element in each prefix
    ///
    /// ```
    /// use pleasant::{Gpu, Pipeline, Sum};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let input = gpu.upload(&[1u32, 2, 3, 4])?;
    /// let scan = Pipeline::<u32>::new().inclusive_prefix_scan(Sum).compile(&gpu)?;
    ///
    /// assert_eq!(scan.run(&input)?.readback()?, [1, 3, 6, 10]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn inclusive_prefix_scan(&self, monoid: impl Monoid<O>) -> PrefixScan<I, O> {
        self.prefix_scan(monoid, PrefixScanKind::Inclusive)
    }

    /// combines only the elements preceding each position, starting with the identity
    ///
    /// ```
    /// use pleasant::{Gpu, Pipeline, Sum};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let input = gpu.upload(&[1u32, 2, 3, 4])?;
    /// let scan = Pipeline::<u32>::new()
    ///     .map(|x| x * 2)
    ///     .exclusive_prefix_scan(Sum)
    ///     .compile(&gpu)?;
    ///
    /// assert_eq!(scan.run(&input)?.readback()?, [0, 2, 6, 12]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::{BitXor, Pipeline};
    /// let _ = Pipeline::<f32>::new().exclusive_prefix_scan(BitXor);
    /// ```
    pub fn exclusive_prefix_scan(&self, monoid: impl Monoid<O>) -> PrefixScan<I, O> {
        self.prefix_scan(monoid, PrefixScanKind::Exclusive)
    }

    fn prefix_scan(&self, monoid: impl Monoid<O>, kind: PrefixScanKind) -> PrefixScan<I, O> {
        PrefixScan {
            pipeline: self.clone(),
            monoid: SymbolicMonoid::new(monoid),
            kind,
        }
    }
}

impl<I: InputShape, O: StorageType> PrefixScan<I, O> {
    pub fn identity(&self) -> O {
        self.monoid.identity
    }

    pub fn transform_wgsl(&self) -> String {
        self.pipeline.function_wgsl()
    }

    pub fn combine_wgsl(&self) -> String {
        self.monoid.combine_wgsl()
    }

    pub fn compile(&self, gpu: &Gpu) -> Result<CompiledPipeline<I, O>> {
        let initial =
            wgsl::emit_prefix_scan(&self.monoid, self.kind, Some(self.pipeline.transform()));

        let totals = wgsl::emit_prefix_scan(&self.monoid, PrefixScanKind::Exclusive, None);
        let propagate = wgsl::emit_propagate(&self.monoid);

        let operation = CompiledOperation::PrefixScan {
            initial: initial.compile(gpu, "pleasant local prefix scan")?,
            totals: totals.compile(gpu, "pleasant prefix scan of block totals")?,
            propagate: propagate.compile(gpu, "pleasant prefix offset propagation")?,
        };

        Ok(CompiledPipeline::new(gpu, operation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Product, Sum};

    #[test]
    fn enumerate_tracks_original_positions_across_scan_levels() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.allocate::<i32>(65_537)?;
        let positions = Pipeline::<i32>::new().enumerate().map(|(i, _)| i);

        for (scan, inclusive) in [
            (positions.inclusive_prefix_scan(Sum), true),
            (positions.exclusive_prefix_scan(Sum), false),
        ] {
            let compiled = scan.compile(&gpu)?;
            let mut sources = compiled.wgsl();

            assert!(sources.next().unwrap().contains("transform(input[i], i)"));
            assert!(sources.all(|source| !source.contains("transform")));

            let output = compiled.run(&input)?.readback()?;
            let mut sum = 0u32;

            assert_eq!(output.len(), input.len());

            for (i, value) in output.into_iter().enumerate() {
                let before = sum;
                sum += i as u32;

                assert_eq!(value, if inclusive { sum } else { before }, "index {i}");
            }
        }

        Ok(())
    }

    #[test]
    fn symbolic_scans_reuse_the_map() {
        let map = Pipeline::<u32>::new().map(|x| x + 1);
        let inclusive = map.inclusive_prefix_scan(Sum);
        let exclusive = map.exclusive_prefix_scan(Product);

        assert_eq!(inclusive.transform_wgsl(), map.function_wgsl());
        assert_eq!(exclusive.transform_wgsl(), map.function_wgsl());

        assert_eq!(inclusive.identity(), 0);
        assert_eq!(exclusive.identity(), 1);
        assert!(inclusive.combine_wgsl().contains("arg0 + arg1"));
        assert!(exclusive.combine_wgsl().contains("arg0 * arg1"));
    }

    #[test]
    fn both_kinds_match_cpu_at_block_and_recursion_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;
        let pipeline = Pipeline::<u32>::new().map(|x| x + 1).map(|x| x * 2);
        let inclusive = pipeline.inclusive_prefix_scan(Sum).compile(&gpu)?;
        let exclusive = pipeline.exclusive_prefix_scan(Sum).compile(&gpu)?;

        for (len, passes) in [
            (0, 0),
            (1, 1),
            (255, 1),
            (256, 1),
            (257, 3),
            (513, 3),
            (65_535, 3),
            (65_536, 3),
            (65_537, 5),
        ] {
            let values = (0..len).map(|i| (i % 11) as u32).collect::<Vec<_>>();
            let input = gpu.upload(&values)?;
            let output = gpu.allocate(len)?;

            for (compiled, include) in [(&inclusive, true), (&exclusive, false)] {
                let plan = compiled.prepare_into(&input, &output)?;

                assert_eq!(plan.dispatch_count(), passes, "length {len}");

                plan.run()?;

                let actual = output.readback()?;
                let mut sum = 0;

                assert_eq!(actual.len(), len);

                for (i, &value) in values.iter().enumerate() {
                    let before = sum;
                    sum += (value + 1) * 2;

                    assert_eq!(
                        actual[i],
                        if include { sum } else { before },
                        "index {i}, length {len}, inclusive {include}"
                    );
                }
            }
        }

        Ok(())
    }

    #[test]
    fn type_changing_scan_tracks_nesting_depth() -> Result<()> {
        let gpu = Gpu::new()?;
        let pipeline = Pipeline::<u32>::new()
            .map(|x| (x.eq(123), x.eq(125)))
            .map(|(open, close)| open.select(1i32, close.select(-1i32, 0i32)));
        let compiled = pipeline.inclusive_prefix_scan(Sum).compile(&gpu)?;

        let sources = compiled.wgsl().collect::<Vec<_>>();

        assert_eq!(sources.len(), 3);
        assert!(sources[0].contains("transform(input[i])"));
        assert!(
            sources[1..]
                .iter()
                .all(|source| !source.contains("transform"))
        );

        let values = [123u32, 123, 125, 0, 125].repeat(200);
        let input = gpu.upload(&values)?;
        let output = compiled.run(&input)?;

        assert_eq!(output.readback()?, [1i32, 2, 1, 1, 0].repeat(200));

        Ok(())
    }

    // pack the affine function x -> ax + b (mod 256) into two bytes
    // compose the earlier function first. Reversing operands changes b
    struct Compose;

    impl Monoid<u32> for Compose {
        fn identity(&self) -> u32 {
            1 << 8
        }

        fn combine<'a>(&self, lhs: Expr<'a, u32>, rhs: Expr<'a, u32>) -> Expr<'a, u32> {
            let a = ((rhs >> 8) * (lhs >> 8)) & 255;
            let b = ((rhs >> 8) * (lhs & 255) + (rhs & 255)) & 255;

            (a << 8) | b
        }
    }

    #[test]
    fn noncommutative_prefixes_preserve_order_across_levels() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..66_123u32)
            .map(|i| (((i % 7) * 2 + 1) << 8) | ((i * 31 + i / 17) % 256))
            .collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        let pipeline = Pipeline::<u32>::new();

        let inclusive = pipeline
            .inclusive_prefix_scan(Compose)
            .compile(&gpu)?
            .run(&input)?
            .readback()?;
        let exclusive = pipeline
            .exclusive_prefix_scan(Compose)
            .compile(&gpu)?
            .run(&input)?
            .readback()?;

        let (mut a, mut b) = (1, 0);

        for (i, &value) in values.iter().enumerate() {
            assert_eq!(exclusive[i], a * 256 + b, "exclusive index {i}");

            a = (value / 256 * a) % 256;
            b = (value / 256 * b + value % 256) % 256;

            assert_eq!(inclusive[i], a * 256 + b, "inclusive index {i}");
        }

        Ok(())
    }

    #[test]
    fn prepared_scan_reuses_buffers_and_chains_into_reduction() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&vec![1u32; 600])?;
        let output = gpu.allocate(600)?;
        let result = gpu.allocate(1)?;

        let pipeline = Pipeline::<u32>::new();
        let scan = pipeline
            .exclusive_prefix_scan(Sum)
            .compile(&gpu)?
            .prepare_into(&input, &output)?;
        let sum = pipeline
            .reduce(Sum)
            .compile(&gpu)?
            .prepare_into(&output, &result)?;

        scan.run()?;

        assert_eq!(output.readback()?, (0..600).collect::<Vec<_>>());

        input.write(&vec![2; 600])?;

        gpu.submit(|encoder| {
            scan.encode(encoder);
            sum.encode(encoder);
        })?;

        assert_eq!(result.readback()?, [600 * 599]);

        Ok(())
    }

    #[test]
    fn caller_output_and_nonzero_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut values = vec![1.0f32; 259];
        values[0] = 2.0;
        values[256] = 3.0;

        let input = gpu.upload(&values)?;
        let output = gpu.allocate(values.len())?;
        let compiled = Pipeline::<f32>::new()
            .exclusive_prefix_scan(Product)
            .compile(&gpu)?;

        compiled.run_into(&input, &output)?;

        let actual = output.readback()?;

        assert_eq!(actual[0], 1.0);
        assert!(actual[1..=256].iter().all(|&x| x == 2.0));
        assert_eq!(&actual[257..], &[6.0, 6.0]);

        assert!(compiled.prepare_into(&input, &input).is_err());
        assert!(compiled.prepare_into(&input, &gpu.allocate(1)?).is_err());

        Ok(())
    }

    #[test]
    fn packed_u16_inclusive_scan_wraps_across_blocks() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..4101)
            .map(|i| (i % 7) as u16 * 10000)
            .collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        let mut sum = 0u16;
        let expected = values
            .iter()
            .map(|x| {
                sum = sum.wrapping_add(*x);
                sum
            })
            .collect::<Vec<_>>();
        let p = Pipeline::<u16>::new();
        assert_eq!(
            p.inclusive_prefix_scan(Sum)
                .compile(&gpu)?
                .run(&input)?
                .readback()?,
            expected
        );
        Ok(())
    }

    #[test]
    fn packed_u8_exclusive_scan_wraps_across_levels() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..65539)
            .map(|i| ((i * 37 + i / 29) % 251) as u8)
            .collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        let scan = Pipeline::<u8>::new()
            .exclusive_prefix_scan(Sum)
            .compile(&gpu)?;
        assert!(scan.wgsl().all(|s| !s.contains("atomic")));
        let prefixes = scan.run(&input)?.readback()?;
        let mut sum = 0u8;
        for (i, &x) in values.iter().enumerate() {
            assert_eq!(prefixes[i], sum, "at {i}");
            sum = sum.wrapping_add(x);
        }
        Ok(())
    }
}
