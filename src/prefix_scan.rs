use crate::{
    Buffer, Expression, Gpu, Monoid, StorageType,
    compiled::{CompiledKernel, Kernel},
    execution::Commands,
    execution::Dispatch,
    graph::Operation,
    input::{BoundInput, InputBinding},
    monoid::SymbolicMonoid,
    wgsl,
};
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefixScanKind {
    Inclusive,
    Exclusive,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum BoolScratch {
    #[cfg(test)]
    Bool,
    U32,
}

pub(crate) struct PrefixScan<O: StorageType> {
    expression: Expression<O>,
    monoid: SymbolicMonoid<O>,
    kind: PrefixScanKind,
    pub(crate) scratch: BoolScratch,
}

impl<O: StorageType> Expression<O> {
    pub fn inclusive_prefix_scan(&self, monoid: impl Monoid<Element = O>) -> PrefixScan<O> {
        self.prefix_scan(monoid, PrefixScanKind::Inclusive)
    }

    pub fn exclusive_prefix_scan(&self, monoid: impl Monoid<Element = O>) -> PrefixScan<O> {
        self.prefix_scan(monoid, PrefixScanKind::Exclusive)
    }

    fn prefix_scan(&self, monoid: impl Monoid<Element = O>, kind: PrefixScanKind) -> PrefixScan<O> {
        PrefixScan {
            expression: self.clone(),
            monoid: SymbolicMonoid::new(monoid),
            kind,
            scratch: BoolScratch::U32,
        }
    }
}

impl<O: StorageType> PrefixScan<O> {
    #[cfg(test)]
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

    pub(crate) fn kernels(&self, inputs: Vec<InputBinding>) -> [Kernel; 3] {
        [
            wgsl::emit_prefix_scan(
                &self.monoid,
                self.kind,
                Some(self.expression.transform(inputs)),
                self.scratch,
            ),
            wgsl::emit_prefix_scan(&self.monoid, PrefixScanKind::Exclusive, None, self.scratch),
            wgsl::emit_propagate(&self.monoid),
        ]
    }
}

impl<O: StorageType> Operation<O> for PrefixScan<O> {
    fn name(&self) -> &'static str {
        match self.kind {
            PrefixScanKind::Inclusive => "inclusive_prefix_scan",
            PrefixScanKind::Exclusive => "exclusive_prefix_scan",
        }
    }

    fn prepare(&self, gpu: &Gpu, input: &[BoundInput<'_>], output: &Buffer<O>) -> Result<Commands> {
        let [initial, totals, propagate] = self.kernels(BoundInput::signature(input));
        let initial = initial.compile(gpu, "pleasant local prefix scan")?;
        let totals = totals.compile(gpu, "pleasant prefix scan of block totals")?;
        let propagate = propagate.compile(gpu, "pleasant prefix offset propagation")?;
        let mut dispatches = Vec::new();
        scan_level(
            gpu,
            input,
            output,
            &initial,
            &totals,
            &propagate,
            &mut dispatches,
        )?;
        Ok(Commands::Compute(dispatches))
    }
}

fn scan_level<O: StorageType>(
    gpu: &Gpu,
    input: &[BoundInput<'_>],
    output: &Buffer<O>,
    local: &CompiledKernel,
    totals: &CompiledKernel,
    propagate: &CompiledKernel,
    dispatches: &mut Vec<Dispatch>,
) -> Result<()> {
    let summaries = local.summary_count(input[0].len);
    let block_totals = Buffer::<O>::zeros(gpu, summaries)?;

    dispatches.push(local.bind_dispatch(
        gpu,
        input[0].len,
        input,
        &[&output.allocation, &block_totals.allocation],
    )?);

    if summaries > 1 {
        let offsets = Buffer::<O>::zeros(gpu, summaries)?;

        // finish every prefix at the coarser level before reading its offsets
        scan_level(
            gpu,
            &[BoundInput::new(&block_totals)],
            &offsets,
            totals,
            totals,
            propagate,
            dispatches,
        )?;

        dispatches.push(propagate.bind_dispatch(
            gpu,
            output.len(),
            &[BoundInput::new(&offsets)],
            &[&output.allocation],
        )?);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Type;
    use crate::{Expr, monoid};

    #[test]
    fn enumerate_tracks_original_positions_across_scan_levels() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<i32>::zeros(&gpu, 65_537)?;
        let positions = Expression::<i32>::new().enumerate().map(|(i, _)| i);

        for (scan, inclusive) in [
            (positions.inclusive_prefix_scan(monoid::SumU32), true),
            (positions.exclusive_prefix_scan(monoid::SumU32), false),
        ] {
            let mut sources = scan
                .kernels(vec![InputBinding::Element(Type::I32)])
                .into_iter()
                .map(|kernel| kernel.source);

            assert!(sources.next().unwrap().contains("transform(input[i], i)"));
            assert!(sources.all(|source| !source.contains("transform")));

            let positions = input.iter().enumerate().map(|(i, _)| i);
            let output = if inclusive {
                positions.inclusive_prefix_scan(monoid::SumU32)
            } else {
                positions.exclusive_prefix_scan(monoid::SumU32)
            }
            .run()?
            .to_vec()?;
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
        let map = Expression::<u32>::new().map(|x| x + 1);
        let inclusive = map.inclusive_prefix_scan(monoid::SumU32);
        let exclusive = map.exclusive_prefix_scan(monoid::ProductU32);

        assert_eq!(
            inclusive.transform_wgsl(vec![InputBinding::Element(Type::U32)]),
            map.function_wgsl(vec![InputBinding::Element(Type::U32)])
        );
        assert_eq!(
            exclusive.transform_wgsl(vec![InputBinding::Element(Type::U32)]),
            map.function_wgsl(vec![InputBinding::Element(Type::U32)])
        );

        assert_eq!(inclusive.identity(), 0);
        assert_eq!(exclusive.identity(), 1);
        assert!(inclusive.combine_wgsl().contains("arg0 + arg1"));
        assert!(exclusive.combine_wgsl().contains("arg0 * arg1"));
    }

    #[test]
    fn both_kinds_match_cpu_at_block_and_recursion_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;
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
            let input = Buffer::from_slice(&gpu, &values)?;
            let output = Buffer::zeros(&gpu, len)?;

            let pipeline = input.iter().map(|x| x + 1).map(|x| x * 2);
            let inclusive = pipeline.inclusive_prefix_scan(monoid::SumU32);
            let exclusive = pipeline.exclusive_prefix_scan(monoid::SumU32);
            for (compiled, include) in [(&inclusive, true), (&exclusive, false)] {
                let plan = compiled.compile_into(&output)?;

                assert_eq!(plan.dispatch_count(), passes, "length {len}");

                plan.run()?;

                let actual = output.to_vec()?;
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
        let pipeline = Expression::<u32>::new()
            .map(|x| (x.eq(123), x.eq(125)))
            .map(|(open, close)| open.select(1i32, close.select(-1i32, 0i32)));
        let sources = pipeline
            .inclusive_prefix_scan(monoid::SumI32)
            .kernels(vec![InputBinding::Element(Type::U32)])
            .map(|kernel| kernel.source);

        assert_eq!(sources.len(), 3);
        assert!(sources[0].contains("transform(input[i])"));
        assert!(
            sources[1..]
                .iter()
                .all(|source| !source.contains("transform"))
        );

        let values = [123u32, 123, 125, 0, 125].repeat(200);
        let input = Buffer::from_slice(&gpu, &values)?;
        let output = input
            .iter()
            .map(|x| (x.eq(123), x.eq(125)))
            .map(|(open, close)| open.select(1i32, close.select(-1i32, 0i32)))
            .inclusive_prefix_scan(monoid::SumI32)
            .run()?;

        assert_eq!(output.to_vec()?, [1i32, 2, 1, 1, 0].repeat(200));

        Ok(())
    }

    // pack the affine function x -> ax + b (mod 256) into two bytes
    // compose the earlier function first. Reversing operands changes b
    struct Compose;

    impl Monoid for Compose {
        type Element = u32;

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
        let input = Buffer::from_slice(&gpu, &values)?;
        let pipeline = input.iter();

        let inclusive = pipeline.inclusive_prefix_scan(Compose).run()?.to_vec()?;
        let exclusive = pipeline.exclusive_prefix_scan(Compose).run()?.to_vec()?;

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
        let input = Buffer::from_slice(&gpu, &vec![1u32; 600])?;
        let output = Buffer::zeros(&gpu, 600)?;
        let result = Buffer::zeros(&gpu, 1)?;

        let scan = input
            .iter()
            .exclusive_prefix_scan(monoid::SumU32)
            .compile_into(&output)?;
        let sum = output.iter().reduce(monoid::SumU32).compile_into(&result)?;

        scan.run()?;

        assert_eq!(output.to_vec()?, (0..600).collect::<Vec<_>>());

        input.copy_from_slice(&vec![2; 600])?;

        gpu.submit(|encoder| {
            scan.encode(encoder);
            sum.encode(encoder);
        })?;

        assert_eq!(result.to_vec()?, [600 * 599]);

        Ok(())
    }

    #[test]
    fn caller_output_and_nonzero_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut values = vec![1.0f32; 259];
        values[0] = 2.0;
        values[256] = 3.0;

        let input = Buffer::from_slice(&gpu, &values)?;
        let output = Buffer::zeros(&gpu, values.len())?;
        let compiled = input.iter().exclusive_prefix_scan(monoid::ProductF32);
        compiled.compile_into(&output)?.run()?;

        let actual = output.to_vec()?;

        assert_eq!(actual[0], 1.0);
        assert!(actual[1..=256].iter().all(|&x| x == 2.0));
        assert_eq!(&actual[257..], &[6.0, 6.0]);

        assert!(compiled.compile_into(&input).is_err());
        assert!(compiled.compile_into(&Buffer::zeros(&gpu, 1)?).is_err());

        Ok(())
    }

    #[test]
    fn packed_u16_inclusive_scan_wraps_across_blocks() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..4101)
            .map(|i| (i % 7) as u16 * 10000)
            .collect::<Vec<_>>();
        let input = Buffer::from_slice(&gpu, &values)?;
        let mut sum = 0u16;
        let expected = values
            .iter()
            .map(|x| {
                sum = sum.wrapping_add(*x);
                sum
            })
            .collect::<Vec<_>>();
        let p = input.iter();
        assert_eq!(
            p.inclusive_prefix_scan(monoid::SumU16).run()?.to_vec()?,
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
        let input = Buffer::from_slice(&gpu, &values)?;
        let scan = Expression::<u8>::new().exclusive_prefix_scan(monoid::SumU8);
        assert!(
            scan.kernels(vec![InputBinding::Element(Type::U8)])
                .iter()
                .all(|k| !k.source.contains("atomic"))
        );
        let prefixes = input
            .iter()
            .exclusive_prefix_scan(monoid::SumU8)
            .run()?
            .to_vec()?;
        let mut sum = 0u8;
        for (i, &x) in values.iter().enumerate() {
            assert_eq!(prefixes[i], sum, "at {i}");
            sum = sum.wrapping_add(x);
        }
        Ok(())
    }

    mod string_state {
        use crate::{Buffer, Expr, Gpu, GpuStruct, Monoid};
        use anyhow::Result;

        #[derive(Clone, Copy, Debug, PartialEq, GpuStruct)]
        #[repr(C)]
        struct Transition {
            outside: u32,
            inside: u32,
            escaped: u32,
        }

        const IDENTITY: Transition = Transition {
            outside: 0,
            inside: 1,
            escaped: 2,
        };

        const QUOTE: Transition = Transition {
            outside: 1,
            inside: 0,
            escaped: 1,
        };

        const BACKSLASH: Transition = Transition {
            outside: 0,
            inside: 2,
            escaped: 1,
        };

        const OTHER: Transition = Transition {
            outside: 0,
            inside: 1,
            escaped: 1,
        };

        struct Compose;

        impl Monoid for Compose {
            type Element = Transition;

            fn identity(&self) -> Transition {
                IDENTITY
            }

            fn combine<'a>(
                &self,
                a: Expr<'a, Transition>,
                b: Expr<'a, Transition>,
            ) -> Expr<'a, Transition> {
                let apply = |state: Expr<'a, u32>| {
                    state
                        .eq(0)
                        .select(b.outside, state.eq(1).select(b.inside, b.escaped))
                };

                Transition::expr(apply(a.outside), apply(a.inside), apply(a.escaped))
            }
        }

        #[test]
        fn string_state_scan_preserves_order_across_blocks() -> Result<()> {
            let gpu = Gpu::new()?;

            let mut bytes = vec![b' '; 254];
            bytes.extend_from_slice(br#""a\"b" "#);

            let input = Buffer::from_slice(&gpu, &bytes)?;

            let graph = input
                .iter()
                .map(|byte| {
                    let other = byte.eq(b'\\').select(BACKSLASH, OTHER);

                    byte.eq(b'"').select(QUOTE, other)
                })
                .exclusive_prefix_scan(Compose)
                .map(|prefix| prefix.outside)
                .compile()?;

            let result = graph.run()?.to_vec()?;

            assert_eq!(&result[254..], &[0, 1, 1, 2, 1, 1, 0]);

            Ok(())
        }
    }

    struct Parity;

    impl Monoid for Parity {
        type Element = bool;

        fn identity(&self) -> bool {
            false
        }

        fn combine<'a>(&self, a: Expr<'a, bool>, b: Expr<'a, bool>) -> Expr<'a, bool> {
            a ^ b
        }
    }

    #[test]
    fn packed_scans_and_reduction_preserve_parity_across_levels() -> Result<()> {
        use crate::Compile;

        let gpu = Gpu::new()?;
        let data: Vec<_> = (0..65539).map(|i| i % 7 == 0 || i % 23 == 1).collect();
        let input = Buffer::from_slice(&gpu, &data)?;

        let graph = (
            input.iter().inclusive_prefix_scan(Parity),
            input.iter().exclusive_prefix_scan(Parity),
            input.iter().reduce(Parity),
        )
            .compile()?;

        let (inclusive, exclusive, total) = graph.run()?;
        let inclusive = inclusive.to_vec()?;
        let exclusive = exclusive.to_vec()?;

        let mut parity = false;

        for (i, flag) in data.into_iter().enumerate() {
            assert_eq!(exclusive[i], parity, "exclusive at {i}");

            parity ^= flag;

            assert_eq!(inclusive[i], parity, "inclusive at {i}");
        }

        assert_eq!(total.to_vec()?, [parity]);

        Ok(())
    }

    #[test]
    #[ignore = "issue #1: compare both shaders with --ignored --nocapture"]
    fn diagnose_parity_scratch() -> Result<()> {
        use crate::Compile;
        use PrefixScanKind::{Exclusive, Inclusive};

        let gpu = Gpu::new()?;
        let original: Vec<_> = (0..65539).map(|i| i % 7 == 0 || i % 23 == 1).collect();
        let mut failed = false;
        for data in [&original[..], &original[..256], &original[..128]] {
            let input = Buffer::from_slice(&gpu, data)?;
            for scratch in [BoolScratch::Bool, BoolScratch::U32] {
                eprintln!("n={} scratch={scratch:?}", data.len());
                let stream = input.iter();
                let graph = (
                    stream.scan_with_scratch(Parity, Inclusive, scratch),
                    stream.scan_with_scratch(Parity, Exclusive, scratch),
                    stream.reduce(Parity),
                )
                    .compile()?;
                let (inc, exc, total) = graph.run()?;
                let inc = inc.to_vec()?;
                let exc = exc.to_vec()?;

                let mut parity = false;
                let mut errors = [0; 2];
                let mut first = [None; 2];
                let mut masks = [[0u32; 8]; 2];
                for (i, &bit) in data.iter().enumerate() {
                    let before = parity;
                    parity ^= bit;
                    for (k, wrong) in [exc[i] != before, inc[i] != parity].into_iter().enumerate() {
                        if wrong {
                            errors[k] += 1;
                            first[k].get_or_insert(i);
                            if i < 256 {
                                masks[k][i / 32] |= 1 << (i % 32);
                            }
                        }
                    }
                }
                for (k, name) in ["exclusive", "inclusive"].iter().enumerate() {
                    let words = masks[k]
                        .iter()
                        .take(data.len().div_ceil(32))
                        .map(|m| format!("{m:08x}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    eprintln!(
                        "  {name}: errors={} first={:?} masks={words}",
                        errors[k], first[k]
                    );
                }
                let correct = total.to_vec()? == [parity];
                eprintln!("  reduction correct={correct}");
                failed |= errors != [0, 0] || !correct;
            }
        }
        // Collect both variants' results even when the original scan fails.
        assert!(!failed, "parity mismatch; see diagnostics above");
        Ok(())
    }
}
