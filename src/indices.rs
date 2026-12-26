use anyhow::Result;

use crate::{
    Buffer, Expression, Gpu,
    execution::Commands,
    graph::{Operation, OutputLength},
    input::{BoundInput, InputBinding},
    monoid::SumU32,
    types::Type,
    wgsl,
};

pub(crate) struct Indices;

impl Operation<u32> for Indices {
    fn name(&self) -> &'static str {
        "filter"
    }

    fn output_length(&self) -> OutputLength {
        OutputLength::Compact
    }

    fn prepare(
        &self,
        gpu: &Gpu,
        inputs: &[BoundInput<'_>],
        output: &Buffer<u32>,
    ) -> Result<Commands> {
        let flags = inputs[0];
        let count = output
            .allocation
            .count
            .as_deref()
            .expect("compaction count");

        // scan one popcount per storage word
        let words = BoundInput {
            raw: flags.raw,
            binding: InputBinding::Element(Type::U32),
            len: flags.len.div_ceil(32),
            count: None,
        };
        let offsets = Buffer::<u32>::zeros(gpu, words.len)?;

        let scan = Expression::<u32>::new()
            .map(|word| word.count_ones())
            .exclusive_prefix_scan(SumU32);

        let Commands::Compute(mut dispatches) = scan.prepare(gpu, &[words], &offsets)? else {
            unreachable!("a nonempty scan always dispatches")
        };

        let inputs = [flags, BoundInput::new(&offsets)];
        let compact = wgsl::emit_indices(flags.binding).compile(gpu, "pleasant indices")?;

        dispatches.push(compact.bind_dispatch(
            gpu,
            flags.len,
            &inputs,
            &[&output.allocation, &count.allocation],
        )?);

        Ok(Commands::Compute(dispatches))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Compile, Dynamic, Fixed, GpuStruct, Length, Stream, monoid};

    #[test]
    fn stable_indices_replay_over_partial_words_and_scan_levels() -> Result<()> {
        let gpu = Gpu::new()?;

        for n in [0usize, 1, 31, 32, 33, 8193, 65537] {
            let flags = Buffer::<bool>::zeros(&gpu, n)?;
            let graph = flags
                .iter()
                .enumerate()
                .filter(|(_, flag)| flag)
                .map(|(i, _)| i)
                .compile()?;

            assert_eq!(flags.capacity(), flags.len());

            for data in [
                vec![true; n],
                (0..n).map(|i| i % 3 == 1).collect(),
                vec![false; n],
                (0..n).map(|i| i % 5 == 0).collect(),
            ] {
                flags.copy_from_slice(&data)?;

                let positions: Buffer<u32, Dynamic> = graph.run()?;
                let expected: Vec<_> = data
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &flag)| flag.then_some(i as u32))
                    .collect();

                assert_eq!(positions.capacity(), n);
                assert_eq!(positions.read_len()?, expected.len());
                assert_eq!(positions.to_vec()?, expected);
            }
        }

        Ok(())
    }

    #[test]
    fn original_positions_reuse_the_compaction_output() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[false, true, false, true])?;

        let positions = input
            .iter()
            .enumerate()
            .filter(|(_, flag)| flag)
            .map(|(i, _)| i);
        let graph = positions.compile()?;

        // one word scan and one scatter, with no predicate or output copy
        assert_eq!(graph.dispatch_count(), 2);
        assert_eq!(graph.run()?.to_vec()?, [1, 3]);

        let indices = Buffer::from_slice(&gpu, &[1u32, 0, 2])?;
        let lookup = indices.iter().gather(&positions, 99);
        let shared = (lookup, positions).compile()?;

        assert_eq!(shared.dispatch_count(), 3);

        let (values, positions) = shared.run()?;

        assert_eq!(values.to_vec()?, [3, 1, 99]);
        assert_eq!(positions.to_vec()?, [1, 3]);

        Ok(())
    }

    #[test]
    fn zipped_array_filter_fuses_maps_and_distinguishes_both_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let left = Buffer::from_slice(&gpu, &[1u32, 4, 2, 7])?;
        let right = Buffer::from_slice(&gpu, &[3u32, 5, 4, 3])?;

        let graph = left
            .iter()
            .map(|x| x * 2)
            .zip(&right.iter())
            .map(|(x, y)| [x, y])
            .enumerate()
            .filter(|(_, [x, y])| x.gt(y))
            .enumerate()
            .map(|(rank, (i, [x, y]))| (rank, i, x - y))
            .map(|(rank, i, delta)| rank * 1000 + i * 100 + delta)
            .compile()?;

        // predicate, word scan, scatter and one fused output shader
        assert_eq!(graph.dispatch_count(), 4);
        assert_eq!(graph.run()?.to_vec()?, [103, 1311]);

        left.copy_from_slice(&[0; 4])?;
        assert!(graph.run()?.to_vec()?.is_empty());

        left.copy_from_slice(&[3; 4])?;
        assert_eq!(graph.run()?.to_vec()?, [3, 1101, 2202, 3303]);

        Ok(())
    }

    #[test]
    fn filtered_lookups_preserve_table_lengths_and_guarded_reads() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2u32, 0, 7, 1])?;
        let table = Buffer::from_slice(&gpu, &[5u32, 8])?;

        let selected = input
            .iter()
            .with_buffer(&table)
            .filter(|(i, t)| t.get(i).unwrap_or(99).gt(5));
        let values = selected.map(|(i, t)| t.get(i).unwrap_or(10) + t.len());
        let graph = values.filter(|x| x.gt(10)).reduce(SumU32).compile()?;

        assert_eq!(graph.run()?.to_vec()?, [24]);

        table.copy_from_slice(&[11, 12])?;
        assert_eq!(graph.run()?.to_vec()?, [51]);

        Ok(())
    }

    #[test]
    fn filtering_validates_zip_even_when_only_the_index_survives() -> Result<()> {
        let gpu = Gpu::new()?;
        let flags = Buffer::from_slice(&gpu, &[true, false])?;
        let other = Buffer::from_slice(&gpu, &[1u32])?;

        let positions = flags
            .iter()
            .zip(&other.iter())
            .enumerate()
            .filter(|(_, (flag, _))| flag)
            .map(|(i, _)| i);

        assert!(
            positions
                .compile()
                .unwrap_err()
                .to_string()
                .contains("equal lengths")
        );

        Ok(())
    }

    fn double<L: Length>(values: Stream<'_, u32, L>) -> Stream<'_, u32, L> {
        values.map(|x| x * 2)
    }

    #[test]
    fn dynamic_branches_share_the_count_and_reduce_to_a_fixed_buffer() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u32>::zeros(&gpu, 33001)?;

        let values = double(input.iter().filter(|x| x.ne(0)));
        let prefix = values.inclusive_prefix_scan(SumU32);
        let previous = values.exclusive_prefix_scan(SumU32);
        let zipped = prefix.zip(&previous).map(|(a, b)| a - b);
        let total = values.reduce(SumU32);
        let graph = (values, prefix, zipped, total).compile()?;

        for len in [33001, 257, 0, 1, 8193] {
            let mut data = vec![0; input.len()];
            data[..len].fill(1);
            input.copy_from_slice(&data)?;

            let (values, prefix, zipped, total) = graph.run()?;
            let total: Buffer<u32, Fixed> = total;

            assert_eq!(total.len(), 1);
            assert_eq!(total.to_vec()?, [2 * len as u32]);
            assert_eq!(values.read_len()?, len);
            assert_eq!(zipped.to_vec()?, vec![2; len]);
            assert_eq!(
                prefix.to_vec()?,
                (1..=len as u32).map(|i| 2 * i).collect::<Vec<_>>()
            );

            let count =
                |b: &Buffer<u32, Dynamic>| b.allocation.count.as_ref().unwrap().raw().clone();

            assert_eq!(count(&values), count(&prefix));
            assert_eq!(count(&values), count(&zipped));
        }

        Ok(())
    }

    #[test]
    fn packed_scans_and_products_ignore_the_inactive_tail_on_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u8>::zeros(&gpu, 9001)?;

        let values = input.iter().filter(|x| x.ne(0));
        let scan = values.inclusive_prefix_scan(monoid::SumU8);
        let product = values.cast::<u32>().reduce(monoid::ProductU32);
        let graph = (scan, product).compile()?;

        for len in [9001, 3, 0, 257, 1] {
            let mut data = vec![0; input.len()];
            data[..len].fill(1);

            if len > 0 {
                data[0] = 2;
            }

            input.copy_from_slice(&data)?;

            let (scan, product) = graph.run()?;
            let expected = (1..=len).map(|i| (i + 1) as u8).collect::<Vec<_>>();

            assert_eq!(scan.to_vec()?, expected);
            assert_eq!(product.to_vec()?, [if len == 0 { 1 } else { 2 }]);
        }

        Ok(())
    }

    #[test]
    fn independent_compactions_cannot_zip_by_capacity_alone() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;

        let left = input.iter().filter(|x| x.lt(3));
        let right = input.iter().filter(|x| x.gt(2));
        let invalid = left.zip(&right).map(|(x, y)| x + y);

        assert!(
            invalid
                .compile()
                .unwrap_err()
                .to_string()
                .contains("shared length")
        );

        let first = left.compile()?;
        let second = left.compile()?;
        let a = first.run()?;

        input.copy_from_slice(&[5; 4])?;

        let b = second.run()?;

        assert_eq!(a.to_vec()?, [1, 2]);
        assert_eq!(b.read_len()?, 0);

        Ok(())
    }

    #[test]
    fn dynamic_indexed_reads_and_followup_graphs_observe_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[7u8, 1, 3, 9, 5])?;
        let indices = Buffer::from_slice(&gpu, &[2u32, 0, 4, u32::MAX])?;

        let selected = input.iter().filter(|x| x.gt(4));
        let read = indices.iter().gather(&selected, 99);
        let graph = (selected, read).compile()?;

        let (values, result) = graph.run()?;
        let lengths = indices
            .iter()
            .with_buffer(&values)
            .map(|(_, table)| table.len())
            .compile()?;
        let nested = values
            .iter()
            .enumerate()
            .map(|(i, x)| i + x.cast::<u32>())
            .compile()?;

        assert_eq!(values.to_vec()?, [7, 9, 5]);
        assert_eq!(result.to_vec()?, [5, 7, 99, 99]);
        assert_eq!(lengths.run()?.to_vec()?, [3; 4]);
        assert_eq!(nested.run()?.to_vec()?, [7, 10, 7]);

        input.copy_from_slice(&[0; 5])?;
        graph.run()?;

        assert_eq!(result.to_vec()?, [99; 4]);
        assert_eq!(lengths.run()?.to_vec()?, [0; 4]);
        assert!(nested.run()?.to_vec()?.is_empty());

        Ok(())
    }

    #[test]
    fn nested_compaction_ignores_stale_words_and_rewrites_zero_counts() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u32>::zeros(&gpu, 8201)?;

        let live = input.iter().filter(|x| x.ne(0));
        let indices = live.enumerate().filter(|(_, x)| x.eq(2)).map(|(i, _)| i);
        let second = live.filter(|x| x.eq(2));
        let previous = live.find_previous(monoid::MaxU32, |a, b| a.gt(b));
        let graph = (indices, second, previous).compile()?;

        for len in [8201, 33, 0, 257] {
            let mut data = vec![0; input.len()];

            for (i, x) in data[..len].iter_mut().enumerate() {
                *x = if i % 39 == 0 { 2 } else { 1 };
            }

            input.copy_from_slice(&data)?;

            let (indices, second, previous) = graph.run()?;
            let expected: Vec<_> = (0..len as u32).step_by(39).collect();

            assert_eq!(indices.to_vec()?, expected);
            assert_eq!(second.to_vec()?, vec![2; expected.len()]);

            let expected: Vec<_> = (0..len as u32)
                .map(|i| if i % 39 == 0 { u32::MAX } else { i - i % 39 })
                .collect();

            assert_eq!(previous.to_vec()?, expected);
        }

        Ok(())
    }

    #[derive(Clone, Copy, Debug, PartialEq, GpuStruct)]
    #[repr(C)]
    struct Entry {
        id: u32,
        depth: i32,
    }

    #[test]
    fn filter_preserves_struct_order_and_supports_zero_capacity() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = Entry { id: 3, depth: -1 };
        let b = Entry { id: 2, depth: 2 };
        let c = Entry { id: 1, depth: -2 };

        let input = Buffer::from_slice(&gpu, &[a, b, c])?;
        let graph = input.iter().filter(|entry| entry.depth.lt(0)).compile()?;

        assert_eq!(graph.run()?.to_vec()?, [a, c]);

        let empty = Buffer::<Entry>::zeros(&gpu, 0)?;
        let output = empty
            .iter()
            .filter(|entry| entry.depth.lt(0))
            .compile()?
            .run()?;

        assert_eq!(output.read_len()?, 0);
        assert!(output.to_vec()?.is_empty());

        let indices = Buffer::from_slice(&gpu, &[0u32, 1])?;
        let graph = indices.iter().gather(&output.iter(), b).compile()?;

        assert_eq!(graph.run()?.to_vec()?, [b, b]);

        Ok(())
    }
}
