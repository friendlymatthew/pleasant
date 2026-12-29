use std::marker::PhantomData;

use crate::{
    Buffer, Expr, StorageType,
    expr::IntoExpr,
    ir::{Graph, Node, NodeId},
    shape::{IntoShape, Shape},
};

/// A read-only view of a buffer for indexed access within a shader.
#[derive(Debug, Clone, Copy)]
pub struct BufferExpr<'a, T: StorageType> {
    graph: &'a Graph,
    length: NodeId,
    marker: PhantomData<T>,
}

impl<'a, T: StorageType> BufferExpr<'a, T> {
    /// The number of elements in the live portion of this lookup buffer.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(self) -> Expr<'a, u32> {
        Expr::from_id(self.graph, self.length)
    }

    /// Read an odd number of elements centered on an index in increasing order.
    /// Each position outside the live buffer uses the supplied padding.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
    ///
    /// let sums = input.iter().enumerate().with_buffer(&input)
    ///     .map(|((i, _), values)| {
    ///         let [left, center, right] = values.window::<3>(i, 0);
    ///         left + center + right
    ///     })
    ///     .compile()?
    ///     .run()?;
    ///
    /// assert_eq!(sums.to_vec()?, [3, 6, 5]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn window<const N: usize>(
        self,
        center: impl IntoExpr<'a, u32>,
        padding: impl IntoExpr<'a, T>,
    ) -> [Expr<'a, T>; N] {
        const {
            assert!(
                N % 2 == 1 && N <= u32::MAX as usize,
                "window width must be odd and fit in u32"
            );
        }

        let center = center.into_expr(self.graph);
        let padding = padding.into_expr(self.graph);

        std::array::from_fn(|i| {
            let offset = i.abs_diff(N / 2) as u32;

            // map underflow and overflow to the invalid index u32::MAX
            let index = match i.cmp(&(N / 2)) {
                std::cmp::Ordering::Less => center.max(offset - 1) - offset,
                std::cmp::Ordering::Equal => center,
                std::cmp::Ordering::Greater => center.min(u32::MAX - offset) + offset,
            };

            self.get(index).unwrap_or(padding)
        })
    }

    /// Look up an element by its unsigned index.
    pub fn get(self, index: impl IntoExpr<'a, u32>) -> OptionExpr<'a, T> {
        OptionExpr {
            buffer: self,
            index: index.into_expr(self.graph).id(),
        }
    }
}

/// The symbolic result of a buffer lookup that may be out of bounds.
#[must_use]
#[derive(Debug, Clone, Copy)]
pub struct OptionExpr<'a, T: StorageType> {
    buffer: BufferExpr<'a, T>,
    index: NodeId,
}

impl<'a, T: StorageType> OptionExpr<'a, T> {
    /// Read the element if in bounds, otherwise use the supplied value.
    pub fn unwrap_or(self, fallback: impl IntoExpr<'a, T>) -> Expr<'a, T> {
        let graph = self.buffer.graph;
        let fallback = fallback.into_expr(graph).id();

        Expr::new(
            graph,
            Node::Load {
                length: self.buffer.length,
                index: self.index,
                fallback: Some(fallback),
            },
        )
    }
}

impl<T: StorageType> Shape for Buffer<T> {
    type Ids = NodeId;
    type View<'a> = BufferExpr<'a, T>;

    fn view<'a>(graph: &'a Graph, length: &NodeId) -> Self::View<'a> {
        BufferExpr {
            graph,
            length: *length,
            marker: PhantomData,
        }
    }
}

impl<T: StorageType> IntoShape for BufferExpr<'_, T> {
    type Shape = Buffer<T>;

    fn into_ids(self, graph: &Graph) -> NodeId {
        self.len().into_expr(graph).id()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expression, Gpu, Stream, monoid};
    use anyhow::Result;

    #[test]
    fn get_defers_the_read_until_unwrap_or() {
        let graph = Graph::new();
        let index = graph.input::<u32>(0);
        let length = graph.input::<u32>(1).id();
        let table = Buffer::<i32>::view(&graph, &length);
        let lookup: OptionExpr<'_, i32> = table.get(index);

        assert_eq!(graph.len(), 2);

        let _unused = lookup.unwrap_or(99);
        let value = lookup.unwrap_or(-1);

        assert_eq!(
            graph.reachable(value.id()),
            [true, true, false, false, true, true]
        );
    }

    #[test]
    #[should_panic(expected = "cannot combine expressions from different graphs")]
    fn rejects_foreign_handles() {
        let a = Expression::<u32>::new().with_buffer::<u32>(1);
        let b = Expression::<u32>::new();

        a.map(|(_, table)| {
            let _ = b.map(|_| table);
            table.len()
        });
    }

    #[test]
    fn centered_windows_pad_both_edges_without_wrapping() -> Result<()> {
        let gpu = Gpu::new()?;
        let indices = Buffer::from_slice(&gpu, &[0u32, 1, 2, 3, u32::MAX])?;
        let values = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;

        let graph = indices
            .iter()
            .with_buffer(&values)
            .map(|(i, table)| {
                let [a, b, c, d, e] = table.window::<5>(i, 9);
                a * 10000 + b * 1000 + c * 100 + d * 10 + e
            })
            .compile()?;

        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(graph.run()?.to_vec()?, [99123, 91239, 12399, 23999, 99999]);

        Ok(())
    }

    #[test]
    fn byte_windows_cross_packed_words() -> Result<()> {
        use crate::Compile;

        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, b"12 34 5")?;

        let graph = input
            .iter()
            .enumerate()
            .with_buffer(&input)
            .map(|((i, _), bytes)| {
                let [previous, byte, next] = bytes.window::<3>(i, b' ');

                (
                    previous.eq(b' ') & byte.ne(b' '),
                    byte.ne(b' ') & next.eq(b' '),
                )
            })
            .unzip()
            .compile()?;

        let (starts, ends) = graph.run()?;

        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(
            starts.to_vec()?,
            [true, false, false, true, false, false, true]
        );
        assert_eq!(
            ends.to_vec()?,
            [false, true, false, false, true, false, true]
        );

        Ok(())
    }

    #[test]
    fn windows_follow_live_length_on_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 0, 2])?;
        let live = input.iter().filter(|x| x.ne(0));
        let indices = Buffer::from_slice(&gpu, &[0u32, 1])?;

        let graph = indices
            .iter()
            .with_stream(&live)
            .map(|(i, table)| {
                let [left, center, right] = table.window::<3>(i, i + 7);
                left * 100 + center * 10 + right
            })
            .compile()?;

        assert_eq!(graph.run()?.to_vec()?, [712, 128]);

        input.copy_from_slice(&[0, 0, 0])?;
        assert_eq!(graph.run()?.to_vec()?, [777, 888]);

        Ok(())
    }

    #[test]
    fn lookup_is_read_only_and_reusable() -> Result<()> {
        let gpu = Gpu::new()?;
        let indices = Buffer::from_slice(&gpu, &[2u32, 0, 2, 3, u32::MAX])?;
        let values = Buffer::from_slice(&gpu, &[11i32, 13, 17])?;
        let output = Buffer::<i32>::zeros(&gpu, 5)?;
        let lookup = indices
            .iter()
            .with_buffer(&values)
            .map(|(i, table)| (table, i))
            .map(|(table, i)| table.get(i).unwrap_or(-1));

        let plan = lookup.compile_into(&output)?;
        assert_eq!(plan.dispatch_count(), 1);
        plan.run()?;

        assert_eq!(output.to_vec()?, [17, 11, 17, -1, -1]);
        assert_eq!(indices.to_vec()?, [2, 0, 2, 3, u32::MAX]);
        assert_eq!(values.to_vec()?, [11, 13, 17]);

        values.copy_from_slice(&[1, 2, 3])?;
        plan.run()?;
        assert_eq!(output.to_vec()?, [3, 1, 3, -1, -1]);
        Ok(())
    }

    #[test]
    fn mixed_bindings_reject_empty_lookups() -> Result<()> {
        let gpu = Gpu::new()?;
        fn pipeline<'a>(
            (indices, a, fallback, b): (
                &'a Buffer<u32>,
                &'a Buffer<u32>,
                &'a Buffer<u32>,
                &'a Buffer<u32>,
            ),
        ) -> Stream<'a, u32> {
            indices
                .iter()
                .with_buffer(a)
                .zip(&fallback.iter())
                .with_buffer(b)
                .enumerate()
                .map(|(i, (((index, a), fallback), b))| {
                    let x = a.get(index).unwrap_or(fallback);
                    let y = b.get(i).unwrap_or(100);
                    x + y + a.len() * 1000
                })
        }

        let indices = Buffer::from_slice(&gpu, &[0u32, 1])?;
        let fallback = Buffer::from_slice(&gpu, &[5u32, 6])?;
        let empty = Buffer::<u32>::zeros(&gpu, 0)?;
        let one = Buffer::from_slice(&gpu, &[9u32])?;
        let long = Buffer::from_slice(&gpu, &[7u32, 8, 9])?;

        for inputs in [
            (&indices, &empty, &fallback, &one),
            (&indices, &one, &fallback, &empty),
            (&empty, &empty, &empty, &one),
        ] {
            let err = pipeline(inputs).run().unwrap_err();
            assert!(err.to_string().contains("lookup buffers must be nonempty"));
        }
        assert_eq!(
            pipeline((&indices, &one, &fallback, &one))
                .run()?
                .to_vec()?,
            [1018, 1106]
        );
        assert_eq!(
            pipeline((&indices, &long, &fallback, &long))
                .run()?
                .to_vec()?,
            [3014, 3016]
        );
        assert!(
            pipeline((&empty, &one, &empty, &long))
                .compile_into(&empty)
                .is_err()
        );
        assert!(pipeline((&empty, &one, &empty, &long)).run()?.is_empty());
        assert!(pipeline((&indices, &one, &one, &long)).run().is_err());
        assert!(
            pipeline((&indices, &fallback, &indices, &long))
                .compile_into(&fallback)
                .is_err()
        );

        let other = Gpu::new()?;
        let foreign = Buffer::zeros(&other, 1)?;
        assert!(
            pipeline((&indices, &foreign, &fallback, &long))
                .run()
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn gathers_across_scan_reduction_and_search_passes() -> Result<()> {
        let gpu = Gpu::new()?;
        let indices = Buffer::from_slice(&gpu, &(0..4099u32).map(|i| i % 4).collect::<Vec<_>>())?;
        let table = Buffer::from_slice(&gpu, &[1i32, 2, 3])?;
        let lookup = indices
            .iter()
            .with_buffer(&table)
            .map(|(i, table)| table.get(i).unwrap_or(0));

        let scan = lookup.exclusive_prefix_scan(monoid::SumI32);
        let reduce = lookup.reduce(monoid::SumI32);
        let search = lookup.find_previous(monoid::MinI32, |a, b| a.lt(b));

        let mut sum = 0;
        let prefixes = (0..indices.len())
            .map(|i| {
                let previous = sum;
                sum += [1, 2, 3, 0][i % 4];
                previous
            })
            .collect::<Vec<_>>();

        assert_eq!(scan.run()?.to_vec()?, prefixes);
        assert_eq!(reduce.run()?.to_vec()?, [sum]);

        let previous = search.run()?.to_vec()?;
        for (i, &parent) in previous.iter().enumerate() {
            let expected = if i == 0 || i % 4 == 3 {
                u32::MAX
            } else {
                i as u32 - 1
            };
            assert_eq!(parent, expected);
        }

        Ok(())
    }

    #[test]
    fn parent_byte_positions_to_tape_indices() -> Result<()> {
        let gpu = Gpu::new()?;

        // token starts and depth before each byte of `[1, [2]]`
        let starts = Buffer::from_slice(&gpu, &[1u32, 1, 1, 0, 1, 1, 1, 1])?;
        let depths = Buffer::from_slice(&gpu, &[0i32, 1, 1, 1, 1, 2, 2, 1])?;
        let ranks = Buffer::<u32>::zeros(&gpu, 8)?;
        let parents = Buffer::<u32>::zeros(&gpu, 8)?;
        let output = Buffer::<u32>::zeros(&gpu, 8)?;

        let scan = starts
            .iter()
            .exclusive_prefix_scan(monoid::SumU32)
            .compile_into(&ranks)?;

        let search = depths
            .iter()
            .find_previous(monoid::MinI32, |a, b| a.lt(b))
            .compile_into(&parents)?;

        let gather = parents
            .iter()
            .with_buffer(&ranks)
            .map(|(byte, ranks)| ranks.get(byte).unwrap_or(u32::MAX))
            .compile_into(&output)?;

        gpu.submit(|encoder| {
            scan.encode(encoder);
            search.encode(encoder);
            gather.encode(encoder);
        })?;

        assert_eq!(output.to_vec()?, [u32::MAX, 0, 0, 0, 0, 3, 3, 0]);
        Ok(())
    }

    #[test]
    fn unused_and_length_only_bindings() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[4u32, 5])?;
        let table = Buffer::from_slice(&gpu, &[1i32, 2, 3])?;
        let pipeline = input.iter().with_buffer(&table);

        let lengths = pipeline.map(|(_, b)| b.len());
        let unused = pipeline.map(|(x, _)| x);

        assert_eq!(lengths.run()?.to_vec()?, [3, 3]);
        assert_eq!(unused.run()?.to_vec()?, [4, 5]);
        Ok(())
    }

    #[test]
    fn neighboring_reads_guard_wrapped_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = Buffer::from_slice(&gpu, &[10u32, 20, 30])?;
        let neighbors = values
            .iter()
            .enumerate()
            .with_buffer(&values)
            .map(|((i, x), data)| data.get(i - 1).unwrap_or(0) + x + data.get(i + 1).unwrap_or(0));

        assert_eq!(neighbors.run()?.to_vec()?, [30, 60, 50]);
        Ok(())
    }

    #[test]
    fn packed_lookup_retains_unused_and_length_only_bindings() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[4u32, 5])?;
        let table = Buffer::from_slice(&gpu, &[1u8, 2, 3])?;
        let pipeline = input.iter().with_buffer(&table);

        let lengths = pipeline.map(|(_, b)| b.len());
        let unused = pipeline.map(|(x, _)| x);

        assert_eq!(lengths.run()?.to_vec()?, [3, 3]);
        assert_eq!(unused.run()?.to_vec()?, [4, 5]);
        Ok(())
    }

    #[test]
    fn packed_lookup_excludes_tail_padding() -> Result<()> {
        let gpu = Gpu::new()?;
        let indices = Buffer::from_slice(&gpu, &[0u32, 2, 3, 4, u32::MAX])?;
        let lookup = |table: &Buffer<u16>| {
            indices
                .iter()
                .with_buffer(table)
                .map(|(i, table)| table.get(i).unwrap_or(42))
                .run()
        };
        let table = Buffer::from_slice(&gpu, &[65535u16, 0, 1234])?;
        assert_eq!(lookup(&table)?.to_vec()?, [65535, 1234, 42, 42, 42]);
        assert!(lookup(&Buffer::zeros(&gpu, 0)?).is_err());
        Ok(())
    }

    #[derive(Debug, Clone, Copy, PartialEq, crate::GpuStruct)]
    #[repr(C)]
    struct Entry {
        id: u32,
        depth: i32,
        weight: f32,
    }

    #[test]
    fn mixed_fields_indexed_reads_and_struct_literals() -> Result<()> {
        let gpu = Gpu::new()?;

        let a = Entry {
            id: 7,
            depth: -3,
            weight: 0.25,
        };

        let b = Entry {
            id: 9,
            depth: 5,
            weight: 1.25,
        };

        let fallback = Entry {
            id: 0,
            depth: i32::MIN,
            weight: -1.0,
        };

        let table = Buffer::from_slice(&gpu, &[a, b])?;
        let indices = Buffer::from_slice(&gpu, &[1u32, 2, 0])?;

        let entries = indices
            .iter()
            .with_buffer(&table)
            .map(|(i, t)| t.get(i).unwrap_or(fallback));

        assert_eq!(entries.compile()?.run()?.to_vec()?, [b, fallback, a]);

        let graph = entries
            .map(|e| {
                let shifted = Entry::expr(e.id + 1, e.depth, e.weight + 1.0);

                (e.ne(fallback) & !e.eq(b)).select(shifted, fallback)
            })
            .compile()?;

        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(
            graph.run()?.to_vec()?,
            [
                fallback,
                fallback,
                Entry {
                    id: 8,
                    depth: -3,
                    weight: 1.25
                }
            ]
        );

        Ok(())
    }
}
