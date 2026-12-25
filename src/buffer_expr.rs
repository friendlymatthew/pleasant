use std::marker::PhantomData;

use crate::{
    Buffer, Expr, StorageType,
    expr::IntoExpr,
    ir::{Graph, Node, NodeId},
    shape::{IntoShape, Shape},
};

/// a read-only buffer available to every invocation of a symbolic expression
#[derive(Clone, Copy, Debug)]
pub struct BufferExpr<'a, T: StorageType> {
    graph: &'a Graph,
    length: NodeId,
    marker: PhantomData<T>,
}

impl<'a, T: StorageType> BufferExpr<'a, T> {
    /// the number of elements in this nonempty lookup buffer
    #[allow(clippy::len_without_is_empty)]
    pub fn len(self) -> Expr<'a, u32> {
        Expr::from_id(self.graph, self.length)
    }

    /// look up an element by its unsigned index
    pub fn get(self, index: impl IntoExpr<'a, u32>) -> OptionExpr<'a, T> {
        OptionExpr {
            buffer: self,
            index: index.into_expr(self.graph).id(),
        }
    }
}

/// a symbolic lookup that may be out of bounds
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct OptionExpr<'a, T: StorageType> {
    buffer: BufferExpr<'a, T>,
    index: NodeId,
}

impl<'a, T: StorageType> OptionExpr<'a, T> {
    /// read the element if in bounds, otherwise use the supplied value
    pub fn unwrap_or(self, fallback: impl IntoExpr<'a, T>) -> Expr<'a, T> {
        let graph = self.buffer.graph;
        let fallback = fallback.into_expr(graph).id();

        Expr::new(
            graph,
            Node::Load {
                length: self.buffer.length,
                index: self.index,
                fallback,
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
    use crate::{Gpu, Min, Pipeline, Sum};
    use anyhow::Result;

    #[test]
    fn get_defers_the_read_until_unwrap_or() {
        let graph = Graph::new();
        let index = graph.input::<u32>(0);
        let length = Expr::<u32>::new(
            &graph,
            Node::BufferLength {
                binding: 1,
                element: crate::types::Type::I32,
            },
        )
        .id();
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
        let a = Pipeline::<u32>::new().with_buffer::<u32>();
        let b = Pipeline::<u32>::new();

        a.map(|(_, table)| {
            let _ = b.map(|_| table);
            table.len()
        });
    }

    #[test]
    fn lookup_is_read_only_and_reusable() -> Result<()> {
        let gpu = Gpu::new()?;
        let indices = gpu.upload(&[2u32, 0, 2, 3, u32::MAX])?;
        let values = gpu.upload(&[11i32, 13, 17])?;
        let output = gpu.allocate::<i32>(5)?;
        let lookup = Pipeline::<u32>::new()
            .with_buffer::<i32>()
            .map(|(i, table)| (table, i))
            .map(|(table, i)| table.get(i).unwrap_or(-1))
            .compile(&gpu)?;

        let plan = lookup.prepare((&indices, &values), &output)?;
        assert_eq!(plan.dispatch_count(), 1);
        plan.run()?;

        assert_eq!(output.readback()?, [17, 11, 17, -1, -1]);
        assert_eq!(indices.readback()?, [2, 0, 2, 3, u32::MAX]);
        assert_eq!(values.readback()?, [11, 13, 17]);

        values.write(&[1, 2, 3])?;
        plan.run()?;
        assert_eq!(output.readback()?, [3, 1, 3, -1, -1]);
        Ok(())
    }

    #[test]
    fn mixed_bindings_reject_empty_lookups() -> Result<()> {
        let gpu = Gpu::new()?;
        let pipeline = Pipeline::<u32>::new()
            .with_buffer::<u32>()
            .zip::<u32>()
            .with_buffer::<u32>()
            .enumerate()
            .map(|(i, (((index, a), fallback), b))| {
                let x = a.get(index).unwrap_or(fallback);
                let y = b.get(i).unwrap_or(100);
                x + y + a.len() * 1000
            })
            .compile(&gpu)?;

        let indices = gpu.upload(&[0u32, 1])?;
        let fallback = gpu.upload(&[5u32, 6])?;
        let empty = gpu.allocate::<u32>(0)?;
        let one = gpu.upload(&[9u32])?;
        let long = gpu.upload(&[7u32, 8, 9])?;

        for inputs in [
            (&indices, &empty, &fallback, &one),
            (&indices, &one, &fallback, &empty),
            (&empty, &empty, &empty, &one),
        ] {
            let err = pipeline.run(inputs).unwrap_err();
            assert!(err.to_string().contains("lookup buffers must be nonempty"));
        }
        assert_eq!(
            pipeline
                .run((&indices, &one, &fallback, &one))?
                .readback()?,
            [1018, 1106]
        );
        assert_eq!(
            pipeline
                .run((&indices, &long, &fallback, &long))?
                .readback()?,
            [3014, 3016]
        );
        assert!(
            pipeline
                .prepare((&empty, &one, &empty, &long), &empty)
                .is_err()
        );
        assert!(pipeline.run((&empty, &one, &empty, &long))?.is_empty());
        assert!(pipeline.run((&indices, &one, &one, &long)).is_err());
        assert!(
            pipeline
                .prepare((&indices, &fallback, &indices, &long), &fallback)
                .is_err()
        );

        let other = Gpu::new()?;
        let foreign = other.allocate(1)?;
        assert!(
            pipeline
                .run((&indices, &foreign, &fallback, &long))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn gathers_across_scan_reduction_and_search_passes() -> Result<()> {
        let gpu = Gpu::new()?;
        let lookup = Pipeline::<u32>::new()
            .with_buffer::<i32>()
            .map(|(i, table)| table.get(i).unwrap_or(0));

        let indices = gpu.upload(&(0..4099u32).map(|i| i % 4).collect::<Vec<_>>())?;
        let table = gpu.upload(&[1i32, 2, 3])?;
        let inputs = (&indices, &table);

        let scan = lookup.exclusive_prefix_scan(Sum).compile(&gpu)?;
        let reduce = lookup.reduce(Sum).compile(&gpu)?;
        let search = lookup.find_previous(Min, |a, b| a.lt(b)).compile(&gpu)?;

        let mut sum = 0;
        let prefixes = (0..indices.len())
            .map(|i| {
                let previous = sum;
                sum += [1, 2, 3, 0][i % 4];
                previous
            })
            .collect::<Vec<_>>();

        assert_eq!(scan.run(inputs)?.readback()?, prefixes);
        assert_eq!(reduce.run(inputs)?.readback()?, [sum]);

        let previous = search.run(inputs)?.readback()?;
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
        let starts = gpu.upload(&[1u32, 1, 1, 0, 1, 1, 1, 1])?;
        let depths = gpu.upload(&[0i32, 1, 1, 1, 1, 2, 2, 1])?;
        let ranks = gpu.allocate::<u32>(8)?;
        let parents = gpu.allocate::<u32>(8)?;
        let output = gpu.allocate::<u32>(8)?;

        let scan = Pipeline::<u32>::new()
            .exclusive_prefix_scan(Sum)
            .compile(&gpu)?
            .prepare(&starts, &ranks)?;

        let search = Pipeline::<i32>::new()
            .find_previous(Min, |a, b| a.lt(b))
            .compile(&gpu)?
            .prepare(&depths, &parents)?;

        let gather = Pipeline::<u32>::new()
            .with_buffer::<u32>()
            .map(|(byte, ranks)| ranks.get(byte).unwrap_or(u32::MAX))
            .compile(&gpu)?
            .prepare((&parents, &ranks), &output)?;

        gpu.submit(|encoder| {
            scan.encode(encoder);
            search.encode(encoder);
            gather.encode(encoder);
        })?;

        assert_eq!(output.readback()?, [u32::MAX, 0, 0, 0, 0, 3, 3, 0]);
        Ok(())
    }

    #[test]
    fn unused_and_length_only_bindings() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[4u32, 5])?;
        let table = gpu.upload(&[1i32, 2, 3])?;
        let pipeline = Pipeline::<u32>::new().with_buffer::<i32>();

        let lengths = pipeline.map(|(_, b)| b.len()).compile(&gpu)?;
        let unused = pipeline.map(|(x, _)| x).compile(&gpu)?;

        assert_eq!(lengths.run((&input, &table))?.readback()?, [3, 3]);
        assert_eq!(unused.run((&input, &table))?.readback()?, [4, 5]);
        Ok(())
    }

    #[test]
    fn neighboring_reads_guard_wrapped_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = gpu.upload(&[10u32, 20, 30])?;
        let neighbors = Pipeline::<u32>::new()
            .enumerate()
            .with_buffer::<u32>()
            .map(|((i, x), data)| data.get(i - 1).unwrap_or(0) + x + data.get(i + 1).unwrap_or(0))
            .compile(&gpu)?;

        assert_eq!(neighbors.run((&values, &values))?.readback()?, [30, 60, 50]);
        Ok(())
    }

    #[test]
    fn packed_lookup_retains_unused_and_length_only_bindings() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[4u32, 5])?;
        let table = gpu.upload(&[1u8, 2, 3])?;
        let pipeline = Pipeline::<u32>::new().with_buffer::<u8>();

        let lengths = pipeline.map(|(_, b)| b.len()).compile(&gpu)?;
        let unused = pipeline.map(|(x, _)| x).compile(&gpu)?;

        assert_eq!(lengths.run((&input, &table))?.readback()?, [3, 3]);
        assert_eq!(unused.run((&input, &table))?.readback()?, [4, 5]);
        Ok(())
    }

    #[test]
    fn packed_lookup_excludes_tail_padding() -> Result<()> {
        let gpu = Gpu::new()?;
        let indices = gpu.upload(&[0u32, 2, 3, 4, u32::MAX])?;
        let lookup = Pipeline::<u32>::new()
            .with_buffer::<u16>()
            .map(|(i, table)| table.get(i).unwrap_or(42))
            .compile(&gpu)?;
        let table = gpu.upload(&[65535u16, 0, 1234])?;
        assert_eq!(
            lookup.run((&indices, &table))?.readback()?,
            [65535, 1234, 42, 42, 42]
        );
        assert!(lookup.run((&indices, &gpu.allocate(0)?)).is_err());
        Ok(())
    }
}
