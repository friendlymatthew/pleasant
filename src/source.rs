use std::{
    marker::PhantomData,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::Result;

use crate::{Buffer, CompiledPipeline, Gpu, InputShape, StorageType, graph::ComputeGraphBuilder};

pub trait Producer<T: StorageType> {
    fn prepare(&self, builder: &mut ComputeGraphBuilder) -> Result<Buffer<T>>;
}

/// Resolve dependencies before preparing this operation in the same graph.
pub(crate) struct OperationProducer<'a, I: InputShape, F> {
    pub(crate) inputs: I::Sources<'a>,
    pub(crate) compile: F,
}

impl<I, O, F> Producer<O> for OperationProducer<'_, I, F>
where
    I: InputShape,
    O: StorageType,
    F: Fn(&Gpu) -> Result<CompiledPipeline<I, O>>,
{
    fn prepare(&self, builder: &mut ComputeGraphBuilder) -> Result<Buffer<O>> {
        let resolved = I::resolve(&self.inputs, builder)?;
        let compiled = (self.compile)(builder.gpu())?;
        compiled.prepare_in(I::borrow(&resolved), builder)
    }
}

/// Cloning a source preserves its key, even if the original stream is dropped.
#[derive(Clone, Copy)]
pub struct ProducerId<T> {
    key: u64,
    marker: PhantomData<T>,
}

impl<T> ProducerId<T> {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let key = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("producer ID space exhausted");
        Self {
            key,
            marker: PhantomData,
        }
    }

    pub(crate) fn key(self) -> u64 {
        self.key
    }
}

#[derive(Clone)]
pub enum Source<'a, T: StorageType> {
    /// data that already exists on the GPU
    Buffer(&'a Buffer<T>),
    /// data that will be produced by another computation
    /// when we compile the graph
    Deferred {
        id: ProducerId<T>,
        producer: Rc<dyn Producer<T> + 'a>,
    },
}

impl<'a, T: StorageType> Source<'a, T> {
    pub(crate) fn deferred(producer: impl Producer<T> + 'a) -> Self {
        Self::Deferred {
            id: ProducerId::new(),
            producer: Rc::new(producer),
        }
    }
}
