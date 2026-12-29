use crate::{
    Expression, StorageType,
    buffer::Allocation,
    graph::{ComputeGraphBuilder, Operation},
    input::Input,
};
use anyhow::Result;
use std::{
    panic::Location,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

/// One ID per deferred operation, shared by every branch that uses it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ProducerId(u64);

impl ProducerId {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let key = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("producer id space exhausted");
        Self(key)
    }
}

type Prepare<'a> = dyn Fn(&mut ComputeGraphBuilder, Option<&Allocation>) -> Result<Allocation> + 'a;

#[derive(Clone)]
pub(crate) struct Producer<'a> {
    id: ProducerId,
    prepare: Rc<Prepare<'a>>,
}

impl Producer<'_> {
    pub(crate) fn id(&self) -> ProducerId {
        self.id
    }

    pub(crate) fn prepare(
        &self,
        builder: &mut ComputeGraphBuilder,
        destination: Option<&Allocation>,
    ) -> Result<Allocation> {
        (self.prepare)(builder, destination)
    }
}

#[derive(Clone)]
pub(crate) enum Source<'a> {
    Buffer(&'a Allocation),
    Deferred(Producer<'a>),
}

impl<'a> Source<'a> {
    pub(crate) fn deferred<T: StorageType>(
        id: ProducerId,
        inputs: Rc<[Input<'a>]>,
        operation: impl Operation<T> + 'a,
        location: &'static Location<'static>,
    ) -> Self {
        Self::Deferred(Producer {
            id,
            prepare: Rc::new(move |builder, destination| {
                let output = destination.map(Allocation::typed::<T>).transpose()?;
                Ok(builder
                    .record(&inputs, &operation, location, output.as_ref())?
                    .allocation)
            }),
        })
    }

    #[track_caller]
    pub(crate) fn pair<A: StorageType, B: StorageType>(
        inputs: Rc<[Input<'a>]>,
        expression: Expression<(A, B)>,
    ) -> [Self; 2] {
        let location = Location::caller();
        let ids = [ProducerId::new(), ProducerId::new()];

        std::array::from_fn(|side| {
            let inputs = inputs.clone();
            let expression = expression.clone();

            Self::Deferred(Producer {
                id: ids[side],
                prepare: Rc::new(move |builder, destination| {
                    builder.record_pair(&inputs, &expression, ids, side, location, destination)
                }),
            })
        })
    }

    pub(crate) fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Buffer(a), Self::Buffer(b)) => a.raw == b.raw,
            (Self::Deferred(a), Self::Deferred(b)) => a.id() == b.id(),
            _ => false,
        }
    }
}
