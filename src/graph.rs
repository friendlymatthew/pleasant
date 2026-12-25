use anyhow::{Result, ensure};
use std::collections::HashMap;

use crate::{
    Buffer, Expression, Gpu, StorageType,
    buffer::Allocation,
    execution::Commands,
    input::{self, BoundInput, Input},
    source::{Producer, ProducerId, Source},
};

/// reusable gpu work with fixed buffer bindings
#[derive(Debug)]
#[must_use = "run the graph or encode it into a command encoder"]
pub struct ComputeGraph<O> {
    outputs: O,
    gpu: Gpu,
    stages: Vec<Commands>,
}

impl<O: Clone> ComputeGraph<O> {
    /// the number of compute dispatches
    pub fn dispatch_count(&self) -> usize {
        self.stages.iter().map(Commands::dispatch_count).sum()
    }

    /// record the stages and return handles to their output buffers
    /// submit the encoder before reading the results
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) -> O {
        for stage in &self.stages {
            stage.encode(encoder);
        }
        self.outputs.clone()
    }

    /// submit all stages and return the output handles without waiting for the gpu
    ///
    /// each run writes to the same buffers, so earlier handles see the latest results
    /// read back before the next run to keep a snapshot
    pub fn run(&self) -> Result<O> {
        if self.stages.is_empty() {
            return Ok(self.outputs.clone());
        }
        self.gpu.submit(|encoder| self.encode(encoder))
    }
}

pub(crate) enum OutputLength {
    Inherit,
    Fixed(usize),
    Compact,
}

/// prepare one stage after its input buffers and destination are known
pub(crate) trait Operation<T: StorageType> {
    fn is_identity(&self) -> bool {
        false
    }

    fn output_length(&self) -> OutputLength {
        OutputLength::Inherit
    }

    fn prepare(&self, gpu: &Gpu, inputs: &[BoundInput<'_>], output: &Buffer<T>)
    -> Result<Commands>;
}

pub(crate) struct ComputeGraphBuilder {
    cache: HashMap<ProducerId, Allocation>,
    destination: Option<wgpu::Buffer>,
    gpu: Gpu,
    stages: Vec<Commands>,
}

impl ComputeGraphBuilder {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        Self {
            gpu: gpu.clone(),
            stages: Vec::new(),
            cache: HashMap::new(),
            destination: None,
        }
    }

    pub(crate) fn push(&mut self, commands: Commands) {
        if !commands.is_empty() {
            self.stages.push(commands);
        }
    }

    pub(crate) fn finish<O>(self, outputs: O) -> ComputeGraph<O> {
        ComputeGraph {
            outputs,
            gpu: self.gpu,
            stages: self.stages,
        }
    }

    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub(crate) fn output<T: StorageType>(
        &mut self,
        inputs: &[Input<'_>],
        expression: &Expression<T>,
        lookup_id: Option<ProducerId>,
        destination: Option<&Buffer<T>>,
    ) -> Result<Buffer<T>> {
        // check the final destination against inputs of every upstream stage
        self.destination = destination.map(|buffer| buffer.raw().clone());
        // a terminal producer already writes the requested result
        if expression.is_identity()
            && let [input] = inputs
            && let Source::Deferred(producer) = input.source()
        {
            return self
                .resolve_producer(producer, destination.map(|buffer| &buffer.allocation))?
                .typed();
        }

        // a mapped lookup may also be requested as a terminal output in either order
        if let Some(id) = lookup_id
            && destination.is_none()
        {
            return self
                .cached(id, |builder| {
                    Ok(builder.record(inputs, expression, None)?.allocation)
                })?
                .typed();
        }

        self.record(inputs, expression, destination)
    }

    fn resolve(&mut self, source: &Source<'_>) -> Result<Allocation> {
        match source {
            Source::Buffer(buffer) => Ok((*buffer).clone()),
            Source::Deferred(producer) => self.resolve_producer(producer, None),
        }
    }

    fn resolve_producer(
        &mut self,
        producer: &Producer<'_>,
        destination: Option<&Allocation>,
    ) -> Result<Allocation> {
        // a caller-owned destination belongs only to the terminal output
        if destination.is_some() {
            return producer.prepare(self, destination);
        }

        self.cached(producer.id(), |builder| producer.prepare(builder, None))
    }

    fn cached(
        &mut self,
        id: ProducerId,
        prepare: impl FnOnce(&mut Self) -> Result<Allocation>,
    ) -> Result<Allocation> {
        if let Some(output) = self.cache.get(&id) {
            return Ok(output.clone());
        }

        let output = prepare(self)?;

        self.cache.insert(id, output.clone());
        Ok(output)
    }

    pub(crate) fn record<T: StorageType>(
        &mut self,
        inputs: &[Input<'_>],
        operation: &impl Operation<T>,
        destination: Option<&Buffer<T>>,
    ) -> Result<Buffer<T>> {
        let reuse_first = destination.is_none()
            && operation.is_identity()
            && matches!(inputs[0].source(), Source::Deferred(_));

        let resolved = inputs
            .iter()
            .map(|input| Ok((self.resolve(input.source())?, input.binding())))
            .collect::<Result<Vec<_>>>()?;
        let inputs = input::bind(&self.gpu, &resolved)?;
        ensure!(
            inputs
                .iter()
                .all(|input| Some(input.raw) != self.destination.as_ref()),
            "a stream requires distinct input and output buffers"
        );

        // a projection such as the original filter positions needs no copy
        // keep the validation above even for unused zip and lookup inputs
        if reuse_first {
            return resolved[0].0.typed();
        }

        let (expected, count) = match operation.output_length() {
            OutputLength::Inherit => (inputs[0].len, resolved[0].0.count.clone()),
            OutputLength::Fixed(len) => (len, None),
            OutputLength::Compact => {
                let count = Buffer::<u32>::allocate(&self.gpu, 1, wgpu::BufferUsages::UNIFORM)?;

                (inputs[0].len, Some(std::sync::Arc::new(count)))
            }
        };

        let output = if let Some(output) = destination {
            ensure!(
                output.belongs_to(&self.gpu),
                "buffer and stream belong to different GPU devices"
            );
            ensure!(
                output.len() == expected,
                "expected {expected} output elements, received {}",
                output.len()
            );
            output.clone()
        } else {
            let mut output = Buffer::zeros(&self.gpu, expected)?;
            output.allocation.count = count;

            output
        };
        if !output.is_empty() {
            self.push(operation.prepare(&self.gpu, &inputs, &output)?);
        }
        Ok(output)
    }
}
