use anyhow::{Result, ensure};
use std::{collections::HashMap, panic::Location};

use crate::{
    Buffer, Expression, Gpu, StorageType,
    buffer::Allocation,
    execution::Commands,
    input::{self, BoundInput, Input, InputBinding},
    source::{Producer, ProducerId, Source},
};

#[derive(Debug)]
pub(crate) struct Stage {
    pub(crate) name: &'static str,
    pub(crate) location: Option<&'static Location<'static>>,
    pub(crate) commands: Commands,
}

/// A compiled, reusable GPU computation with fixed buffer bindings.
///
/// [`crate::Stream::compile`] binds the graph to its input buffers. Replace their
/// contents with [`Buffer::copy_from_slice`] to process new data of the same length.
///
/// [`Self::run`] submits work and returns handles to the same output buffers on
/// each run. Call [`Buffer::to_vec`] before the next run to keep a CPU snapshot.
///
/// Inspect generated WGSL with [`Self::shaders`] or time a run with [`Self::profile`].
#[derive(Debug)]
#[must_use = "run the graph or encode it into a command encoder"]
pub struct ComputeGraph<O> {
    outputs: O,
    gpu: Gpu,
    stages: Vec<Stage>,
}

impl<O: Clone> ComputeGraph<O> {
    /// The number of compute dispatches.
    pub fn dispatch_count(&self) -> usize {
        self.stages
            .iter()
            .map(|stage| stage.commands.dispatches().len())
            .sum()
    }

    /// Borrow the shader label and generated WGSL for each dispatch in execution order.
    ///
    /// Inspection submits no work. Reused shaders appear once per dispatch.
    /// Buffer copies have no shader and are skipped.
    pub fn shaders(&self) -> impl Iterator<Item = (&'static str, &str)> {
        self.stages
            .iter()
            .flat_map(|stage| stage.commands.dispatches())
            .map(|dispatch| (dispatch.label, dispatch.kernel.source.as_str()))
    }

    /// Record the stages and return handles to their output buffers.
    /// Submit the encoder before reading the results.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) -> O {
        for stage in &self.stages {
            stage.commands.encode(encoder);
        }
        self.outputs.clone()
    }

    /// Run once and wait for wall time and optional per-dispatch GPU timestamps.
    ///
    /// Profiling drains earlier work before timing and reuses the graph's output buffers.
    /// Timestamped dispatches use separate compute passes, which can change performance.
    /// Devices without timestamp queries still report wall time and dispatch counts.
    ///
    /// ```
    /// # fn main() -> anyhow::Result<()> {
    /// use pleasant::{Buffer, Gpu, monoid::SumU32};
    ///
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
    ///
    /// let graph = input.iter()
    ///     .map(|x| x + 1)
    ///     .reduce(SumU32)
    ///     .compile()?;
    ///
    /// let (output, profile) = graph.profile()?;
    ///
    /// println!("{profile}");
    /// assert_eq!(output.to_vec()?, [9]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn profile(&self) -> Result<(O, crate::Profile)> {
        let profile = crate::profile::run(&self.gpu, &self.stages, self.dispatch_count())?;

        Ok((self.outputs.clone(), profile))
    }

    /// Submit all stages and return the output handles without waiting for the GPU.
    ///
    /// Each run writes to the same buffers, so earlier handles see the latest results.
    /// Read back before the next run to keep a snapshot.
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

/// Prepare one stage after its input buffers and destination are known.
pub(crate) trait Operation<T: StorageType> {
    fn name(&self) -> &'static str;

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
    stages: Vec<Stage>,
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

    pub(crate) fn push(
        &mut self,
        name: &'static str,
        location: Option<&'static Location<'static>>,
        commands: Commands,
    ) {
        if !commands.is_empty() {
            self.stages.push(Stage {
                name,
                location,
                commands,
            });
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
        location: &'static Location<'static>,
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
                    Ok(builder
                        .record(inputs, expression, location, None)?
                        .allocation)
                })?
                .typed();
        }

        self.record(inputs, expression, location, destination)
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

    fn resolve_inputs(&mut self, inputs: &[Input<'_>]) -> Result<Vec<(Allocation, InputBinding)>> {
        inputs
            .iter()
            .map(|input| {
                let buffer = self.resolve(input.source())?;

                ensure!(
                    Some(&buffer.raw) != self.destination.as_ref(),
                    "a stream requires distinct input and output buffers"
                );

                Ok((buffer, input.binding()))
            })
            .collect()
    }

    fn allocate<T: StorageType>(
        &self,
        expected: usize,
        count: Option<std::sync::Arc<Buffer<u32>>>,
        destination: Option<&Buffer<T>>,
    ) -> Result<Buffer<T>> {
        if let Some(output) = destination {
            ensure!(
                output.belongs_to(&self.gpu),
                "buffer and stream belong to different GPU devices"
            );
            ensure!(
                output.len() == expected,
                "expected {expected} output elements, received {}",
                output.len()
            );
            Ok(output.clone())
        } else {
            let mut output = Buffer::zeros(&self.gpu, expected)?;
            output.allocation.count = count;

            Ok(output)
        }
    }

    pub(crate) fn record_pair<A: StorageType, B: StorageType>(
        &mut self,
        inputs: &[Input<'_>],
        expression: &Expression<(A, B)>,
        ids: [ProducerId; 2],
        side: usize,
        location: &'static Location<'static>,
        destination: Option<&Allocation>,
    ) -> Result<Allocation> {
        let resolved = self.resolve_inputs(inputs)?;
        let inputs = input::bind(&self.gpu, &resolved)?;
        let len = inputs[0].len;
        let count = &resolved[0].0.count;

        let mut targets = [None, None];
        targets[side] = destination;

        let left = self.allocate::<A>(
            len,
            count.clone(),
            targets[0].map(Allocation::typed).transpose()?.as_ref(),
        )?;
        let right = self.allocate::<B>(
            len,
            count.clone(),
            targets[1].map(Allocation::typed).transpose()?.as_ref(),
        )?;

        if len != 0 {
            let kernel = expression
                .unzip_kernel(BoundInput::signature(&inputs))
                .compile(&self.gpu, "pleasant unzip")?;
            let dispatch = kernel.bind_dispatch(
                &self.gpu,
                len,
                &inputs,
                &[&left.allocation, &right.allocation],
            )?;

            self.push("unzip", Some(location), Commands::Compute(vec![dispatch]));
        }

        // the normal producer cache stores the requested side on return
        let outputs = [left.allocation, right.allocation];
        self.cache.insert(ids[1 - side], outputs[1 - side].clone());

        Ok(outputs[side].clone())
    }

    pub(crate) fn record<T: StorageType>(
        &mut self,
        inputs: &[Input<'_>],
        operation: &impl Operation<T>,
        location: &'static Location<'static>,
        destination: Option<&Buffer<T>>,
    ) -> Result<Buffer<T>> {
        let reuse_first = destination.is_none()
            && operation.is_identity()
            && matches!(inputs[0].source(), Source::Deferred(_));

        let resolved = self.resolve_inputs(inputs)?;
        let inputs = input::bind(&self.gpu, &resolved)?;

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

        let output = self.allocate(expected, count, destination)?;

        if !output.is_empty() {
            self.push(
                operation.name(),
                Some(location),
                operation.prepare(&self.gpu, &inputs, &output)?,
            );
        }
        Ok(output)
    }
}
