use anyhow::Result;

use crate::{Buffer, Gpu, StorageType, buffer::ProducerCache, execution::Commands, source::Source};

/// reusable gpu work with fixed buffer bindings
#[derive(Debug)]
pub struct ComputeGraph {
    gpu: Gpu,
    stages: Vec<Commands>,
}

impl ComputeGraph {
    /// the number of compute dispatches
    pub fn dispatch_count(&self) -> usize {
        self.stages.iter().map(Commands::dispatch_count).sum()
    }

    /// records all stages into an encoder without submitting
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for stage in &self.stages {
            stage.encode(encoder);
        }
    }

    /// submit all stages together
    pub fn run(&self) -> Result<()> {
        if self.stages.is_empty() {
            return Ok(());
        }
        self.gpu.submit(|encoder| self.encode(encoder))
    }
}

pub struct ComputeGraphBuilder {
    cache: ProducerCache,
    gpu: Gpu,
    stages: Vec<Commands>,
}

impl ComputeGraphBuilder {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        Self {
            gpu: gpu.clone(),
            stages: Vec::new(),
            cache: ProducerCache::default(),
        }
    }

    pub(crate) fn push(&mut self, commands: Commands) {
        if !commands.is_empty() {
            self.stages.push(commands);
        }
    }

    pub(crate) fn finish(self) -> ComputeGraph {
        ComputeGraph {
            gpu: self.gpu,
            stages: self.stages,
        }
    }

    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub(crate) fn resolve<T: StorageType>(&mut self, source: &Source<'_, T>) -> Result<Buffer<T>> {
        match source {
            Source::Buffer(buffer) => Ok((*buffer).clone()),
            Source::Deferred { id, producer } => {
                if let Some(output) = self.cache.get(*id) {
                    return Ok(output);
                }
                // Dependencies may recursively populate the same cache.
                let output = producer.prepare(self)?;
                self.cache.insert(*id, &output);
                Ok(output)
            }
        }
    }
}
