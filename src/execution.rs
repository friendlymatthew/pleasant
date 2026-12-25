use crate::{Buffer, Gpu, StorageType};
use anyhow::{Context, Result, ensure};

#[derive(Debug)]
pub(crate) struct Dispatch {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bindings: wgpu::BindGroup,
    pub(crate) workgroups: [u32; 3],
}

impl Dispatch {
    fn record(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);

        let [x, y, z] = self.workgroups;
        pass.dispatch_workgroups(x, y, z);
    }
}

#[derive(Debug)]
enum Commands {
    Compute(Vec<Dispatch>),
    CopyIdentity {
        source: wgpu::Buffer,
        output: wgpu::Buffer,
    },
}

/// reusable gpu work with fixed buffer bindings. note: the bind groups retain
/// intermediate buffers, so running the plan again only requires updating the input
#[derive(Debug)]
pub struct ExecutionPlan {
    gpu: Gpu,
    commands: Commands,
}

impl ExecutionPlan {
    pub(crate) fn compute(gpu: &Gpu, dispatches: Vec<Dispatch>) -> Self {
        Self {
            gpu: gpu.clone(),
            commands: Commands::Compute(dispatches),
        }
    }

    pub(crate) fn copy_identity<T: StorageType>(
        gpu: &Gpu,
        identity: T,
        output: &Buffer<T>,
    ) -> Result<Self> {
        let source = gpu.upload(&[identity])?;

        Ok(Self {
            gpu: gpu.clone(),
            commands: Commands::CopyIdentity {
                source: source.raw().clone(),
                output: output.raw().clone(),
            },
        })
    }

    pub fn dispatch_count(&self) -> usize {
        match &self.commands {
            Commands::Compute(dispatches) => dispatches.len(),
            Commands::CopyIdentity { .. } => 0,
        }
    }

    /// record all work into an encoder from the same device, without submitting it
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        match &self.commands {
            Commands::Compute(dispatches) if dispatches.is_empty() => {}
            Commands::Compute(dispatches) => {
                let mut pass = encoder.begin_compute_pass(&Default::default());

                for dispatch in dispatches {
                    dispatch.record(&mut pass);
                }
            }
            Commands::CopyIdentity { source, output } => {
                encoder.copy_buffer_to_buffer(source, 0, output, 0, source.size());
            }
        }
    }

    /// submit the recorded operations without a CPU wait or readback
    pub fn run(&self) -> Result<()> {
        if matches!(&self.commands, Commands::Compute(dispatches) if dispatches.is_empty()) {
            return Ok(());
        }

        self.gpu.submit(|encoder| self.encode(encoder))
    }
}

pub(crate) fn linear_grid(len: usize, elements_per_workgroup: u32, limit: u32) -> Result<[u32; 3]> {
    debug_assert!(len > 0 && elements_per_workgroup > 0 && limit > 0);

    let len = u32::try_from(len).context("input length exceeds the u32 shader index range")?;
    let groups = len.div_ceil(elements_per_workgroup);
    let rows = groups.div_ceil(limit);

    ensure!(
        rows <= limit,
        "{groups} workgroups exceed the {limit} x {limit} dispatch grid"
    );

    let cols = groups.div_ceil(rows);

    // even padded lanes must fit the shader's u32 index without wrapping
    let padded_groups = u64::from(cols) * u64::from(rows);

    ensure!(
        padded_groups <= (1_u64 << 32) / u64::from(elements_per_workgroup),
        "padded dispatch exceeds the u32 shader index range"
    );

    Ok([cols, rows, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_cover_partial_workgroups_and_rows() -> Result<()> {
        assert_eq!(linear_grid(1, 256, 4)?, [1, 1, 1]);
        assert_eq!(linear_grid(1024, 256, 4)?, [4, 1, 1]);
        assert_eq!(linear_grid(1025, 256, 4)?, [3, 2, 1]);
        assert_eq!(linear_grid(4096, 256, 4)?, [4, 4, 1]);

        assert!(
            linear_grid(4097, 256, 4)
                .unwrap_err()
                .to_string()
                .contains("dispatch grid")
        );

        assert!(
            linear_grid(u32::MAX as usize, 256, 65535)
                .unwrap_err()
                .to_string()
                .contains("padded dispatch")
        );

        Ok(())
    }
}
