use crate::{Buffer, Gpu, StorageType, compiled::Kernel};
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

#[derive(Debug)]
pub(crate) struct Dispatch {
    pub(crate) label: &'static str,
    pub(crate) kernel: Arc<Kernel>,
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bindings: wgpu::BindGroup,
    pub(crate) workgroups: [u32; 3],
}

impl Dispatch {
    pub(crate) fn name(&self) -> &'static str {
        self.label.strip_prefix("pleasant ").unwrap_or(self.label)
    }

    pub(crate) fn record(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);

        let [x, y, z] = self.workgroups;
        pass.dispatch_workgroups(x, y, z);
    }
}

#[derive(Debug)]
pub(crate) enum Commands {
    Compute(Vec<Dispatch>),
    CopyIdentity {
        source: wgpu::Buffer,
        output: wgpu::Buffer,
    },
}

impl Commands {
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Compute(dispatches) if dispatches.is_empty())
    }

    pub(crate) fn copy_identity<T: StorageType>(
        gpu: &Gpu,
        identity: T,
        output: &Buffer<T>,
    ) -> Result<Self> {
        let source = Buffer::from_slice(gpu, &[identity])?;

        Ok(Self::CopyIdentity {
            source: source.raw().clone(),
            output: output.raw().clone(),
        })
    }

    pub(crate) fn dispatches(&self) -> &[Dispatch] {
        match self {
            Self::Compute(dispatches) => dispatches,
            Self::CopyIdentity { .. } => &[],
        }
    }

    /// Record all work into an encoder from the same device, without submitting it.
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        match self {
            Self::Compute(dispatches) if dispatches.is_empty() => {}
            Self::Compute(dispatches) => {
                let mut pass = encoder.begin_compute_pass(&Default::default());

                for dispatch in dispatches {
                    dispatch.record(&mut pass);
                }
            }
            Self::CopyIdentity { source, output } => {
                encoder.copy_buffer_to_buffer(source, 0, output, 0, source.size());
            }
        }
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
