use crate::{Gpu, Result};
use anyhow::{Context, ensure};

#[derive(Debug)]
struct Dispatch {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    workgroups: [u32; 3],
}

impl Dispatch {
    fn record(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);

        let [x, y, z] = self.workgroups;
        pass.dispatch_workgroups(x, y, z);
    }
}

/// A reusable sequence of GPU dispatches with fixed buffer bindings.
/// Bind groups retain the buffers. Updating their contents does not require
/// preparing another plan.
#[derive(Debug)]
pub struct ExecutionPlan {
    gpu: Gpu,
    dispatches: Vec<Dispatch>,
}

impl ExecutionPlan {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        Self {
            gpu: gpu.clone(),
            dispatches: Vec::new(),
        }
    }

    pub(crate) fn push(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bindings: wgpu::BindGroup,
        workgroups: [u32; 3],
    ) {
        self.dispatches.push(Dispatch {
            pipeline: pipeline.clone(),
            bindings,
            workgroups,
        });
    }

    pub fn dispatch_count(&self) -> usize {
        self.dispatches.len()
    }

    /// Record all work into an encoder from the same device, without submitting it.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.dispatches.is_empty() {
            return;
        }

        let mut pass = encoder.begin_compute_pass(&Default::default());

        for dispatch in &self.dispatches {
            dispatch.record(&mut pass);
        }
    }

    /// Submit the recorded operations without a CPU wait or readback.
    pub fn run(&self) -> Result<()> {
        if self.dispatches.is_empty() {
            return Ok(());
        }

        self.gpu.submit(|encoder| self.encode(encoder))
    }
}

/// Split a nonempty linear workload into rows, keeping the final padding small.
/// The shader flattens the group coordinates and guards padded invocations.
pub(crate) fn linear_grid(len: usize, lanes: u32, limit: u32) -> Result<[u32; 3]> {
    debug_assert!(len > 0 && lanes > 0 && limit > 0);

    let len = u32::try_from(len).context("map length exceeds the u32 shader index range")?;
    let groups = len.div_ceil(lanes);
    let rows = groups.div_ceil(limit);

    ensure!(
        rows <= limit,
        "{groups} workgroups exceed the {limit} x {limit} dispatch grid"
    );

    let cols = groups.div_ceil(rows);

    // Even padded lanes must fit the shader's u32 index without wrapping.
    let padded_groups = u64::from(cols) * u64::from(rows);

    ensure!(
        padded_groups <= (1_u64 << 32) / u64::from(lanes),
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
