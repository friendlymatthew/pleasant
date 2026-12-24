use anyhow::{Context, bail, ensure};
use std::marker::PhantomData;

use crate::{
    Buffer, ExecutionPlan, Gpu, Result, StorageType, execution::linear_grid, gpu::capture_errors,
    types::Type,
};

#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    pub source: String,
    pub inputs: Vec<Type>,
    pub outputs: Vec<Type>,
    pub workgroup_size: u32,
}

#[derive(Debug)]
pub(crate) struct CompiledKernel {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) kernel: Kernel,
}

impl CompiledKernel {
    fn prepare_map<I: StorageType, O: StorageType>(
        &self,
        gpu: &Gpu,
        input: &Buffer<I>,
        output: &Buffer<O>,
    ) -> Result<ExecutionPlan> {
        ensure!(
            self.kernel.inputs == [I::TYPE] && self.kernel.outputs == [O::TYPE],
            "map kernel types do not match the input and output buffers"
        );

        let mut plan = ExecutionPlan::new(gpu);

        if input.is_empty() {
            return Ok(plan);
        }

        let device = gpu.device();
        let grid = linear_grid(
            input.len(),
            self.kernel.workgroup_size,
            device.limits().max_compute_workgroups_per_dimension,
        )?;

        let bindings = capture_errors(device, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pleasant map"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input.raw().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output.raw().as_entire_binding(),
                    },
                ],
            })
        })
        .context("failed to create the map bind group")?;

        plan.push(&self.pipeline, bindings, grid);

        Ok(plan)
    }

    fn compile(device: &wgpu::Device, kernel: Kernel, index: usize) -> Result<Self> {
        let label = format!("pleasant kernel {index}");

        let module = capture_errors(device, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&label),
                source: wgpu::ShaderSource::Wgsl(kernel.source.as_str().into()),
            })
        })
        .with_context(|| format!("failed to create shader module for {label}"))?;

        let pipeline = capture_errors(device, || {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .with_context(|| format!("failed to create compute pipeline for {label}"))?;

        Ok(Self { pipeline, kernel })
    }
}

#[derive(Debug)]
pub struct CompiledPipeline<I: StorageType, O: StorageType> {
    pub(crate) gpu: Gpu,
    pub(crate) kernels: Vec<CompiledKernel>,
    marker: PhantomData<(I, O)>,
}

impl<I: StorageType, O: StorageType> CompiledPipeline<I, O> {
    pub(crate) fn new(gpu: &Gpu, kernels: Vec<Kernel>) -> Result<Self> {
        assert!(
            !kernels.is_empty(),
            "a compiled pipeline requires at least one kernel"
        );

        let kernels = kernels
            .into_iter()
            .enumerate()
            .map(|(index, kernel)| CompiledKernel::compile(gpu.device(), kernel, index))
            .collect::<Result<_>>()?;

        Ok(Self {
            gpu: gpu.clone(),
            kernels,
            marker: PhantomData,
        })
    }

    /// allocate an output buffer and submit the work. readback is explicit
    ///
    /// ```
    /// use pleasant::{Gpu, Pipeline, Result};
    /// fn main() -> Result<()> {
    ///     let gpu = Gpu::try_new()?;
    ///     let input = gpu.upload(&[1u32, 2, 3, 4])?;
    ///
    ///     let double = Pipeline::<u32>::new().map(|x| x * 2).compile(&gpu)?;
    ///
    ///     let output = double.try_run(&input)?;
    ///
    ///     assert_eq!(output.try_readback()?, [2, 4, 6, 8]);
    ///
    ///     Ok(())
    /// }
    /// ```
    pub fn try_run(&self, input: &Buffer<I>) -> Result<Buffer<O>> {
        ensure!(
            input.belongs_to(&self.gpu),
            "input and pipeline belong to different GPU devices"
        );

        let output = self.gpu.allocate(input.len())?;

        self.try_run_into(input, &output)?;

        Ok(output)
    }

    /// submit work into a caller provided buffer without waiting for completion
    pub fn try_run_into(&self, input: &Buffer<I>, output: &Buffer<O>) -> Result<()> {
        self.prepare(input, output)?.run()
    }

    /// bind distinct, equal length buffers on this device for repeated execution
    pub fn prepare(&self, input: &Buffer<I>, output: &Buffer<O>) -> Result<ExecutionPlan> {
        ensure!(
            input.belongs_to(&self.gpu) && output.belongs_to(&self.gpu),
            "buffer and pipeline belong to different GPU devices"
        );

        ensure!(
            input.len() == output.len(),
            "expected {} output elements, received {}",
            input.len(),
            output.len()
        );

        ensure!(
            input.raw() != output.raw(),
            "a map requires distinct input and output buffers"
        );

        let [compiled] = self.kernels.as_slice() else {
            bail!(
                "expected a single map kernel, received {}",
                self.kernels.len()
            );
        };

        compiled.prepare_map(&self.gpu, input, output)
    }

    pub fn wgsl(&self) -> impl ExactSizeIterator<Item = &str> {
        self.kernels
            .iter()
            .map(|compiled| compiled.kernel.source.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pipeline;

    #[test]
    fn simple_map() -> Result<()> {
        let gpu = Gpu::try_new()?;
        let input = gpu.upload(&[1u32, 2, 3, 4])?;

        let double = Pipeline::<u32>::new().map(|x| x * 2).compile(&gpu)?;

        let output = double.try_run(&input)?;

        assert_eq!(output.try_readback()?, [2, 4, 6, 8]);
        assert_eq!(input.try_readback()?, [1, 2, 3, 4]);

        Ok(())
    }

    #[test]
    fn fused_map_handles_empty_and_partial_workgroups() -> Result<()> {
        let gpu = Gpu::try_new()?;

        let compiled = Pipeline::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x * 4)
            .map(|x| x + 1)
            .compile(&gpu)?;

        for n in [0, 1, 255, 256, 257, 513, 10_001] {
            let values = (0..n).collect::<Vec<_>>();
            let input = gpu.upload(&values)?;
            let output = gpu.allocate(values.len())?;

            let plan = compiled.prepare(&input, &output)?;

            assert_eq!(plan.dispatch_count(), usize::from(n != 0));

            plan.run()?;

            let expected = values.iter().map(|x| (x & 255) * 4 + 1).collect::<Vec<_>>();

            assert_eq!(output.try_readback()?, expected);
        }

        Ok(())
    }

    #[test]
    fn run_into_classifies_bytes_with_float_output() -> Result<()> {
        let gpu = Gpu::try_new()?;
        let input = gpu.upload(&[34u32, 92, 65, 0, 34])?;
        let output = gpu.allocate::<f32>(input.len())?;

        let classify = Pipeline::<u32>::new()
            .map(|x| ([x.eq(34), x.eq(92)], x))
            .map(|([quote, escape], _)| quote.select(1.0f32, escape.select(2.0f32, 0.0)))
            .compile(&gpu)?;

        classify.try_run_into(&input, &output)?;

        assert_eq!(output.try_readback()?, [1.0, 2.0, 0.0, 0.0, 1.0]);

        Ok(())
    }

    #[test]
    fn reusable_plan_outlives_compiled_pipeline() -> Result<()> {
        let gpu = Gpu::try_new()?;
        let input = gpu.upload(&[1i32, 2, 3])?;
        let output = gpu.allocate(3)?;

        let plan = Pipeline::<i32>::new()
            .map(|x| -x)
            .compile(&gpu)?
            .prepare(&input, &output)?;

        plan.run()?;

        assert_eq!(output.try_readback()?, [-1, -2, -3]);

        input.write(&[-4, 5, -6])?;
        plan.run()?;

        assert_eq!(output.try_readback()?, [4, -5, 6]);

        Ok(())
    }

    #[test]
    fn chain_gpu_buffers_and_batch_plans() -> Result<()> {
        let gpu = Gpu::try_new()?;
        let input = gpu.upload(&[1u32, 2, 3, 4])?;

        let double = Pipeline::<u32>::new().map(|x| x * 2).compile(&gpu)?;
        let square = Pipeline::<u32>::new().map(|x| x * x).compile(&gpu)?;

        let intermediate = double.try_run(&input)?;

        let output = square.try_run(&intermediate)?;

        assert_eq!(output.try_readback()?, [4, 16, 36, 64]);

        let first = double.prepare(&input, &intermediate)?;
        let second = square.prepare(&intermediate, &output)?;

        input.write(&[5, 6, 7, 8])?;

        gpu.submit(|encoder| {
            first.encode(encoder);
            second.encode(encoder);
        })?;

        assert_eq!(output.try_readback()?, [100, 144, 196, 256]);

        Ok(())
    }

    #[test]
    fn rejects_invalid_buffers() -> Result<()> {
        let gpu = Gpu::try_new()?;

        let compiled = Pipeline::<u32>::new().compile(&gpu)?;

        let input = gpu.allocate(3)?;

        let other = Gpu::try_new()?.allocate(3)?;
        let short = gpu.allocate(2)?;

        assert!(
            compiled
                .prepare(&input, &input)
                .unwrap_err()
                .to_string()
                .contains("distinct input and output")
        );

        assert!(
            compiled
                .prepare(&input, &short)
                .unwrap_err()
                .to_string()
                .contains("expected 3 output elements, received 2")
        );

        assert!(
            compiled
                .prepare(&input, &other)
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );

        assert!(
            compiled
                .try_run(&other)
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );

        Ok(())
    }

    #[test]
    fn large_map_spans_dispatch_rows() -> Result<()> {
        let gpu = Gpu::try_new()?;

        let compiled = Pipeline::<u32>::new().map(|x| x + 1).compile(&gpu)?;

        let limit = gpu.device().limits().max_compute_workgroups_per_dimension;
        let n = (limit as usize + 1) * 256 + 1;

        let input = gpu.allocate::<u32>(n)?;

        gpu.queue().write_buffer(
            input.raw(),
            ((n - 1) * 4) as u64,
            bytemuck::bytes_of(&41u32),
        );

        let output = gpu.allocate(n)?;

        let plan = compiled.prepare(&input, &output)?;

        assert_eq!(plan.dispatch_count(), 1);

        plan.run()?;

        let values = output.try_readback()?;

        assert_eq!(values[n - 1], 42);
        assert!(values[..n - 1].iter().all(|&v| v == 1));

        Ok(())
    }

    #[test]
    fn fused_maps_compile_to_one_kernel() -> Result<()> {
        let gpu = Gpu::try_new()?;

        let pipeline = Pipeline::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x * 4)
            .map(|x| x + 1);

        let compiled = pipeline.compile(&gpu)?;

        assert_eq!(compiled.wgsl().collect::<Vec<_>>(), [pipeline.wgsl()]);

        Ok(())
    }
}
