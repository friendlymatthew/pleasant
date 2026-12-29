use anyhow::{Context, Result};
use std::sync::Arc;

use crate::{
    Buffer, Gpu, StorageType,
    buffer::Allocation,
    execution::{Dispatch, linear_grid},
    gpu::capture_errors,
    input::BoundInput,
    layout::KernelLayout,
};

#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    pub source: String,
    pub layout: KernelLayout,

    pub workgroup_size: u32,
    pub items_per_thread: u32,
    pub blocks_per_workgroup: u32,
}

pub(crate) fn checked_element_count(workgroup_size: u32, items_per_thread: u32) -> u32 {
    assert!(workgroup_size > 0, "workgroup size must be positive");
    assert!(items_per_thread > 0, "items per thread must be positive");

    workgroup_size
        .checked_mul(items_per_thread)
        .expect("element count exceeds u32")
}

impl Kernel {
    pub(crate) fn compile(self, gpu: &Gpu, label: &'static str) -> Result<CompiledKernel> {
        #[cfg(test)]
        if let Some(dir) = std::env::var_os("PLEASANT_SPIRV_DIR") {
            self.export_spirv(label, std::path::Path::new(&dir))
                .with_context(|| format!("failed to export SPIR-V for {label}"))?;
        }

        let device = gpu.device();
        #[cfg(target_os = "linux")]
        let _compiling = crate::gpu::compiling();

        let module = capture_errors(device, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(self.source.as_str().into()),
            })
        })
        .with_context(|| format!("failed to create shader module for {label}"))?;

        let layout = capture_errors(device, || self.layout.pipeline_layout(device, label))
            .with_context(|| format!("failed to create pipeline layout for {label}"))?;
        let pipeline = capture_errors(device, || {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .with_context(|| format!("failed to create compute pipeline for {label}"))?;

        Ok(CompiledKernel {
            label,
            pipeline,
            kernel: Arc::new(self),
        })
    }

    // exercise naga's spir-v writer even when tests run on metal
    #[cfg(test)]
    fn export_spirv(&self, label: &str, dir: &std::path::Path) -> Result<()> {
        use naga::{back::spv, valid::Validator};
        use std::hash::{DefaultHasher, Hash, Hasher};

        let module = naga::front::wgsl::parse_str(&self.source)?;
        let info = Validator::new(
            naga::valid::ValidationFlags::all(),
            spv::supported_capabilities(),
        )
        .validate(&module)?;
        let options = spv::Options {
            lang_version: (1, 6),
            ..Default::default()
        };
        let pipeline = spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        };
        let words = spv::write_vec(&module, &info, &options, Some(&pipeline))?;
        let mut hash = DefaultHasher::new();
        words.hash(&mut hash);
        let name = format!("{label}-{:016x}.spv", hash.finish());
        std::fs::write(dir.join(name), bytemuck::cast_slice(&words))?;
        Ok(())
    }

    pub(crate) fn elements_per_workgroup(&self) -> u32 {
        checked_element_count(self.workgroup_size, self.items_per_thread)
    }

    // packed kernels can write several block summaries in one workgroup
    pub(crate) fn elements_per_block(&self) -> u32 {
        self.elements_per_workgroup() / self.blocks_per_workgroup
    }

    pub(crate) fn summary_count(&self, len: usize) -> usize {
        len.div_ceil(self.elements_per_block() as usize)
    }
}

#[derive(Debug)]
pub(crate) struct CompiledKernel {
    label: &'static str,
    pipeline: wgpu::ComputePipeline,
    kernel: Arc<Kernel>,
}

impl CompiledKernel {
    pub(crate) fn summary_count(&self, len: usize) -> usize {
        self.kernel.summary_count(len)
    }

    pub(crate) fn prepare_dispatch<O: StorageType>(
        &self,
        gpu: &Gpu,
        input: &[BoundInput<'_>],
        output: &Buffer<O>,
    ) -> Result<Dispatch> {
        self.bind_dispatch(gpu, input[0].len, input, &[&output.allocation])
    }

    // propagation runs over the output length, while its input holds only
    // one offset per block. Local scans also bind a second writable buffer
    pub(crate) fn bind_dispatch(
        &self,
        gpu: &Gpu,
        len: usize,
        input: &[BoundInput<'_>],
        outputs: &[&Allocation],
    ) -> Result<Dispatch> {
        let device = gpu.device();
        let grid = linear_grid(
            len,
            self.kernel.elements_per_workgroup(),
            device.limits().max_compute_workgroups_per_dimension,
        )?;

        let bindings = self.kernel.layout.bind_group(
            device,
            &self.pipeline.get_bind_group_layout(0),
            len,
            input,
            outputs,
        )?;

        Ok(Dispatch {
            label: self.label,
            kernel: self.kernel.clone(),
            pipeline: self.pipeline.clone(),
            bindings,
            workgroups: grid,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Expression, Monoid, monoid};
    use crate::{execution::Commands, graph::Operation, reduction::ReduceConfig, types::Type};
    use crate::{graph::ComputeGraphBuilder, input::InputBinding};

    #[test]
    #[should_panic(expected = "workgroup size must be positive")]
    fn rejects_empty_workgroups() {
        checked_element_count(0, 1);
    }

    #[test]
    #[should_panic(expected = "element count exceeds u32")]
    fn rejects_overflowing_blocks() {
        checked_element_count(1 << 31, 2);
    }

    #[test]
    fn packed_reduction_counts_one_summary_per_logical_block() {
        let config = ReduceConfig {
            workgroup_size: 32,
            items_per_thread: 2,
        };
        let kernel = Expression::<u8>::new()
            .reduce(monoid::SumU8)
            .initial_kernel(config, vec![InputBinding::Element(Type::U8)]);

        assert_eq!(kernel.elements_per_workgroup(), 256);
        assert_eq!(kernel.elements_per_block(), 64);

        assert_eq!(kernel.summary_count(0), 0);
        assert_eq!(kernel.summary_count(65), 2);
        assert_eq!(kernel.summary_count(256), 4);
        assert_eq!(kernel.summary_count(257), 5);
    }

    #[test]
    fn compiles_type_changing_maps_only_in_the_initial_pass() -> Result<()> {
        let gpu = Gpu::new()?;
        let reduction = Expression::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x.eq(34).select(2.0f32, 1.0f32))
            .reduce(monoid::ProductF32);

        let initial = reduction.initial_kernel(
            ReduceConfig::default(),
            vec![InputBinding::Element(Type::U32)],
        );
        let partial = reduction.partial_kernel(ReduceConfig::default());
        assert!(initial.source.contains("transform(input[i])"));
        assert!(!partial.source.contains("transform"));

        assert_eq!(initial.layout.inputs, [InputBinding::Element(Type::U32)]);
        assert_eq!(initial.layout.outputs, [Type::F32]);
        assert_eq!(partial.layout.inputs, [InputBinding::Element(Type::F32)]);
        assert_eq!(partial.layout.outputs, initial.layout.outputs);

        assert_eq!(initial.elements_per_block(), 1024);
        assert_eq!(partial.elements_per_block(), 1024);
        assert_eq!(reduction.identity(), 1.0);

        let mut values = vec![0u32; 2051];
        values[0] = 34;
        values[1024] = 290;
        values[2050] = 34;

        let output = Buffer::from_slice(&gpu, &values)?
            .iter()
            .map(|x| x & 255)
            .map(|x| x.eq(34).select(2.0f32, 1.0f32))
            .reduce(monoid::ProductF32)
            .run()?;

        assert_eq!(output.to_vec()?, [8.0]);

        Ok(())
    }

    #[test]
    fn each_reduction_pass_uses_its_own_block_size() -> Result<()> {
        let gpu = Gpu::new()?;
        let reduction = Expression::<u32>::new()
            .map(|x| x + 1)
            .reduce(monoid::SumU32);

        let initial = ReduceConfig {
            workgroup_size: 4,
            items_per_thread: 4,
        };
        let partial = ReduceConfig {
            items_per_thread: 1,
            ..initial
        };

        let input = Buffer::from_slice(&gpu, &[1u32; 65])?;
        let output = Buffer::<u32>::zeros(&gpu, 1)?;
        let mut builder = ComputeGraphBuilder::new(&gpu);
        builder.push(
            "reduce",
            None,
            reduction.prepare_with_configs(
                &gpu,
                &[BoundInput::new(&input)],
                &output,
                initial,
                partial,
            )?,
        );
        let plan = builder.finish(output.clone());

        // the initial pass consumes 16 inputs per group, then each group reduces four
        // 65 -> 5 -> 2 -> 1
        assert_eq!(plan.dispatch_count(), 3);

        plan.run()?;

        assert_eq!(output.to_vec()?, [130]);

        Ok(())
    }

    #[test]
    fn compiles_custom_monoid_with_nondefault_config() -> Result<()> {
        struct FirstNonzero;

        impl Monoid for FirstNonzero {
            type Element = u32;

            fn identity(&self) -> u32 {
                0
            }

            fn combine<'a>(&self, lhs: Expr<'a, u32>, rhs: Expr<'a, u32>) -> Expr<'a, u32> {
                lhs.eq(0).select(rhs, lhs)
            }
        }

        let gpu = Gpu::new()?;
        let reduction = Expression::<u32>::new().reduce(FirstNonzero);
        let config = ReduceConfig {
            workgroup_size: 64,
            items_per_thread: 2,
        };

        let initial = reduction.initial_kernel(config, vec![InputBinding::Element(Type::U32)]);
        let partial = reduction.partial_kernel(config);
        for source in [&initial.source, &partial.source] {
            assert!(source.contains("select(arg0, arg1,"));
            assert!(source.contains("@workgroup_size(64)"));
            assert!(source.contains("block * 128u + lane * 2u"));
        }

        assert_eq!(initial.elements_per_block(), 128);
        assert_eq!(partial.elements_per_block(), 128);
        assert_eq!(reduction.identity(), 0);

        let mut values = vec![0u32; 128 * 128 + 1];
        values[129] = 7;
        values[130] = 8;
        values[256] = 9;
        values[128 * 128] = 10;

        let input = Buffer::from_slice(&gpu, &values)?;
        let output = Buffer::zeros(&gpu, 1)?;
        let mut builder = ComputeGraphBuilder::new(&gpu);
        builder.push(
            "reduce",
            None,
            reduction.prepare_with_configs(
                &gpu,
                &[BoundInput::new(&input)],
                &output,
                config,
                config,
            )?,
        );
        let plan = builder.finish(output.clone());

        assert_eq!(plan.dispatch_count(), 3);

        plan.run()?;

        assert_eq!(output.to_vec()?, [7]);

        Ok(())
    }

    #[test]
    fn built_in_reductions_match_cpu_results() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[7i32, 3, -2, 6])?;
        let pipeline = input.iter();

        for (reduction, expected) in [
            (pipeline.reduce(monoid::SumI32), 14),
            (pipeline.reduce(monoid::ProductI32), -252),
            (pipeline.reduce(monoid::MinI32), -2),
            (pipeline.reduce(monoid::MaxI32), 7),
            (pipeline.reduce(monoid::BitAndI32), 7 & 3 & -2 & 6),
            (pipeline.reduce(monoid::BitOrI32), 7 | 3 | -2 | 6),
            (pipeline.reduce(monoid::BitXorI32), 7 ^ 3 ^ -2 ^ 6),
        ] {
            let output = reduction.run()?;

            assert_eq!(output.len(), 1);
            assert_eq!(output.to_vec()?, [expected]);
        }

        Ok(())
    }

    #[test]
    fn fused_sum_at_block_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;

        let block = ReduceConfig::default().elements_per_block() as usize;

        for (len, passes) in [
            (0, 0),
            (1, 1),
            (block - 1, 1),
            (block, 1),
            (block + 1, 2),
            (block * block, 2),
            (block * block + 1, 3),
        ] {
            let values = (0..len).map(|i| (i % 31) as u32).collect::<Vec<_>>();
            let expected = values.iter().map(|x| (x + 1) * 2).sum::<u32>();

            let input = Buffer::from_slice(&gpu, &values)?;
            let output = Buffer::from_slice(&gpu, &[u32::MAX])?;
            let plan = input
                .iter()
                .map(|x| x + 1)
                .map(|x| x * 2)
                .reduce(monoid::SumU32)
                .compile_into(&output)?;

            assert_eq!(plan.dispatch_count(), passes, "length {len}");

            let shaders = plan.shaders().collect::<Vec<_>>();
            assert_eq!(shaders.len(), passes);
            for (i, (label, wgsl)) in shaders.into_iter().enumerate() {
                let expected_label = if i == 0 {
                    "pleasant initial reduction"
                } else {
                    "pleasant partial reduction"
                };
                assert_eq!(label, expected_label);
                assert_eq!(wgsl.contains("fn transform("), i == 0);
            }
            assert_eq!(output.to_vec()?, [u32::MAX]);
            plan.run()?;

            assert_eq!(output.to_vec()?, [expected], "length {len}");
        }

        Ok(())
    }

    #[test]
    fn reduction_spans_multiple_dispatch_rows() -> Result<()> {
        let gpu = Gpu::new()?;
        let config = ReduceConfig {
            workgroup_size: 4,
            items_per_thread: 1,
        };

        let limit = gpu.device().limits().max_compute_workgroups_per_dimension as usize;
        let len = (limit + 1) * config.elements_per_block() as usize + 1;
        let input = Buffer::from_slice(&gpu, &vec![1u32; len])?;

        let reduction = Expression::<u32>::new().reduce(monoid::SumU32);
        let output = Buffer::zeros(&gpu, 1)?;
        let commands = reduction.prepare_with_configs(
            &gpu,
            &[BoundInput::new(&input)],
            &output,
            config,
            config,
        )?;
        gpu.submit(|encoder| commands.encode(encoder))?;

        assert_eq!(output.to_vec()?, [len as u32]);

        Ok(())
    }

    #[test]
    fn graph_replays_copy_before_compute() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[0u32])?;
        let output = Buffer::<u32>::zeros(&gpu, 1)?;
        let double = Expression::<u32>::new().map(|x| x * 2);
        let copy = Commands::copy_identity(&gpu, 7u32, &input)?;
        let compute = double.prepare(&gpu, &[BoundInput::new(&input)], &output)?;

        let mut builder = ComputeGraphBuilder::new(&gpu);
        builder.push("copy", None, copy);
        builder.push("map", None, compute);
        let graph = builder.finish(output.clone());

        assert_eq!(graph.dispatch_count(), 1);
        for value in [11, 23] {
            input.copy_from_slice(&[value])?;
            output.copy_from_slice(&[0])?;
            graph.run()?;
            assert_eq!(output.to_vec()?, [14]);
        }
        Ok(())
    }

    #[test]
    fn empty_reduction_encodes_identity_on_every_run() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u32>::zeros(&gpu, 0)?;
        let output = Buffer::from_slice(&gpu, &[42.0f32])?;

        let plan = input
            .iter()
            .map(|x| x.eq(0).select(9.0f32, 2.0f32))
            .reduce(monoid::ProductF32)
            .compile_into(&output)?;

        assert_eq!(plan.dispatch_count(), 0);
        assert_eq!(output.to_vec()?, [42.0]);

        plan.run()?;

        assert_eq!(output.to_vec()?, [1.0]);

        output.copy_from_slice(&[99.0])?;

        let double = output.iter().map(|x| x * 2.0);
        let result = Buffer::zeros(&gpu, 1)?;
        let next = double.compile_into(&result)?;

        gpu.submit(|encoder| {
            plan.encode(encoder);
            next.encode(encoder);
        })?;

        assert_eq!(result.to_vec()?, [2.0]);

        Ok(())
    }

    #[test]
    fn reusable_reduction_keeps_intermediates_alive() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &vec![2i32; 2049])?;
        let output = Buffer::zeros(&gpu, 1)?;

        let plan = input.iter().reduce(monoid::SumI32).compile_into(&output)?;

        plan.run()?;

        assert_eq!(output.to_vec()?, [4098]);

        input.copy_from_slice(&vec![-3; 2049])?;

        gpu.submit(|encoder| plan.encode(encoder))?;

        assert_eq!(output.to_vec()?, [-6147]);

        Ok(())
    }

    #[test]
    fn reduction_validates_caller_provided_buffers() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let output = Buffer::zeros(&gpu, 1)?;
        let compiled = input.iter().reduce(monoid::SumU32);

        compiled.compile_into(&output)?.run()?;

        assert_eq!(output.to_vec()?, [6]);

        for len in [0, 3] {
            let wrong = Buffer::zeros(&gpu, len)?;
            let error = compiled.compile_into(&wrong).unwrap_err();

            assert!(error.to_string().contains("expected 1 output"));
        }

        let foreign = Buffer::zeros(&Gpu::new()?, 1)?;

        assert!(
            compiled
                .compile_into(&foreign)
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );
        assert!(
            output
                .iter()
                .reduce(monoid::SumU32)
                .compile_into(&output)
                .unwrap_err()
                .to_string()
                .contains("distinct input and output")
        );

        Ok(())
    }

    #[test]
    fn floating_point_extrema_preserve_the_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let empty = Buffer::<f32>::zeros(&gpu, 0)?;
        let input = Buffer::from_slice(&gpu, &[3.0f32, 6.0])?;
        let negative = Buffer::from_slice(&gpu, &[-3.0f32, -6.0])?;
        assert_eq!(
            empty.iter().reduce(monoid::MinF32).run()?.to_vec()?,
            [f32::INFINITY]
        );
        assert_eq!(
            empty.iter().reduce(monoid::MaxF32).run()?.to_vec()?,
            [f32::NEG_INFINITY]
        );
        assert_eq!(input.iter().reduce(monoid::MinF32).run()?.to_vec()?, [3.0]);
        assert_eq!(
            negative.iter().reduce(monoid::MaxF32).run()?.to_vec()?,
            [-3.0]
        );

        Ok(())
    }

    #[test]
    fn simple_map() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;

        let double = input.iter().map(|x| x * 2);

        let output = double.run()?;

        assert_eq!(output.to_vec()?, [2, 4, 6, 8]);
        assert_eq!(input.to_vec()?, [1, 2, 3, 4]);

        Ok(())
    }

    #[test]
    fn fused_map_handles_empty_and_partial_workgroups() -> Result<()> {
        let gpu = Gpu::new()?;

        for n in [0, 1, 255, 256, 257, 513, 10_001] {
            let values = (0..n).collect::<Vec<u32>>();
            let input = Buffer::from_slice(&gpu, &values)?;
            let output = Buffer::zeros(&gpu, values.len())?;

            let plan = input
                .iter()
                .map(|x| x & 255)
                .map(|x| x * 4)
                .map(|x| x + 1)
                .compile_into(&output)?;

            assert_eq!(plan.dispatch_count(), usize::from(n != 0));

            plan.run()?;

            let expected = values.iter().map(|x| (x & 255) * 4 + 1).collect::<Vec<_>>();

            assert_eq!(output.to_vec()?, expected);
        }

        Ok(())
    }

    #[test]
    fn run_into_classifies_bytes_with_float_output() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[34u32, 92, 65, 0, 34])?;
        let output = Buffer::<f32>::zeros(&gpu, input.len())?;

        input
            .iter()
            .map(|x| ([x.eq(34), x.eq(92)], x))
            .map(|([quote, escape], _)| quote.select(1.0f32, escape.select(2.0f32, 0.0)))
            .compile_into(&output)?
            .run()?;

        assert_eq!(output.to_vec()?, [1.0, 2.0, 0.0, 0.0, 1.0]);

        Ok(())
    }

    #[test]
    fn reusable_plan_outlives_compiled_pipeline() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1i32, 2, 3])?;
        let output = Buffer::zeros(&gpu, 3)?;

        let plan = input.iter().map(|x| -x).compile_into(&output)?;

        plan.run()?;

        assert_eq!(output.to_vec()?, [-1, -2, -3]);

        input.copy_from_slice(&[-4, 5, -6])?;
        plan.run()?;

        assert_eq!(output.to_vec()?, [4, -5, 6]);

        Ok(())
    }

    #[test]
    fn chain_gpu_buffers_and_batch_plans() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;

        let double = input.iter().map(|x| x * 2);

        let intermediate = double.run()?;

        let square = intermediate.iter().map(|x| x * x);
        let output = square.run()?;

        assert_eq!(output.to_vec()?, [4, 16, 36, 64]);

        let first = double.compile_into(&intermediate)?;
        let second = square.compile_into(&output)?;

        input.copy_from_slice(&[5, 6, 7, 8])?;

        gpu.submit(|encoder| {
            first.encode(encoder);
            second.encode(encoder);
        })?;

        assert_eq!(output.to_vec()?, [100, 144, 196, 256]);

        Ok(())
    }

    #[test]
    fn rejects_invalid_buffers() -> Result<()> {
        let gpu = Gpu::new()?;

        let input = Buffer::<u32>::zeros(&gpu, 3)?;
        let compiled = input.iter();

        let other = Buffer::zeros(&Gpu::new()?, 3)?;
        let short = Buffer::zeros(&gpu, 2)?;

        assert!(
            compiled
                .compile_into(&input)
                .unwrap_err()
                .to_string()
                .contains("distinct input and output")
        );

        assert!(
            compiled
                .compile_into(&short)
                .unwrap_err()
                .to_string()
                .contains("expected 3 output elements, received 2")
        );

        assert!(
            compiled
                .compile_into(&other)
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );

        assert!(
            other
                .iter()
                .compile_into(&input)
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );

        Ok(())
    }

    #[test]
    fn large_map_spans_dispatch_rows() -> Result<()> {
        let gpu = Gpu::new()?;

        let limit = gpu.device().limits().max_compute_workgroups_per_dimension;
        let n = (limit as usize + 1) * 256 + 1;

        let input = Buffer::<u32>::zeros(&gpu, n)?;

        gpu.queue().write_buffer(
            input.raw(),
            ((n - 1) * 4) as u64,
            bytemuck::bytes_of(&41u32),
        );

        let output = Buffer::zeros(&gpu, n)?;

        let plan = input
            .iter()
            .enumerate()
            .map(|(i, x)| i + x + 1)
            .compile_into(&output)?;

        assert_eq!(plan.dispatch_count(), 1);

        plan.run()?;

        let values = output.to_vec()?;

        assert_eq!(values[n - 1], n as u32 + 41);
        assert!(
            values[..n - 1]
                .iter()
                .enumerate()
                .all(|(i, &v)| v == i as u32 + 1)
        );

        Ok(())
    }

    #[test]
    fn fused_maps_compile_to_one_kernel() -> Result<()> {
        let gpu = Gpu::new()?;

        let input = Buffer::from_slice(&gpu, &[257u32, 2])?;
        let graph = input
            .iter()
            .map(|x| x & 255)
            .map(|x| x * 4)
            .map(|x| x + 1)
            .compile()?;
        assert_eq!(graph.dispatch_count(), 1);
        let output = graph.run()?;
        assert_eq!(output.to_vec()?, [5, 9]);
        Ok(())
    }

    #[test]
    fn packed_maps_preserve_width_and_replace_existing_words() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..=255u8).chain([0, 255, 1]).collect::<Vec<_>>();
        let input = Buffer::from_slice(&gpu, &values)?;
        let output = Buffer::from_slice(&gpu, &vec![255u8; values.len()])?;
        input
            .iter()
            .map(|x| x + 1)
            .map(|x| x.reverse_bits() ^ x.leading_zeros() ^ x.trailing_zeros() ^ (x >> 9))
            .compile_into(&output)?
            .run()?;
        assert_eq!(
            output.to_vec()?,
            values
                .iter()
                .map(|x| {
                    let y = x.wrapping_add(1);
                    y.reverse_bits() ^ y.leading_zeros() as u8 ^ y.trailing_zeros() as u8 ^ (y >> 1)
                })
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn packed_words_cover_tails_and_keep_logical_indices() -> Result<()> {
        let gpu = Gpu::new()?;
        let map = Expression::<u8>::new()
            .zip::<u16>(1)
            .enumerate()
            .map(|(i, (x, y))| i.eq(1024).select(77u8, y.eq(99).select(x, 0)))
            .kernel(vec![
                InputBinding::Element(Type::U8),
                InputBinding::Element(Type::U16),
            ]);
        let shader = map.source;
        assert!(!shader.contains("atomic"));
        assert_eq!(shader.matches("output[word] =").count(), 1);
        assert_eq!(shader.matches("input[word]").count(), 1);
        for len in [0, 1, 2, 3, 4, 1023, 1024, 1025, 1026, 1027] {
            let bytes = Buffer::from_slice(&gpu, &vec![42u8; len])?;
            let flags = Buffer::from_slice(&gpu, &vec![99u16; len])?;
            let mut expected = vec![42u8; len];
            if len > 1024 {
                expected[1024] = 77;
            }
            assert_eq!(
                bytes
                    .iter()
                    .zip(&flags.iter())
                    .enumerate()
                    .map(|(i, (x, y))| i.eq(1024).select(77u8, y.eq(99).select(x, 0)))
                    .run()?
                    .to_vec()?,
                expected
            );
        }
        Ok(())
    }
}
