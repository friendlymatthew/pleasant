use anyhow::{Context, Result, ensure};
use std::marker::PhantomData;

use crate::{
    Buffer, ExecutionPlan, Gpu, InputShape, StorageType,
    execution::{Dispatch, linear_grid},
    gpu::capture_errors,
    input::Input,
    types::Type,
};

#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    pub source: String,
    pub inputs: Vec<Type>,
    pub outputs: Vec<Type>,
    pub workgroup_size: u32,
    pub items_per_thread: u32,
    // Scans and reductions produce one summary per logical block. A workgroup
    // owns enough adjacent blocks to write a complete word of summaries.
    pub blocks_per_workgroup: u32,
}

pub(crate) fn checked_block_size(workgroup_size: u32, items_per_thread: u32) -> u32 {
    assert!(workgroup_size > 0, "workgroup size must be positive");
    assert!(items_per_thread > 0, "items per thread must be positive");

    workgroup_size
        .checked_mul(items_per_thread)
        .expect("block size exceeds u32")
}

impl Kernel {
    fn needs_lengths(&self) -> bool {
        self.inputs.iter().any(|ty| ty.packed_bits().is_some())
    }

    fn pipeline_layout(&self, device: &wgpu::Device, label: &str) -> wgpu::PipelineLayout {
        use wgpu::BufferBindingType::{Storage, Uniform};

        let entries = self
            .inputs
            .iter()
            .map(|_| Storage { read_only: true })
            .chain(self.outputs.iter().map(|_| Storage { read_only: false }))
            .chain(self.needs_lengths().then_some(Uniform))
            .enumerate()
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&group)],
            ..Default::default()
        })
    }

    pub(crate) fn block_size(&self) -> u32 {
        checked_block_size(self.workgroup_size, self.items_per_thread) / self.blocks_per_workgroup
    }
}

#[derive(Debug)]
struct CompiledKernel {
    pipeline: wgpu::ComputePipeline,
    kernel: Kernel,
}

impl CompiledKernel {
    fn prepare_dispatch<O: StorageType>(
        &self,
        gpu: &Gpu,
        input: &[Input<'_>],
        output: &Buffer<O>,
    ) -> Result<Dispatch> {
        self.bind_dispatch(gpu, input[0].len, input, &[output])
    }

    // propagation runs over the output length, while its input holds only
    // one offset per block. Local scans also bind a second writable buffer
    fn bind_dispatch<O: StorageType>(
        &self,
        gpu: &Gpu,
        len: usize,
        input: &[Input<'_>],
        outputs: &[&Buffer<O>],
    ) -> Result<Dispatch> {
        ensure!(
            self.kernel
                .inputs
                .iter()
                .copied()
                .eq(input.iter().map(|input| input.ty))
                && self.kernel.outputs.len() == outputs.len()
                && self.kernel.outputs.iter().all(|ty| *ty == O::TYPE),
            "kernel types do not match the input and output buffers"
        );

        let device = gpu.device();
        let grid = linear_grid(
            len,
            checked_block_size(self.kernel.workgroup_size, self.kernel.items_per_thread),
            device.limits().max_compute_workgroups_per_dimension,
        )?;

        let mut entries = input
            .iter()
            .map(|item| item.raw)
            .chain(outputs.iter().map(|buffer| buffer.raw()))
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();

        // Packed words include padding. Supply the dispatch and logical input lengths.
        let params_buffer;
        if self.kernel.needs_lengths() {
            use wgpu::util::DeviceExt;

            let mut lengths = vec![u32::try_from(len)?];
            for item in input {
                lengths.push(u32::try_from(item.len)?);
            }
            params_buffer = capture_errors(device, || {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pleasant dispatch parameters"),
                    contents: bytemuck::cast_slice(&lengths),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })?;
            entries.push(wgpu::BindGroupEntry {
                binding: entries.len() as u32,
                resource: params_buffer.as_entire_binding(),
            });
        }

        let bindings = capture_errors(device, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pleasant dispatch"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        })
        .context("failed to create the dispatch bind group")?;

        Ok(Dispatch {
            pipeline: self.pipeline.clone(),
            bindings,
            workgroups: grid,
        })
    }

    fn compile(device: &wgpu::Device, kernel: Kernel, label: &str) -> Result<Self> {
        let module = capture_errors(device, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(kernel.source.as_str().into()),
            })
        })
        .with_context(|| format!("failed to create shader module for {label}"))?;

        let layout = capture_errors(device, || kernel.pipeline_layout(device, label))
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

        Ok(Self { pipeline, kernel })
    }
}

#[derive(Debug)]
enum CompiledOperation<O> {
    FindPrevious {
        transform: Option<CompiledKernel>,
        summarize: CompiledKernel,
        search: CompiledKernel,
    },
    Map {
        kernel: CompiledKernel,
    },
    PrefixScan {
        initial: CompiledKernel,
        totals: CompiledKernel,
        propagate: CompiledKernel,
    },
    Reduce {
        initial: CompiledKernel,
        partial: CompiledKernel,
        identity: O,
    },
}

impl<O: StorageType> CompiledOperation<O> {
    fn output_len(&self, input_len: usize) -> usize {
        match self {
            Self::Map { .. } | Self::FindPrevious { .. } | Self::PrefixScan { .. } => input_len,
            Self::Reduce { .. } => 1,
        }
    }

    fn prepare(&self, gpu: &Gpu, input: &[Input<'_>], output: &Buffer<O>) -> Result<ExecutionPlan> {
        match self {
            Self::FindPrevious {
                transform,
                summarize,
                search,
            } => {
                let prepare = match summarize.kernel.inputs[0] {
                    Type::I32 => prepare_find_previous::<i32, O>,
                    Type::U8 => prepare_find_previous::<u8, O>,
                    Type::U16 => prepare_find_previous::<u16, O>,
                    Type::U32 => prepare_find_previous::<u32, O>,
                    Type::F32 => prepare_find_previous::<f32, O>,
                    Type::Bool => unreachable!("booleans cannot be stored"),
                };

                prepare(gpu, input, output, transform.as_ref(), summarize, search)
            }
            Self::Map { kernel } => prepare_map(gpu, input, output, kernel),
            Self::PrefixScan {
                initial,
                totals,
                propagate,
            } => prepare_prefix_scan(gpu, input, output, initial, totals, propagate),
            Self::Reduce {
                initial,
                partial,
                identity,
            } => prepare_reduce(gpu, input, output, initial, partial, *identity),
        }
    }
}

fn prepare_find_previous<T: StorageType, O: StorageType>(
    gpu: &Gpu,
    input: &[Input<'_>],
    output: &Buffer<O>,
    transform: Option<&CompiledKernel>,
    summarize: &CompiledKernel,
    search: &CompiledKernel,
) -> Result<ExecutionPlan> {
    let mut dispatches = Vec::new();
    let mut len = input[0].len;

    if len == 0 {
        return Ok(ExecutionPlan::compute(gpu, dispatches));
    }

    let mapped;
    let values = if let Some(transform) = transform {
        mapped = gpu.allocate::<T>(len)?;
        dispatches.push(transform.prepare_dispatch(gpu, input, &mapped)?);
        Input::new(&mapped)
    } else {
        input[0]
    };

    // the top level fits in one block and never needs a summary of its own
    let width = summarize.kernel.block_size() as usize;
    let mut levels = Vec::new();
    while len > width {
        len = len.div_ceil(width);
        levels.push(gpu.allocate::<T>(len)?);
    }

    // the shader has a fixed layout, so unused levels reuse the first read binding
    let mut bindings = [values; crate::find_previous::LEVELS];
    for (level, summaries) in levels.iter().enumerate() {
        dispatches.push(summarize.prepare_dispatch(gpu, &[bindings[level]], summaries)?);
        bindings[level + 1] = Input::new(summaries);
    }

    dispatches.push(search.prepare_dispatch(gpu, &bindings, output)?);
    Ok(ExecutionPlan::compute(gpu, dispatches))
}

fn prepare_map<O: StorageType>(
    gpu: &Gpu,
    input: &[Input<'_>],
    output: &Buffer<O>,
    kernel: &CompiledKernel,
) -> Result<ExecutionPlan> {
    let mut dispatches = Vec::new();

    if input[0].len != 0 {
        dispatches.push(kernel.prepare_dispatch(gpu, input, output)?);
    }

    Ok(ExecutionPlan::compute(gpu, dispatches))
}

fn prepare_prefix_scan<O: StorageType>(
    gpu: &Gpu,
    input: &[Input<'_>],
    output: &Buffer<O>,
    initial: &CompiledKernel,
    totals: &CompiledKernel,
    propagate: &CompiledKernel,
) -> Result<ExecutionPlan> {
    let mut dispatches = Vec::new();

    if input[0].len != 0 {
        scan_level(
            gpu,
            input,
            output,
            initial,
            totals,
            propagate,
            &mut dispatches,
        )?;
    }

    Ok(ExecutionPlan::compute(gpu, dispatches))
}

fn scan_level<O: StorageType>(
    gpu: &Gpu,
    input: &[Input<'_>],
    output: &Buffer<O>,
    local: &CompiledKernel,
    totals: &CompiledKernel,
    propagate: &CompiledKernel,
    dispatches: &mut Vec<Dispatch>,
) -> Result<()> {
    let groups = input[0].len.div_ceil(local.kernel.block_size() as usize);
    let block_totals = gpu.allocate::<O>(groups)?;

    dispatches.push(local.bind_dispatch(gpu, input[0].len, input, &[output, &block_totals])?);

    if groups > 1 {
        let offsets = gpu.allocate::<O>(groups)?;

        // finish every prefix at the coarser level before reading its offsets
        scan_level(
            gpu,
            &[Input::new(&block_totals)],
            &offsets,
            totals,
            totals,
            propagate,
            dispatches,
        )?;

        dispatches.push(propagate.bind_dispatch(
            gpu,
            output.len(),
            &[Input::new(&offsets)],
            &[output],
        )?);
    }

    Ok(())
}

fn prepare_reduce<O: StorageType>(
    gpu: &Gpu,
    input: &[Input<'_>],
    output: &Buffer<O>,
    initial: &CompiledKernel,
    partial: &CompiledKernel,
    identity: O,
) -> Result<ExecutionPlan> {
    if input[0].len == 0 {
        return ExecutionPlan::copy_identity(gpu, identity, output);
    }

    let mut dispatches = Vec::new();
    let mut previous: Option<Buffer<O>> = None;

    loop {
        let (pass, len) = match &previous {
            None => (initial, input[0].len),
            Some(buffer) => (partial, buffer.len()),
        };

        let groups = len.div_ceil(pass.kernel.block_size() as usize);

        let temporary = if groups > 1 {
            Some(gpu.allocate::<O>(groups)?)
        } else {
            None
        };

        let destination = temporary.as_ref().unwrap_or(output);

        let dispatch = match &previous {
            None => pass.prepare_dispatch(gpu, input, destination)?,
            Some(buffer) => pass.prepare_dispatch(gpu, &[Input::new(buffer)], destination)?,
        };

        dispatches.push(dispatch);

        if groups == 1 {
            break;
        }

        previous = temporary;
    }

    Ok(ExecutionPlan::compute(gpu, dispatches))
}

#[derive(Debug)]
pub struct CompiledPipeline<I: InputShape, O: StorageType> {
    gpu: Gpu,
    operation: CompiledOperation<O>,
    marker: PhantomData<I>,
}

impl<I: InputShape, O: StorageType> CompiledPipeline<I, O> {
    fn new(gpu: &Gpu, operation: CompiledOperation<O>) -> Self {
        Self {
            gpu: gpu.clone(),
            operation,
            marker: PhantomData,
        }
    }

    pub(crate) fn compile_map(gpu: &Gpu, kernel: Kernel) -> Result<Self> {
        let kernel = CompiledKernel::compile(gpu.device(), kernel, "pleasant map")?;

        Ok(Self::new(gpu, CompiledOperation::Map { kernel }))
    }

    pub(crate) fn compile_find_previous(
        gpu: &Gpu,
        transform: Option<Kernel>,
        summarize: Kernel,
        search: Kernel,
    ) -> Result<Self> {
        let device = gpu.device();
        let operation = CompiledOperation::FindPrevious {
            transform: transform
                .map(|kernel| CompiledKernel::compile(device, kernel, "pleasant search transform"))
                .transpose()?,
            summarize: CompiledKernel::compile(device, summarize, "pleasant search summaries")?,
            search: CompiledKernel::compile(device, search, "pleasant find previous")?,
        };

        Ok(Self::new(gpu, operation))
    }

    pub(crate) fn compile_prefix_scan(
        gpu: &Gpu,
        initial: Kernel,
        totals: Kernel,
        propagate: Kernel,
    ) -> Result<Self> {
        let device = gpu.device();

        let operation = CompiledOperation::PrefixScan {
            initial: CompiledKernel::compile(device, initial, "pleasant local prefix scan")?,
            totals: CompiledKernel::compile(
                device,
                totals,
                "pleasant prefix scan of block totals",
            )?,
            propagate: CompiledKernel::compile(
                device,
                propagate,
                "pleasant prefix offset propagation",
            )?,
        };

        Ok(Self::new(gpu, operation))
    }

    pub(crate) fn compile_reduction(
        gpu: &Gpu,
        initial: Kernel,
        partial: Kernel,
        identity: O,
    ) -> Result<Self> {
        let initial = CompiledKernel::compile(gpu.device(), initial, "pleasant initial reduction")?;
        let partial = CompiledKernel::compile(gpu.device(), partial, "pleasant partial reduction")?;

        let operation = CompiledOperation::Reduce {
            initial,
            partial,
            identity,
        };

        Ok(Self::new(gpu, operation))
    }

    /// allocate an output buffer and submit the work. readback is explicit
    ///
    /// ```
    /// use pleasant::{Gpu, Pipeline};
    /// fn main() -> anyhow::Result<()> {
    ///     let gpu = Gpu::new()?;
    ///     let input = gpu.upload(&[1u32, 2, 3, 4])?;
    ///
    ///     let double = Pipeline::<u32>::new().map(|x| x * 2).compile(&gpu)?;
    ///
    ///     let output = double.run(&input)?;
    ///
    ///     assert_eq!(output.readback()?, [2, 4, 6, 8]);
    ///
    ///     Ok(())
    /// }
    /// ```
    pub fn run(&self, input: I::Buffers<'_>) -> Result<Buffer<O>> {
        let bindings = I::bind(&self.gpu, input)?;
        let inputs = bindings.as_ref();

        let output = self
            .gpu
            .allocate(self.operation.output_len(inputs[0].len))?;
        self.operation.prepare(&self.gpu, inputs, &output)?.run()?;

        Ok(output)
    }

    /// submit work to a caller-provided buffer without waiting for completion
    pub fn run_into(&self, input: I::Buffers<'_>, output: &Buffer<O>) -> Result<()> {
        self.prepare(input, output)?.run()
    }

    /// bind equal-length inputs and a distinct output on the pipeline's device
    pub fn prepare(&self, input: I::Buffers<'_>, output: &Buffer<O>) -> Result<ExecutionPlan> {
        let bindings = I::bind(&self.gpu, input)?;
        let inputs = bindings.as_ref();

        ensure!(
            output.belongs_to(&self.gpu),
            "buffer and pipeline belong to different GPU devices"
        );

        let expected = self.operation.output_len(inputs[0].len);

        ensure!(
            expected == output.len(),
            "expected {expected} output elements, received {}",
            output.len()
        );

        ensure!(
            inputs.iter().all(|input| input.raw != output.raw()),
            "a pipeline requires distinct input and output buffers"
        );

        self.operation.prepare(&self.gpu, inputs, output)
    }

    pub fn wgsl(&self) -> impl ExactSizeIterator<Item = &str> {
        let kernels = match &self.operation {
            CompiledOperation::Map { kernel } => vec![kernel],
            CompiledOperation::FindPrevious {
                transform,
                summarize,
                search,
            } => transform.iter().chain([summarize, search]).collect(),
            CompiledOperation::PrefixScan {
                initial,
                totals,
                propagate,
            } => vec![initial, totals, propagate],
            CompiledOperation::Reduce {
                initial, partial, ..
            } => vec![initial, partial],
        };

        kernels
            .into_iter()
            .map(|compiled| compiled.kernel.source.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduction::ReduceConfig;
    use crate::{BitAnd, BitOr, BitXor, Expr, Max, Min, Monoid, Pipeline, Product, Sum};

    #[test]
    #[should_panic(expected = "workgroup size must be positive")]
    fn rejects_empty_workgroups() {
        checked_block_size(0, 1);
    }

    #[test]
    #[should_panic(expected = "block size exceeds u32")]
    fn rejects_overflowing_blocks() {
        checked_block_size(1 << 31, 2);
    }

    #[test]
    fn compiles_type_changing_maps_only_in_the_initial_pass() -> Result<()> {
        let gpu = Gpu::new()?;
        let reduction = Pipeline::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x.eq(34).select(2.0f32, 1.0f32))
            .reduce(Product);

        let compiled = reduction.compile(&gpu)?;
        let mut sources = compiled.wgsl();

        assert_eq!(sources.len(), 2);

        let initial = sources.next().unwrap();
        let partial = sources.next().unwrap();

        assert_eq!(initial, reduction.initial_wgsl());
        assert_eq!(partial, reduction.partial_wgsl());
        assert!(initial.contains("transform(input[i])"));
        assert!(!partial.contains("transform"));

        let CompiledOperation::Reduce {
            initial,
            partial,
            identity,
        } = &compiled.operation
        else {
            panic!("expected a compiled reduction");
        };

        assert_eq!(initial.kernel.inputs, [Type::U32]);
        assert_eq!(initial.kernel.outputs, [Type::F32]);
        assert_eq!(partial.kernel.inputs, initial.kernel.outputs);
        assert_eq!(partial.kernel.outputs, initial.kernel.outputs);

        assert_eq!(initial.kernel.block_size(), 1024);
        assert_eq!(partial.kernel.block_size(), 1024);
        assert_eq!(*identity, 1.0);

        let mut values = vec![0u32; 2051];
        values[0] = 34;
        values[1024] = 290;
        values[2050] = 34;

        let output = compiled.run(&gpu.upload(&values)?)?;

        assert_eq!(output.readback()?, [8.0]);

        Ok(())
    }

    #[test]
    fn each_reduction_pass_uses_its_own_block_size() -> Result<()> {
        let gpu = Gpu::new()?;
        let reduction = Pipeline::<u32>::new().map(|x| x + 1).reduce(Sum);

        let initial = ReduceConfig {
            workgroup_size: 4,
            items_per_thread: 4,
        };
        let partial = ReduceConfig {
            items_per_thread: 1,
            ..initial
        };

        let compiled = reduction.compile_with_configs(&gpu, initial, partial)?;

        let input = gpu.upload(&[1u32; 65])?;
        let output = gpu.allocate::<u32>(1)?;
        let plan = compiled.prepare(&input, &output)?;

        // the initial pass consumes 16 inputs per group, then each group reduces four
        // 65 -> 5 -> 2 -> 1
        assert_eq!(plan.dispatch_count(), 3);

        plan.run()?;

        assert_eq!(output.readback()?, [130]);

        Ok(())
    }

    #[test]
    fn compiles_custom_monoid_with_nondefault_config() -> Result<()> {
        struct FirstNonzero;

        impl Monoid<u32> for FirstNonzero {
            fn identity(&self) -> u32 {
                0
            }

            fn combine<'a>(&self, lhs: Expr<'a, u32>, rhs: Expr<'a, u32>) -> Expr<'a, u32> {
                lhs.eq(0).select(rhs, lhs)
            }
        }

        let gpu = Gpu::new()?;
        let reduction = Pipeline::<u32>::new().reduce(FirstNonzero);
        let config = ReduceConfig {
            workgroup_size: 64,
            items_per_thread: 2,
        };

        let compiled = reduction.compile_with_configs(&gpu, config, config)?;

        for source in compiled.wgsl() {
            assert!(source.contains("select(arg0, arg1,"));
            assert!(source.contains("@workgroup_size(64)"));
            assert!(source.contains("block * 128u + lane * 2u"));
        }

        let CompiledOperation::Reduce {
            initial,
            partial,
            identity,
        } = &compiled.operation
        else {
            panic!("expected a compiled reduction");
        };

        assert_eq!(initial.kernel.block_size(), 128);
        assert_eq!(partial.kernel.block_size(), 128);
        assert_eq!(*identity, 0);

        let mut values = vec![0u32; 128 * 128 + 1];
        values[129] = 7;
        values[130] = 8;
        values[256] = 9;
        values[128 * 128] = 10;

        let input = gpu.upload(&values)?;
        let output = gpu.allocate(1)?;
        let plan = compiled.prepare(&input, &output)?;

        assert_eq!(plan.dispatch_count(), 3);

        plan.run()?;

        assert_eq!(output.readback()?, [7]);

        Ok(())
    }

    #[test]
    fn built_in_reductions_match_cpu_results() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[7i32, 3, -2, 6])?;
        let pipeline = Pipeline::<i32>::new();

        for (reduction, expected) in [
            (pipeline.reduce(Sum), 14),
            (pipeline.reduce(Product), -252),
            (pipeline.reduce(Min), -2),
            (pipeline.reduce(Max), 7),
            (pipeline.reduce(BitAnd), 7 & 3 & -2 & 6),
            (pipeline.reduce(BitOr), 7 | 3 | -2 | 6),
            (pipeline.reduce(BitXor), 7 ^ 3 ^ -2 ^ 6),
        ] {
            let compiled = reduction.compile(&gpu)?;
            let output = compiled.run(&input)?;

            assert_eq!(output.len(), 1);
            assert_eq!(output.readback()?, [expected]);
        }

        Ok(())
    }

    #[test]
    fn fused_sum_at_block_boundaries() -> Result<()> {
        let gpu = Gpu::new()?;
        let compiled = Pipeline::<u32>::new()
            .map(|x| x + 1)
            .map(|x| x * 2)
            .reduce(Sum)
            .compile(&gpu)?;

        let block = ReduceConfig::default().block_size() as usize;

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

            let input = gpu.upload(&values)?;
            let output = gpu.upload(&[u32::MAX])?;
            let plan = compiled.prepare(&input, &output)?;

            assert_eq!(plan.dispatch_count(), passes, "length {len}");

            plan.run()?;

            assert_eq!(output.readback()?, [expected], "length {len}");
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
        let len = (limit + 1) * config.block_size() as usize + 1;
        let input = gpu.upload(&vec![1u32; len])?;

        let reduction = Pipeline::<u32>::new().reduce(Sum);
        let compiled = reduction.compile_with_configs(&gpu, config, config)?;
        let output = compiled.run(&input)?;

        assert_eq!(output.readback()?, [len as u32]);

        Ok(())
    }

    #[test]
    fn empty_reduction_encodes_identity_on_every_run() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.allocate::<u32>(0)?;
        let output = gpu.upload(&[42.0f32])?;

        let plan = Pipeline::<u32>::new()
            .map(|x| x.eq(0).select(9.0f32, 2.0f32))
            .reduce(Product)
            .compile(&gpu)?
            .prepare(&input, &output)?;

        assert_eq!(plan.dispatch_count(), 0);
        assert_eq!(output.readback()?, [42.0]);

        plan.run()?;

        assert_eq!(output.readback()?, [1.0]);

        output.write(&[99.0])?;

        let double = Pipeline::<f32>::new().map(|x| x * 2.0).compile(&gpu)?;
        let result = gpu.allocate(1)?;
        let next = double.prepare(&output, &result)?;

        gpu.submit(|encoder| {
            plan.encode(encoder);
            next.encode(encoder);
        })?;

        assert_eq!(result.readback()?, [2.0]);

        Ok(())
    }

    #[test]
    fn reusable_reduction_keeps_intermediates_alive() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&vec![2i32; 2049])?;
        let output = gpu.allocate(1)?;

        let plan = Pipeline::<i32>::new()
            .reduce(Sum)
            .compile(&gpu)?
            .prepare(&input, &output)?;

        plan.run()?;

        assert_eq!(output.readback()?, [4098]);

        input.write(&vec![-3; 2049])?;

        gpu.submit(|encoder| plan.encode(encoder))?;

        assert_eq!(output.readback()?, [-6147]);

        Ok(())
    }

    #[test]
    fn reduction_validates_caller_provided_buffers() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3])?;
        let output = gpu.allocate(1)?;
        let compiled = Pipeline::<u32>::new().reduce(Sum).compile(&gpu)?;

        compiled.run_into(&input, &output)?;

        assert_eq!(output.readback()?, [6]);

        for len in [0, 3] {
            let wrong = gpu.allocate(len)?;
            let error = compiled.prepare(&input, &wrong).unwrap_err();

            assert!(error.to_string().contains("expected 1 output"));
        }

        let foreign = Gpu::new()?.allocate(1)?;

        assert!(
            compiled
                .prepare(&input, &foreign)
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );
        assert!(
            compiled
                .prepare(&output, &output)
                .unwrap_err()
                .to_string()
                .contains("distinct input and output")
        );

        Ok(())
    }

    #[test]
    fn floating_point_extrema_preserve_the_identity() -> Result<()> {
        let gpu = Gpu::new()?;
        let empty = gpu.allocate::<f32>(0)?;
        let pipeline = Pipeline::<f32>::new();

        for (reduction, value) in [(pipeline.reduce(Min), 3.0), (pipeline.reduce(Max), -3.0)] {
            let compiled = reduction.compile(&gpu)?;
            let input = gpu.upload(&[value, value * 2.0])?;

            assert_eq!(compiled.run(&empty)?.readback()?, [reduction.identity()]);
            assert_eq!(compiled.run(&input)?.readback()?, [value]);
        }

        Ok(())
    }

    #[test]
    fn simple_map() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3, 4])?;

        let double = Pipeline::<u32>::new().map(|x| x * 2).compile(&gpu)?;

        let output = double.run(&input)?;

        assert_eq!(output.readback()?, [2, 4, 6, 8]);
        assert_eq!(input.readback()?, [1, 2, 3, 4]);

        Ok(())
    }

    #[test]
    fn fused_map_handles_empty_and_partial_workgroups() -> Result<()> {
        let gpu = Gpu::new()?;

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

            assert_eq!(output.readback()?, expected);
        }

        Ok(())
    }

    #[test]
    fn run_into_classifies_bytes_with_float_output() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[34u32, 92, 65, 0, 34])?;
        let output = gpu.allocate::<f32>(input.len())?;

        let classify = Pipeline::<u32>::new()
            .map(|x| ([x.eq(34), x.eq(92)], x))
            .map(|([quote, escape], _)| quote.select(1.0f32, escape.select(2.0f32, 0.0)))
            .compile(&gpu)?;

        classify.run_into(&input, &output)?;

        assert_eq!(output.readback()?, [1.0, 2.0, 0.0, 0.0, 1.0]);

        Ok(())
    }

    #[test]
    fn reusable_plan_outlives_compiled_pipeline() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1i32, 2, 3])?;
        let output = gpu.allocate(3)?;

        let plan = Pipeline::<i32>::new()
            .map(|x| -x)
            .compile(&gpu)?
            .prepare(&input, &output)?;

        plan.run()?;

        assert_eq!(output.readback()?, [-1, -2, -3]);

        input.write(&[-4, 5, -6])?;
        plan.run()?;

        assert_eq!(output.readback()?, [4, -5, 6]);

        Ok(())
    }

    #[test]
    fn chain_gpu_buffers_and_batch_plans() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = gpu.upload(&[1u32, 2, 3, 4])?;

        let double = Pipeline::<u32>::new().map(|x| x * 2).compile(&gpu)?;
        let square = Pipeline::<u32>::new().map(|x| x * x).compile(&gpu)?;

        let intermediate = double.run(&input)?;

        let output = square.run(&intermediate)?;

        assert_eq!(output.readback()?, [4, 16, 36, 64]);

        let first = double.prepare(&input, &intermediate)?;
        let second = square.prepare(&intermediate, &output)?;

        input.write(&[5, 6, 7, 8])?;

        gpu.submit(|encoder| {
            first.encode(encoder);
            second.encode(encoder);
        })?;

        assert_eq!(output.readback()?, [100, 144, 196, 256]);

        Ok(())
    }

    #[test]
    fn rejects_invalid_buffers() -> Result<()> {
        let gpu = Gpu::new()?;

        let compiled = Pipeline::<u32>::new().compile(&gpu)?;

        let input = gpu.allocate(3)?;

        let other = Gpu::new()?.allocate(3)?;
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
                .run(&other)
                .unwrap_err()
                .to_string()
                .contains("different GPU devices")
        );

        Ok(())
    }

    #[test]
    fn large_map_spans_dispatch_rows() -> Result<()> {
        let gpu = Gpu::new()?;

        let compiled = Pipeline::<u32>::new()
            .enumerate()
            .map(|(i, x)| i + x + 1)
            .compile(&gpu)?;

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

        let values = output.readback()?;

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

        let pipeline = Pipeline::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x * 4)
            .map(|x| x + 1);

        let compiled = pipeline.compile(&gpu)?;

        assert_eq!(compiled.wgsl().collect::<Vec<_>>(), [pipeline.wgsl()]);

        Ok(())
    }

    #[test]
    fn packed_maps_preserve_width_and_replace_existing_words() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = (0..=255u8).chain([0, 255, 1]).collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        let output = gpu.upload(&vec![255u8; values.len()])?;
        let map = Pipeline::<u8>::new()
            .map(|x| x + 1)
            .map(|x| x.reverse_bits() ^ x.leading_zeros() ^ x.trailing_zeros() ^ (x >> 9))
            .compile(&gpu)?;
        map.run_into(&input, &output)?;
        assert_eq!(
            output.readback()?,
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
        let map = Pipeline::<u8>::new()
            .zip::<u16>()
            .enumerate()
            .map(|(i, (x, y))| i.eq(1024).select(77u8, y.eq(99).select(x, 0)))
            .compile(&gpu)?;
        let shader = map.wgsl().next().unwrap();
        assert!(!shader.contains("atomic"));
        assert_eq!(shader.matches("output[word] =").count(), 1);
        assert_eq!(shader.matches("input[word]").count(), 1);
        for len in [0, 1, 2, 3, 4, 1023, 1024, 1025, 1026, 1027] {
            let bytes = gpu.upload(&vec![42u8; len])?;
            let flags = gpu.upload(&vec![99u16; len])?;
            let mut expected = vec![42u8; len];
            if len > 1024 {
                expected[1024] = 77;
            }
            assert_eq!(map.run((&bytes, &flags))?.readback()?, expected);
        }
        Ok(())
    }
}
