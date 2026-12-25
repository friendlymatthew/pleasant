use anyhow::{Context, Result, ensure};

use crate::{
    buffer::Allocation,
    gpu::capture_errors,
    input::{BoundInput, InputBinding},
    types::Type,
};

#[derive(Debug, Clone)]
pub(crate) struct KernelLayout {
    pub inputs: Vec<InputBinding>,
    pub outputs: &'static [Type],
}

impl KernelLayout {
    pub(crate) fn new(inputs: &[InputBinding], outputs: &'static [Type]) -> Self {
        Self {
            inputs: inputs.to_vec(),
            outputs,
        }
    }

    pub(crate) fn lengths_binding(&self) -> Option<usize> {
        self.inputs
            .iter()
            .any(|input| input.ty().packed_bits().is_some())
            .then_some(self.inputs.len() + self.outputs.len())
    }

    // counts follow the storage slots and optional packed length metadata
    pub(crate) fn dynamic_slots(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let first =
            self.inputs.len() + self.outputs.len() + usize::from(self.lengths_binding().is_some());

        self.inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| input.dynamic())
            .enumerate()
            .map(move |(offset, (slot, _))| (slot, first + offset))
    }

    #[cfg(test)]
    pub(crate) fn binding_count(&self) -> usize {
        self.inputs.len()
            + self.outputs.len()
            + usize::from(self.lengths_binding().is_some())
            + self.dynamic_slots().count()
    }

    fn validate(&self, inputs: &[BoundInput<'_>], outputs: &[&Allocation]) -> Result<()> {
        ensure!(
            self.inputs
                .iter()
                .copied()
                .eq(inputs.iter().map(|input| input.binding)),
            "kernel input bindings do not match the supplied buffers"
        );

        ensure!(
            self.outputs
                .iter()
                .copied()
                .eq(outputs.iter().map(|output| output.ty)),
            "kernel output bindings do not match the supplied buffers"
        );

        Ok(())
    }

    pub(crate) fn bind_group(
        &self,
        device: &wgpu::Device,
        group_layout: &wgpu::BindGroupLayout,
        len: usize,
        input: &[BoundInput<'_>],
        outputs: &[&Allocation],
    ) -> Result<wgpu::BindGroup> {
        self.validate(input, outputs)?;

        // packed words include padding, so supply logical lengths separately
        let params = if self.lengths_binding().is_some() {
            use wgpu::util::DeviceExt;

            let lengths = std::iter::once(len)
                .chain(input.iter().map(|item| item.len))
                .map(u32::try_from)
                .collect::<Result<Vec<_>, _>>()?;

            Some(capture_errors(device, || {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pleasant dispatch parameters"),
                    contents: bytemuck::cast_slice(&lengths),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })?)
        } else {
            None
        };

        let entries = input
            .iter()
            .map(|item| item.raw)
            .chain(outputs.iter().map(|buffer| &buffer.raw))
            .chain(params.as_ref())
            .chain(
                self.dynamic_slots()
                    .map(|(slot, _)| input[slot].count.expect("dynamic input count")),
            )
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();

        capture_errors(device, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pleasant dispatch"),
                layout: group_layout,
                entries: &entries,
            })
        })
        .context("failed to create the dispatch bind group")
    }

    pub(crate) fn pipeline_layout(
        &self,
        device: &wgpu::Device,
        label: &str,
    ) -> wgpu::PipelineLayout {
        use wgpu::BufferBindingType::{Storage, Uniform};

        let entries = self
            .inputs
            .iter()
            .map(|_| Storage { read_only: true })
            .chain(self.outputs.iter().map(|_| Storage { read_only: false }))
            .chain(self.lengths_binding().map(|_| Uniform))
            .chain(self.dynamic_slots().map(|_| Uniform))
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Buffer, Gpu, input::bind};

    #[test]
    fn lookup_and_element_bindings_are_distinct() -> Result<()> {
        let gpu = Gpu::new()?;
        let values = Buffer::from_slice(&gpu, &[1u32, 2])?;
        let output = Buffer::<u32>::zeros(&gpu, 2)?;

        let element = InputBinding::Element(Type::U32);
        let layout = KernelLayout::new(&[element, InputBinding::Buffer(Type::U32)], &[Type::U32]);
        let lookup_inputs = [
            (values.allocation.clone(), element),
            (values.allocation.clone(), InputBinding::Buffer(Type::U32)),
        ];
        let zipped_inputs = [
            (values.allocation.clone(), element),
            (values.allocation.clone(), element),
        ];
        let lookup = bind(&gpu, &lookup_inputs)?;
        let zipped = bind(&gpu, &zipped_inputs)?;

        layout.validate(lookup.as_ref(), &[&output.allocation])?;
        assert!(
            layout
                .validate(zipped.as_ref(), &[&output.allocation])
                .is_err()
        );
        assert_eq!(layout.lengths_binding(), None);

        Ok(())
    }
}
