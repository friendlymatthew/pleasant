use super::{Transform, emit_inputs, emit_type};
use crate::{
    InputShape, StorageType,
    compiled::{Kernel, checked_block_size},
};

/// generates a one-dimensional map over equally sized storage buffers
pub(crate) fn emit_map<I: InputShape, O: StorageType>(
    transform: Transform,
    workgroup_size: u32,
) -> Kernel {
    let items_per_thread = 1;
    let block_size = checked_block_size(workgroup_size, items_per_thread);

    let inputs = emit_inputs(I::TYPES);
    let output = emit_type(O::TYPE);
    let binding = I::TYPES.len();
    let call = transform.call(binding);
    let transform = transform.source;

    let source = format!(
        r#"{inputs}@group(0) @binding({binding})
var<storage, read_write> output: array<{output}>;

{transform}
@compute @workgroup_size({workgroup_size})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let i = (group.y * grid.x + group.x) * {block_size}u + lane;
    if i < arrayLength(&input) {{
        output[i] = {call};
    }}
}}
"#
    );

    Kernel {
        source,
        inputs: I::TYPES.to_vec(),
        outputs: vec![O::TYPE],
        workgroup_size,
        items_per_thread,
    }
}
