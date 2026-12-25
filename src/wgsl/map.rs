use super::{Transform, emit_inputs, storage};
use crate::{
    InputShape, StorageType,
    compiled::{Kernel, checked_block_size},
};

/// generates a one-dimensional map over equally sized storage buffers
pub(crate) fn emit_map<I: InputShape, O: StorageType>(
    transform: Transform,
    workgroup_size: u32,
) -> Kernel {
    let items_per_thread = storage::lanes(O::TYPE);
    let block_size = checked_block_size(workgroup_size, items_per_thread);

    let inputs = emit_inputs(I::TYPES);
    let count = storage::count(I::TYPES, "input");
    let lengths = storage::lengths(I::TYPES, 1);
    let binding = I::TYPES.len();
    let output = storage::output(O::TYPE, "output", binding);
    let (loads, call) = transform.map_call(I::TYPES, O::TYPE.packed_bits());
    let body = if let Some(bits) = O::TYPE.packed_bits() {
        let store = storage::word_store(bits, &count, &loads, &call);
        format!("let word = (group.y * grid.x + group.x) * {workgroup_size}u + lane;\n    {store}")
    } else {
        format!(
            "let i = (group.y * grid.x + group.x) * {block_size}u + lane;\n    if i < {count} {{\n        output[i] = {call};\n    }}"
        )
    };
    let transform = transform.source;

    let source = format!(
        r#"{inputs}{lengths}{output}

{transform}
@compute @workgroup_size({workgroup_size})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    {body}
}}
"#
    );

    Kernel {
        source,
        inputs: I::TYPES.to_vec(),
        outputs: vec![O::TYPE],
        workgroup_size,
        items_per_thread,
        blocks_per_workgroup: 1,
    }
}
