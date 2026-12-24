use super::{emit_function, emit_type};
use crate::{
    StorageType,
    compiled::{Kernel, checked_block_size},
    ir::{Graph, NodeId},
};

/// Generates a one-dimensional map over equally sized storage buffers.
pub(crate) fn emit_map<I: StorageType, O: StorageType>(
    graph: &Graph,
    root: NodeId,
    workgroup_size: u32,
) -> Kernel {
    let items_per_thread = 1;
    let block_size = checked_block_size(workgroup_size, items_per_thread);

    let input = emit_type(I::TYPE);
    let output = emit_type(O::TYPE);
    let transform = emit_function(graph, root, "transform");

    let source = format!(
        r#"@group(0) @binding(0)
var<storage, read> input: array<{input}>;

@group(0) @binding(1)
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
        output[i] = transform(input[i]);
    }}
}}
"#
    );

    Kernel {
        source,
        inputs: vec![I::TYPE],
        outputs: vec![O::TYPE],
        workgroup_size,
        items_per_thread,
    }
}
