use super::{Transform, storage};
use crate::{
    StorageType,
    compiled::{Kernel, checked_element_count},
    layout::KernelLayout,
};

/// Generates a one-dimensional map over equally sized storage buffers.
pub(crate) fn emit_map<O: StorageType>(transform: Transform, workgroup_size: u32) -> Kernel {
    let items_per_thread = storage::lanes(O::TYPE);
    let elements_per_workgroup = checked_element_count(workgroup_size, items_per_thread);

    let layout = KernelLayout::new(&transform.inputs, &[O::TYPE]);
    let bindings = storage::bindings(&layout, "input", &["output"]);
    let count = storage::count(&layout, "input");

    let (loads, call) = transform.map_call(&layout, O::TYPE.packed_bits());
    let body = if let Some(bits) = O::TYPE.packed_bits() {
        let store = storage::word_store(bits, &count, &loads, &call);
        format!("let word = (group.y * grid.x + group.x) * {workgroup_size}u + lane;\n    {store}")
    } else {
        format!(
            "let i = (group.y * grid.x + group.x) * {elements_per_workgroup}u + lane;\n    if i < {count} {{\n        output[i] = {call};\n    }}"
        )
    };
    let transform = transform.source;

    let source = format!(
        r#"{bindings}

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
        layout,
        workgroup_size,
        items_per_thread,
        blocks_per_workgroup: 1,
    }
}
