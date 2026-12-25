use super::storage;
use crate::{compiled::Kernel, input::InputBinding, layout::KernelLayout, types::Type};

pub(crate) fn emit_indices(flags: InputBinding) -> Kernel {
    let inputs = [flags, InputBinding::Element(Type::U32)];
    let layout = KernelLayout::new(&inputs, &[Type::U32, Type::U32]);
    let bindings = storage::bindings(&layout, "flags", &["positions", "total"]);
    let count = storage::count(&layout, "flags");
    let workgroup_size = 256;

    // the last live bit computes the exact count, ignoring stale bits beyond the prefix
    let source = format!(
        r#"{bindings}

@compute @workgroup_size({workgroup_size})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let i = (group.y * grid.x + group.x) * {workgroup_size}u + lane;
    let count = {count};

    if count == 0u && i == 0u {{ total[0] = 0u; }}
    if i >= count {{ return; }}

    let word = flags[i / 32u];
    let bit = i % 32u;
    let rank = input1[i / 32u] + countOneBits(word << (31u - bit));

    if (word & (1u << bit)) != 0u {{
        positions[rank - 1u] = i;
    }}

    if i == count - 1u {{ total[0] = rank; }}
}}
"#
    );

    Kernel {
        source,
        layout,
        workgroup_size,
        items_per_thread: 1,
        blocks_per_workgroup: 1,
    }
}
