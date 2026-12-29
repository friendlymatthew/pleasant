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

    if count == 0u {{
        if i == 0u {{ total[0] = 0u; }}
        return;
    }}

    let last = (count - 1u) / 32u;
    if i > last {{ return; }}

    let base = i * 32u;
    var word = flags[i];
    var rank = input1[i];

    // ignore stale bits beyond the logical end on replay
    if i == last {{
        word = extractBits(word, 0u, count - base);
    }}

    while word != 0u {{
        positions[rank] = base + firstTrailingBit(word);
        rank++;
        word &= word - 1u;
    }}

    if i == last {{ total[0] = rank; }}
}}
"#
    );

    Kernel {
        source,
        layout,
        workgroup_size,
        items_per_thread: 32,
        blocks_per_workgroup: 1,
    }
}
