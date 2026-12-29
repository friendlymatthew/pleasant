use super::storage;
use crate::{compiled::Kernel, input::InputBinding, layout::KernelLayout, types::Type};

pub(crate) fn emit_indices(flags: InputBinding) -> Kernel {
    let inputs = [flags, InputBinding::Element(Type::U32)];
    let layout = KernelLayout::new(&inputs, &[Type::U32, Type::U32]);
    let bindings = storage::bindings(&layout, "flags", &["positions", "total"]);
    let count = storage::count(&layout, "flags");
    let workgroup_size = 256;

    let items_per_thread = 4;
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

    let last = (count - 1u) / {items_per_thread}u;
    if i > last {{ return; }}

    let base = i * {items_per_thread}u;
    let word = flags[base / 32u];
    let offset = base % 32u;
    // add the number of set bits before this thread's flags to the word's rank
    var rank = input1[base / 32u] + countOneBits(extractBits(word, 0u, offset));
    var bits = extractBits(word, offset, min({items_per_thread}u, count - base));

    while bits != 0u {{
        positions[rank] = base + firstTrailingBit(bits);
        rank++;
        bits &= bits - 1u;
    }}

    if i == last {{ total[0] = rank; }}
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
