use super::{emit, emit_type, storage};
use crate::{
    compiled::Kernel,
    input::InputBinding,
    ir::{Graph, NodeId},
    layout::KernelLayout,
    types::Type,
};
use std::fmt::Write;

pub(crate) fn emit_unzip(
    graph: &Graph,
    roots: [NodeId; 2],
    inputs: Vec<InputBinding>,
    outputs: &'static [Type; 2],
) -> Kernel {
    let layout = KernelLayout::new(&inputs, outputs);
    let bindings = storage::bindings(&layout, "input", &["left", "right"]);
    let count = storage::count(&layout, "input");
    let transform = emit::transform(graph, roots, inputs);
    let [a, b] = outputs.map(emit_type);

    // one invocation owns complete words in both outputs, including mixed widths
    let lanes = outputs.map(storage::lanes).into_iter().max().unwrap();
    let (loads, call) = transform.map_call(&layout, (lanes > 1).then_some(32 / lanes));
    let mut variables = String::new();
    let mut stores = String::new();

    for (name, ty) in ["left", "right"].into_iter().zip(*outputs) {
        if let Some(bits) = ty.packed_bits() {
            let width = storage::lanes(ty);
            let value = storage::pack(bits, &format!("pair.{name}"));

            writeln!(variables, "var {name}_word = 0u;").unwrap();
            writeln!(
                stores,
                r#"
        {name}_word |= ({value}) << ((slot % {width}u) * {bits}u);
        if (slot + 1u) % {width}u == 0u || i + 1u == count {{
            {name}[i / {width}u] = {name}_word;
            {name}_word = 0u;
        }}"#
            )
            .unwrap();
        } else {
            writeln!(stores, "        {name}[i] = pair.{name};").unwrap();
        }
    }

    let transform = transform.source;
    let source = format!(
        r#"{bindings}

struct PairResult {{ left: {a}, right: {b}, }}

{transform}
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let word = (group.y * grid.x + group.x) * 256u + lane;
    let base = word * {lanes}u;
    let count = {count};
    if base >= count {{ return; }}

    {loads}{variables}
    for (var slot = 0u; slot < {lanes}u && slot < count - base; slot++) {{
        let i = base + slot;
        let pair = {call};
{stores}
    }}
}}
"#
    );

    Kernel {
        source,
        layout,
        workgroup_size: 256,
        items_per_thread: lanes,
        blocks_per_workgroup: 1,
    }
}
