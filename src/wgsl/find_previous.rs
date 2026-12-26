use std::fmt::Write;

use super::{emit_type, storage};
use crate::{
    StorageType,
    compiled::Kernel,
    find_previous::{LEVELS, WIDTH},
    input::InputBinding,
    layout::KernelLayout,
    types::Type,
};

pub(crate) fn emit_find_previous<T: StorageType>(
    predicate: &str,
    guard: Option<&str>,
    dynamic: bool,
) -> Kernel {
    let mut inputs = [InputBinding::Element(T::TYPE); LEVELS];
    inputs[0] = InputBinding::element(T::TYPE, dynamic);

    let layout = KernelLayout::new(&inputs, &[Type::U32]);
    let bindings = storage::bindings(&layout, "input", &["output"]);
    let count = storage::count(&layout, "input");
    let ty = emit_type(T::TYPE);

    let base = storage::load(T::TYPE, "input", "index");
    let current = storage::load(T::TYPE, "input", "i");
    let mut cases = String::new();

    for level in 1..LEVELS {
        writeln!(
            cases,
            "        case {level}u: {{ return {}; }}",
            storage::load(T::TYPE, &format!("input{level}"), "index")
        )
        .unwrap();
    }

    let early_return = if guard.is_some() {
        "\n    if !should_search(current) { return 0xffffffffu; }"
    } else {
        ""
    };
    let guard = guard.unwrap_or_default();

    let workgroup_size = 256;
    let source = format!(
        r#"{bindings}

{predicate}{guard}
fn read_level(level: u32, index: u32) -> {ty} {{
    switch level {{
{cases}        default: {{ return {base}; }}
    }}
}}

fn previous(i: u32) -> u32 {{
    let current = {current};{early_return}
    var level = 0u;
    var cursor = i;
    var begin = i - i % {WIDTH}u;
    var descending = false;

    loop {{
        if cursor == begin {{
            if descending || begin == 0u {{ break; }}

            // skip the block we just searched and visit its preceding siblings
            cursor = begin / {WIDTH}u;
            begin = cursor - cursor % {WIDTH}u;
            level++;
            continue;
        }}

        cursor--;
        if !predicate(read_level(level, cursor), current) {{ continue; }}
        if level == 0u {{ return cursor; }}

        // the nearest matching block is complete, so start at its rightmost child
        descending = true;
        begin = cursor * {WIDTH}u;
        cursor = begin + {WIDTH}u;
        level--;
    }}
    return 0xffffffffu;
}}

@compute @workgroup_size({workgroup_size})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let i = (group.y * grid.x + group.x) * {workgroup_size}u + lane;
    if i < {count} {{
        output[i] = previous(i);
    }}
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expression, monoid};
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    #[test]
    fn signed_previous_smaller() {
        let search = Expression::<i32>::new().find_previous(monoid::MinI32, |a, b| a.lt(b));
        let kernel = emit_find_previous::<i32>(&search.predicate_wgsl(), None, false);

        let module = naga::front::wgsl::parse_str(&kernel.source).unwrap();
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap();

        assert_eq!(
            kernel.layout.inputs,
            [InputBinding::Element(Type::I32); LEVELS]
        );
        assert_eq!(kernel.layout.outputs, [Type::U32]);
        insta::assert_snapshot!(kernel.source, @"
        @group(0) @binding(0)
        var<storage, read> input: array<i32>;

        @group(0) @binding(1)
        var<storage, read> input1: array<i32>;

        @group(0) @binding(2)
        var<storage, read> input2: array<i32>;

        @group(0) @binding(3)
        var<storage, read> input3: array<i32>;

        @group(0) @binding(4)
        var<storage, read> input4: array<i32>;

        @group(0) @binding(5)
        var<storage, read> input5: array<i32>;

        @group(0) @binding(6)
        var<storage, read> input6: array<i32>;

        @group(0) @binding(7)
        var<storage, read_write> output: array<u32>;

        fn predicate(arg0: i32, arg1: i32) -> bool {
            let v2 = arg0 < arg1;
            return v2;
        }

        fn read_level(level: u32, index: u32) -> i32 {
            switch level {
                case 1u: { return input1[index]; }
                case 2u: { return input2[index]; }
                case 3u: { return input3[index]; }
                case 4u: { return input4[index]; }
                case 5u: { return input5[index]; }
                case 6u: { return input6[index]; }
                default: { return input[index]; }
            }
        }

        fn previous(i: u32) -> u32 {
            let current = input[i];
            var level = 0u;
            var cursor = i;
            var begin = i - i % 32u;
            var descending = false;

            loop {
                if cursor == begin {
                    if descending || begin == 0u { break; }

                    // skip the block we just searched and visit its preceding siblings
                    cursor = begin / 32u;
                    begin = cursor - cursor % 32u;
                    level++;
                    continue;
                }

                cursor--;
                if !predicate(read_level(level, cursor), current) { continue; }
                if level == 0u { return cursor; }

                // the nearest matching block is complete, so start at its rightmost child
                descending = true;
                begin = cursor * 32u;
                cursor = begin + 32u;
                level--;
            }
            return 0xffffffffu;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let i = (group.y * grid.x + group.x) * 256u + lane;
            if i < arrayLength(&input) {
                output[i] = previous(i);
            }
        }
        ");
    }
}
