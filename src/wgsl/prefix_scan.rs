use super::{Transform, emit_literal, emit_type, storage};
use crate::{
    StorageType, compiled::Kernel, input::InputBinding, layout::KernelLayout,
    monoid::SymbolicMonoid, prefix_scan::PrefixScanKind,
};
use std::fmt::Write;

const WIDTH: u32 = 256;

// unroll the tree for unpacked types
fn emit_tree() -> String {
    let mut source = String::new();
    let strides = (0..WIDTH.ilog2()).map(|i| 1u32 << i);

    let mut level = |stride: u32, first: u32| {
        let step = 2 * stride;
        let active = (WIDTH - first).div_ceil(step);

        writeln!(
            source,
            r#"    if lane < {active}u {{
        let right = lane * {step}u + {first}u;
        scratch[right] = combine(scratch[right - {stride}u], scratch[right]);
    }}
    workgroupBarrier();"#
        )
        .unwrap();
    };

    // upsweep
    for stride in strides.clone() {
        level(stride, 2 * stride - 1);
    }

    // downsweep, skips the root
    for stride in strides.rev().skip(1) {
        level(stride, 3 * stride - 1);
    }

    source
}

pub(crate) fn emit_prefix_scan<O: StorageType>(
    monoid: &SymbolicMonoid<O>,
    kind: PrefixScanKind,
    transform: Option<Transform>,
) -> Kernel {
    let element = [InputBinding::Element(O::TYPE)];
    let inputs = transform.as_ref().map_or(element.as_slice(), |f| &f.inputs);
    let layout = KernelLayout::new(inputs, &[O::TYPE, O::TYPE]);
    let bindings = storage::bindings(&layout, "input", &["output", "totals"]);
    let count = storage::count(&layout, "input");

    let capacity = if layout.inputs[0].dynamic() {
        storage::capacity(&layout, "input")
    } else {
        "count".into()
    };

    let lanes = storage::lanes(O::TYPE);
    let output = emit_type(O::TYPE);
    let scratch_type = storage::storage_type(O::TYPE);
    let identity = emit_literal(monoid.identity.into());
    let combine = monoid.combine_wgsl();

    let (transform, value) = Transform::load(transform, &layout);

    let (load, store, total, tree, guard) = if let Some(bits) = O::TYPE.packed_bits() {
        // Each thread scans one word locally. The shared tree scans word totals
        // in independent segments, one per logical block of WIDTH elements.
        let segment = WIDTH / lanes;
        let word_total = storage::pack(bits, "acc");
        let word_offset = storage::unpack(bits, "scratch[lane - 1u]".into());
        let prefix = match kind {
            PrefixScanKind::Inclusive => {
                "acc = combine(acc, value);\n        prefixes[slot] = acc;"
            }
            PrefixScanKind::Exclusive => {
                "prefixes[slot] = acc;\n        acc = combine(acc, value);"
            }
        };
        let load = format!(
            r#"let word = block * WIDTH + lane;
    let base = word * {lanes}u;
    let count = {count};
    var prefixes: array<{output}, {lanes}>;
    var acc = identity();
    for (var slot = 0u; slot < {lanes}u; slot++) {{
        let i = base + slot;
        var value = identity();
        if i < count {{
            value = {value};
        }}
        {prefix}
    }}
    scratch[lane] = {word_total};"#
        );
        let combined = storage::pack(bits, "combine(offset, prefixes[slot])");

        let store = format!(
            r#"var offset = identity();
        if lane % {segment}u != 0u {{
            offset = {word_offset};
        }}
        var result = 0u;
        for (var slot = 0u; slot < {lanes}u; slot++) {{
            if base + slot < count {{
                result |= {combined} << (slot * {bits}u);
            }}
        }}
        output[word] = result;"#
        );

        let merge = storage::scratch_combine(O::TYPE, "right - stride", "right");
        let down_start = segment / 4;
        let tree = format!(
            r#"    for (var stride = 1u; stride < {segment}u; stride *= 2u) {{
        let right = (lane + 1u) * 2u * stride - 1u;
        if right < WIDTH {{
            scratch[right] = {merge};
        }}
        workgroupBarrier();
    }}

    for (var stride = {down_start}u; stride > 0u; stride /= 2u) {{
        let right = (lane * 2u + 3u) * stride - 1u;
        if right < WIDTH && right % {segment}u >= stride {{
            scratch[right] = {merge};
        }}
        workgroupBarrier();
    }}
"#
        );
        (
            load,
            store,
            storage::summaries(O::TYPE, segment, segment - 1),
            tree,
            "base",
        )
    } else {
        let load = format!(
            r#"let i = block * WIDTH + lane;
    let count = {count};

    var value = identity();
    if i < count {{
        value = {value};
    }}
    scratch[lane] = value;"#
        );
        let store = match kind {
            PrefixScanKind::Inclusive => "output[i] = scratch[lane];",
            PrefixScanKind::Exclusive => {
                "if lane == 0u {
            output[i] = identity();
        } else {
            output[i] = scratch[lane - 1u];
        }"
            }
        };
        (
            load,
            store.into(),
            "scratch[WIDTH - 1u]".into(),
            emit_tree(),
            "i",
        )
    };

    // the Brent–Kung algorithm builds inclusive prefixes in shared memory
    let source = format!(
        r#"{bindings}

const WIDTH = {WIDTH}u;
var<workgroup> scratch: array<{scratch_type}, WIDTH>;

{transform}{combine}
fn identity() -> {output} {{
    return {identity};
}}

@compute @workgroup_size(WIDTH)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let block = group.y * grid.x + group.x;
    {load}
    workgroupBarrier();

{tree}
    if {guard} < count {{
        {store}
    }}

    if lane == 0u && {guard} < {capacity} {{
        totals[block] = {total};
    }}
}}
"#
    );

    Kernel {
        source,
        layout,
        workgroup_size: WIDTH,
        items_per_thread: lanes,
        blocks_per_workgroup: lanes,
    }
}

pub(crate) fn emit_propagate<T: StorageType>(monoid: &SymbolicMonoid<T>) -> Kernel {
    let layout = KernelLayout::new(&[InputBinding::Element(T::TYPE)], &[T::TYPE]);
    let bindings = storage::bindings(&layout, "offsets", &["output"]);
    let count = storage::count(&layout, "output");

    let offset = storage::load(T::TYPE, "offsets", "block");
    let lanes = storage::lanes(T::TYPE);
    let threads = WIDTH / lanes;
    let body = if let Some(bits) = T::TYPE.packed_bits() {
        let current = storage::unpack(
            bits,
            format!("extractBits(current, slot * {bits}u, {bits}u)"),
        );

        let store = storage::word_store(
            bits,
            &count,
            &format!("let offset = {offset};\n        let current = output[word];\n        "),
            &format!("combine(offset, {current})"),
        );
        format!(
            r#"let word = block * {threads}u + lane;
    if block == 0u {{ return; }}
    {store}"#
        )
    } else {
        format!(
            r#"let i = block * {WIDTH}u + lane;

    if block > 0u && i < {count} {{
        output[i] = combine({offset}, output[i]);
    }}"#
        )
    };
    let combine = monoid.combine_wgsl();

    let source = format!(
        r#"{bindings}

{combine}
@compute @workgroup_size({threads})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let block = group.y * grid.x + group.x;
    {body}
}}
"#
    );

    Kernel {
        source,
        layout,
        workgroup_size: threads,
        items_per_thread: lanes,
        blocks_per_workgroup: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expression, monoid, types::Type};
    use insta::assert_snapshot;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate(kernel: &Kernel) {
        let source = &kernel.source;
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));

        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));

        assert_eq!(
            module.entry_points[0].workgroup_size,
            [kernel.workgroup_size, 1, 1]
        );
        assert_eq!(
            module
                .global_variables
                .iter()
                .filter(|(_, var)| var.binding.is_some())
                .count(),
            kernel.layout.binding_count()
        );
    }

    #[test]
    fn initial_totals_and_propagation() {
        let monoid = SymbolicMonoid::<i32>::new(monoid::SumI32);
        let map = Expression::<u32>::new().map(|x| x.eq(123).select(1i32, -1i32));

        let initial = emit_prefix_scan(
            &monoid,
            PrefixScanKind::Inclusive,
            Some(map.transform(vec![InputBinding::Element(Type::U32)])),
        );
        let totals = emit_prefix_scan(&monoid, PrefixScanKind::Exclusive, None);
        let propagate = emit_propagate(&monoid);

        for kernel in [&initial, &totals, &propagate] {
            validate(kernel);
        }

        assert_eq!(initial.layout.inputs, [InputBinding::Element(Type::U32)]);
        assert_eq!(initial.layout.outputs, [Type::I32, Type::I32]);
        assert_eq!(totals.layout.inputs, [InputBinding::Element(Type::I32)]);
        assert_eq!(totals.layout.outputs, initial.layout.outputs);
        assert_eq!(propagate.layout.inputs, [InputBinding::Element(Type::I32)]);
        assert_eq!(propagate.layout.outputs, [Type::I32]);

        assert_snapshot!(initial.source, @"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<i32>;

        @group(0) @binding(2)
        var<storage, read_write> totals: array<i32>;

        const WIDTH = 256u;
        var<workgroup> scratch: array<i32, WIDTH>;

        fn transform(arg0: u32) -> i32 {
            let v2 = arg0 == 123u;
            let v5 = select((-1i), 1i, v2);
            return v5;
        }

        fn combine(arg0: i32, arg1: i32) -> i32 {
            let v2 = arg0 + arg1;
            return v2;
        }

        fn identity() -> i32 {
            return 0i;
        }

        @compute @workgroup_size(WIDTH)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let block = group.y * grid.x + group.x;
            let i = block * WIDTH + lane;
            let count = arrayLength(&input);

            var value = identity();
            if i < count {
                value = transform(input[i]);
            }
            scratch[lane] = value;
            workgroupBarrier();

            if lane < 128u {
                let right = lane * 2u + 1u;
                scratch[right] = combine(scratch[right - 1u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 64u {
                let right = lane * 4u + 3u;
                scratch[right] = combine(scratch[right - 2u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 32u {
                let right = lane * 8u + 7u;
                scratch[right] = combine(scratch[right - 4u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 16u {
                let right = lane * 16u + 15u;
                scratch[right] = combine(scratch[right - 8u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 8u {
                let right = lane * 32u + 31u;
                scratch[right] = combine(scratch[right - 16u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 4u {
                let right = lane * 64u + 63u;
                scratch[right] = combine(scratch[right - 32u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 2u {
                let right = lane * 128u + 127u;
                scratch[right] = combine(scratch[right - 64u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 1u {
                let right = lane * 256u + 255u;
                scratch[right] = combine(scratch[right - 128u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 1u {
                let right = lane * 128u + 191u;
                scratch[right] = combine(scratch[right - 64u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 3u {
                let right = lane * 64u + 95u;
                scratch[right] = combine(scratch[right - 32u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 7u {
                let right = lane * 32u + 47u;
                scratch[right] = combine(scratch[right - 16u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 15u {
                let right = lane * 16u + 23u;
                scratch[right] = combine(scratch[right - 8u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 31u {
                let right = lane * 8u + 11u;
                scratch[right] = combine(scratch[right - 4u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 63u {
                let right = lane * 4u + 5u;
                scratch[right] = combine(scratch[right - 2u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 127u {
                let right = lane * 2u + 2u;
                scratch[right] = combine(scratch[right - 1u], scratch[right]);
            }
            workgroupBarrier();

            if i < count {
                output[i] = scratch[lane];
            }

            if lane == 0u && i < count {
                totals[block] = scratch[WIDTH - 1u];
            }
        }
        ");

        assert_snapshot!(totals.source, @"
        @group(0) @binding(0)
        var<storage, read> input: array<i32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<i32>;

        @group(0) @binding(2)
        var<storage, read_write> totals: array<i32>;

        const WIDTH = 256u;
        var<workgroup> scratch: array<i32, WIDTH>;

        fn combine(arg0: i32, arg1: i32) -> i32 {
            let v2 = arg0 + arg1;
            return v2;
        }

        fn identity() -> i32 {
            return 0i;
        }

        @compute @workgroup_size(WIDTH)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let block = group.y * grid.x + group.x;
            let i = block * WIDTH + lane;
            let count = arrayLength(&input);

            var value = identity();
            if i < count {
                value = input[i];
            }
            scratch[lane] = value;
            workgroupBarrier();

            if lane < 128u {
                let right = lane * 2u + 1u;
                scratch[right] = combine(scratch[right - 1u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 64u {
                let right = lane * 4u + 3u;
                scratch[right] = combine(scratch[right - 2u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 32u {
                let right = lane * 8u + 7u;
                scratch[right] = combine(scratch[right - 4u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 16u {
                let right = lane * 16u + 15u;
                scratch[right] = combine(scratch[right - 8u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 8u {
                let right = lane * 32u + 31u;
                scratch[right] = combine(scratch[right - 16u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 4u {
                let right = lane * 64u + 63u;
                scratch[right] = combine(scratch[right - 32u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 2u {
                let right = lane * 128u + 127u;
                scratch[right] = combine(scratch[right - 64u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 1u {
                let right = lane * 256u + 255u;
                scratch[right] = combine(scratch[right - 128u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 1u {
                let right = lane * 128u + 191u;
                scratch[right] = combine(scratch[right - 64u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 3u {
                let right = lane * 64u + 95u;
                scratch[right] = combine(scratch[right - 32u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 7u {
                let right = lane * 32u + 47u;
                scratch[right] = combine(scratch[right - 16u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 15u {
                let right = lane * 16u + 23u;
                scratch[right] = combine(scratch[right - 8u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 31u {
                let right = lane * 8u + 11u;
                scratch[right] = combine(scratch[right - 4u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 63u {
                let right = lane * 4u + 5u;
                scratch[right] = combine(scratch[right - 2u], scratch[right]);
            }
            workgroupBarrier();
            if lane < 127u {
                let right = lane * 2u + 2u;
                scratch[right] = combine(scratch[right - 1u], scratch[right]);
            }
            workgroupBarrier();

            if i < count {
                if lane == 0u {
                    output[i] = identity();
                } else {
                    output[i] = scratch[lane - 1u];
                }
            }

            if lane == 0u && i < count {
                totals[block] = scratch[WIDTH - 1u];
            }
        }
        ");

        assert_snapshot!(propagate.source, @"
        @group(0) @binding(0)
        var<storage, read> offsets: array<i32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<i32>;

        fn combine(arg0: i32, arg1: i32) -> i32 {
            let v2 = arg0 + arg1;
            return v2;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let block = group.y * grid.x + group.x;
            let i = block * 256u + lane;

            if block > 0u && i < arrayLength(&output) {
                output[i] = combine(offsets[block], output[i]);
            }
        }
        ");
    }
}
