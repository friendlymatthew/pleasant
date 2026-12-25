use super::{Transform, emit_inputs, emit_literal, emit_type};
use crate::{
    InputShape, StorageType, compiled::Kernel, monoid::SymbolicMonoid, prefix_scan::PrefixScanKind,
};

const WIDTH: u32 = 256;

pub(crate) fn emit_prefix_scan<I: InputShape, O: StorageType>(
    monoid: &SymbolicMonoid<O>,
    kind: PrefixScanKind,
    transform: Option<Transform>,
) -> Kernel {
    let inputs = emit_inputs(I::TYPES);
    let binding = I::TYPES.len();
    let totals_binding = binding + 1;
    let output = emit_type(O::TYPE);
    let identity = emit_literal(monoid.identity.into());
    let combine = monoid.combine_wgsl();

    let (transform, value) = match transform {
        Some(function) => (format!("{}\n", function.source), function.call(binding)),
        None => (String::new(), "input[i]".into()),
    };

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

    // the Brent–Kung algorithm builds inclusive prefixes in shared memory
    let source = format!(
        r#"{inputs}@group(0) @binding({binding})
var<storage, read_write> output: array<{output}>;

@group(0) @binding({totals_binding})
var<storage, read_write> totals: array<{output}>;

const WIDTH = {WIDTH}u;
var<workgroup> scratch: array<{output}, WIDTH>;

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
    let i = block * WIDTH + lane;
    let count = arrayLength(&input);

    var value = identity();
    if i < count {{
        value = {value};
    }}
    scratch[lane] = value;
    workgroupBarrier();

    for (var stride = 1u; stride < WIDTH; stride *= 2u) {{
        let right = (lane + 1u) * 2u * stride - 1u;
        if right < WIDTH {{
            scratch[right] = combine(scratch[right - stride], scratch[right]);
        }}
        workgroupBarrier();
    }}

    for (var stride = WIDTH / 4u; stride > 0u; stride /= 2u) {{
        let right = (lane * 2u + 3u) * stride - 1u;
        if right < WIDTH {{
            scratch[right] = combine(scratch[right - stride], scratch[right]);
        }}
        workgroupBarrier();
    }}

    if i < count {{
        {store}
    }}

    if lane == 0u && i < count {{
        totals[block] = scratch[WIDTH - 1u];
    }}
}}
"#
    );

    Kernel {
        source,
        inputs: I::TYPES.to_vec(),
        outputs: vec![O::TYPE, O::TYPE],
        workgroup_size: WIDTH,
        items_per_thread: 1,
    }
}

pub(crate) fn emit_propagate<T: StorageType>(monoid: &SymbolicMonoid<T>) -> Kernel {
    let ty = emit_type(T::TYPE);
    let combine = monoid.combine_wgsl();

    let source = format!(
        r#"@group(0) @binding(0)
var<storage, read> offsets: array<{ty}>;

@group(0) @binding(1)
var<storage, read_write> output: array<{ty}>;

{combine}
@compute @workgroup_size({WIDTH})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let block = group.y * grid.x + group.x;
    let i = block * {WIDTH}u + lane;

    if block > 0u && i < arrayLength(&output) {{
        output[i] = combine(offsets[block], output[i]);
    }}
}}
"#
    );

    Kernel {
        source,
        inputs: vec![T::TYPE],
        outputs: vec![T::TYPE],
        workgroup_size: WIDTH,
        items_per_thread: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pipeline, Sum, types::Type};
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
            [kernel.block_size(), 1, 1]
        );
        assert_eq!(
            module
                .global_variables
                .iter()
                .filter(|(_, var)| var.binding.is_some())
                .count(),
            kernel.inputs.len() + kernel.outputs.len()
        );
    }

    #[test]
    fn initial_totals_and_propagation() {
        let monoid = SymbolicMonoid::<i32>::new(Sum);
        let map = Pipeline::<u32>::new().map(|x| x.eq(123).select(1i32, -1i32));

        let initial =
            emit_prefix_scan::<u32, i32>(&monoid, PrefixScanKind::Inclusive, Some(map.transform()));
        let totals = emit_prefix_scan::<i32, i32>(&monoid, PrefixScanKind::Exclusive, None);
        let propagate = emit_propagate(&monoid);

        for kernel in [&initial, &totals, &propagate] {
            validate(kernel);
        }

        assert_eq!(initial.inputs, [Type::U32]);
        assert_eq!(initial.outputs, [Type::I32, Type::I32]);
        assert_eq!(totals.inputs, [Type::I32]);
        assert_eq!(totals.outputs, initial.outputs);
        assert_eq!(propagate.inputs, [Type::I32]);
        assert_eq!(propagate.outputs, [Type::I32]);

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

            for (var stride = 1u; stride < WIDTH; stride *= 2u) {
                let right = (lane + 1u) * 2u * stride - 1u;
                if right < WIDTH {
                    scratch[right] = combine(scratch[right - stride], scratch[right]);
                }
                workgroupBarrier();
            }

            for (var stride = WIDTH / 4u; stride > 0u; stride /= 2u) {
                let right = (lane * 2u + 3u) * stride - 1u;
                if right < WIDTH {
                    scratch[right] = combine(scratch[right - stride], scratch[right]);
                }
                workgroupBarrier();
            }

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

            for (var stride = 1u; stride < WIDTH; stride *= 2u) {
                let right = (lane + 1u) * 2u * stride - 1u;
                if right < WIDTH {
                    scratch[right] = combine(scratch[right - stride], scratch[right]);
                }
                workgroupBarrier();
            }

            for (var stride = WIDTH / 4u; stride > 0u; stride /= 2u) {
                let right = (lane * 2u + 3u) * stride - 1u;
                if right < WIDTH {
                    scratch[right] = combine(scratch[right - stride], scratch[right]);
                }
                workgroupBarrier();
            }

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
