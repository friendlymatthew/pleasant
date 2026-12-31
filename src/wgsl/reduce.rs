use std::fmt::Write;

use super::{Transform, emit_literal, emit_type, storage};
use crate::{
    StorageType,
    compiled::Kernel,
    input::InputBinding,
    layout::KernelLayout,
    monoid::SymbolicMonoid,
    reduction::{ReduceConfig, ReduceStrategy},
};

pub(crate) fn emit_reduce<O: StorageType>(
    monoid: &SymbolicMonoid<O>,
    transform: Option<Transform>,
    config: ReduceConfig,
    strategy: ReduceStrategy,
) -> Kernel {
    let workgroup_size = config.workgroup_size;

    let blocks_per_workgroup = storage::lanes(O::TYPE);
    let workgroup_size = workgroup_size.max(blocks_per_workgroup);
    let elements_per_workgroup = config
        .elements_per_block()
        .checked_mul(blocks_per_workgroup)
        .expect("packed workgroup size overflow");
    let items_per_thread = elements_per_workgroup / workgroup_size;

    let element = [InputBinding::Element(O::TYPE)];
    let inputs = transform.as_ref().map_or(element.as_slice(), |f| &f.inputs);
    let layout = KernelLayout::new(inputs, &[O::TYPE]);
    let bindings = storage::bindings(&layout, "input", &["output"]);
    // write an identity summary for every inactive block on every replay
    let count = storage::capacity(&layout, "input");
    let active = if layout.inputs[0].dynamic() {
        "count0"
    } else {
        "count"
    };

    let (transform, value) = Transform::load(transform, &layout);

    let output = emit_type(O::TYPE);
    let scratch_type = storage::storage_type(O::TYPE);
    let lane_total = storage::pack(O::TYPE.packed_bits().unwrap_or(32), "acc");
    let identity = emit_literal(monoid.identity.into());
    let combine = monoid.combine_wgsl();

    // Striped loads keep adjacent lanes on adjacent elements at each iteration.
    let (first, step) = if strategy.striped_reads {
        ("lane".to_owned(), format!("offset * {workgroup_size}u"))
    } else {
        (format!("lane * {items_per_thread}u"), "offset".to_owned())
    };

    let mut source = format!(
        r#"{bindings}

var<workgroup> scratch: array<{scratch_type}, {workgroup_size}>;

{transform}{combine}
fn identity() -> {output} {{
    return {identity};
}}

@compute @workgroup_size({workgroup_size})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let block = group.y * grid.x + group.x;
    let start = block * {elements_per_workgroup}u + {first};
    let count = {count};
    var acc = identity();

    for (var offset = 0u; offset < {items_per_thread}u; offset++) {{
        let i = start + {step};
        if i < {active} {{
            acc = combine(acc, {value});
        }}
    }}

    scratch[lane] = {lane_total};
"#
    );

    emit_tree(
        &mut source,
        workgroup_size,
        O::TYPE,
        config.elements_per_block(),
        strategy.sequential_tree,
    );

    Kernel {
        source,
        layout,
        blocks_per_workgroup,
        workgroup_size,
        items_per_thread,
    }
}

fn emit_tree(
    source: &mut String,
    workgroup_size: u32,
    ty: crate::types::Type,
    elements_per_block: u32,
    sequential: bool,
) {
    let mut stride = 1;

    let segment = workgroup_size / storage::lanes(ty);
    let end = if ty.packed_bits().is_some() {
        segment
    } else {
        segment / 2
    };
    while stride < end {
        // Halving the distance keeps active lanes contiguous but reorders inputs.
        let (distance, active) = if sequential {
            let half = end / stride;
            (half, format!("lane < {half}u"))
        } else {
            let mask = 2 * stride - 1;
            (stride, format!("(lane & {mask}u) == 0u"))
        };
        let merge = storage::scratch_combine(ty, "lane", &format!("lane + {distance}u"));

        writeln!(
            source,
            r#"
    workgroupBarrier();
    if {active} {{
        scratch[lane] = {merge};
    }}"#
        )
        .unwrap();

        stride *= 2;
    }

    let result = if ty == crate::types::Type::Bool {
        // clear unused summary bits even when the identity is true
        let word = storage::summaries(ty, segment, 0);
        let valid = format!("min(32u, 1u + (count - start - 1u) / {elements_per_block}u)");

        format!("extractBits({word}, 0u, {valid})")
    } else if ty.packed_bits().is_some() {
        storage::summaries(ty, segment, 0)
    } else {
        let last = if sequential { 1 } else { stride };
        format!("combine(scratch[0], scratch[{last}])")
    };

    // skip padding groups in a 2d grid
    writeln!(
        source,
        r#"
    workgroupBarrier();
    if lane == 0u && start < count {{
        output[block] = {result};
    }}
}}"#
    )
    .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Expression, Monoid, monoid, types::Type};
    use insta::assert_snapshot;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate(source: &str, size: u32) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));

        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));

        let entry = &module.entry_points[0];

        assert_eq!(entry.name, "main");
        assert_eq!(entry.stage, naga::ShaderStage::Compute);
        assert_eq!(entry.workgroup_size, [size, 1, 1]);
    }

    #[test]
    fn initial_pass_fuses_maps_and_partial_pass_reduces_outputs() {
        let reduction = Expression::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x.eq(34).select(1.0f32, 0.0f32))
            .reduce(monoid::SumF32);

        let config = ReduceConfig {
            workgroup_size: 4,
            items_per_thread: 2,
        };
        let initial = reduction.initial_kernel(config, vec![InputBinding::Element(Type::U32)]);
        let partial = reduction.partial_kernel(config);

        assert_eq!(initial.layout.inputs, [InputBinding::Element(Type::U32)]);
        assert_eq!(initial.layout.outputs, [Type::F32]);
        assert_eq!(partial.layout.inputs, [InputBinding::Element(Type::F32)]);
        assert_eq!(partial.layout.outputs, initial.layout.outputs);

        for kernel in [&initial, &partial] {
            assert_eq!(kernel.workgroup_size, config.workgroup_size);
            assert_eq!(kernel.items_per_thread, config.items_per_thread);
            assert_eq!(kernel.elements_per_block(), config.elements_per_block());
            validate(&kernel.source, config.workgroup_size);
        }

        assert_snapshot!(initial.source, @"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<f32>;

        var<workgroup> scratch: array<f32, 4>;

        fn transform(arg0: u32) -> f32 {
            let v2 = arg0 & 255u;
            let v4 = v2 == 34u;
            let v7 = select(0.0f, 1.0f, v4);
            return v7;
        }

        fn combine(arg0: f32, arg1: f32) -> f32 {
            let v2 = arg0 + arg1;
            return v2;
        }

        fn identity() -> f32 {
            return 0.0f;
        }

        @compute @workgroup_size(4)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let block = group.y * grid.x + group.x;
            let start = block * 8u + lane * 2u;
            let count = arrayLength(&input);
            var acc = identity();

            for (var offset = 0u; offset < 2u; offset++) {
                let i = start + offset;
                if i < count {
                    acc = combine(acc, transform(input[i]));
                }
            }

            scratch[lane] = acc;

            workgroupBarrier();
            if (lane & 1u) == 0u {
                scratch[lane] = combine(scratch[lane], scratch[lane + 1u]);
            }

            workgroupBarrier();
            if lane == 0u && start < count {
                output[block] = combine(scratch[0], scratch[2]);
            }
        }
        ");

        assert_snapshot!(partial.source, @"
        @group(0) @binding(0)
        var<storage, read> input: array<f32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<f32>;

        var<workgroup> scratch: array<f32, 4>;

        fn combine(arg0: f32, arg1: f32) -> f32 {
            let v2 = arg0 + arg1;
            return v2;
        }

        fn identity() -> f32 {
            return 0.0f;
        }

        @compute @workgroup_size(4)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let block = group.y * grid.x + group.x;
            let start = block * 8u + lane * 2u;
            let count = arrayLength(&input);
            var acc = identity();

            for (var offset = 0u; offset < 2u; offset++) {
                let i = start + offset;
                if i < count {
                    acc = combine(acc, input[i]);
                }
            }

            scratch[lane] = acc;

            workgroupBarrier();
            if (lane & 1u) == 0u {
                scratch[lane] = combine(scratch[lane], scratch[lane + 1u]);
            }

            workgroupBarrier();
            if lane == 0u && start < count {
                output[block] = combine(scratch[0], scratch[2]);
            }
        }
        ");
    }

    #[test]
    fn ordered_tree_for_custom_monoid() {
        struct FirstNonzero;

        impl Monoid for FirstNonzero {
            type Element = u32;

            fn identity(&self) -> u32 {
                0
            }

            fn combine<'a>(&self, lhs: Expr<'a, u32>, rhs: Expr<'a, u32>) -> Expr<'a, u32> {
                lhs.eq(0).select(rhs, lhs)
            }
        }

        let reduction = Expression::<u32>::new().reduce(FirstNonzero);
        let config = ReduceConfig {
            workgroup_size: 8,
            items_per_thread: 1,
        };

        let kernel = reduction.initial_kernel(config, vec![InputBinding::Element(Type::U32)]);

        validate(&kernel.source, config.workgroup_size);
        assert_snapshot!(kernel.source, @"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<u32>;

        var<workgroup> scratch: array<u32, 8>;

        fn transform(arg0: u32) -> u32 {
            return arg0;
        }

        fn combine(arg0: u32, arg1: u32) -> u32 {
            let v3 = arg0 == 0u;
            let v4 = select(arg0, arg1, v3);
            return v4;
        }

        fn identity() -> u32 {
            return 0u;
        }

        @compute @workgroup_size(8)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let block = group.y * grid.x + group.x;
            let start = block * 8u + lane * 1u;
            let count = arrayLength(&input);
            var acc = identity();

            for (var offset = 0u; offset < 1u; offset++) {
                let i = start + offset;
                if i < count {
                    acc = combine(acc, transform(input[i]));
                }
            }

            scratch[lane] = acc;

            workgroupBarrier();
            if (lane & 1u) == 0u {
                scratch[lane] = combine(scratch[lane], scratch[lane + 1u]);
            }

            workgroupBarrier();
            if (lane & 3u) == 0u {
                scratch[lane] = combine(scratch[lane], scratch[lane + 2u]);
            }

            workgroupBarrier();
            if lane == 0u && start < count {
                output[block] = combine(scratch[0], scratch[4]);
            }
        }
        ");
    }

    #[test]
    fn default_passes_use_one_barrier_per_tree_level() {
        let reduction = Expression::<i32>::new().reduce(monoid::MaxI32);

        for source in [
            reduction.initial_wgsl(vec![InputBinding::Element(Type::I32)]),
            reduction.partial_wgsl(),
        ] {
            validate(&source, 256);

            assert!(source.contains("block * 1024u + lane * 4u;"));
            assert!(source.contains("start + offset;"));
            assert!(source.contains("if lane < 128u"));
            assert_eq!(source.matches("workgroupBarrier();").count(), 8);
            assert!(source.contains("combine(scratch[0], scratch[1])"));
        }
    }

    #[test]
    fn floating_point_extrema_and_smallest_tree() {
        let config = ReduceConfig {
            workgroup_size: 2,
            items_per_thread: 3,
        };

        for reduction in [
            Expression::<f32>::new().reduce(monoid::MinF32),
            Expression::<f32>::new().reduce(monoid::MaxF32),
        ] {
            let kernel = reduction.partial_kernel(config);

            validate(&kernel.source, 2);

            assert_eq!(kernel.source.matches("workgroupBarrier();").count(), 1);
            assert!(kernel.source.contains("combine(scratch[0], scratch[1])"));
        }
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_incomplete_tree() {
        let config = ReduceConfig {
            workgroup_size: 6,
            items_per_thread: 1,
        };

        Expression::<u32>::new()
            .reduce(monoid::SumU32)
            .initial_kernel(config, vec![InputBinding::Element(Type::U32)]);
    }

    #[test]
    #[should_panic(expected = "items per thread must be positive")]
    fn rejects_empty_lane() {
        let config = ReduceConfig {
            items_per_thread: 0,
            ..Default::default()
        };

        Expression::<u32>::new()
            .reduce(monoid::SumU32)
            .initial_kernel(config, vec![InputBinding::Element(Type::U32)]);
    }
}
