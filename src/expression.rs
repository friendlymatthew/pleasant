use crate::{
    Buffer, Gpu, StorageType,
    compiled::Kernel,
    execution::Commands,
    graph::Operation,
    input::{BoundInput, InputBinding},
    ir::{Graph, Node},
    shape::{IntoShape, Shape},
    types::GpuType,
    wgsl,
};
use anyhow::Result;
use std::rc::Rc;

/// Symbolic values for a single fused shader.
pub(crate) struct Expression<O: Shape> {
    graph: Rc<Graph>,
    roots: O::Ids,
}

impl<O: Shape> Clone for Expression<O>
where
    O::Ids: Clone,
{
    fn clone(&self) -> Self {
        Self {
            graph: self.graph.clone(),
            roots: self.roots.clone(),
        }
    }
}

impl<T: StorageType> Expression<T> {
    pub(crate) fn new() -> Self {
        let graph = Rc::new(Graph::new());
        let roots = graph.input::<T>(0).id();

        Self { graph, roots }
    }

    pub(crate) fn kernel(&self, inputs: Vec<InputBinding>) -> Kernel {
        wgsl::emit_map::<T>(self.transform(inputs), 256)
    }

    #[cfg(test)]
    fn wgsl(&self, inputs: Vec<InputBinding>) -> String {
        self.kernel(inputs).source
    }
}

impl<A: StorageType, B: StorageType> Expression<(A, B)> {
    pub(crate) fn unzip_kernel(&self, inputs: Vec<InputBinding>) -> Kernel {
        wgsl::emit_unzip(
            &self.graph,
            [self.roots.0, self.roots.1],
            inputs,
            &[A::TYPE, B::TYPE],
        )
    }
}

impl<T: StorageType> Operation<T> for Expression<T> {
    fn name(&self) -> &'static str {
        "map"
    }

    fn is_identity(&self) -> bool {
        matches!(self.graph.get_node(self.roots).node, Node::Arg(0))
    }

    fn prepare(&self, gpu: &Gpu, input: &[BoundInput<'_>], output: &Buffer<T>) -> Result<Commands> {
        let kernel = self
            .kernel(BoundInput::signature(input))
            .compile(gpu, "pleasant map")?;
        Ok(Commands::Compute(vec![
            kernel.prepare_dispatch(gpu, input, output)?,
        ]))
    }
}

impl<O: GpuType> Expression<O> {
    #[cfg(test)]
    pub(crate) fn function_wgsl(&self, inputs: Vec<InputBinding>) -> String {
        self.transform(inputs).standalone()
    }

    pub(crate) fn transform(&self, inputs: Vec<InputBinding>) -> wgsl::Transform {
        wgsl::emit_transform(&self.graph, self.roots, inputs)
    }
}

impl<O: Shape> Expression<O> {
    // slot zero holds original positions, and every original input becomes a lookup
    pub(crate) fn filtered(&self, slots: &[(usize, InputBinding)]) -> Self {
        let graph = Rc::new(Graph::new());
        let position = graph.input::<u32>(0).id();

        let roots = graph.import_with(&self.graph, &self.roots, |node| match node {
            Node::Index => Node::Arg(0),
            Node::Arg(i) => {
                let (slot, binding) = slots[i as usize];

                match binding {
                    InputBinding::Element(_) => Node::Load {
                        length: graph.input::<u32>(slot as u32).id(),
                        index: position,
                        fallback: None,
                    },
                    InputBinding::Buffer(_) => Node::Arg(slot as u32),
                    _ => unreachable!("dynamic slots are assigned during binding"),
                }
            }
            node => node,
        });

        Self { graph, roots }
    }

    pub(crate) fn map<'a, R: IntoShape>(
        &'a self,
        f: impl FnOnce(O::View<'a>) -> R,
    ) -> Expression<R::Shape> {
        let input = O::view(&self.graph, &self.roots);
        let roots = f(input).into_ids(&self.graph);
        Expression {
            graph: Rc::clone(&self.graph),
            roots,
        }
    }
}

impl<O: Shape> Expression<O>
where
    O::Ids: Clone,
{
    pub(crate) fn enumerate(&self) -> Expression<(u32, O)> {
        Expression {
            graph: self.graph.clone(),
            roots: (self.graph.index().id(), self.roots.clone()),
        }
    }

    pub(crate) fn with_buffer<T: StorageType>(&self, slot: usize) -> Expression<(O, Buffer<T>)> {
        let graph = Rc::new(self.graph.as_ref().clone());
        let argument = graph.input::<u32>(slot as u32).id();
        Expression {
            graph,
            roots: (self.roots.clone(), argument),
        }
    }

    pub(crate) fn join<P: Shape>(
        &self,
        other: &Expression<P>,
        slots: &[usize],
    ) -> Expression<(O, P)> {
        // we are doing a deep copy of the graph here, which is a bit unforch
        let graph = Rc::new(self.graph.as_ref().clone());

        let roots = graph.import(&other.graph, &other.roots, slots);
        Expression {
            graph,
            roots: (self.roots.clone(), roots),
        }
    }

    #[cfg(test)]
    pub(crate) fn zip<T: StorageType>(&self, slot: usize) -> Expression<(O, T)> {
        self.join(&Expression::<T>::new(), &[slot])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Type::*;
    use InputBinding::Element;
    use insta::assert_snapshot;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate(source: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));

        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));

        module
    }

    fn validated_shader<O: GpuType>(pipeline: &Expression<O>, inputs: Vec<InputBinding>) -> String {
        let source = pipeline.function_wgsl(inputs);
        validate(&source);

        source
    }

    fn validated_kernel<O: StorageType>(
        pipeline: &Expression<O>,
        inputs: Vec<InputBinding>,
    ) -> String {
        let kernel = pipeline.kernel(inputs.clone());

        assert_eq!(kernel.layout.inputs, inputs);
        assert_eq!(kernel.layout.outputs, [O::TYPE]);

        let source = kernel.source;

        let module = validate(&source);
        assert_eq!(module.entry_points.len(), 1);

        let entry = &module.entry_points[0];
        assert_eq!(entry.name, "main");
        assert_eq!(entry.stage, naga::ShaderStage::Compute);
        assert_eq!(entry.workgroup_size, [kernel.workgroup_size, 1, 1]);

        let mut bindings: Vec<_> = module
            .global_variables
            .iter()
            .map(|(_, var)| {
                let binding = var.binding.as_ref().unwrap();
                (binding.group, binding.binding)
            })
            .collect();

        bindings.sort_unstable();

        assert_eq!(
            bindings,
            (0..kernel.layout.binding_count() as u32)
                .map(|i| (0, i))
                .collect::<Vec<_>>()
        );

        source
    }

    #[derive(Clone, Copy, crate::GpuStruct)]
    #[repr(C)]
    struct Pair {
        a: u32,
        b: u32,
    }

    #[test]
    fn projected_struct_fuses_and_drops_unused_work() {
        let pipeline = Expression::<u32>::new()
            .map(|x| Pair::expr(x + 1, x * 99))
            .map(|p| p.a + p.a);

        let source = validated_kernel(&pipeline, vec![Element(U32)]);

        assert!(!source.contains("Record_"));
        assert!(!source.contains("99u"));
        assert_eq!(source.matches(" + 1u").count(), 1);
        assert_eq!(source.matches("@binding(").count(), 2);
    }

    #[test]
    fn struct_bindings_share_one_declaration_and_no_temporary_buffer() {
        let pipeline = Expression::<Pair>::new()
            .map(|p| Pair::expr(p.b, p.a))
            .map(|p| Pair::expr(p.a + 1, p.b));

        let source = validated_kernel(&pipeline, vec![Element(Pair::TYPE)]);

        assert_eq!(source.matches("struct Record_").count(), 1);
        assert_eq!(source.matches("Record_u32_u32(").count(), 1);
        assert_eq!(source.matches("@binding(").count(), 2);
    }

    #[test]
    fn packed_elements_and_lookups_share_a_length_uniform() {
        let pipeline = Expression::<u8>::new()
            .zip::<u8>(1)
            .with_buffer::<u8>(2)
            .map(|((x, y), table)| x + y + table.get(0).unwrap_or(0));

        let source = validated_kernel(
            &pipeline,
            vec![Element(U8), Element(U8), InputBinding::Buffer(U8)],
        );

        assert!(source.contains("@binding(4)\nvar<uniform> lengths"));
        assert!(source.contains("lengths.len2"));
        assert!(source.contains("input2["));
    }

    #[test]
    fn lookup_bindings_are_independent_and_guarded() {
        let base = Expression::<u32>::new();
        let lookup = base
            .with_buffer::<i32>(1)
            .map(|(i, b)| b.get(i).unwrap_or(-7));
        let zipped = base.zip::<f32>(1).map(|(_, x)| x);

        validate(&lookup.function_wgsl(vec![Element(U32), InputBinding::Buffer(I32)]));
        validated_kernel(&base, vec![Element(U32)]);
        validated_kernel(&zipped, vec![Element(U32), Element(F32)]);

        let source = lookup.wgsl(vec![Element(U32), InputBinding::Buffer(I32)]);
        validate(&source);
        assert_snapshot!(source, @"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read> input1: array<i32>;

        @group(0) @binding(2)
        var<storage, read_write> output: array<i32>;

        fn transform(arg0: u32, arg1: u32) -> i32 {
            var v3 = (-7i);
            if arg0 < arg1 {
                v3 = input1[arg0];
            }
            return v3;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let i = (group.y * grid.x + group.x) * 256u + lane;
            if i < arrayLength(&input) {
                output[i] = transform(input[i], arrayLength(&input1));
            }
        }
        ");
    }

    #[test]
    fn zip_preserves_argument_order_and_index() {
        let pipeline = Expression::<u32>::new()
            .map(|x| x + 1)
            .zip::<i32>(1)
            .enumerate()
            .map(|(i, (x, y))| y.lt(0).select(i, x));

        assert_snapshot!(validated_kernel(&pipeline, vec![Element(U32), Element(I32)]), @"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read> input1: array<i32>;

        @group(0) @binding(2)
        var<storage, read_write> output: array<u32>;

        fn transform(arg0: u32, arg1: i32, index: u32) -> u32 {
            let v2 = arg0 + 1u;
            let v6 = arg1 < 0i;
            let v7 = select(v2, index, v6);
            return v7;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let i = (group.y * grid.x + group.x) * 256u + lane;
            if i < arrayLength(&input) {
                output[i] = transform(input[i], input1[i], i);
            }
        }
        ");
    }

    #[test]
    #[should_panic(expected = "cannot combine expressions from different graphs")]
    fn zip_rejects_captured_operand_from_sibling_branch() {
        let base = Expression::<u32>::new();
        // Slot 1 refers to a different input in each branch.
        let ab = base.zip::<u32>(1);
        let ac = base.zip::<u32>(1);

        ab.map(|(_, y)| {
            let _ = ac.map(|(_, z)| y + z);
            y
        });
    }

    #[test]
    fn zip_keeps_branch_signatures_independent() {
        let base = Expression::<u32>::new().map(|x| x * 2);
        let original = base.wgsl(vec![Element(U32)]);

        let signed = base.zip::<i32>(1).map(|(_, y)| y);
        let float = base.zip::<f32>(1).map(|(x, y)| x.eq(0).select(y, 0.0f32));
        let ignored = base.zip::<u32>(1).map(|(x, _)| x);

        assert_eq!(base.wgsl(vec![Element(U32)]), original);
        assert!(validated_kernel(&signed, vec![Element(U32), Element(I32)]).contains("arg1: i32"));
        assert!(validated_kernel(&float, vec![Element(U32), Element(F32)]).contains("arg1: f32"));
        assert!(
            validated_kernel(&ignored, vec![Element(U32), Element(U32)])
                .contains("transform(input[i], input1[i])")
        );
    }

    #[test]
    fn enumerate_emits_one_index_for_nested_values() {
        let pipeline = Expression::<u32>::new()
            .map(|x| (x, [x, x]))
            .enumerate()
            .enumerate()
            .map(|(j, (i, (x, [a, b])))| i + x + a + b + j);

        assert_snapshot!(validated_shader(&pipeline, vec![Element(U32)]), @r"
        fn transform(arg0: u32, index: u32) -> u32 {
            let v3 = index + arg0;
            let v4 = v3 + arg0;
            let v5 = v4 + arg0;
            let v6 = v5 + index;
            return v6;
        }
        ");

        let source = validated_kernel(&pipeline, vec![Element(U32)]);

        assert!(source.contains("output[i] = transform(input[i], i);"));
    }

    #[test]
    fn enumerate_omits_unused_indices_on_shared_graphs() {
        let base = Expression::<f32>::new();
        let original = base.wgsl(vec![Element(F32)]);
        let indexed = base.enumerate();

        let positions = indexed.map(|(i, _)| i);
        let values = indexed.map(|(_, x)| x);
        let unrelated = base.map(|x| x + 1.0);

        assert_snapshot!(validated_shader(&positions, vec![Element(F32)]), @r"
        fn transform(arg0: f32, index: u32) -> u32 {
            return index;
        }
        ");

        assert_eq!(validated_kernel(&values, vec![Element(F32)]), original);
        assert_eq!(base.wgsl(vec![Element(F32)]), original);
        assert!(!validated_kernel(&unrelated, vec![Element(F32)]).contains("index: u32"));
    }

    #[test]
    fn custom_workgroup_size_matches_metadata() {
        let pipeline = Expression::<i32>::new();
        let kernel = wgsl::emit_map::<i32>(pipeline.transform(vec![Element(I32)]), 64);

        assert_eq!(kernel.workgroup_size, 64);
        assert_eq!(kernel.items_per_thread, 1);
        assert_eq!(kernel.elements_per_workgroup(), 64);

        assert_eq!(
            validate(&kernel.source).entry_points[0].workgroup_size,
            [64, 1, 1]
        );
    }

    #[test]
    fn identity_reuses_the_input_node() {
        let pipeline = Expression::<u32>::new();
        let identity = validated_shader(&pipeline, vec![Element(U32)]);

        assert_snapshot!(identity, @r"
        fn transform(arg0: u32) -> u32 {
            return arg0;
        }
        ");

        let pipeline = pipeline.map(|x| x);

        assert_eq!(pipeline.graph.len(), 1);
        assert_eq!(pipeline.function_wgsl(vec![Element(U32)]), identity);
    }

    #[test]
    fn fused_maps() {
        let mask = 255u32;

        let pipeline = Expression::<u32>::new()
            .map(|x| x & mask)
            .map(|x| x * 4)
            .map(|x| x + 1);

        assert_eq!(pipeline.graph.len(), 7);

        assert_snapshot!(validated_shader(&pipeline, vec![Element(U32)]), @r"
        fn transform(arg0: u32) -> u32 {
            let v2 = arg0 & 255u;
            let v4 = v2 * 4u;
            let v6 = v4 + 1u;
            return v6;
        }
        ");
    }

    #[test]
    fn maps_can_change_output_type() {
        let quotes = Expression::<u32>::new().map(|byte| byte.eq(34));
        let weights = quotes.map(|is_quote| is_quote.select(1.0f32, 0.0));

        assert_snapshot!(validated_shader(&weights, vec![Element(U32)]), @r"
        fn transform(arg0: u32) -> f32 {
            let v2 = arg0 == 34u;
            let v5 = select(0.0f, 1.0f, v2);
            return v5;
        }
        ");
    }

    #[test]
    fn tuple_reuses_the_same_input_three_times() {
        let triple = Expression::<u32>::new().map(|x| (x, x, x));

        assert_eq!(triple.graph.len(), 1);

        let result = triple.map(|(a, b, c)| a + b + c);
        drop(triple);
        assert_snapshot!(validated_shader(&result, vec![Element(U32)]), @r"
        fn transform(arg0: u32) -> u32 {
            let v1 = arg0 + arg0;
            let v2 = v1 + arg0;
            return v2;
        }
        ");
    }

    #[test]
    fn arrays_and_tuples_fuse_into_scalar_wgsl() {
        let pipeline = Expression::<u32>::new()
            .map(|x| ([x, x * x], (x.eq(34), x + 1)))
            .map(|([x, square], (quote, other))| quote.select(x + square, other));

        assert_snapshot!(validated_shader(&pipeline, vec![Element(U32)]), @r"
        fn transform(arg0: u32) -> u32 {
            let v1 = arg0 * arg0;
            let v3 = arg0 == 34u;
            let v5 = arg0 + 1u;
            let v6 = arg0 + v1;
            let v7 = select(v5, v6, v3);
            return v7;
        }
        ");
    }

    #[test]
    fn arrays_support_const_lengths_and_iteration() {
        let repeated = Expression::<u32>::new().map(|x| [x; 32]);

        assert_eq!(repeated.graph.len(), 1);

        let sum = repeated.map(|values| values.into_iter().reduce(|a, b| a + b).unwrap());

        assert_eq!(
            validated_shader(&sum, vec![Element(U32)])
                .matches(" + ")
                .count(),
            31
        );
    }

    #[test]
    fn branches_emit_only_their_own_dependencies() {
        let base = Expression::<u32>::new().map(|x| (x, x * x));

        let increment = base.map(|(x, _)| x + 1);
        let square = base.map(|(_, square)| square);

        assert_snapshot!(validated_shader(&increment, vec![Element(U32)]), @r"
        fn transform(arg0: u32) -> u32 {
            let v3 = arg0 + 1u;
            return v3;
        }
        ");

        assert_snapshot!(validated_shader(&square, vec![Element(U32)]), @r"
        fn transform(arg0: u32) -> u32 {
            let v1 = arg0 * arg0;
            return v1;
        }
        ");
    }

    #[test]
    fn twelve_element_tuple_preserves_order() {
        let pipeline = Expression::<u32>::new()
            .map(|x| (x, x, x, x, x, x, x, x, x, x, x, x + 1))
            .map(|(_, _, _, _, _, _, _, _, _, _, _, last)| last);

        assert_eq!(
            pipeline.function_wgsl(vec![Element(U32)]),
            Expression::<u32>::new()
                .map(|x| x + 1)
                .function_wgsl(vec![Element(U32)])
        );
    }

    #[test]
    fn identity_kernel() {
        let pipeline = Expression::<u32>::new();

        assert_snapshot!(validated_kernel(&pipeline, vec![Element(U32)]), @r"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<u32>;

        fn transform(arg0: u32) -> u32 {
            return arg0;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let i = (group.y * grid.x + group.x) * 256u + lane;
            if i < arrayLength(&input) {
                output[i] = transform(input[i]);
            }
        }
        ");
    }

    #[test]
    fn fused_map_kernel() {
        let pipeline = Expression::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x * 4)
            .map(|x| x + 1);

        assert_snapshot!(validated_kernel(&pipeline, vec![Element(U32)]), @r"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<u32>;

        fn transform(arg0: u32) -> u32 {
            let v2 = arg0 & 255u;
            let v4 = v2 * 4u;
            let v6 = v4 + 1u;
            return v6;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let i = (group.y * grid.x + group.x) * 256u + lane;
            if i < arrayLength(&input) {
                output[i] = transform(input[i]);
            }
        }
        ");
    }

    #[test]
    fn type_changing_kernel() {
        let pipeline = Expression::<u32>::new()
            .map(|byte| byte.eq(34))
            .map(|quote| quote.select(1.0f32, 0.0));

        assert_snapshot!(validated_kernel(&pipeline, vec![Element(U32)]), @r"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<f32>;

        fn transform(arg0: u32) -> f32 {
            let v2 = arg0 == 34u;
            let v5 = select(0.0f, 1.0f, v2);
            return v5;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let i = (group.y * grid.x + group.x) * 256u + lane;
            if i < arrayLength(&input) {
                output[i] = transform(input[i]);
            }
        }
        ");
    }

    #[test]
    fn classification_kernel() {
        let pipeline = Expression::<u32>::new()
            .map(|byte| (byte.eq(34), byte.eq(92)))
            .map(|(quote, escape)| quote.select(1u32, escape.select(2u32, 0u32)));

        assert_snapshot!(validated_kernel(&pipeline, vec![Element(U32)]), @r"
        @group(0) @binding(0)
        var<storage, read> input: array<u32>;

        @group(0) @binding(1)
        var<storage, read_write> output: array<u32>;

        fn transform(arg0: u32) -> u32 {
            let v2 = arg0 == 34u;
            let v4 = arg0 == 92u;
            let v7 = select(0u, 2u, v4);
            let v9 = select(v7, 1u, v2);
            return v9;
        }

        @compute @workgroup_size(256)
        fn main(
            @builtin(workgroup_id) group: vec3<u32>,
            @builtin(num_workgroups) grid: vec3<u32>,
            @builtin(local_invocation_index) lane: u32,
        ) {
            let i = (group.y * grid.x + group.x) * 256u + lane;
            if i < arrayLength(&input) {
                output[i] = transform(input[i]);
            }
        }
        ");
    }
}
