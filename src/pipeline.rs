use anyhow::Result;
use std::{marker::PhantomData, rc::Rc};

use crate::{
    Buffer, CompiledPipeline, Gpu, InputShape,
    compiled::{CompiledOperation, Kernel},
    input::{InputSignature, InputSlot, ZipInputs},
    ir::{Graph, Node, TypedNode},
    shape::{IntoShape, Shape},
    types::{GpuType, StorageType},
    wgsl,
};

pub struct Pipeline<I: Shape, O: Shape = I> {
    graph: Rc<Graph>,
    roots: O::Ids,
    marker: PhantomData<I>,
}

impl<I: Shape, O: Shape> Clone for Pipeline<I, O>
where
    O::Ids: Clone,
{
    fn clone(&self) -> Self {
        Self {
            graph: Rc::clone(&self.graph),
            roots: self.roots.clone(),
            marker: PhantomData,
        }
    }
}

impl<I: GpuType> Default for Pipeline<I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I: GpuType> Pipeline<I> {
    pub fn new() -> Self {
        let graph = Rc::new(Graph::new());
        let roots = graph.input::<I>(0).id();
        Self {
            graph,
            roots,
            marker: PhantomData,
        }
    }
}

impl<I: InputShape, O: Shape> Pipeline<I, O>
where
    O::Ids: Clone,
{
    pub(crate) fn join<J: InputShape, P: Shape>(
        &self,
        right: &Pipeline<J, P>,
    ) -> Pipeline<I::Joined, (O, P)>
    where
        I: ZipInputs<J>,
    {
        let graph = Rc::new(self.graph.as_ref().clone());
        // todo: reuse binding slots when both branches read the same buffer in the same way
        let roots = graph.import(&right.graph, &right.roots, I::INPUTS.len() as u32);
        Pipeline {
            graph,
            roots: (self.roots.clone(), roots),
            marker: PhantomData,
        }
    }

    fn append<T: InputSlot>(&self) -> Pipeline<I::Appended<T>, (O, T)>
    where
        I::Appended<T>: InputShape,
    {
        // fork so siblings can use the same argument slot for different types
        let graph = Rc::new(self.graph.as_ref().clone());
        let argument = graph.push_node(TypedNode {
            ty: T::BINDING.argument_type(),
            node: Node::Arg(I::INPUTS.len() as u32),
        });

        Pipeline {
            graph,
            roots: (self.roots.clone(), argument),
            marker: PhantomData,
        }
    }

    /// pairs the current value with the next input buffer's element
    /// supply all buffers in order, on the same GPU and with equal lengths
    /// chaining zips nests the values but keeps the buffer tuple flat
    ///
    /// ```
    /// use pleasant::{Gpu, Pipeline};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let a = gpu.upload(&[1u32, 2, 3])?;
    /// let b = gpu.upload(&[4u32, 5, 6])?;
    ///
    /// let add = Pipeline::<u32>::new()
    ///     .zip::<u32>()
    ///     .map(|(x, y)| x + y)
    ///     .compile(&gpu)?;
    ///
    /// assert_eq!(add.run((&a, &b))?.readback()?, [5, 7, 9]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::{Buffer, CompiledPipeline};
    /// fn wrong_order(p: &CompiledPipeline<(u32, f32), f32>, x: &Buffer<u32>, y: &Buffer<f32>) {
    ///     let _ = p.run((y, x));
    /// }
    /// ```
    pub fn zip<T: StorageType>(&self) -> Pipeline<I::Appended<T>, (O, T)>
    where
        I::Appended<T>: InputShape,
    {
        self.append::<T>()
    }

    /// bind a nonempty read-only lookup buffer alongside the current value
    ///
    /// supply buffers in binding order at execution time. the first input controls
    /// the output length and zipped inputs must still match that first length
    ///
    /// ```
    /// use pleasant::{Gpu, Pipeline};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let indices = gpu.upload(&[2u32, 0, 2, u32::MAX])?;
    /// let values = gpu.upload(&[10.0f32, 20.0, 30.0])?;
    ///
    /// let gather = Pipeline::<u32>::new()
    ///     .with_buffer::<f32>()
    ///     .map(|(i, values)| values.get(i).unwrap_or(-1.0))
    ///     .compile(&gpu)?;
    ///
    /// let output = gather.run((&indices, &values))?;
    /// assert_eq!(output.readback()?, [30.0, 10.0, 30.0, -1.0]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Pipeline;
    /// let _ = Pipeline::<i32>::new().with_buffer::<u32>().map(|(i, b)| b.get(i).unwrap_or(0));
    /// ```
    ///
    /// ```compile_fail
    /// use pleasant::Pipeline;
    /// let _ = Pipeline::<u32>::new().with_buffer::<f32>().map(|(i, b)| b.get(i).unwrap_or(0u32));
    /// ```
    pub fn with_buffer<T: StorageType>(&self) -> Pipeline<I::Appended<Buffer<T>>, (O, Buffer<T>)>
    where
        I::Appended<Buffer<T>>: InputShape,
    {
        self.append::<Buffer<T>>()
    }
}

impl<I: Shape, O: Shape> Pipeline<I, O> {
    /// pairs each value with its zero-based input position as a symbolic `u32`
    /// note: the index is computed in the kernel and needs no extra buffer
    ///
    /// ```
    /// use pleasant::{Gpu, Pipeline};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let input = gpu.upload(&[10u32, 20, 30])?;
    /// let pipeline = Pipeline::<u32>::new()
    ///     .enumerate()
    ///     .map(|(i, x)| i + x)
    ///     .compile(&gpu)?;
    ///
    /// assert_eq!(pipeline.run(&input)?.readback()?, [10, 21, 32]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn enumerate(&self) -> Pipeline<I, (u32, O)>
    where
        O::Ids: Clone,
    {
        let index = self.graph.index().id();

        Pipeline {
            graph: Rc::clone(&self.graph),
            roots: (index, self.roots.clone()),
            marker: PhantomData,
        }
    }

    /// runs the closure once. The result shares the graph and owns its roots,
    /// so the original pipeline can be reused or dropped
    ///
    /// ```
    /// use pleasant::Pipeline;
    /// let pipeline = Pipeline::<u32>::new()
    ///     .map(|x| (x, [x, x * x]))
    ///     .map(|(x, [_, square])| x + square);
    /// assert!(pipeline.function_wgsl().contains("arg0 * arg0"));
    /// ```
    pub fn map<'a, R: IntoShape>(
        &'a self,
        f: impl FnOnce(O::View<'a>) -> R,
    ) -> Pipeline<I, R::Shape> {
        let input = O::view(&self.graph, &self.roots);
        let roots = f(input).into_ids(&self.graph);
        Pipeline {
            graph: Rc::clone(&self.graph),
            roots,
            marker: PhantomData,
        }
    }
}

impl<I: InputSignature, O: GpuType> Pipeline<I, O> {
    /// emits the scalar function and any read-only lookup declarations
    /// each lookup argument supplies its logical length in elements
    pub fn function_wgsl(&self) -> String {
        self.transform().standalone()
    }

    pub(crate) fn transform(&self) -> wgsl::Transform {
        wgsl::emit_transform(&self.graph, self.roots, I::INPUTS)
    }
}

impl<I: InputShape, O: StorageType> Pipeline<I, O> {
    pub(crate) fn is_identity(&self) -> bool {
        I::INPUTS.len() == 1 && matches!(self.graph.get_node(self.roots).node, Node::Arg(0))
    }

    pub(crate) fn kernel(&self) -> Kernel {
        wgsl::emit_map::<O>(self.transform(), 256)
    }

    /// compiles this computation on the given device without binding buffers
    /// the returned pipeline owns its kernels independently of this graph
    ///
    /// ```no_run
    /// use pleasant::{Gpu, Pipeline};
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let compiled = Pipeline::<u32>::new().map(|x| x * 2).compile(&gpu)?;
    /// assert_eq!(compiled.wgsl().len(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn compile(&self, gpu: &Gpu) -> Result<CompiledPipeline<I, O>> {
        let kernel = self.kernel().compile(gpu, "pleasant map")?;

        Ok(CompiledPipeline::new(
            gpu,
            CompiledOperation::Map { kernel },
        ))
    }

    /// emits a complete one-dimensional map. Bind the input buffers in order
    /// followed by the output, starting at group 0, binding 0
    /// With packed inputs, the last binding is a uniform of consecutive u32 values
    /// containing the dispatch length followed by each input length in elements.
    /// note: bools can be used internally, but cannot be stored directly
    ///
    /// ```compile_fail,E0599
    /// use pleasant::Pipeline;
    /// let _ = Pipeline::<u32>::new().map(|x| x.eq(34)).wgsl();
    /// ```
    ///
    /// ```compile_fail,E0599
    /// use pleasant::Pipeline;
    /// let _ = Pipeline::<bool>::new().map(|x| x.select(1u32, 0u32)).wgsl();
    /// ```
    pub fn wgsl(&self) -> String {
        self.kernel().source
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn validated_shader<I: InputSignature, O: GpuType>(pipeline: &Pipeline<I, O>) -> String {
        let source = pipeline.function_wgsl();
        validate(&source);

        source
    }

    fn validated_kernel<I: InputShape, O: StorageType>(pipeline: &Pipeline<I, O>) -> String {
        let kernel = pipeline.kernel();

        assert_eq!(kernel.layout.inputs, I::INPUTS);
        assert_eq!(kernel.layout.outputs, [O::TYPE]);

        let source = pipeline.wgsl();
        assert_eq!(source, kernel.source);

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

    #[test]
    fn packed_elements_and_lookups_share_a_length_uniform() {
        let pipeline = Pipeline::<u8>::new()
            .zip::<u8>()
            .with_buffer::<u8>()
            .map(|((x, y), table)| x + y + table.get(0).unwrap_or(0));

        let source = validated_kernel(&pipeline);

        assert!(source.contains("@binding(4)\nvar<uniform> lengths"));
        assert!(source.contains("lengths.len2"));
        assert!(source.contains("input2["));
    }

    #[test]
    fn lookup_bindings_are_independent_and_guarded() {
        let base = Pipeline::<u32>::new();
        let lookup = base
            .with_buffer::<i32>()
            .map(|(i, b)| b.get(i).unwrap_or(-7));
        let zipped = base.zip::<f32>().map(|(_, x)| x);

        validate(&lookup.function_wgsl());
        validated_kernel(&base);
        validated_kernel(&zipped);

        let source = lookup.wgsl();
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
        let pipeline = Pipeline::<u32>::new()
            .map(|x| x + 1)
            .zip::<i32>()
            .enumerate()
            .map(|(i, (x, y))| y.lt(0).select(i, x));

        assert_snapshot!(validated_kernel(&pipeline), @"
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
    fn zip_keeps_branch_signatures_independent() {
        let base = Pipeline::<u32>::new().map(|x| x * 2);
        let original = base.wgsl();

        let signed = base.zip::<i32>().map(|(_, y)| y);
        let float = base.zip::<f32>().map(|(x, y)| x.eq(0).select(y, 0.0f32));
        let ignored = base.zip::<u32>().map(|(x, _)| x);

        assert_eq!(base.wgsl(), original);
        assert!(validated_kernel(&signed).contains("arg1: i32"));
        assert!(validated_kernel(&float).contains("arg1: f32"));
        assert!(validated_kernel(&ignored).contains("transform(input[i], input1[i])"));
    }

    #[test]
    fn enumerate_emits_one_index_for_nested_values() {
        let pipeline = Pipeline::<u32>::new()
            .map(|x| (x, [x, x]))
            .enumerate()
            .enumerate()
            .map(|(j, (i, (x, [a, b])))| i + x + a + b + j);

        assert_snapshot!(validated_shader(&pipeline), @r"
        fn transform(arg0: u32, index: u32) -> u32 {
            let v3 = index + arg0;
            let v4 = v3 + arg0;
            let v5 = v4 + arg0;
            let v6 = v5 + index;
            return v6;
        }
        ");

        let source = validated_kernel(&pipeline);

        assert!(source.contains("output[i] = transform(input[i], i);"));
    }

    #[test]
    fn enumerate_omits_unused_indices_on_shared_graphs() {
        let base = Pipeline::<f32>::new();
        let original = base.wgsl();
        let indexed = base.enumerate();

        let positions = indexed.map(|(i, _)| i);
        let values = indexed.map(|(_, x)| x);
        let unrelated = base.map(|x| x + 1.0);

        assert_snapshot!(validated_shader(&positions), @r"
        fn transform(arg0: f32, index: u32) -> u32 {
            return index;
        }
        ");

        assert_eq!(validated_kernel(&values), original);
        assert_eq!(base.wgsl(), original);
        assert!(!validated_kernel(&unrelated).contains("index: u32"));
    }

    #[test]
    fn custom_workgroup_size_matches_metadata() {
        let pipeline = Pipeline::<i32>::new();
        let kernel = wgsl::emit_map::<i32>(pipeline.transform(), 64);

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
        let pipeline = Pipeline::<u32>::new();
        let identity = validated_shader(&pipeline);

        assert_snapshot!(identity, @r"
        fn transform(arg0: u32) -> u32 {
            return arg0;
        }
        ");

        let pipeline = pipeline.map(|x| x);

        assert_eq!(pipeline.graph.len(), 1);
        assert_eq!(pipeline.function_wgsl(), identity);
    }

    #[test]
    fn fused_maps() {
        let mask = 255u32;

        let pipeline = Pipeline::<u32>::new()
            .map(|x| x & mask)
            .map(|x| x * 4)
            .map(|x| x + 1);

        assert_eq!(pipeline.graph.len(), 7);

        assert_snapshot!(validated_shader(&pipeline), @r"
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
        let quotes = Pipeline::<u32>::new().map(|byte| byte.eq(34));
        let weights = quotes.map(|is_quote| is_quote.select(1.0f32, 0.0));

        assert_snapshot!(validated_shader(&weights), @r"
        fn transform(arg0: u32) -> f32 {
            let v2 = arg0 == 34u;
            let v5 = select(0.0f, 1.0f, v2);
            return v5;
        }
        ");
    }

    #[test]
    fn tuple_reuses_the_same_input_three_times() {
        let triple = Pipeline::<u32>::new().map(|x| (x, x, x));

        assert_eq!(triple.graph.len(), 1);

        let result = triple.map(|(a, b, c)| a + b + c);
        drop(triple);
        assert_snapshot!(validated_shader(&result), @r"
        fn transform(arg0: u32) -> u32 {
            let v1 = arg0 + arg0;
            let v2 = v1 + arg0;
            return v2;
        }
        ");
    }

    #[test]
    fn arrays_and_tuples_fuse_into_scalar_wgsl() {
        let pipeline = Pipeline::<u32>::new()
            .map(|x| ([x, x * x], (x.eq(34), x + 1)))
            .map(|([x, square], (quote, other))| quote.select(x + square, other));

        assert_snapshot!(validated_shader(&pipeline), @r"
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
        let repeated = Pipeline::<u32>::new().map(|x| [x; 32]);

        assert_eq!(repeated.graph.len(), 1);

        let sum = repeated.map(|values| values.into_iter().reduce(|a, b| a + b).unwrap());

        assert_eq!(validated_shader(&sum).matches(" + ").count(), 31);
    }

    #[test]
    fn branches_emit_only_their_own_dependencies() {
        let base = Pipeline::<u32>::new().map(|x| (x, x * x));

        let increment = base.map(|(x, _)| x + 1);
        let square = base.map(|(_, square)| square);

        assert_snapshot!(validated_shader(&increment), @r"
        fn transform(arg0: u32) -> u32 {
            let v3 = arg0 + 1u;
            return v3;
        }
        ");

        assert_snapshot!(validated_shader(&square), @r"
        fn transform(arg0: u32) -> u32 {
            let v1 = arg0 * arg0;
            return v1;
        }
        ");
    }

    #[test]
    fn twelve_element_tuple_preserves_order() {
        let pipeline = Pipeline::<u32>::new()
            .map(|x| (x, x, x, x, x, x, x, x, x, x, x, x + 1))
            .map(|(_, _, _, _, _, _, _, _, _, _, _, last)| last);

        assert_eq!(
            pipeline.function_wgsl(),
            Pipeline::<u32>::new().map(|x| x + 1).function_wgsl()
        );
    }

    #[test]
    fn identity_kernel() {
        let pipeline = Pipeline::<u32>::new();

        assert_snapshot!(validated_kernel(&pipeline), @r"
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
        let pipeline = Pipeline::<u32>::new()
            .map(|x| x & 255)
            .map(|x| x * 4)
            .map(|x| x + 1);

        assert_snapshot!(validated_kernel(&pipeline), @r"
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
        let pipeline = Pipeline::<u32>::new()
            .map(|byte| byte.eq(34))
            .map(|quote| quote.select(1.0f32, 0.0));

        assert_snapshot!(validated_kernel(&pipeline), @r"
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
        let pipeline = Pipeline::<u32>::new()
            .map(|byte| (byte.eq(34), byte.eq(92)))
            .map(|(quote, escape)| quote.select(1u32, escape.select(2u32, 0u32)));

        assert_snapshot!(validated_kernel(&pipeline), @r"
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
