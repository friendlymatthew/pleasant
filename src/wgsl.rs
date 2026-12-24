use std::{collections::BTreeMap, fmt::Write};

use crate::{
    compiled::Kernel,
    ir::{BinOp, Graph, Lit, Node, NodeId, UnOp},
    types::{StorageType, Type},
};

fn emit_type(ty: Type) -> &'static str {
    match ty {
        Type::Bool => "bool",
        Type::U32 => "u32",
        Type::I32 => "i32",
        Type::F32 => "f32",
    }
}

fn emit_literal(literal: Lit) -> String {
    match literal {
        Lit::Bool(value) => value.to_string(),
        Lit::U32(value) => format!("{value}u"),
        // the positive magnitude of i32::MIN cannot be an i32 literal
        Lit::I32(i32::MIN) => "bitcast<i32>(0x80000000u)".into(),
        Lit::I32(value) if value < 0 => format!("({value}i)"),
        Lit::I32(value) => format!("{value}i"),
        // the WGSL language has no numeric literal syntax for NaN or infinity
        Lit::F32(value) if !value.is_finite() => {
            format!("bitcast<f32>(0x{:08x}u)", value.to_bits())
        }
        Lit::F32(value) if value.is_sign_negative() => format!("({value:?}f)"),
        Lit::F32(value) => format!("{value:?}f"),
    }
}

fn emit_operand(graph: &Graph, id: NodeId) -> String {
    match graph.get_node(id).node {
        Node::Arg(index) => format!("arg{index}"),
        Node::Lit(literal) => emit_literal(literal),
        _ => format!("v{}", id.index()),
    }
}

fn emit_binary(op: BinOp, lhs: &str, rhs: &str) -> String {
    let operator = match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
        BinOp::BitAnd => "&",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::Shl => "<<",
        BinOp::Shr => ">>",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::And => "&&",
        BinOp::Or => "||",
        BinOp::Min => return format!("min({lhs}, {rhs})"),
        BinOp::Max => return format!("max({lhs}, {rhs})"),
    };
    format!("{lhs} {operator} {rhs}")
}

fn emit_unary(op: UnOp, arg: &str) -> String {
    match op {
        UnOp::Neg => format!("-{arg}"),
        UnOp::Abs => format!("abs({arg})"),
        UnOp::BitNot => format!("~{arg}"),
        UnOp::Popcnt => format!("countOneBits({arg})"),
        UnOp::Clz => format!("countLeadingZeros({arg})"),
        UnOp::Ctz => format!("countTrailingZeros({arg})"),
        UnOp::BitRev => format!("reverseBits({arg})"),
        UnOp::Not => format!("!{arg}"),
    }
}

fn emit_node(graph: &Graph, node: Node) -> Option<String> {
    let operand = |id| emit_operand(graph, id);

    match node {
        Node::Arg(_) | Node::Lit(_) => None,
        Node::Unary { op, arg } => Some(emit_unary(op, &operand(arg))),
        Node::Binary { op, lhs, rhs } => Some(emit_binary(op, &operand(lhs), &operand(rhs))),
        Node::Select {
            cond,
            accept,
            reject,
        } => {
            // in WGSL, select takes the false branch first
            Some(format!(
                "select({}, {}, {})",
                operand(reject),
                operand(accept),
                operand(cond)
            ))
        }
    }
}

fn emit_body(graph: &Graph, root: NodeId) -> String {
    let reachable = graph.reachable(root);
    let mut source = String::new();

    for (id, node) in graph.iter().take(root.index() + 1) {
        if !reachable[id.index()] {
            continue;
        }

        if let Some(expression) = emit_node(graph, node.node) {
            writeln!(source, "    let v{} = {expression};", id.index()).unwrap();
        }
    }

    writeln!(source, "    return {};", emit_operand(graph, root)).unwrap();

    source
}

/// the entire graph defines the signature, even when the result ignores an argument
fn collect_arguments(graph: &Graph) -> BTreeMap<u32, Type> {
    let mut arguments = BTreeMap::new();

    for (_, node) in graph.iter() {
        if let Node::Arg(index) = node.node
            && let Some(previous) = arguments.insert(index, node.ty)
        {
            assert_eq!(previous, node.ty, "conflicting types for arg{index}");
        }
    }

    arguments
}

/// the caller supplies a valid, compiler-controlled WGSL function name
pub(crate) fn emit_function(graph: &Graph, root: NodeId, name: &str) -> String {
    let mut source = format!("fn {name}(");

    for (position, (index, ty)) in collect_arguments(graph).into_iter().enumerate() {
        if position != 0 {
            source.push_str(", ");
        }

        write!(source, "arg{index}: {}", emit_type(ty)).unwrap();
    }

    let result = emit_type(graph.get_node(root).ty);

    writeln!(source, ") -> {result} {{").unwrap();

    source.push_str(&emit_body(graph, root));
    source.push_str("}\n");

    source
}

/// Generates a one-dimensional map over equally sized storage buffers.
pub(crate) fn emit_map<I: StorageType, O: StorageType>(
    graph: &Graph,
    root: NodeId,
    workgroup_size: u32,
) -> Kernel {
    assert!(workgroup_size > 0, "workgroup size must be positive");

    let input = emit_type(I::TYPE);
    let output = emit_type(O::TYPE);
    let transform = emit_function(graph, root, "transform");

    let source = format!(
        r#"@group(0) @binding(0)
var<storage, read> input: array<{input}>;

@group(0) @binding(1)
var<storage, read_write> output: array<{output}>;

{transform}
@compute @workgroup_size({workgroup_size})
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {{
    let i = (group.y * grid.x + group.x) * {workgroup_size}u + lane;
    if i < arrayLength(&input) {{
        output[i] = transform(input[i]);
    }}
}}
"#
    );

    Kernel {
        source,
        inputs: vec![I::TYPE],
        outputs: vec![O::TYPE],
        workgroup_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::TypedNode;
    use insta::assert_snapshot;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validated_function(graph: &Graph, root: NodeId, name: &str) -> String {
        let source = emit_function(graph, root, name);

        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&source)));

        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&source)));

        source
    }

    #[test]
    fn identity_and_constant_preserve_argument_signature() {
        let graph = Graph::new();

        let input = graph.push_node(TypedNode {
            ty: Type::U32,
            node: Node::Arg(0),
        });

        let constant = graph.push_node(TypedNode {
            ty: Type::I32,
            node: Node::Lit(Lit::I32(-7)),
        });

        assert_snapshot!(validated_function(&graph, input, "identity"), @r"
        fn identity(arg0: u32) -> u32 {
            return arg0;
        }
        ");

        assert_snapshot!(validated_function(&graph, constant, "constant_value"), @r"
        fn constant_value(arg0: u32) -> i32 {
            return (-7i);
        }
        ");
    }

    #[test]
    fn zero_argument_function() {
        let graph = Graph::new();

        let root = graph.push_node(TypedNode {
            ty: Type::F32,
            node: Node::Lit(Lit::F32(0.0)),
        });

        assert_snapshot!(validated_function(&graph, root, "zero"), @r"
        fn zero() -> f32 {
            return 0.0f;
        }
        ");
    }

    #[test]
    fn orders_and_deduplicates_mixed_arguments() {
        let graph = Graph::new();
        let y = graph.input::<f32>(1);
        let flag = graph.input::<bool>(0);
        let duplicate = graph.input::<f32>(1);

        let _result = flag.select(y, duplicate + 1.0);
        let root = graph.iter().last().unwrap().0;

        assert_snapshot!(validated_function(&graph, root, "choose"), @r"
        fn choose(arg0: bool, arg1: f32) -> f32 {
            let v4 = arg1 + 1.0f;
            let v5 = select(v4, arg1, arg0);
            return v5;
        }
        ");
    }

    #[test]
    #[should_panic(expected = "conflicting types for arg0")]
    fn rejects_conflicting_argument_types() {
        let graph = Graph::new();

        graph.input::<u32>(0);
        graph.input::<i32>(0);
        collect_arguments(&graph);
    }

    #[test]
    fn comparison_returns_bool() {
        let graph = Graph::new();

        let _result = graph.input::<i32>(0).lt(0);
        let root = graph.iter().last().unwrap().0;

        assert_snapshot!(validated_function(&graph, root, "negative"), @r"
        fn negative(arg0: i32) -> bool {
            let v2 = arg0 < 0i;
            return v2;
        }
        ");
    }

    #[test]
    fn returns_arguments_and_literals_directly() {
        let graph = Graph::new();

        let arg = graph.push_node(TypedNode {
            ty: Type::U32,
            node: Node::Arg(2),
        });

        let lit = graph.push_node(TypedNode {
            ty: Type::I32,
            node: Node::Lit(Lit::I32(-7)),
        });

        assert_eq!(emit_body(&graph, arg), "    return arg2;\n");
        assert_eq!(emit_body(&graph, lit), "    return (-7i);\n");
    }

    #[test]
    fn emits_shared_operations_once_and_skips_dead_branches() {
        let graph = Graph::new();
        let x = graph.input::<u32>(0);

        let _unused = x * 2;
        let shared = (x & 255).count_ones();
        let _result = shared + shared;
        let root = graph.iter().last().unwrap().0;
        let _later = x.reverse_bits();

        assert_snapshot!(validated_function(&graph, root, "shared_sum"), @r"
        fn shared_sum(arg0: u32) -> u32 {
            let v4 = arg0 & 255u;
            let v5 = countOneBits(v4);
            let v6 = v5 + v5;
            return v6;
        }
        ");
    }

    #[test]
    fn classifies_quotes_and_backslashes_with_nested_selects() {
        let graph = Graph::new();
        let byte = graph.input::<u32>(0);

        let _kind = byte.eq(34).select(1u32, byte.eq(92).select(2u32, 0u32));
        let root = graph.iter().last().unwrap().0;

        assert_snapshot!(validated_function(&graph, root, "classify"), @r"
        fn classify(arg0: u32) -> u32 {
            let v2 = arg0 == 34u;
            let v4 = arg0 == 92u;
            let v7 = select(0u, 2u, v4);
            let v9 = select(v7, 1u, v2);
            return v9;
        }
        ");
    }

    #[test]
    fn emits_unary_operators_and_builtins() {
        for (op, expected) in [
            (UnOp::Neg, "-x"),
            (UnOp::Abs, "abs(x)"),
            (UnOp::BitNot, "~x"),
            (UnOp::Popcnt, "countOneBits(x)"),
            (UnOp::Clz, "countLeadingZeros(x)"),
            (UnOp::Ctz, "countTrailingZeros(x)"),
            (UnOp::BitRev, "reverseBits(x)"),
            (UnOp::Not, "!x"),
        ] {
            assert_eq!(emit_unary(op, "x"), expected);
        }
    }

    #[test]
    fn emits_binary_operators_and_builtins() {
        for (op, expected) in [
            (BinOp::Add, "x + y"),
            (BinOp::Sub, "x - y"),
            (BinOp::Mul, "x * y"),
            (BinOp::Div, "x / y"),
            (BinOp::Rem, "x % y"),
            (BinOp::BitAnd, "x & y"),
            (BinOp::BitOr, "x | y"),
            (BinOp::BitXor, "x ^ y"),
            (BinOp::Shl, "x << y"),
            (BinOp::Shr, "x >> y"),
            (BinOp::Eq, "x == y"),
            (BinOp::Ne, "x != y"),
            (BinOp::Lt, "x < y"),
            (BinOp::Le, "x <= y"),
            (BinOp::Gt, "x > y"),
            (BinOp::Ge, "x >= y"),
            (BinOp::And, "x && y"),
            (BinOp::Or, "x || y"),
            (BinOp::Min, "min(x, y)"),
            (BinOp::Max, "max(x, y)"),
        ] {
            assert_eq!(emit_binary(op, "x", "y"), expected);
        }
    }

    #[test]
    fn scalar_types() {
        assert_eq!(emit_type(Type::Bool), "bool");
        assert_eq!(emit_type(Type::U32), "u32");
        assert_eq!(emit_type(Type::I32), "i32");
        assert_eq!(emit_type(Type::F32), "f32");
    }

    #[test]
    fn scalar_literals() {
        assert_eq!(emit_literal(Lit::Bool(true)), "true");
        assert_eq!(emit_literal(Lit::Bool(false)), "false");

        assert_eq!(emit_literal(Lit::U32(u32::MAX)), "4294967295u");

        assert_eq!(emit_literal(Lit::I32(42)), "42i");
        assert_eq!(emit_literal(Lit::I32(-7)), "(-7i)");
        assert_eq!(
            emit_literal(Lit::I32(i32::MIN)),
            "bitcast<i32>(0x80000000u)"
        );

        assert_eq!(emit_literal(Lit::F32(1.0)), "1.0f");
        assert_eq!(emit_literal(Lit::F32(-0.25)), "(-0.25f)");
        assert_eq!(emit_literal(Lit::F32(-0.0)), "(-0.0f)");
    }

    #[test]
    fn non_finite_floats() {
        for bits in [0x7f800000, 0xff800000, 0x7fc01234] {
            assert_eq!(
                emit_literal(Lit::F32(f32::from_bits(bits))),
                format!("bitcast<f32>(0x{bits:08x}u)")
            );
        }
    }
}
