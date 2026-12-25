use super::storage;
use std::{collections::BTreeMap, fmt::Write};

use crate::{
    ir::{BinOp, Graph, Lit, Node, NodeId, UnOp},
    types::Type,
};

pub(super) fn emit_type(ty: Type) -> &'static str {
    match ty {
        Type::Bool => "bool",
        Type::U8 | Type::U16 | Type::U32 => "u32",
        Type::I32 => "i32",
        Type::F32 => "f32",
    }
}

pub(super) fn emit_literal(literal: Lit) -> String {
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
        Node::Arg(index) | Node::BufferLength { binding: index, .. } => format!("arg{index}"),
        Node::Index => "index".into(),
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
        Node::Arg(_) | Node::BufferLength { .. } | Node::Index | Node::Lit(_) => None,
        Node::Load { .. } => unreachable!("loads require a guarded statement"),
        Node::Unary { op, arg } => {
            let value = emit_unary(op, &operand(arg));
            let Some(bits) = graph.get_node(arg).ty.packed_bits() else {
                return Some(value);
            };
            let extra = 32 - bits;
            Some(match op {
                UnOp::Clz => format!("{value} - {extra}u"),
                UnOp::Ctz => format!("min({value}, {bits}u)"),
                UnOp::BitRev => format!("{value} >> {extra}u"),
                UnOp::BitNot => format!("({value}) & {}u", (1u32 << bits) - 1),
                _ => value,
            })
        }
        Node::Binary { op, lhs, rhs } => {
            let mut right = operand(rhs);
            let bits = graph.get_node(lhs).ty.packed_bits();
            if let Some(width) = bits
                && matches!(op, BinOp::Shl | BinOp::Shr)
            {
                right = format!("({right} & {}u)", width - 1);
            }
            let value = emit_binary(op, &operand(lhs), &right);
            Some(
                if let Some(width) = bits
                    && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl)
                {
                    format!("({value}) & {}u", (1u32 << width) - 1)
                } else {
                    value
                },
            )
        }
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

fn emit_body(graph: &Graph, root: NodeId) -> (String, bool) {
    let mut uses_index = false;
    let reachable = graph.reachable(root);
    let mut source = String::new();

    for (id, node) in graph.iter().take(root.index() + 1) {
        if !reachable[id.index()] {
            continue;
        }

        if node.node == Node::Index {
            uses_index = true;
        }

        if let Node::Load {
            length,
            index,
            fallback,
        } = node.node
        {
            let Node::BufferLength { binding, .. } = graph.get_node(length).node else {
                unreachable!("a load must reference a buffer length")
            };
            let dst = id.index();
            let input = input_name(binding as usize);
            let index = emit_operand(graph, index);
            let fallback = emit_operand(graph, fallback);

            // select evaluates both operands, so guard the actual storage read
            writeln!(source, "    var v{dst} = {fallback};").unwrap();
            writeln!(source, "    if {index} < arg{binding} {{").unwrap();
            writeln!(
                source,
                "        v{dst} = {};",
                storage::load(node.ty, &input, &index)
            )
            .unwrap();
            writeln!(source, "    }}").unwrap();
        } else if let Some(expression) = emit_node(graph, node.node) {
            writeln!(source, "    let v{} = {expression};", id.index()).unwrap();
        }
    }

    writeln!(source, "    return {};", emit_operand(graph, root)).unwrap();

    (source, uses_index)
}

/// explicit arguments are retained even when unused
fn collect_arguments(graph: &Graph) -> BTreeMap<u32, Type> {
    let mut arguments = BTreeMap::new();

    for (_, node) in graph.iter() {
        if let Node::Arg(index) | Node::BufferLength { binding: index, .. } = node.node
            && let Some(previous) = arguments.insert(index, node.ty)
        {
            assert_eq!(previous, node.ty, "conflicting types for arg{index}");
        }
    }

    arguments
}

pub(crate) struct Transform {
    pub(crate) source: String,
    uses_index: bool,
    buffers: BTreeMap<u32, Type>,
}

pub(crate) fn emit_transform(graph: &Graph, root: NodeId) -> Transform {
    let (source, uses_index) = build_function(graph, root, "transform");

    let buffers = graph
        .iter()
        .filter_map(|(_, node)| match node.node {
            Node::BufferLength { binding, element } => Some((binding, element)),
            _ => None,
        })
        .collect();

    Transform {
        source,
        uses_index,
        buffers,
    }
}

fn input_name(index: usize) -> String {
    if index == 0 {
        "input".into()
    } else {
        format!("input{index}")
    }
}

pub(super) fn emit_inputs(types: &[Type]) -> String {
    let mut source = String::new();

    for (index, &ty) in types.iter().enumerate() {
        writeln!(source, "@group(0) @binding({index})").unwrap();
        writeln!(
            source,
            "var<storage, read> {}: array<{}>;\n",
            input_name(index),
            emit_type(ty)
        )
        .unwrap();
    }

    source
}

impl Transform {
    pub(crate) fn standalone(self) -> String {
        if self.buffers.is_empty() {
            return self.source;
        }

        let mut source = String::new();
        for (binding, ty) in self.buffers {
            writeln!(source, "@group(0) @binding({binding})").unwrap();
            writeln!(
                source,
                "var<storage, read> input{binding}: array<{}>;\n",
                emit_type(ty)
            )
            .unwrap();
        }
        source.push_str(&self.source);
        source
    }

    pub(super) fn call(&self, types: &[Type]) -> String {
        self.map_call(types, None).1
    }

    // Only element inputs with the output's packing share its word index.
    pub(super) fn map_call(&self, types: &[Type], word_bits: Option<u32>) -> (String, String) {
        let mut loads = String::new();
        let mut args = (0..types.len())
            .map(|index| {
                let name = input_name(index);
                if self.buffers.contains_key(&(index as u32)) {
                    if storage::packed(types) {
                        return format!("lengths.len{index}");
                    }
                    format!("arrayLength(&{name})")
                } else if let Some(bits) = word_bits
                    && types[index].packed_bits() == Some(bits)
                {
                    write!(loads, "let word{index} = {name}[word];\n        ").unwrap();
                    format!("extractBits(word{index}, slot * {bits}u, {bits}u)")
                } else {
                    storage::load(types[index], &name, "i")
                }
            })
            .collect::<Vec<_>>();

        if self.uses_index {
            args.push("i".into());
        }

        (loads, format!("transform({})", args.join(", ")))
    }
}

pub(crate) fn emit_function(graph: &Graph, root: NodeId, name: &str) -> String {
    build_function(graph, root, name).0
}

fn build_function(graph: &Graph, root: NodeId, name: &str) -> (String, bool) {
    let (body, uses_index) = emit_body(graph, root);
    let arguments = collect_arguments(graph);
    let mut source = format!("fn {name}(");

    for (position, (index, ty)) in arguments.iter().enumerate() {
        if position != 0 {
            source.push_str(", ");
        }

        write!(source, "arg{index}: {}", emit_type(*ty)).unwrap();
    }

    if uses_index {
        if !arguments.is_empty() {
            source.push_str(", ");
        }

        source.push_str("index: u32");
    }

    let result = emit_type(graph.get_node(root).ty);

    writeln!(source, ") -> {result} {{").unwrap();

    source.push_str(&body);
    source.push_str("}\n");

    (source, uses_index)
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
    fn index_can_be_the_only_parameter() {
        let graph = Graph::new();
        let index = graph.index();

        assert_snapshot!(validated_function(&graph, index.id(), "position"), @r"
        fn position(index: u32) -> u32 {
            return index;
        }
        ");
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

        assert_eq!(emit_body(&graph, arg).0, "    return arg2;\n");
        assert_eq!(emit_body(&graph, lit).0, "    return (-7i);\n");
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
