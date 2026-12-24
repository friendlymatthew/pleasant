use std::marker::PhantomData;

use crate::{
    ir::{BinOp, Graph, Lit, Node, NodeId, TypedNode, UnOp},
    types::{GpuType, Integer, Numeric, Signed},
};

/// a symbolic GPU value of type `T`
///
/// arithmetic accepts expressions and literals of the same numeric type
///
/// ```
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let x = graph.input::<u32>(0);
/// let y = graph.input::<u32>(1);
/// let _ = (x + y) & 255;
/// # }
/// ```
///
/// signed and unsigned inputs cannot be added
///
/// ```compile_fail,E0277
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let _ = graph.input::<u32>(0) + graph.input::<i32>(1);
/// # }
/// ```
///
/// a floating-point literal cannot be added to an integer expression
///
/// ```compile_fail,E0277
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let _ = graph.input::<u32>(0) + 1.0f32;
/// # }
/// ```
///
/// bitwise operands must have matching types
///
/// ```compile_fail,E0277
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let _ = graph.input::<i32>(0) | graph.input::<u32>(1);
/// # }
/// ```
///
/// boolean expressions do not support addition
///
/// ```compile_fail,E0369
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let flag = graph.input::<bool>(0);
/// let _ = flag + flag;
/// # }
/// ```
///
/// floating-point expressions do not support bitwise operations
///
/// ```compile_fail,E0369
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let x = graph.input::<f32>(0);
/// let _ = x & x;
/// # }
/// ```
///
/// only supported GPU types can be used as inputs
///
/// ```compile_fail,E0277
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let _ = graph.input::<u64>(0);
/// # }
/// ```
///
/// shift counts must be unsigned
///
/// ```compile_fail,E0277
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let _ = graph.input::<i32>(0) >> 1i32;
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Expr<'a, T: GpuType> {
    graph: &'a Graph,
    id: NodeId,
    marker: PhantomData<T>,
}

impl<'a, T: GpuType> Expr<'a, T> {
    pub(crate) fn new(graph: &'a Graph, node: Node) -> Self {
        let id = graph.push_node(TypedNode { ty: T::TYPE, node });

        Self::from_id(graph, id)
    }

    pub(crate) fn id(self) -> NodeId {
        self.id
    }

    /// Wrap an existing node without adding another computation to the graph.
    pub(crate) fn from_id(graph: &'a Graph, id: NodeId) -> Self {
        debug_assert_eq!(graph.get_node(id).ty, T::TYPE);
        Self {
            graph,
            id,
            marker: PhantomData,
        }
    }

    fn binary<R: GpuType, U: GpuType>(self, op: BinOp, rhs: impl IntoExpr<'a, R>) -> Expr<'a, U> {
        let rhs = rhs.into_expr(self.graph);

        Expr::new(
            self.graph,
            Node::Binary {
                op,
                lhs: self.id,
                rhs: rhs.id,
            },
        )
    }

    fn unary<U: GpuType>(self, op: UnOp) -> Expr<'a, U> {
        Expr::new(self.graph, Node::Unary { op, arg: self.id })
    }

    pub fn eq(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Eq, rhs)
    }

    pub fn ne(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Ne, rhs)
    }
}

/// unsigned expressions cannot be negated
///
/// ```compile_fail,E0600
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let _ = -graph.input::<u32>(0);
/// # }
/// ```
impl<'a, T: Signed> std::ops::Neg for Expr<'a, T> {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary(UnOp::Neg)
    }
}

impl<'a, T: Signed> Expr<'a, T> {
    pub fn abs(self) -> Self {
        self.unary(UnOp::Abs)
    }
}

impl<'a, T: Integer> std::ops::Not for Expr<'a, T> {
    type Output = Self;

    fn not(self) -> Self {
        self.unary(UnOp::BitNot)
    }
}

impl<'a> std::ops::Not for Expr<'a, bool> {
    type Output = Self;

    fn not(self) -> Self {
        self.unary(UnOp::Not)
    }
}

/// bit counts preserve the input type, including signedness, as in WGSL
///
/// ```compile_fail,E0599
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
/// # fn main() {
/// # let graph = ir::Graph::new();
/// let _ = graph.input::<f32>(0).count_ones();
/// # }
/// ```
impl<'a, T: Integer> Expr<'a, T> {
    pub fn count_ones(self) -> Self {
        self.unary(UnOp::Popcnt)
    }

    pub fn leading_zeros(self) -> Self {
        self.unary(UnOp::Clz)
    }

    pub fn trailing_zeros(self) -> Self {
        self.unary(UnOp::Ctz)
    }

    pub fn reverse_bits(self) -> Self {
        self.unary(UnOp::BitRev)
    }
}

impl<'a> Expr<'a, bool> {
    pub fn select<T: GpuType>(
        self,
        accept: impl IntoExpr<'a, T>,
        reject: impl IntoExpr<'a, T>,
    ) -> Expr<'a, T> {
        let accept = accept.into_expr(self.graph);
        let reject = reject.into_expr(self.graph);

        Expr::new(
            self.graph,
            Node::Select {
                cond: self.id,
                accept: accept.id,
                reject: reject.id,
            },
        )
    }
}

impl<'a, T: Numeric> Expr<'a, T> {
    /// returns the smaller of two values of the same numeric type
    ///
    /// ```compile_fail,E0277
    /// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
    /// # fn main() {
    /// # let graph = ir::Graph::new();
    /// let _ = graph.input::<f32>(0).min(1u32);
    /// # }
    /// ```
    pub fn min(self, rhs: impl IntoExpr<'a, T>) -> Self {
        self.binary(BinOp::Min, rhs)
    }

    /// returns the larger of two values of the same numeric type
    pub fn max(self, rhs: impl IntoExpr<'a, T>) -> Self {
        self.binary(BinOp::Max, rhs)
    }

    pub fn lt(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Lt, rhs)
    }

    pub fn le(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Le, rhs)
    }

    pub fn gt(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Gt, rhs)
    }

    pub fn ge(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Ge, rhs)
    }
}

/// converts a literal or an existing expression into an operand in this graph
pub trait IntoExpr<'a, T: GpuType> {
    fn into_expr(self, graph: &'a Graph) -> Expr<'a, T>;
}

impl<'a, T: GpuType> IntoExpr<'a, T> for Expr<'a, T> {
    fn into_expr(self, graph: &'a Graph) -> Expr<'a, T> {
        assert!(
            std::ptr::eq(self.graph, graph),
            "cannot combine expressions from different graphs"
        );
        self
    }
}

impl<'a, T: GpuType + Into<Lit>> IntoExpr<'a, T> for T {
    fn into_expr(self, graph: &'a Graph) -> Expr<'a, T> {
        Expr::new(graph, Node::Lit(self.into()))
    }
}

macro_rules! binary_operator {
    ($trait:ident, $method:ident, $bound:ident) => {
        binary_operator!($trait, $method, $bound, T);
    };
    ($trait:ident, $method:ident, $bound:ident, $rhs:ty) => {
        impl<'a, T: $bound, R: IntoExpr<'a, $rhs>> std::ops::$trait<R> for Expr<'a, T> {
            type Output = Self;

            fn $method(self, rhs: R) -> Self {
                self.binary(BinOp::$trait, rhs)
            }
        }
    };
}

binary_operator!(Add, add, Numeric);
binary_operator!(Sub, sub, Numeric);
binary_operator!(Mul, mul, Numeric);
binary_operator!(Div, div, Numeric);
binary_operator!(Rem, rem, Numeric);

binary_operator!(BitAnd, bitand, Integer);
binary_operator!(BitOr, bitor, Integer);
binary_operator!(BitXor, bitxor, Integer);

// shift counts in WGSL are unsigned even for signed values
binary_operator!(Shl, shl, Integer, u32);
binary_operator!(Shr, shr, Integer, u32);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Type;

    #[test]
    fn unary_operations_preserve_type_and_operand() {
        fn check<T: GpuType>(input: Expr<T>, output: Expr<T>, op: UnOp) {
            assert_eq!(
                input.graph.get_node(output.id),
                TypedNode {
                    ty: T::TYPE,
                    node: Node::Unary { op, arg: input.id },
                }
            );
        }

        fn check_bits<T: Integer>(x: Expr<T>) {
            check(x, !x, UnOp::BitNot);
            check(x, x.count_ones(), UnOp::Popcnt);
            check(x, x.leading_zeros(), UnOp::Clz);
            check(x, x.trailing_zeros(), UnOp::Ctz);
            check(x, x.reverse_bits(), UnOp::BitRev);
        }

        let graph = Graph::new();
        let int = graph.input::<i32>(0);
        let float = graph.input::<f32>(1);
        let flag = graph.input::<bool>(2);

        check_bits(int);
        check_bits(graph.input::<u32>(3));
        check(int, -int, UnOp::Neg);
        check(int, int.abs(), UnOp::Abs);
        check(float, -float, UnOp::Neg);
        check(float, float.abs(), UnOp::Abs);
        check(flag, !flag, UnOp::Not);
    }

    #[test]
    fn create_input() {
        let graph = Graph::new();

        let x = graph.input::<u32>(0);

        assert_eq!(graph.len(), 1);

        assert_eq!(
            graph.get_node(x.id),
            TypedNode {
                ty: Type::U32,
                node: Node::Arg(0),
            }
        );
    }

    #[test]
    fn add_inputs() {
        let graph = Graph::new();
        let x = graph.input::<u32>(0);
        let y = graph.input::<u32>(1);

        let sum = x + y;

        assert_eq!(graph.len(), 3);

        assert_eq!(
            graph.get_node(sum.id),
            TypedNode {
                ty: Type::U32,
                node: Node::Binary {
                    op: BinOp::Add,
                    lhs: x.id,
                    rhs: y.id,
                },
            }
        );
    }

    #[test]
    fn into_expr_reuses_existing_nodes() {
        let graph = Graph::new();
        let x = true.into_expr(&graph);

        assert_eq!(graph.get_node(x.id).node, Node::Lit(Lit::Bool(true)));
        assert_eq!(x.into_expr(&graph).id, x.id);
        assert_eq!(graph.len(), 1);
    }

    #[test]
    #[should_panic(expected = "cannot combine expressions from different graphs")]
    fn reject_mixed_graphs() {
        let a = Graph::new();
        let b = Graph::new();

        let _ = a.input::<u32>(0) + b.input::<u32>(0);
    }

    #[test]
    fn signed_shifts_use_unsigned_counts() {
        let graph = Graph::new();
        let x = graph.input::<i32>(0);
        let count = graph.input::<u32>(1);

        for (result, op) in [(x << count, BinOp::Shl), (x >> count, BinOp::Shr)] {
            assert_eq!(
                graph.get_node(result.id),
                TypedNode {
                    ty: Type::I32,
                    node: Node::Binary {
                        op,
                        lhs: x.id,
                        rhs: count.id
                    },
                }
            );
        }

        let shifted = x >> 2;
        let Node::Binary { rhs, .. } = graph.get_node(shifted.id).node else {
            panic!("expected a shift");
        };

        assert_eq!(graph.get_node(rhs).node, Node::Lit(Lit::U32(2)));
    }

    #[test]
    fn min_max_preserve_numeric_types() {
        let graph = Graph::new();
        let x = graph.input::<f32>(0);
        let y = graph.input::<i32>(1);

        assert_eq!(graph.get_node(x.max(0.0).min(1.0).id).ty, Type::F32);
        assert_eq!(graph.get_node(y.min(10).max(-10).id).ty, Type::I32);
    }

    #[test]
    fn binary_operators_preserve_operands() {
        let graph = Graph::new();
        let x = graph.input::<u32>(0);
        let y = graph.input::<u32>(1);

        for (expression, literal, expected) in [
            (x + y, x + 7, BinOp::Add),
            (x - y, x - 7, BinOp::Sub),
            (x * y, x * 7, BinOp::Mul),
            (x / y, x / 7, BinOp::Div),
            (x % y, x % 7, BinOp::Rem),
            (x & y, x & 7, BinOp::BitAnd),
            (x | y, x | 7, BinOp::BitOr),
            (x ^ y, x ^ 7, BinOp::BitXor),
            (x << y, x << 7, BinOp::Shl),
            (x >> y, x >> 7, BinOp::Shr),
            (x.min(y), x.min(7), BinOp::Min),
            (x.max(y), x.max(7), BinOp::Max),
        ] {
            for result in [expression, literal] {
                let node = graph.get_node(result.id);

                assert_eq!(node.ty, Type::U32);

                let Node::Binary { op, lhs, rhs } = node.node else {
                    panic!("expected a binary operation");
                };

                assert_eq!(op, expected);
                assert_eq!(lhs, x.id);

                if result.id == expression.id {
                    assert_eq!(rhs, y.id);
                } else {
                    assert_eq!(graph.get_node(rhs).node, Node::Lit(Lit::U32(7)));
                }
            }
        }
    }
}
