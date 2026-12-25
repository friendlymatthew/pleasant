use crate::{
    Expr, StorageType,
    expr::IntoExpr,
    ir::{Graph, NodeId},
    wgsl,
};

pub trait Monoid<T: StorageType> {
    fn identity(&self) -> T;
    fn combine<'a>(&self, lhs: Expr<'a, T>, rhs: Expr<'a, T>) -> Expr<'a, T>;
}

pub(crate) struct SymbolicMonoid<T: StorageType> {
    graph: Graph,
    root: NodeId,
    pub(crate) identity: T,
}

impl<T: StorageType> SymbolicMonoid<T> {
    pub(crate) fn new(monoid: impl Monoid<T>) -> Self {
        let graph = Graph::new();
        let lhs = graph.input::<T>(0);
        let rhs = graph.input::<T>(1);

        let root = monoid.combine(lhs, rhs).into_expr(&graph).id();

        Self {
            graph,
            root,
            identity: monoid.identity(),
        }
    }

    pub(crate) fn combine_wgsl(&self) -> String {
        wgsl::emit_function(&self.graph, self.root, "combine")
    }
}

macro_rules! impl_monoid {
    ($(#[$attr:meta])* $name:ident, |$lhs:ident, $rhs:ident| $body:expr, $($ty:ty => $identity:expr),+ $(,)?) => {
        $(#[$attr])*
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name;

        $(
            impl Monoid<$ty> for $name {
                fn identity(&self) -> $ty {
                    $identity
                }

                fn combine<'a>(&self, $lhs: Expr<'a, $ty>, $rhs: Expr<'a, $ty>) -> Expr<'a, $ty> {
                    $body
                }
            }
        )+
    };
}

impl_monoid!(Sum, |a, b| a + b, u8 => 0, u16 => 0, u32 => 0, i32 => 0, f32 => 0.0);
impl_monoid!(Product, |a, b| a * b, u8 => 1, u16 => 1, u32 => 1, i32 => 1, f32 => 1.0);
impl_monoid!(Min, |a, b| a.min(b), u8 => u8::MAX, u16 => u16::MAX, u32 => u32::MAX, i32 => i32::MAX, f32 => f32::INFINITY);
impl_monoid!(Max, |a, b| a.max(b), u8 => u8::MIN, u16 => u16::MIN, u32 => u32::MIN, i32 => i32::MIN, f32 => f32::NEG_INFINITY);
impl_monoid!(BitAnd, |a, b| a & b, u8 => !0, u16 => !0, u32 => !0, i32 => !0);
impl_monoid!(BitOr, |a, b| a | b, u8 => 0, u16 => 0, u32 => 0, i32 => 0);
impl_monoid!(BitXor, |a, b| a ^ b, u8 => 0, u16 => 0, u32 => 0, i32 => 0);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinOp, Node};

    fn check<T: StorageType + std::fmt::Debug + PartialEq>(
        monoid: impl Monoid<T>,
        identity: T,
        op: BinOp,
    ) {
        let symbolic = SymbolicMonoid::new(monoid);
        let node = symbolic.graph.get_node(symbolic.root);

        assert_eq!(symbolic.identity, identity);
        assert_eq!(node.ty, T::TYPE);

        let Node::Binary {
            op: actual,
            lhs,
            rhs,
        } = node.node
        else {
            panic!("expected a binary operation");
        };

        assert_eq!(actual, op);
        assert_eq!(symbolic.graph.get_node(lhs).node, Node::Arg(0));
        assert_eq!(symbolic.graph.get_node(rhs).node, Node::Arg(1));
    }

    #[test]
    fn arithmetic() {
        check(Sum, 0u32, BinOp::Add);
        check(Sum, 0i32, BinOp::Add);

        check(Product, 1u32, BinOp::Mul);
        check(Product, 1i32, BinOp::Mul);
    }

    #[test]
    fn extrema() {
        check(Min, u32::MAX, BinOp::Min);
        check(Min, i32::MAX, BinOp::Min);

        check(Max, u32::MIN, BinOp::Max);
        check(Max, i32::MIN, BinOp::Max);
    }

    #[test]
    fn floating_point_arithmetic() {
        check(Sum, 0.0f32, BinOp::Add);
        check(Product, 1.0f32, BinOp::Mul);
    }

    #[test]
    fn floating_point_extrema() {
        check(Min, f32::INFINITY, BinOp::Min);
        check(Max, f32::NEG_INFINITY, BinOp::Max);
    }

    #[test]
    fn bitwise() {
        check(BitAnd, u32::MAX, BinOp::BitAnd);
        check(BitAnd, -1i32, BinOp::BitAnd);

        check(BitOr, 0u32, BinOp::BitOr);
        check(BitOr, 0i32, BinOp::BitOr);

        check(BitXor, 0u32, BinOp::BitXor);
        check(BitXor, 0i32, BinOp::BitXor);
    }
}
