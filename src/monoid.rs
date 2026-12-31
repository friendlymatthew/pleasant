//! Built-in monoids for reductions, prefix scans, and searches.
//!
//! Choose a monoid that matches the stream's element type.
//!
//! | Operation | Integer types | Floating point |
//! | --- | --- | --- |
//! | Sum | [`SumU8`], [`SumU16`], [`SumU32`], [`SumI32`] | [`SumF32`] |
//! | Product | [`ProductU8`], [`ProductU16`], [`ProductU32`], [`ProductI32`] | [`ProductF32`] |
//! | Minimum | [`MinU8`], [`MinU16`], [`MinU32`], [`MinI32`] | [`MinF32`] |
//! | Maximum | [`MaxU8`], [`MaxU16`], [`MaxU32`], [`MaxI32`] | [`MaxF32`] |
//! | Bitwise AND | [`BitAndU8`], [`BitAndU16`], [`BitAndU32`], [`BitAndI32`] | — |
//! | Bitwise OR | [`BitOrU8`], [`BitOrU16`], [`BitOrU32`], [`BitOrI32`] | — |
//! | Bitwise XOR | [`BitXorU8`], [`BitXorU16`], [`BitXorU32`], [`BitXorI32`] | — |
//!
//! # Examples
//!
//! ```
//! use pleasant::{Buffer, monoid::SumI32};
//!
//! fn total(values: &Buffer<i32>) -> anyhow::Result<Buffer<i32>> {
//!     values.iter().reduce(SumI32).compile()?.run()
//! }
//! ```
//!
//! A monoid never implicitly converts unsigned values to signed values.
//!
//! ```compile_fail,E0271
//! use pleasant::{Buffer, monoid::SumI32};
//!
//! fn invalid(values: &Buffer<u32>) {
//!     // the buffer holds u32 values, but SumI32 expects i32 elements
//!     let _ = values.iter().reduce(SumI32);
//! }
//! ```
//!
//! Integer sums and products wrap at the width of the element type.
//! Floating-point addition and multiplication are only approximately associative.
//! Rounding can make parallel results differ from sequential results.

use crate::{
    Expr, StorageType,
    expr::IntoExpr,
    ir::{Graph, NodeId},
    types::{GpuType, Type},
    wgsl,
};

/// An associative binary operation with a two-sided identity element.
///
/// The GPU can combine adjacent chunks independently. Regrouping operands must
/// preserve the result, so `(a • b) • c` must equal `a • (b • c)`. The operation
/// need not be commutative. For example, composing parser state transitions is
/// associative even though reversing two transitions can change the result.
///
/// For [`SumU32`], the identity is zero. Given record lengths in bytes, the same
/// monoid computes the total length or the offsets of individual records.
///
/// | Operation on `[3, 1, 4]` | Result | Meaning |
/// | --- | --- | --- |
/// | `reduce(SumU32)` | `[8]` | Total bytes |
/// | `exclusive_prefix_scan(SumU32)` | `[0, 3, 4]` | Start offsets |
/// | `inclusive_prefix_scan(SumU32)` | `[3, 4, 8]` | End offsets |
pub trait Monoid {
    /// Whether a reduction may reorder inputs without changing the result.
    ///
    /// Set this to `true` only if `combine(a, b) == combine(b, a)` for every
    /// pair of inputs.
    ///
    /// For example, integer addition is commutative because `a + b == b + a`.
    /// Leave the default for order-sensitive operations such as function composition.
    const COMMUTATIVE: bool = false;

    /// The value type shared by the input and the result.
    type Element: StorageType;

    /// Returns a value that leaves either operand unchanged when combined with it.
    fn identity(&self) -> Self::Element;

    /// Combines two expressions in input order.
    fn combine<'a>(
        &self,
        lhs: Expr<'a, Self::Element>,
        rhs: Expr<'a, Self::Element>,
    ) -> Expr<'a, Self::Element>;
}

pub(crate) struct SymbolicMonoid<T: StorageType> {
    graph: Graph,
    root: NodeId,
    pub(crate) identity: T,
}

impl<T: StorageType> SymbolicMonoid<T> {
    pub(crate) fn new(monoid: impl Monoid<Element = T>) -> Self {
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

macro_rules! impl_monoids {
    ($operation:literal, |$lhs:ident, $rhs:ident| $body:expr, $($name:ident: $ty:ty => $identity:expr),+ $(,)?) => {
        $(
            #[doc = concat!($operation, " on `", stringify!($ty), "` with identity `", stringify!($identity), "`.")]
            #[derive(Debug, Clone, Copy, Default)]
            pub struct $name;

            impl Monoid for $name {
                // Keep floating-point reductions ordered because reordering can
                // affect rounding, NaNs, or the sign of zero.
                const COMMUTATIVE: bool = !matches!(
                    <$ty as GpuType>::TYPE,
                    Type::F32
                );

                type Element = $ty;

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

impl_monoids!("Addition", |a, b| a + b,
    SumU8: u8 => 0,
    SumU16: u16 => 0,
    SumU32: u32 => 0,
    SumI32: i32 => 0,
    SumF32: f32 => 0.0,
);

impl_monoids!("Multiplication", |a, b| a * b,
    ProductU8: u8 => 1,
    ProductU16: u16 => 1,
    ProductU32: u32 => 1,
    ProductI32: i32 => 1,
    ProductF32: f32 => 1.0,
);

impl_monoids!("Minimum", |a, b| a.min(b),
    MinU8: u8 => u8::MAX,
    MinU16: u16 => u16::MAX,
    MinU32: u32 => u32::MAX,
    MinI32: i32 => i32::MAX,
    MinF32: f32 => f32::INFINITY,
);

impl_monoids!("Maximum", |a, b| a.max(b),
    MaxU8: u8 => u8::MIN,
    MaxU16: u16 => u16::MIN,
    MaxU32: u32 => u32::MIN,
    MaxI32: i32 => i32::MIN,
    MaxF32: f32 => f32::NEG_INFINITY,
);

impl_monoids!("Bitwise AND", |a, b| a & b,
    BitAndU8: u8 => !0,
    BitAndU16: u16 => !0,
    BitAndU32: u32 => !0,
    BitAndI32: i32 => !0,
);

impl_monoids!("Bitwise OR", |a, b| a | b,
    BitOrU8: u8 => 0,
    BitOrU16: u16 => 0,
    BitOrU32: u32 => 0,
    BitOrI32: i32 => 0,
);

impl_monoids!("Bitwise XOR", |a, b| a ^ b,
    BitXorU8: u8 => 0,
    BitXorU16: u16 => 0,
    BitXorU32: u32 => 0,
    BitXorI32: i32 => 0,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinOp, Node};

    fn check<T: StorageType + std::fmt::Debug + PartialEq, M: Monoid<Element = T>>(
        monoid: M,
        identity: T,
        op: BinOp,
    ) {
        let symbolic = SymbolicMonoid::new(monoid);
        let node = symbolic.graph.get_node(symbolic.root);

        assert_eq!(
            M::COMMUTATIVE,
            matches!(T::TYPE, Type::U8 | Type::U16 | Type::U32 | Type::I32)
        );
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
        check(SumU8, 0u8, BinOp::Add);
        check(SumU16, 0u16, BinOp::Add);
        check(SumU32, 0u32, BinOp::Add);
        check(SumI32, 0i32, BinOp::Add);

        check(ProductU8, 1u8, BinOp::Mul);
        check(ProductU16, 1u16, BinOp::Mul);
        check(ProductU32, 1u32, BinOp::Mul);
        check(ProductI32, 1i32, BinOp::Mul);
    }

    #[test]
    fn extrema() {
        check(MinU8, u8::MAX, BinOp::Min);
        check(MinU16, u16::MAX, BinOp::Min);
        check(MinU32, u32::MAX, BinOp::Min);
        check(MinI32, i32::MAX, BinOp::Min);

        check(MaxU8, u8::MIN, BinOp::Max);
        check(MaxU16, u16::MIN, BinOp::Max);
        check(MaxU32, u32::MIN, BinOp::Max);
        check(MaxI32, i32::MIN, BinOp::Max);
    }

    #[test]
    fn floating_point_arithmetic() {
        check(SumF32, 0.0f32, BinOp::Add);
        check(ProductF32, 1.0f32, BinOp::Mul);
    }

    #[test]
    fn floating_point_extrema() {
        check(MinF32, f32::INFINITY, BinOp::Min);
        check(MaxF32, f32::NEG_INFINITY, BinOp::Max);
    }

    #[test]
    fn bitwise() {
        check(BitAndU8, u8::MAX, BinOp::BitAnd);
        check(BitAndU16, u16::MAX, BinOp::BitAnd);
        check(BitAndU32, u32::MAX, BinOp::BitAnd);
        check(BitAndI32, -1i32, BinOp::BitAnd);

        check(BitOrU8, 0u8, BinOp::BitOr);
        check(BitOrU16, 0u16, BinOp::BitOr);
        check(BitOrU32, 0u32, BinOp::BitOr);
        check(BitOrI32, 0i32, BinOp::BitOr);

        check(BitXorU8, 0u8, BinOp::BitXor);
        check(BitXorU16, 0u16, BinOp::BitXor);
        check(BitXorU32, 0u32, BinOp::BitXor);
        check(BitXorI32, 0i32, BinOp::BitXor);
    }
}
