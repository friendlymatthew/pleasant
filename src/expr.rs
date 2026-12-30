use std::ops::Deref;

use crate::{
    ir::{BinOp, Graph, Lit, Node, NodeId, TypedNode, UnOp},
    types::{GpuType, Integer, Numeric, Signed},
};

/// A symbolic representation of a value in a GPU computation.
///
/// Arithmetic accepts expressions and literals of the same numeric type.
///
/// ```
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, u32>, b: Stream<'_, u32>) {
///     let _ = a.zip(&b).map(|(x, y)| (x + y) & 255);
/// }
/// ```
///
/// Signed and unsigned inputs cannot be added.
///
/// ```compile_fail,E0277
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, u32>, b: Stream<'_, i32>) {
///     // addition requires matching types, but x is u32 and y is i32
///     let _ = a.zip(&b).map(|(x, y)| x + y);
/// }
/// ```
///
/// A floating-point literal cannot be added to an integer expression.
///
/// ```compile_fail,E0277
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, u32>) {
///     // the f32 literal cannot be added to a u32 expression
///     let _ = a.map(|x| x + 1.0f32);
/// }
/// ```
///
/// Bitwise operands must have matching types.
///
/// ```compile_fail,E0277
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, i32>, b: Stream<'_, u32>) {
///     // bitwise OR requires matching types, but x is i32 and y is u32
///     let _ = a.zip(&b).map(|(x, y)| x | y);
/// }
/// ```
///
/// Combine predicates with `&`, `|`, `^` and `!`.
///
/// ```
/// # use pleasant::Expr;
/// fn is_digit(byte: Expr<'_, u8>) -> Expr<'_, bool> {
///     byte.ge(b'0') & byte.le(b'9')
/// }
/// ```
///
/// Boolean operators reject integer operands.
///
/// ```compile_fail,E0277
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, bool>) {
///     // the right operand of a boolean AND must also be boolean
///     let _ = a.map(|flag| flag & 1u32);
/// }
/// ```
///
/// Boolean expressions do not support addition.
///
/// ```compile_fail,E0369
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, bool>) {
///     // boolean expressions do not implement addition
///     let _ = a.map(|flag| flag + flag);
/// }
/// ```
///
/// Floating-point expressions do not support bitwise operations.
///
/// ```compile_fail,E0369
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, f32>) {
///     // bitwise AND is undefined for f32 expressions
///     let _ = a.map(|x| x & x);
/// }
/// ```
///
/// Only supported GPU types can be used as inputs.
///
/// ```compile_fail,E0277
/// # use pleasant::Stream;
/// // u64 is not a supported stream element type
/// fn check(a: Stream<'_, u64>) {
///     let _ = a;
/// }
/// ```
///
/// Shift counts must be unsigned.
///
/// ```compile_fail,E0277
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, i32>) {
///     // the shift count must be u32, even when the value is i32
///     let _ = a.map(|x| x >> 1i32);
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Expr<'a, T: GpuType> {
    graph: &'a Graph,
    id: NodeId,
    fields: T::Fields<'a>,
}

impl<'a, T: crate::types::Struct> Deref for Expr<'a, T> {
    type Target = T::Fields<'a>;

    fn deref(&self) -> &Self::Target {
        &self.fields
    }
}

impl<'a, T: GpuType> Expr<'a, T> {
    pub(crate) fn new(graph: &'a Graph, node: Node) -> Self {
        let id = graph.push_node(TypedNode { ty: T::TYPE, node });

        Self::from_id(graph, id)
    }

    pub(crate) fn id(self) -> NodeId {
        self.id
    }

    /// Wrap an existing node and expose its symbolic fields.
    pub(crate) fn from_id(graph: &'a Graph, id: NodeId) -> Self {
        debug_assert_eq!(graph.get_node(id).ty, T::TYPE);

        Self {
            graph,
            id,
            fields: T::fields(graph, id),
        }
    }

    #[doc(hidden)]
    pub fn __field(graph: &'a Graph, base: NodeId, index: usize) -> Self {
        Self::from_id(graph, graph.get_struct_field(base, index))
    }

    #[doc(hidden)]
    pub fn __construct(graph: &'a Graph, fields: Vec<NodeId>) -> Self {
        Self::new(graph, Node::Construct(fields))
    }

    #[doc(hidden)]
    pub fn __operand(self, graph: &Graph) -> NodeId {
        assert!(
            std::ptr::eq(self.graph, graph),
            "cannot combine expressions from different graphs"
        );
        self.id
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

    /// Returns whether `self` equals `rhs`.
    pub fn eq(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        Expr::from_id(
            self.graph,
            self.graph
                .compare(T::TYPE, BinOp::Eq, self.id, rhs.into_expr(self.graph).id),
        )
    }

    /// Returns whether `self` differs from `rhs`.
    pub fn ne(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        Expr::from_id(
            self.graph,
            self.graph
                .compare(T::TYPE, BinOp::Ne, self.id, rhs.into_expr(self.graph).id),
        )
    }
}

/// Unsigned expressions cannot be negated.
///
/// ```compile_fail,E0600
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, u32>) {
///     // the unary minus operator requires a signed type
///     let _ = a.map(|x| -x);
/// }
/// ```
impl<'a, T: Signed> std::ops::Neg for Expr<'a, T> {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary(UnOp::Neg)
    }
}

impl<'a, T: Signed> Expr<'a, T> {
    /// Returns the absolute value of `self`.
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

impl<'a, T: Integer> Expr<'a, T> {
    /// Convert an integer with the same semantics as a Rust integer cast.
    /// Narrowing keeps the low bits and changing signedness preserves the bit pattern.
    ///
    /// ```compile_fail,E0277
    /// fn invalid(input: pleasant::Expr<'_, u32>) {
    ///     // the cast destination must be an integer type, which excludes bool
    ///     let _ = input.cast::<bool>();
    /// }
    /// ```
    pub fn cast<U: Integer>(self) -> Expr<'a, U> {
        if T::TYPE == U::TYPE {
            return Expr::from_id(self.graph, self.id);
        }
        Expr::new(self.graph, Node::Cast { arg: self.id })
    }
}

/// Bit counts preserve the input type, including signedness, as in WGSL.
///
/// ```compile_fail,E0599
/// # use pleasant::Stream;
/// fn check(a: Stream<'_, f32>) {
///     // count_ones is only available on integer expressions
///     let _ = a.map(|x| x.count_ones());
/// }
/// ```
impl<'a, T: Integer> Expr<'a, T> {
    /// Returns the number of set bits in `self`.
    pub fn count_ones(self) -> Self {
        self.unary(UnOp::Popcnt)
    }

    /// Returns the number of zero bits in `self`.
    pub fn count_zeros(self) -> Self {
        (!self).count_ones()
    }

    /// Returns the number of leading zero bits in `self`.
    pub fn leading_zeros(self) -> Self {
        self.unary(UnOp::Clz)
    }

    /// Returns the number of leading set bits in `self`.
    pub fn leading_ones(self) -> Self {
        (!self).leading_zeros()
    }

    /// Returns the number of trailing zero bits in `self`.
    pub fn trailing_zeros(self) -> Self {
        self.unary(UnOp::Ctz)
    }

    /// Reverses the order of the bits in `self`.
    pub fn reverse_bits(self) -> Self {
        self.unary(UnOp::BitRev)
    }
}

/// A conditional expression waiting for its false branch. See [`Expr::then`].
#[must_use = "finish the conditional with .otherwise(value)"]
#[derive(Clone, Copy)]
pub struct Then<'a, T: GpuType> {
    condition: Expr<'a, bool>,
    accept: Expr<'a, T>,
}

impl<'a, T: GpuType> Then<'a, T> {
    /// Supplies the value to use when the condition is false.
    ///
    /// Both branches must have the same GPU type.
    ///
    /// ```compile_fail
    /// use pleasant::Expr;
    /// fn mismatched(x: Expr<'_, i32>) {
    ///     let _ = x.lt(0).then(x).otherwise(0.0f32);
    /// }
    /// ```
    pub fn otherwise(self, reject: impl IntoExpr<'a, T>) -> Expr<'a, T> {
        let graph = self.condition.graph;
        let reject = reject.into_expr(graph);

        Expr::new(
            graph,
            graph.select(T::TYPE, self.condition.id, self.accept.id, reject.id),
        )
    }
}

impl<'a> Expr<'a, bool> {
    /// Supplies the value to use when this condition is true.
    ///
    /// Finish with [`otherwise`](Then::otherwise). Both branches are evaluated
    /// eagerly, just like [`select`](Self::select).
    ///
    /// ```
    /// use pleasant::{Buffer, Gpu};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[-3i32, 0, 9, 10, 15])?;
    /// let graph = input.iter()
    ///     .map(|x| x.lt(10).then(x).otherwise(10))
    ///     .compile()?;
    /// assert_eq!(graph.run()?.to_vec()?, [-3, 0, 9, 10, 10]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn then<T: GpuType>(self, accept: impl IntoExpr<'a, T>) -> Then<'a, T> {
        Then {
            condition: self,
            accept: accept.into_expr(self.graph),
        }
    }

    /// Returns `accept` if the condition is true and `reject` otherwise.
    ///
    /// ```
    /// use pleasant::{Buffer, Gpu};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let gpu = Gpu::new()?;
    /// let input = Buffer::from_slice(&gpu, &[-3i32, 0, 5])?;
    ///
    /// let graph = input.iter()
    ///     .map(|x| x.lt(0).select(0, x))
    ///     .compile()?;
    ///
    /// assert_eq!(graph.run()?.to_vec()?, [0, 0, 5]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn select<T: GpuType>(
        self,
        accept: impl IntoExpr<'a, T>,
        reject: impl IntoExpr<'a, T>,
    ) -> Expr<'a, T> {
        self.then(accept).otherwise(reject)
    }
}

impl<'a, T: Numeric> Expr<'a, T> {
    /// Returns the smaller of two values of the same numeric type.
    ///
    /// ```compile_fail,E0277
    /// # use pleasant::Stream;
    /// fn check(a: Stream<'_, f32>) {
    ///     // the argument to min must match the f32 expression
    ///     let _ = a.map(|x| x.min(1u32));
    /// }
    /// ```
    pub fn min(self, rhs: impl IntoExpr<'a, T>) -> Self {
        self.binary(BinOp::Min, rhs)
    }

    /// Returns the larger of two values of the same numeric type.
    pub fn max(self, rhs: impl IntoExpr<'a, T>) -> Self {
        self.binary(BinOp::Max, rhs)
    }

    /// Returns whether `self` is less than `rhs`.
    pub fn lt(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Lt, rhs)
    }

    /// Returns whether `self` is less than or equal to `rhs`.
    pub fn le(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Le, rhs)
    }

    /// Returns whether `self` is greater than `rhs`.
    pub fn gt(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Gt, rhs)
    }

    /// Returns whether `self` is greater than or equal to `rhs`.
    pub fn ge(self, rhs: impl IntoExpr<'a, T>) -> Expr<'a, bool> {
        self.binary(BinOp::Ge, rhs)
    }
}

/// Converts a literal or an existing expression into an operand in this graph.
pub trait IntoExpr<'a, T: GpuType> {
    #[doc(hidden)]
    fn __graph(&self) -> Option<&'a Graph> {
        None
    }

    #[allow(missing_docs, reason = "internal GpuStruct derive support")]
    fn into_expr(self, graph: &'a Graph) -> Expr<'a, T>;
}

impl<'a, T: GpuType> IntoExpr<'a, T> for Expr<'a, T> {
    fn __graph(&self) -> Option<&'a Graph> {
        Some(self.graph)
    }

    fn into_expr(self, graph: &'a Graph) -> Expr<'a, T> {
        self.__operand(graph);
        self
    }
}

impl<'a, T: GpuType + Into<Lit>> IntoExpr<'a, T> for T {
    fn into_expr(self, graph: &'a Graph) -> Expr<'a, T> {
        Expr::new(graph, Node::Lit(self.into()))
    }
}

macro_rules! impl_binary_operator {
    ($trait:ident, $method:ident, bool => $op:ident) => {
        impl<'a, R: IntoExpr<'a, bool>> std::ops::$trait<R> for Expr<'a, bool> {
            type Output = Self;

            fn $method(self, rhs: R) -> Self {
                self.binary(BinOp::$op, rhs)
            }
        }
    };
    ($trait:ident, $method:ident, $bound:ident) => {
        impl_binary_operator!($trait, $method, $bound, T);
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

impl_binary_operator!(Add, add, Numeric);
impl_binary_operator!(Sub, sub, Numeric);
impl_binary_operator!(Mul, mul, Numeric);
impl_binary_operator!(Div, div, Numeric);
impl_binary_operator!(Rem, rem, Numeric);

impl_binary_operator!(BitAnd, bitand, Integer);
impl_binary_operator!(BitOr, bitor, Integer);
impl_binary_operator!(BitXor, bitxor, Integer);

impl_binary_operator!(BitAnd, bitand, bool => And);
impl_binary_operator!(BitOr, bitor, bool => Or);
impl_binary_operator!(BitXor, bitxor, bool => Ne);

// shift counts in WGSL are unsigned even for signed values
impl_binary_operator!(Shl, shl, Integer, u32);
impl_binary_operator!(Shr, shr, Integer, u32);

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
    fn then_otherwise_preserves_branch_order_and_infers_literal_types() {
        let graph = Graph::new();
        let x = graph.input::<u8>(0);
        let condition = x.lt(10);
        let result = condition.then(0).otherwise(x);

        let Node::Select {
            cond,
            accept,
            reject,
        } = graph.get_node(result.id).node
        else {
            panic!("expected a select");
        };

        assert_eq!(cond, condition.id);
        assert_eq!(graph.get_node(accept).ty, Type::U8);
        assert_eq!(graph.get_node(accept).node, Node::Lit(0u8.into()));
        assert_eq!(reject, x.id);

        let label = condition.then(1u32).otherwise(2);
        assert_eq!(graph.get_node(label.id).ty, Type::U32);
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
