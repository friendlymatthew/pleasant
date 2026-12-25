use crate::ir::{Graph, Lit, NodeId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    Bool,
    U8,
    U16,
    U32,
    I32,
    F32,
    Struct(&'static [Type]),
}

impl Type {
    pub(crate) fn packed_bits(self) -> Option<u32> {
        match self {
            Self::U8 => Some(8),
            Self::U16 => Some(16),
            _ => None,
        }
    }
}

impl Integer for u8 {}
impl Integer for u16 {}
impl Numeric for u8 {}
impl Numeric for u16 {}
impl StorageType for u8 {}
impl StorageType for u16 {}

pub trait GpuType: Copy + 'static {
    const TYPE: Type;
    type Fields<'a>: Copy;

    fn fields(graph: &Graph, id: NodeId) -> Self::Fields<'_>;
}

pub trait Struct: GpuType {}

macro_rules! scalars {
    ($($ty:ty => $kind:ident),+) => {$(
        impl GpuType for $ty {
            const TYPE: Type = Type::$kind;
            type Fields<'a> = ();

            fn fields(_: &Graph, _: NodeId) {}
        }
    )+};
}

scalars!(u8 => U8, u16 => U16, u32 => U32, i32 => I32, f32 => F32, bool => Bool);

// only these scalar types have matching four-byte host and shader layouts
mod sealed {
    pub trait Word {}

    impl Word for u32 {}
    impl Word for i32 {}
    impl Word for f32 {}
}

pub trait StructField: StorageType + sealed::Word {}

impl<T: StorageType + sealed::Word> StructField for T {}

pub trait Numeric: GpuType {}

impl Numeric for u32 {}
impl Numeric for i32 {}
impl Numeric for f32 {}

pub trait Integer: Numeric {}

impl Integer for u32 {}
impl Integer for i32 {}

pub trait Signed: Numeric {}

impl Signed for i32 {}
impl Signed for f32 {}

/// a buffer element that can also be embedded as a shader literal
///
/// ```no_run
/// use pleasant::{Buffer, ComputeGraph, Monoid, StorageType};
///
/// fn compile<T: StorageType>(
///     input: &Buffer<T>,
///     monoid: impl Monoid<Element = T>,
/// ) -> anyhow::Result<ComputeGraph<Buffer<T>>> {
///     input.iter().reduce(monoid).compile()
/// }
/// ```
pub trait StorageType: GpuType + bytemuck::Pod + Into<Lit> {}

impl StorageType for u32 {}
impl StorageType for i32 {}
impl StorageType for f32 {}
