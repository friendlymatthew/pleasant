use crate::ir::Lit;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    Bool,
    U8,
    U16,
    U32,
    I32,
    F32,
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

impl GpuType for u8 {
    const TYPE: Type = Type::U8;
}
impl GpuType for u16 {
    const TYPE: Type = Type::U16;
}
impl Integer for u8 {}
impl Integer for u16 {}
impl Numeric for u8 {}
impl Numeric for u16 {}
impl StorageType for u8 {}
impl StorageType for u16 {}

pub trait GpuType: Copy + 'static {
    const TYPE: Type;
}

impl GpuType for u32 {
    const TYPE: Type = Type::U32;
}

impl GpuType for bool {
    const TYPE: Type = Type::Bool;
}

impl GpuType for i32 {
    const TYPE: Type = Type::I32;
}

impl GpuType for f32 {
    const TYPE: Type = Type::F32;
}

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
/// use pleasant::{CompiledPipeline, Gpu, Monoid, Pipeline, StorageType};
///
/// fn compile<T: StorageType>(
///     gpu: &Gpu,
///     monoid: impl Monoid<T>,
/// ) -> anyhow::Result<CompiledPipeline<T, T>> {
///     Pipeline::<T>::new().reduce(monoid).compile(gpu)
/// }
/// ```
pub trait StorageType: GpuType + bytemuck::Pod + Into<Lit> {}

impl StorageType for u32 {}
impl StorageType for i32 {}
impl StorageType for f32 {}
