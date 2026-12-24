use crate::ir::Lit;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    Bool,
    U32,
    I32,
    F32,
}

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

/// A buffer element that can also be embedded as a shader literal.
///
/// ```no_run
/// use pleasant::{CompiledPipeline, Gpu, Monoid, Pipeline, Result, StorageType};
///
/// fn compile<T: StorageType>(
///     gpu: &Gpu,
///     monoid: impl Monoid<T>,
/// ) -> Result<CompiledPipeline<T, T>> {
///     Pipeline::<T>::new().reduce(monoid).compile(gpu)
/// }
/// ```
pub trait StorageType: GpuType + bytemuck::Pod + Into<Lit> {}

impl StorageType for u32 {}
impl StorageType for i32 {}
impl StorageType for f32 {}
