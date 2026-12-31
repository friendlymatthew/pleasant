#![doc = include_str!("../docs/overview.md")]
#![deny(missing_docs)]
#![allow(clippy::nursery)]

#[cfg(test)]
extern crate self as pleasant;

mod buffer;
mod buffer_expr;
mod compiled;
mod execution;
mod expr;
mod expression;
mod find_previous;
mod gpu;
mod graph;
mod indices;
mod input;
mod ir;
mod layout;
pub mod monoid;
mod prefix_scan;
mod profile;
mod reduction;
mod shape;
mod source;
mod stream;
mod types;
mod wgsl;

use expression::Expression;

pub use buffer::{Buffer, Dynamic, Fixed, Length};
pub use buffer_expr::{BufferExpr, OptionExpr};
pub use expr::{Expr, Then};
pub use gpu::Gpu;
pub use graph::ComputeGraph;
pub use monoid::Monoid;
pub use profile::{DispatchProfile, Profile, StageProfile};
pub use stream::{Compile, Stream};
pub use types::StorageType;

/// Derive GPU storage and symbolic field access for a nonempty named struct.
///
/// Use `#[repr(C)]` with `f32`, `u32` or `i32` fields and derive `Copy`.
/// The generated `expr` constructor accepts fields in declaration order.
/// At least one argument must be symbolic to identify the expression graph.
/// For constant values use ordinary struct literals.
///
/// ```
/// use pleasant::{Buffer, Gpu, GpuStruct};
///
/// #[derive(Clone, Copy, GpuStruct)]
/// #[repr(C)]
/// struct Point { x: f32, y: f32 }
///
/// # fn main() -> anyhow::Result<()> {
/// let gpu = Gpu::new()?;
/// let points = Buffer::from_slice(&gpu, &[Point { x: 1.0, y: 2.0 }])?;
///
/// let graph = points.iter()
///     .map(|p| Point::expr(p.x + 1.0, p.y + 2.0))
///     .map(|p| p.x * p.x + p.y * p.y)
///     .compile()?;
///
/// assert_eq!(graph.run()?.to_vec()?, [20.0]);
///
/// # Ok(())
/// # }
/// ```
///
/// ```compile_fail
/// // this struct is missing the #[repr(C)] required by GpuStruct
/// #[derive(Clone, Copy, pleasant::GpuStruct)]
/// struct MissingLayout { x: f32 }
/// ```
///
/// ```compile_fail
/// // the u8 field x is unsupported by GpuStruct
/// #[derive(Clone, Copy, pleasant::GpuStruct)]
/// #[repr(C)]
/// struct Unsupported { x: u8, y: u32 }
/// ```
///
/// ```compile_fail
/// // the alignment modifier is unsupported by GpuStruct
/// #[derive(Clone, Copy, pleasant::GpuStruct)]
/// #[repr(C, align(16))]
/// struct Padded { x: u32 }
/// ```
pub use pleasant_derive::GpuStruct;

#[doc(hidden)]
pub mod __private {
    pub use crate::expr::IntoExpr;
    pub use crate::ir::{Graph, Lit, NodeId};
    pub use crate::stream::benchmark_reduction;
    pub use crate::types::{GpuType, Struct, StructField, Type};
    pub use bytemuck::{Pod, Zeroable};
}
