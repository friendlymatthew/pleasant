use crate::ir::{Graph, Lit, NodeId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs, reason = "internal GpuStruct derive support")]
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
            Self::Bool => Some(1),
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

#[allow(missing_docs, reason = "internal GpuStruct derive support")]
pub trait GpuType: Copy + 'static {
    const TYPE: Type;
    type Fields<'a>: Copy;

    fn fields(graph: &Graph, id: NodeId) -> Self::Fields<'_>;
}

#[allow(missing_docs, reason = "internal GpuStruct derive support")]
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

#[allow(missing_docs, reason = "internal GpuStruct derive support")]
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

/// A type that can be stored in a GPU buffer.
///
/// Values of this type can also be embedded as shader literals.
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
pub trait StorageType:
    GpuType + bytemuck::NoUninit + bytemuck::CheckedBitPattern + Into<Lit>
{
}

impl StorageType for bool {}

impl StorageType for u32 {}
impl StorageType for i32 {}
impl StorageType for f32 {}

#[cfg(test)]
mod tests {
    use crate::{Buffer, Expr, Gpu, GpuStruct, Monoid};
    use anyhow::Result;

    #[derive(Clone, Copy, Debug, PartialEq, GpuStruct)]
    #[repr(C)]
    pub struct Point {
        pub x: f32,
        pub y: f32,
    }

    const ZERO: Point = Point { x: 0.0, y: 0.0 };

    fn distance_squared(p: Expr<'_, Point>) -> Expr<'_, f32> {
        p.x * p.x + p.y * p.y
    }

    struct PointSum;

    impl Monoid for PointSum {
        type Element = Point;

        fn identity(&self) -> Point {
            ZERO
        }

        fn combine<'a>(&self, a: Expr<'a, Point>, b: Expr<'a, Point>) -> Expr<'a, Point> {
            Point::expr(a.x + b.x, a.y + b.y)
        }
    }

    #[test]
    fn round_trip_and_replay_fused_translation() -> Result<()> {
        let gpu = Gpu::new()?;
        let points = [Point { x: 1.0, y: 2.0 }, Point { x: 3.0, y: 4.0 }];
        let input = Buffer::from_slice(&gpu, &points)?;

        assert_eq!(input.to_vec()?, points);

        let translated = input.iter().map(|p| Point::expr(p.x + 1.0, p.y + 2.0));
        let graph = translated.map(distance_squared).compile()?;
        let output = graph.run()?;

        assert_eq!(graph.dispatch_count(), 1);

        assert_eq!(output.to_vec()?, [20.0, 52.0]);

        let values = translated.compile()?.run()?;

        assert_eq!(
            values.to_vec()?,
            [Point { x: 2.0, y: 4.0 }, Point { x: 4.0, y: 6.0 }]
        );

        input.copy_from_slice(&[ZERO; 2])?;
        graph.run()?;

        assert_eq!(output.to_vec()?, [5.0, 5.0]);

        Ok(())
    }

    #[test]
    fn mapped_structs_fuse_into_multiblock_scans_and_reductions() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2.0f32; 1031])?;
        let points = input.iter().map(|x| Point::expr(1.0, x));

        let total = points.reduce(PointSum).compile()?;

        assert_eq!(total.dispatch_count(), 2);

        let expected = |i: usize| Point {
            x: i as f32,
            y: (2 * i) as f32,
        };
        assert_eq!(total.run()?.to_vec()?, [expected(1031)]);

        for (scan, offset) in [
            (points.inclusive_prefix_scan(PointSum), 1),
            (points.exclusive_prefix_scan(PointSum), 0),
        ] {
            let graph = scan.compile()?;

            assert_eq!(graph.dispatch_count(), 3);

            let result = graph.run()?.to_vec()?;
            assert_eq!(result.len(), 1031);

            for (i, p) in result.into_iter().enumerate() {
                assert_eq!(p, expected(i + offset));
            }
        }

        let empty = Buffer::<Point>::zeros(&gpu, 0)?;

        assert_eq!(
            empty.iter().reduce(PointSum).compile()?.run()?.to_vec()?,
            [ZERO]
        );

        Ok(())
    }

    #[test]
    fn zipped_struct_constructors_remap_all_fields() -> Result<()> {
        let gpu = Gpu::new()?;
        let x = Buffer::from_slice(&gpu, &[2.0f32, 4.0])?;
        let y = Buffer::from_slice(&gpu, &[3.0f32, 5.0])?;

        let a = x.iter().map(|v| Point::expr(v, 1.0));
        let b = y.iter().map(|v| Point::expr(v, v * 2.0));

        let graph = a
            .zip(&b)
            .map(|(a, b)| Point::expr(a.x + b.x, a.y + b.y))
            .compile()?;

        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(
            graph.run()?.to_vec()?,
            [Point { x: 5.0, y: 7.0 }, Point { x: 9.0, y: 11.0 }]
        );

        Ok(())
    }

    #[test]
    fn with_stream_materializes_structs_once_and_fuses_lookup_into_reduction() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[2.0f32, 3.0])?;
        let indices = Buffer::from_slice(&gpu, &[1u32, 0, 1, 9])?;

        let points = input.iter().map(|x| Point::expr(x, x * x));
        let graph = indices
            .iter()
            .with_stream(&points)
            .map(|(i, table)| table.get(i).unwrap_or(ZERO))
            .reduce(PointSum)
            .compile()?;

        assert_eq!(graph.dispatch_count(), 2);
        assert_eq!(graph.run()?.to_vec()?, [Point { x: 8.0, y: 22.0 }]);

        Ok(())
    }

    #[test]
    fn gather_structs_fuses_field_access_and_uses_typed_fallback() -> Result<()> {
        let gpu = Gpu::new()?;
        let points = [Point { x: 3.0, y: 4.0 }, Point { x: 1.0, y: 2.0 }];
        let values = Buffer::from_slice(&gpu, &points)?;
        let indices = Buffer::from_slice(&gpu, &[1u32, 2, 0])?;

        let graph = indices
            .iter()
            .gather(&values.iter(), Point { x: 2.0, y: 2.0 })
            .map(distance_squared)
            .compile()?;

        assert_eq!(graph.dispatch_count(), 1);
        assert_eq!(graph.run()?.to_vec()?, [5.0, 8.0, 25.0]);

        Ok(())
    }
}
