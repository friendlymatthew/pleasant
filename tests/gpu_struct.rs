use anyhow::Result;
use pleasant::{Buffer, Expr, Gpu, GpuStruct, Monoid};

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

    assert_eq!(graph.dispatch_count(), 1);
    let output = graph.run()?;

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

#[derive(Clone, Copy, Debug, PartialEq, GpuStruct)]
#[repr(C)]
struct Entry {
    id: u32,
    depth: i32,
    weight: f32,
}

#[test]
fn mixed_fields_indexed_reads_and_struct_literals() -> Result<()> {
    let gpu = Gpu::new()?;

    let a = Entry {
        id: 7,
        depth: -3,
        weight: 0.25,
    };

    let b = Entry {
        id: 9,
        depth: 5,
        weight: 1.25,
    };

    let fallback = Entry {
        id: 0,
        depth: i32::MIN,
        weight: -1.0,
    };

    let table = Buffer::from_slice(&gpu, &[a, b])?;
    let indices = Buffer::from_slice(&gpu, &[1u32, 2, 0])?;

    let entries = indices
        .iter()
        .with_buffer(&table)
        .map(|(i, t)| t.get(i).unwrap_or(fallback));

    assert_eq!(entries.compile()?.run()?.to_vec()?, [b, fallback, a]);

    let graph = entries
        .map(|e| {
            let shifted = Entry::expr(e.id + 1, e.depth, e.weight + 1.0);

            (e.ne(fallback) & !e.eq(b)).select(shifted, fallback)
        })
        .compile()?;

    assert_eq!(graph.dispatch_count(), 1);
    assert_eq!(
        graph.run()?.to_vec()?,
        [
            fallback,
            fallback,
            Entry {
                id: 8,
                depth: -3,
                weight: 1.25
            }
        ]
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

#[derive(Clone, Copy, Debug, PartialEq, GpuStruct)]
#[repr(C)]
struct Transition {
    outside: u32,
    inside: u32,
    escaped: u32,
}

const IDENTITY: Transition = Transition {
    outside: 0,
    inside: 1,
    escaped: 2,
};

const QUOTE: Transition = Transition {
    outside: 1,
    inside: 0,
    escaped: 1,
};

const BACKSLASH: Transition = Transition {
    outside: 0,
    inside: 2,
    escaped: 1,
};

const OTHER: Transition = Transition {
    outside: 0,
    inside: 1,
    escaped: 1,
};

struct Compose;

impl Monoid for Compose {
    type Element = Transition;

    fn identity(&self) -> Transition {
        IDENTITY
    }

    fn combine<'a>(
        &self,
        a: Expr<'a, Transition>,
        b: Expr<'a, Transition>,
    ) -> Expr<'a, Transition> {
        let apply = |state: Expr<'a, u32>| {
            state
                .eq(0)
                .select(b.outside, state.eq(1).select(b.inside, b.escaped))
        };

        Transition::expr(apply(a.outside), apply(a.inside), apply(a.escaped))
    }
}

#[test]
fn string_state_scan_preserves_order_across_blocks() -> Result<()> {
    let gpu = Gpu::new()?;

    let mut bytes = vec![b' '; 254];
    bytes.extend_from_slice(br#""a\"b" "#);

    let input = Buffer::from_slice(&gpu, &bytes)?;

    let graph = input
        .iter()
        .map(|byte| {
            let other = byte.eq(b'\\').select(BACKSLASH, OTHER);

            byte.eq(b'"').select(QUOTE, other)
        })
        .exclusive_prefix_scan(Compose)
        .map(|prefix| prefix.outside)
        .compile()?;

    let result = graph.run()?.to_vec()?;

    assert_eq!(&result[254..], &[0, 1, 1, 2, 1, 1, 0]);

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
