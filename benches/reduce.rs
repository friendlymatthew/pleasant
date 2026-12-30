use criterion::{Criterion, criterion_group, criterion_main};
use pleasant::{
    __private::benchmark_reduction,
    Buffer, Gpu, Monoid, StorageType, Stream,
    monoid::{SumF32, SumI32, SumU32},
};

const N: usize = 16_000_000;

fn bench<T: StorageType + PartialEq + std::fmt::Debug>(
    c: &mut Criterion,
    gpu: &Gpu,
    name: &str,
    reduction: Stream<'_, T>,
    expected: T,
) {
    let graph = reduction.compile().unwrap();
    assert_eq!(graph.run().unwrap().to_vec().unwrap(), [expected]);

    c.bench_function(&format!("{name}/{N}"), |b| {
        b.iter(|| {
            graph.run().unwrap();
            gpu.wait().unwrap();
        });
    });
}

fn variants<T: StorageType + PartialEq + std::fmt::Debug>(
    c: &mut Criterion,
    gpu: &Gpu,
    name: &str,
    input: &Buffer<T>,
    sum: impl Monoid<Element = T> + Copy,
    expected: T,
) {
    let stream = input.iter();
    // Preserve the production case name for Spark's comparison against the PR base.
    bench(c, gpu, name, stream.reduce(sum), expected);
    for (variant, striped, sequential) in [
        ("baseline", false, false),
        ("striped", true, false),
        ("sequential", false, true),
        ("both", true, true),
    ] {
        let reduction = benchmark_reduction(&stream, sum, striped, sequential);
        bench(c, gpu, &format!("{name}/{variant}"), reduction, expected);
    }
}

fn reduce(c: &mut Criterion) {
    let gpu = Gpu::new().unwrap();

    let input = Buffer::from_slice(&gpu, &vec![1u32; N]).unwrap();
    variants(c, &gpu, "reduce_u32", &input, SumU32, N as u32);

    let input = Buffer::from_slice(&gpu, &vec![1i32; N]).unwrap();
    variants(c, &gpu, "reduce_i32", &input, SumI32, N as i32);

    let input = Buffer::from_slice(&gpu, &vec![1.0f32; N]).unwrap();
    bench(c, &gpu, "reduce_f32", input.iter().reduce(SumF32), N as f32);
}

criterion_group!(benches, reduce);
criterion_main!(benches);
