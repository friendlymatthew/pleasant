use criterion::{Criterion, criterion_group, criterion_main};
use pleasant::{
    Buffer, Gpu, StorageType, Stream,
    monoid::{SumF32, SumI32, SumU32},
};

const N: usize = 16_000_000;

fn bench<T: StorageType>(c: &mut Criterion, gpu: &Gpu, name: &str, reduction: Stream<'_, T>) {
    let graph = reduction.compile().unwrap();
    gpu.wait().unwrap();

    c.bench_function(&format!("{name}/{N}"), |b| {
        b.iter(|| {
            graph.run().unwrap();
            gpu.wait().unwrap();
        });
    });
}

fn reduce(c: &mut Criterion) {
    let gpu = Gpu::new().unwrap();

    let input = Buffer::from_slice(&gpu, &vec![1u32; N]).unwrap();
    bench(c, &gpu, "reduce_u32", input.iter().reduce(SumU32));

    let input = Buffer::from_slice(&gpu, &vec![1i32; N]).unwrap();
    bench(c, &gpu, "reduce_i32", input.iter().reduce(SumI32));

    let input = Buffer::from_slice(&gpu, &vec![1.0f32; N]).unwrap();
    bench(c, &gpu, "reduce_f32", input.iter().reduce(SumF32));
}

criterion_group!(benches, reduce);
criterion_main!(benches);
