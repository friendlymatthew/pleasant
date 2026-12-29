use criterion::{Criterion, criterion_group, criterion_main};
use pleasant::{
    Buffer, Gpu, StorageType, Stream,
    monoid::{SumF32, SumI32, SumU32},
};

const N: usize = 16_000_000;

fn bench<T: StorageType>(c: &mut Criterion, gpu: &Gpu, name: &str, scan: Stream<'_, T>) {
    let graph = scan.compile().unwrap();
    gpu.wait().unwrap();

    c.bench_function(&format!("{name}/{N}"), |b| {
        b.iter(|| {
            graph.run().unwrap();
            gpu.wait().unwrap();
        });
    });
}

fn prefix_scan(c: &mut Criterion) {
    let gpu = Gpu::new().unwrap();

    let input = Buffer::from_slice(&gpu, &vec![1u32; N]).unwrap();
    let inclusive = input.iter().inclusive_prefix_scan(SumU32);
    let exclusive = input.iter().exclusive_prefix_scan(SumU32);

    bench(c, &gpu, "inclusive_prefix_scan_u32", inclusive);
    bench(c, &gpu, "exclusive_prefix_scan_u32", exclusive);

    let input = Buffer::from_slice(&gpu, &vec![1i32; N]).unwrap();
    let inclusive = input.iter().inclusive_prefix_scan(SumI32);
    let exclusive = input.iter().exclusive_prefix_scan(SumI32);

    bench(c, &gpu, "inclusive_prefix_scan_i32", inclusive);
    bench(c, &gpu, "exclusive_prefix_scan_i32", exclusive);

    let input = Buffer::from_slice(&gpu, &vec![1.0f32; N]).unwrap();
    let inclusive = input.iter().inclusive_prefix_scan(SumF32);
    let exclusive = input.iter().exclusive_prefix_scan(SumF32);

    bench(c, &gpu, "inclusive_prefix_scan_f32", inclusive);
    bench(c, &gpu, "exclusive_prefix_scan_f32", exclusive);
}

criterion_group!(benches, prefix_scan);
criterion_main!(benches);
