// Save with cargo bench --bench readback -- --save-baseline main
// Compare with cargo bench --bench readback -- --baseline main
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pleasant::{Buffer, Gpu, Length};
use std::{cell::LazyCell, time::Duration};

fn bench<L: Length>(
    c: &mut Criterion,
    name: &str,
    setup: impl Fn(usize, usize) -> Buffer<u32, L>,
    percent: usize,
) {
    let mut group = c.benchmark_group(name);
    for kib in [64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072] {
        let n = kib * 1024 / size_of::<u32>();
        let live = n * percent / 100;
        // Report useful bytes returned to the caller. Empty results only have latency.
        if live > 0 {
            group.throughput(Throughput::Bytes((live * size_of::<u32>()) as u64));
        }

        // Spark runs each case with --exact. Only prepare the selected buffer.
        let output = LazyCell::new(|| {
            let buffer = setup(n, live);
            assert_eq!(buffer.to_vec().unwrap().len(), live);
            buffer
        });
        group.bench_function(format!("{kib}KiB"), |b| {
            let buffer = LazyCell::force(&output);
            b.iter(|| buffer.to_vec().unwrap());
        });
    }
    group.finish();
}

fn readback(c: &mut Criterion) {
    let gpu = Gpu::new().unwrap();
    bench(
        c,
        "readback_u32/fixed",
        |n, _| Buffer::zeros(&gpu, n).unwrap(),
        100,
    );

    for percent in [0, 1, 12, 50, 100] {
        bench(
            c,
            &format!("readback_u32/dynamic_{percent}pct"),
            |n, live| {
                let input = Buffer::<u32>::zeros(&gpu, n).unwrap();
                let graph = input
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i.lt(live as u32))
                    .map(|(i, _)| i)
                    .compile()
                    .unwrap();
                graph.run().unwrap()
            },
            percent,
        );
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = readback
}
criterion_main!(benches);
