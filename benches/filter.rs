use criterion::{Criterion, criterion_group, criterion_main};
use pleasant::{Buffer, Gpu};
use std::time::Duration;

const N: usize = 32_000_000;

fn filter(c: &mut Criterion) {
    let gpu = Gpu::new().unwrap();
    let flags = Buffer::<bool>::zeros(&gpu, N).unwrap();
    let graph = flags
        .iter()
        .enumerate()
        .filter(|(_, keep)| keep)
        .map(|(i, _)| i)
        .compile()
        .unwrap();

    let mut ranks = (0..N).map(|i| (i % 100) as u8).collect::<Vec<_>>();
    let mut seed = 42u32;
    for i in (1..N).rev() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ranks.swap(i, seed as usize % (i + 1));
    }

    for percent in [0, 1, 10, 50, 90, 100] {
        let mask: Vec<_> = ranks.iter().map(|&rank| rank < percent).collect();
        flags.copy_from_slice(&mask).unwrap();
        let output = graph.run().unwrap();
        assert_eq!(output.read_len().unwrap(), N * percent as usize / 100);

        c.bench_function(&format!("filter_indices_{percent}pct/{N}"), |b| {
            b.iter(|| {
                graph.run().unwrap();
                gpu.wait().unwrap();
            });
        });
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = filter
}

criterion_main!(benches);
