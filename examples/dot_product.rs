//! run with `cargo run --example dot_product`

use pleasant::{Buffer, Gpu, monoid};

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;

    let a = Buffer::from_slice(&gpu, &[1.0f32, 2.0, 3.0])?;
    let b = Buffer::from_slice(&gpu, &[4.0f32, 5.0, 6.0])?;

    let graph = a
        .iter()
        .zip(&b.iter())
        .map(|(x, y)| x * y)
        .reduce(monoid::SumF32)
        .compile()?;

    let result = graph.run()?.to_vec()?;
    assert_eq!(result, [1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0]);

    println!("a · b = {}", result[0]);

    Ok(())
}
