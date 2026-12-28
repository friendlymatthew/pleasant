//! `cargo r --example conditional`.

use pleasant::{Buffer, Gpu};

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;
    let input = Buffer::from_slice(&gpu, &[3i32, 9, 10, 11, 25])?;

    // cap at each value at 10
    let graph = input
        .iter()
        .map(|x| x.lt(10).then(x).otherwise(10))
        .compile()?;

    let output = graph.run()?.to_vec()?;
    assert_eq!(output, [3, 9, 10, 10, 10]);
    println!("Capped values = {output:?}");

    Ok(())
}
