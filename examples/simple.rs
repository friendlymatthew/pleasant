use pleasant::{Gpu, monoid::SumU32};

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;
    let input = gpu.upload(&[1u32, 2, 3, 4])?;
    let graph = input
        .iter()
        .map(|x| x + 1)
        .map(|x| x * 2)
        .reduce(SumU32)
        .compile()?;
    let output = graph.run()?;
    assert_eq!(output.readback()?, [28]);
    input.write(&[5, 6, 7, 8])?;
    let output = graph.run()?;
    assert_eq!(output.readback()?, [60]);
    Ok(())
}
