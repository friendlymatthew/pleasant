use pleasant::{Buffer, Gpu, monoid::SumU32};

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;
    let input = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;
    let graph = input
        .iter()
        .map(|x| x + 1)
        .map(|x| x * 2)
        .reduce(SumU32)
        .compile()?;
    let output = graph.run()?;
    assert_eq!(output.to_vec()?, [28]);
    input.copy_from_slice(&[5, 6, 7, 8])?;
    let output = graph.run()?;
    assert_eq!(output.to_vec()?, [60]);
    Ok(())
}
