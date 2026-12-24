use pleasant::{Gpu, Pipeline};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::try_new()?;

    let input = gpu.upload(&[1u32, 2, 3, 4])?;

    let pipeline = Pipeline::<u32>::new()
        .map(|x| x + 1)
        .map(|x| x * 2)
        .compile(&gpu)?;

    let output = pipeline.try_run(&input)?.try_readback()?;

    println!("output: {output:?}");
    assert_eq!(output, vec![4, 6, 8, 10]);

    Ok(())
}
