use pleasant::{Gpu, Pipeline, Sum};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new()?;

    let input = gpu.upload(&[1u32, 2, 3, 4])?;

    let pipeline = Pipeline::<u32>::new()
        .map(|x| x + 1) // [2, 3, 4, 5]
        .map(|x| x * 2) // [4, 6, 8, 10]
        .reduce(Sum) // 28
        .compile(&gpu)?;

    let output = pipeline.run(&input)?.readback()?;

    println!("output: {output:?}");
    assert_eq!(output, vec![28]);

    Ok(())
}
