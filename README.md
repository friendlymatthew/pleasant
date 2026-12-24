# pleasant

An iterator based GPU computing library. This crate aims to provide a pleasant and performant way of building compute pipelines by chaining together composable primitives like map, reduce, and prefix scans

As Raph Levien points out, many sequential problems turn out to be parallelizable when framed in terms of monoids and prefix scans


```rs
use pleasant::{Gpu, Pipeline};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new()?;

    let input = gpu.upload(&[1u32, 2, 3, 4])?;

    let pipeline = Pipeline::<u32>::new()
        .map(|x| x + 1) // [2, 3, 4, 5]
        .map(|x| x * 2) // [4, 6, 8, 10]
        .reduce(Sum) // 28
        .compile(&gpu)?;

    // the resulting shader code is equivalent to
    // fn transform(x: u32) -> u32 {
    //    return (x + 1u) * 2u;
    // }

    let output = pipeline.run(&input)?.readback()?;

    println!("output: {output:?}");
    assert_eq!(output, vec![4, 6, 8, 10]);

    Ok(())
}
```

# Reading
https://raphlinus.github.io/gpu/2020/09/05/stack-monoid.html<br>
https://raphlinus.github.io/gpu/2021/05/13/stack-monoid-revisited.html<br>
https://raphlinus.github.io/gpu/2021/11/17/prefix-sum-portable.html<br>
https://www.youtube.com/watch?v=DZRn_jNZjbw&t=1674s<br>
