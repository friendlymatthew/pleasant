# pleasant

Build GPU compute pipelines in Rust with iterator-style operations

This crate aims to make expressing parallel algorithms on the GPU both pleasant and performant. It abstracts the ceremony of writing `wgpu` compute shaders behind a small set of composable parallel primitives.

As it turns out, these primitives are expressive enough to solve a suprisingly wide range of problems, including those Raph Levien calls _humblingly parallel_. 

[You can parse JSON with pleasant](https://chunkofcoal.com/posts/gpu-json/)<br>
[See more examples](https://github.com/friendlymatthew/pleasant/tree/main/examples)

```rust
use pleasant::{Buffer, Gpu, monoid::SumU32};

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;
    let input = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;

    let graph = input
        .iter()
        // consecutive map operations are automatically
        // fused into a single shader, avoiding intermediate buffers
        .map(|x| x + 1)
        .map(|x| x * 2)
        .reduce(SumU32)
        .compile()?;

    let output = graph.run()?;
    assert_eq!(output.to_vec()?, [28]);

    // reuse the compiled graph with new values
    input.copy_from_slice(&[5, 6, 7, 8])?;
    
    let output = graph.run()?;
    assert_eq!(output.to_vec()?, [60]);
   
    Ok(())
}
```


## Reading
https://raphlinus.github.io/gpu/2020/09/05/stack-monoid.html<br>
https://raphlinus.github.io/gpu/2021/05/13/stack-monoid-revisited.html<br>
https://raphlinus.github.io/gpu/2021/11/17/prefix-sum-portable.html<br>
https://www.youtube.com/watch?v=DZRn_jNZjbw&t=1674s<br>
