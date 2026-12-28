# pleasant

Build GPU compute pipelines in Rust with iterator-style operations

[Documentation](https://docs.rs/pleasant/latest/pleasant/index.html)<br>

This library aims to make expressing parallel algorithms on the GPU both pleasant and performant by providing a small set of composable parallel primitives that compile down to WGSL compute shaders. 

One of the nice properties of parallel algorithms is how frequently seemingly unrelated problems can be expressed in terms of the same handful of primitives. A parallel prefix scan is used in stream compaction, radix sort, run length encoding, and [even JSON parsing](https://chunkofcoal.com/posts/gpu-json). These primitives are expressive enough to solve a wide range of problems, including those Raph Levien calls _humblingly parallel_. [See more examples](https://github.com/friendlymatthew/pleasant/tree/main/examples)

Unfortunately, there's quite a bit of ceremony involved in writing GPU programs. Aside from writing compute shaders, you're also responsible for managing intermediate buffers, creating bind groups, and coordinating compute dispatches. Implementing an efficient parallel prefix scan is a pretty heroic exercise in its own right, and ideally something you should only have to do once. `pleasant` abstracts this machinery behind a familiar iterator-style API, letting you write parallel algorithms in terms of maps, filters, reductions, prefix scans, and other higher level operations.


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



# Performance

One of the nice things about Rust iterators is that you can express a computation as a composition of smaller operations and expect the compiler to generate code comparable to a hand written loop. `pleasant` aims to extend that same property to GPU programs.

Much like Rust's iterators, streams in `pleasant` are lazy. The `x` in `|x| x + 1` is an `Expr<u32>` representing a value that will _eventually_ exist on the GPU. We defer shader generation until `.compile()`, this way `pleasant` can reason about the computation as a whole and optimize across individual operations.

In the example above, both maps are fused _directly_ into the reduction. Each thread computes `(x + 1) * 2` as it loads its inputs, eliminating both intermediate buffers and their associated memory traffic.

Some other optimizations include: 
1. **Packed storage** - WGSL lacks native `u8` and `u16` scalar types, and `bool` isn't host-shareable. `pleasant` packs and unpacks 32 `bools`, 4 `u8`s, or 2 `u16`s into a single word for you
2. **Shared computations** - multiple branches of a computation can share intermediate results, avoiding redundant work

```rs
let sums = input.iter().inclusive_prefix_scan(SumU32);

let a = sums.map(|x| x * 2);
let b = sums.map(|x| x + 1);

let graph = (a, b).compile()?;
```
3. **Graph reuse**- shader compilation and intermedaite buffer allocation are performed ahead of execution, amortizing their costs over repeated executions

You can inspect the generated WGSL and profile individual compute dispatches. [See the shader inspection and profiling example.](https://github.com/friendlymatthew/pleasant/blob/main/examples/inspect.rs)


## Reading (Raph Levien)
https://raphlinus.github.io/gpu/2020/09/05/stack-monoid.html<br>
https://raphlinus.github.io/gpu/2021/05/13/stack-monoid-revisited.html<br>
https://raphlinus.github.io/gpu/2021/11/17/prefix-sum-portable.html<br>
https://www.youtube.com/watch?v=DZRn_jNZjbw&t=1674s<br>
