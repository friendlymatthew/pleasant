Build GPU compute pipelines in Rust with iterator-style operations.

Compose parallel operations on GPU buffers and compile them into reusable
compute graphs. `pleasant` generates WGSL shaders and runs them through wgpu.

# Getting started

```
use pleasant::{Buffer, Gpu, monoid::SumU32};

# fn main() -> anyhow::Result<()> {
let gpu = Gpu::new()?;
let input = Buffer::from_slice(&gpu, &[1u32, 2, 3, 4])?;

let graph = input
    .iter()
    .map(|x| x + 2)
    .reduce(SumU32)
    .compile()?;

assert_eq!(graph.run()?.to_vec()?, [18]);

# Ok(())
# }
```

# Core types

- [`Gpu`] — A wgpu device and its submission queue.
- [`Buffer`] — A typed allocation in GPU memory.
- [`Stream`] — A lazy sequence of parallel operations.
- [`Expr`] — A symbolic value in a shader.
- [`ComputeGraph`] — A compiled computation with reusable buffers.
- [`Monoid`] — An associative operation with an identity element.

# Parallel primitives

| Operation | Description |
| --- | --- |
| [`map`](Stream::map) | Transform each element. |
| [`cast`](Stream::cast) | Convert between integer types. |
| [`enumerate`](Stream::enumerate) | Pair each element with its zero-based index. |
| [`filter`](Stream::filter) | Keep matching elements in input order. |
| [`zip`](Stream::zip) | Pair corresponding elements of two equal-length streams. |
| [`unzip`](Stream::unzip) | Split a stream of pairs into two streams. |
| [`reduce`](Stream::reduce) | Combine the entire stream into one value. |
| [`inclusive_prefix_scan`](Stream::inclusive_prefix_scan) | Combine all elements through the current position. |
| [`exclusive_prefix_scan`](Stream::exclusive_prefix_scan) | Combine all elements before the current position. |
| [`gather`](Stream::gather) | Look up a value for each index, with a fallback for missing values. |
| [`with_buffer`](Stream::with_buffer) | Read a buffer at arbitrary indices inside a closure. |
| [`with_stream`](Stream::with_stream) | Read another stream at arbitrary indices inside a closure. |
| [`find_previous`](Stream::find_previous) | Find the nearest earlier matching index, or `u32::MAX` if none matches. |
| [`find_previous_if`](Stream::find_previous_if) | Run the search only at positions that pass a guard. |

# Supported types

| Element | Storage per 32-bit word |
| --- | --- |
| `bool` | 32 flags |
| `u8` | 4 values |
| `u16` | 2 values |
| `u32`, `i32`, `f32` | 1 value |

Derive [`GpuStruct`] for records with `u32`, `i32`, or `f32` fields.

# Examples

- [Dot product](https://github.com/friendlymatthew/pleasant/blob/main/examples/dot_product.rs) combines two inputs with `zip`, `map`, and `reduce`.
- [Balanced parentheses](https://github.com/friendlymatthew/pleasant/blob/main/examples/balanced_parentheses.rs) implements a custom monoid over a pair of counters.
- [JSON parsing](https://github.com/friendlymatthew/pleasant/tree/main/examples/json) composes state transitions to track quoted strings.
- [Shader inspection and profiling](https://github.com/friendlymatthew/pleasant/blob/main/examples/inspect.rs) shows how two maps fuse into one shader.
