//! `cargo r --example inspect`

use pleasant::{Buffer, Gpu};

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;

    // repeat black, red, green, blue and white across one million pixels.
    let red = Buffer::from_slice(&gpu, &[0u32, 255, 0, 0, 255].repeat(200_000))?;
    let green = Buffer::from_slice(&gpu, &[0u32, 0, 255, 0, 255].repeat(200_000))?;
    let blue = Buffer::from_slice(&gpu, &[0u32, 0, 0, 255, 255].repeat(200_000))?;

    let graph = red
        .iter()
        .zip(&green.iter())
        .zip(&blue.iter())
        .map(|((r, g), b)| r * 299 + g * 587 + b * 114)
        .map(|luma| (luma + 500) / 1000)
        .compile()?;

    // inspect how both maps fuse into one shader before execution
    for (label, wgsl) in graph.shaders() {
        println!("// {label}\n{wgsl}");
    }

    // run the graph once and report wall time and GPU timings when available
    let (output, profile) = graph.profile()?;
    println!("{profile:#}");

    let grayscale = output.to_vec()?;
    println!("First five grayscale values: {:?}", &grayscale[..5]);
    assert_eq!(grayscale, [0, 76, 150, 29, 255].repeat(200_000));

    Ok(())
}

// here is a sample output (timings vary by run)
//
// // pleasant map
// @group(0) @binding(0)
// var<storage, read> input: array<u32>;
//
// @group(0) @binding(1)
// var<storage, read> input1: array<u32>;
//
// @group(0) @binding(2)
// var<storage, read> input2: array<u32>;
//
// @group(0) @binding(3)
// var<storage, read_write> output: array<u32>;
//
// fn transform(arg0: u32, arg1: u32, arg2: u32) -> u32 {
//     let v4 = arg0 * 299u;
//     let v6 = arg1 * 587u;
//     let v7 = v4 + v6;
//     let v9 = arg2 * 114u;
//     let v10 = v7 + v9;
//     let v12 = v10 + 500u;
//     let v14 = v12 / 1000u;
//     return v14;
// }
//
// @compute @workgroup_size(256)
// fn main(
//     @builtin(workgroup_id) group: vec3<u32>,
//     @builtin(num_workgroups) grid: vec3<u32>,
//     @builtin(local_invocation_index) lane: u32,
// ) {
//     let i = (group.y * grid.x + group.x) * 256u + lane;
//     if i < arrayLength(&input) {
//         output[i] = transform(input[i], input1[i], input2[i]);
//     }
// }
//
// stage                            dispatches      gpu time    % total  location
// map                                       1      0.131 ms     100.0%  examples/inspect.rs:18:10
//   map                                            0.131 ms     100.0%
// total                                     1      0.131 ms     100.0%
//
// wall time 0.986 ms
// First five grayscale values: [0, 76, 150, 29, 255]
