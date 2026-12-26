use crate::{tape::TapeEntry, validate::VALID};
use anyhow::{Result, ensure};
use pleasant::{Buffer, ComputeGraph, Dynamic, Gpu};
use std::{hint::black_box, time::Instant};

type Output = (Buffer<TapeEntry, Dynamic>, Buffer<u32>, Buffer<u32>);

const WARMUP: usize = 5;
const RUNS: usize = 21;

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn timed(mut run: impl FnMut() -> Result<()>) -> Result<f64> {
    let mut samples = Vec::new();

    for i in 0..WARMUP + RUNS {
        let now = Instant::now();
        run()?;
        let ms = now.elapsed().as_secs_f64() * 1000.0;

        if i >= WARMUP {
            samples.push(ms);
        }
    }

    Ok(median(samples))
}

fn check((_, tokens, bytes): &Output) -> Result<()> {
    let error = tokens.to_vec()?[0].min(bytes.to_vec()?[0]);
    ensure!(error == VALID, "invalid json at byte {error}");
    Ok(())
}

pub(super) fn run(
    gpu: &Gpu,
    input: &Buffer<u8>,
    bytes: &[u8],
    graph: &ComputeGraph<Output>,
) -> Result<()> {
    // exclude file loading and destruction of the parsed value
    let mut samples = Vec::new();
    let mut rows = None;

    for i in 0..WARMUP + RUNS {
        let now = Instant::now();
        let value = black_box(serde_json::from_slice::<serde_json::Value>(bytes)?);
        let ms = now.elapsed().as_secs_f64() * 1000.0;

        rows = value.as_array().map(Vec::len);
        if i >= WARMUP {
            samples.push(ms);
        }
    }

    let output = graph.run()?;
    check(&output)?;
    let tokens = output.0.read_len()?;

    let resident = timed(|| {
        graph.run()?;
        gpu.device().poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    })?;

    let checked = timed(|| {
        input.copy_from_slice(bytes)?;
        check(&graph.run()?)
    })?;

    let host = timed(|| {
        input.copy_from_slice(bytes)?;
        let result = graph.run()?;
        check(&result)?;
        ensure!(black_box(result.0.to_vec()?).len() == tokens);
        Ok(())
    })?;

    println!(
        "bytes={} rows={rows:?} tokens={tokens} serde_ms={:.6} resident_ms={resident:.6} checked_ms={checked:.6} host_ms={host:.6}",
        bytes.len(),
        median(samples)
    );

    // profile separately because timestamp queries change pass boundaries
    let mut profiles = Vec::new();
    for i in 0..WARMUP + RUNS {
        let (_, profile) = graph.profile()?;
        if i >= WARMUP {
            profiles.push(profile);
        }
    }

    println!("dispatches={}", graph.dispatch_count());
    for (index, stage) in profiles[0].stages.iter().enumerate() {
        let times: Option<Vec<_>> = profiles
            .iter()
            .map(|p| p.stages[index].gpu_time().map(|t| t.as_secs_f64() * 1e6))
            .collect();

        if let Some(times) = times {
            println!(
                "{index:02} {} {} {:.3} us",
                stage.name,
                stage.dispatches.len(),
                median(times)
            );
            for (j, dispatch) in stage.dispatches.iter().enumerate() {
                let times = profiles
                    .iter()
                    .filter_map(|p| {
                        p.stages[index].dispatches[j]
                            .gpu_time
                            .map(|t| t.as_secs_f64() * 1e6)
                    })
                    .collect();

                println!("  {index:02}.{j} {} {:.3} us", dispatch.name, median(times));
            }
        } else {
            println!("{index:02} {} unavailable", stage.name);
        }
    }

    Ok(())
}
