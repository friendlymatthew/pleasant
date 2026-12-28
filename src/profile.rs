use crate::{
    Gpu,
    buffer::{create_buffer, map_read},
    execution::Commands,
    gpu::capture_errors,
};
use anyhow::{Context, Result};
use std::{
    fmt,
    time::{Duration, Instant},
};
use wgpu::BufferUsages;

/// Performance measurements for a single graph execution.
#[derive(Clone, Debug)]
pub struct Profile {
    /// Encoding, submission and waiting for completion.
    /// Excludes setup, pending uploads, timestamp resolution and output readback.
    pub wall_time: Duration,
    /// Stages in execution order, including copies with no compute dispatches.
    pub stages: Vec<StageProfile>,
}

/// Performance measurements for a single stage of a compute graph.
///
/// A stage includes the compiled operation and any expressions fused into it.
#[derive(Clone, Debug)]
pub struct StageProfile {
    /// The name of the compiled operation.
    pub name: &'static str,
    /// Compute dispatches in execution order, empty for copy-only stages.
    pub dispatches: Vec<DispatchProfile>,
}

/// Performance measurements for a single compute dispatch.
///
/// GPU timestamps are sampled at the compute pass boundaries.
#[derive(Clone, Debug)]
pub struct DispatchProfile {
    /// The name of the compute dispatch.
    pub name: &'static str,
    /// Unavailable for missing, unsupported or reversed timestamps.
    pub gpu_time: Option<Duration>,
}

fn total<'a>(mut dispatches: impl Iterator<Item = &'a DispatchProfile>) -> Option<Duration> {
    let first = dispatches.next()?.gpu_time?;

    dispatches.try_fold(first, |sum, d| sum.checked_add(d.gpu_time?))
}

impl Profile {
    /// Sum of timed compute passes, excluding copies and gaps between passes.
    /// Overlapping passes contribute their full duration to the sum.
    /// Returns `None` for no compute work or incomplete timestamp data.
    pub fn gpu_time(&self) -> Option<Duration> {
        total(self.stages.iter().flat_map(|stage| &stage.dispatches))
    }

    /// Returns the total number of compute dispatches across all stages.
    pub fn dispatch_count(&self) -> usize {
        self.stages.iter().map(|stage| stage.dispatches.len()).sum()
    }
}

impl StageProfile {
    /// Sum of the stage's compute pass times, if available.
    pub fn gpu_time(&self) -> Option<Duration> {
        total(self.dispatches.iter())
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let time = |value: Option<Duration>| match value {
            Some(t) => format!("{:.3} ms", t.as_secs_f64() * 1000.0),
            None => "n/a".to_owned(),
        };

        writeln!(f, "{:<24} {:>10} {:>14}", "stage", "dispatches", "gpu time")?;

        for stage in &self.stages {
            writeln!(
                f,
                "{:<24} {:>10} {:>14}",
                stage.name,
                stage.dispatches.len(),
                time(stage.gpu_time())
            )?;
        }

        writeln!(
            f,
            "{:<24} {:>10} {:>14}",
            "total",
            self.dispatch_count(),
            time(self.gpu_time())
        )?;
        write!(f, "wall time {}", time(Some(self.wall_time)))
    }
}

struct Timestamps {
    queries: Vec<wgpu::QuerySet>,
    resolved: wgpu::Buffer,
    staging: wgpu::Buffer,
}

impl Timestamps {
    fn new(device: &wgpu::Device, dispatches: usize) -> Result<Option<Self>> {
        if dispatches == 0 || !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Ok(None);
        }

        let mut remaining = u64::try_from(dispatches)?
            .checked_mul(2)
            .context("timestamp count overflow")?;
        let size = remaining
            .checked_mul(u64::from(wgpu::QUERY_SIZE))
            .context("timestamp size overflow")?;
        let mut queries = Vec::new();

        // full query sets occupy a multiple of the required resolve alignment
        while remaining > 0 {
            let count = remaining.min(u64::from(wgpu::QUERY_SET_MAX_QUERIES)) as u32;

            queries.push(capture_errors(device, || {
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("pleasant timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count,
                })
            })?);

            remaining -= u64::from(count);
        }

        let resolved = create_buffer(
            device,
            "pleasant resolved timestamps",
            size,
            BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
        )?;
        let staging = create_buffer(
            device,
            "pleasant timestamp readback",
            size,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        )?;

        Ok(Some(Self {
            queries,
            resolved,
            staging,
        }))
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, stages: &[(&str, Commands)]) {
        let mut pairs = self
            .queries
            .iter()
            .flat_map(|set| (0..set.count()).step_by(2).map(move |index| (set, index)));

        for (_, commands) in stages {
            let Commands::Compute(dispatches) = commands else {
                commands.encode(encoder);
                continue;
            };

            for dispatch in dispatches {
                let (query_set, index) = pairs.next().expect("one pair per dispatch");
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(dispatch.name()),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(index),
                        end_of_pass_write_index: Some(index + 1),
                    }),
                });

                dispatch.record(&mut pass);
            }
        }

        debug_assert!(pairs.next().is_none());
    }

    fn read(self, gpu: &Gpu, stages: &mut [StageProfile]) -> Result<()> {
        // resolve only after the last pass has completed writing its counters
        gpu.submit(|encoder| {
            let mut offset = 0;

            for set in &self.queries {
                encoder.resolve_query_set(set, 0..set.count(), &self.resolved, offset);
                offset += u64::from(set.count()) * u64::from(wgpu::QUERY_SIZE);
            }

            encoder.copy_buffer_to_buffer(
                &self.resolved,
                0,
                &self.staging,
                0,
                self.resolved.size(),
            );
        })?;

        map_read(gpu.device(), &self.staging)?;
        let bytes = self
            .staging
            .get_mapped_range(..)
            .context("could not access gpu timestamps")?;
        let period = gpu.queue().get_timestamp_period();
        let dispatches = stages.iter_mut().flat_map(|stage| &mut stage.dispatches);

        for (dispatch, pair) in dispatches.zip(bytes.as_chunks::<16>().0) {
            let [start, end] = bytemuck::pod_read_unaligned::<[u64; 2]>(pair);

            dispatch.gpu_time = elapsed(start, end, period);
        }

        Ok(())
    }
}

fn elapsed(start: u64, end: u64, period: f32) -> Option<Duration> {
    // an unwritten pair must not appear as a measured zero-duration pass
    if start == 0 && end == 0 {
        return None;
    }

    let ticks = end.checked_sub(start)?;
    let nanos = ticks as f64 * f64::from(period);

    Duration::try_from_secs_f64(nanos * 1e-9).ok()
}

pub(crate) fn run(
    gpu: &Gpu,
    stages: &[(&'static str, Commands)],
    dispatch_count: usize,
) -> Result<Profile> {
    let timestamps = Timestamps::new(gpu.device(), dispatch_count)?;
    let mut reports = Vec::with_capacity(stages.len());

    for &(name, ref commands) in stages {
        let dispatches = match commands {
            Commands::Compute(items) => items
                .iter()
                .map(|item| DispatchProfile {
                    name: item.name(),
                    gpu_time: None,
                })
                .collect(),
            Commands::CopyIdentity { .. } => Vec::new(),
        };

        reports.push(StageProfile { name, dispatches });
    }

    // drain pending uploads and earlier runs outside the measured interval
    gpu.wait()?;
    let start = Instant::now();

    if !stages.is_empty() {
        gpu.submit(|encoder| {
            if let Some(timestamps) = &timestamps {
                timestamps.encode(encoder, stages);
            } else {
                for (_, commands) in stages {
                    commands.encode(encoder);
                }
            }
        })?;

        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .context("waiting for profiled graph failed")?;
    }

    let wall_time = start.elapsed();

    if let Some(timestamps) = timestamps {
        timestamps.read(gpu, &mut reports)?;
    }

    Ok(Profile {
        wall_time,
        stages: reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Buffer, Compile,
        monoid::{ProductU32, SumU32},
    };

    #[test]
    fn timestamps_use_the_queue_period_and_preserve_small_deltas() {
        assert_eq!(
            elapsed(u64::MAX - 8, u64::MAX, 1.5),
            Some(Duration::from_nanos(12))
        );
        assert_eq!(elapsed(5, 5, 1.0), Some(Duration::ZERO));
        assert_eq!(elapsed(6, 5, 1.0), None);
        assert_eq!(elapsed(0, 0, 1.0), None);
    }

    #[test]
    fn profile_tracks_fusion_sharing_and_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32; 8193])?;
        let sums = input.iter().map(|x| x + 1).inclusive_prefix_scan(SumU32);
        let (a, b) = sums.map(|x| (x * 2, x.gt(10))).unzip();
        let graph = (a, b).compile()?;

        let ((values, flags), report) = graph.profile()?;

        assert_eq!(values.to_vec()?[8192], 32772);
        assert_eq!(
            &flags.to_vec()?[..6],
            &[false, false, false, false, false, true]
        );
        assert_eq!(report.dispatch_count(), graph.dispatch_count());
        assert_eq!(report.stages.len(), 2);
        assert_eq!(report.stages[0].name, "inclusive_prefix_scan");
        assert!(report.stages[0].dispatches.len() > 1);
        assert_eq!(report.stages[0].dispatches[0].name, "local prefix scan");
        assert_eq!(report.stages[1].name, "unzip");
        assert_eq!(report.stages[1].dispatches.len(), 1);

        assert!(report.to_string().contains("inclusive_prefix_scan"));

        if gpu
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            let total = report
                .stages
                .iter()
                .map(|stage| stage.gpu_time().unwrap())
                .sum::<Duration>();

            assert_eq!(report.gpu_time(), Some(total));
        } else {
            assert_eq!(report.gpu_time(), None);
        }

        input.copy_from_slice(&[2; 8193])?;
        graph.run()?;
        assert_eq!(values.to_vec()?[8192], 49158);

        input.copy_from_slice(&[0; 8193])?;
        let (_, replay) = graph.profile()?;

        assert_eq!(replay.dispatch_count(), report.dispatch_count());
        assert_eq!(values.to_vec()?[8192], 16386);

        Ok(())
    }

    #[test]
    fn no_timestamp_feature_still_runs_and_reports_wall_time() -> Result<()> {
        let adapter =
            pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default()))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
        let gpu = Gpu::from_wgpu(device, queue);

        let input = Buffer::from_slice(&gpu, &[1u32, 5, 2])?;
        let graph = input.iter().filter(|x| x.gt(1)).reduce(SumU32).compile()?;
        let (result, report) = graph.profile()?;

        assert_eq!(result.to_vec()?, [7]);
        assert_eq!(report.dispatch_count(), graph.dispatch_count());
        assert_eq!(report.gpu_time(), None);
        assert!(report.stages.iter().all(|stage| stage.gpu_time().is_none()));
        assert!(report.to_string().contains("wall time"));
        assert!(report.to_string().contains("n/a"));

        Ok(())
    }

    #[test]
    fn empty_and_copy_only_graphs_need_no_queries() -> Result<()> {
        let gpu = Gpu::new()?;
        let empty = Buffer::<u32>::zeros(&gpu, 0)?;
        let (result, report) = empty.iter().map(|x| x * 2).compile()?.profile()?;

        assert!(result.is_empty());
        assert!(report.stages.is_empty());
        assert_eq!(report.gpu_time(), None);

        let graph = empty.iter().reduce(ProductU32).compile()?;
        let (identity, report) = graph.profile()?;

        assert_eq!(identity.to_vec()?, [1]);
        assert_eq!(report.stages.len(), 1);
        assert_eq!(report.dispatch_count(), 0);
        assert_eq!(report.gpu_time(), None);

        Ok(())
    }
}
