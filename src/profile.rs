use crate::{
    Gpu,
    buffer::{create_buffer, map_read},
    execution::Commands,
    gpu::capture_errors,
    graph::Stage,
};
use anyhow::{Context, Result};
use std::{
    fmt,
    ops::Range,
    panic::Location,
    time::{Duration, Instant},
};
use wgpu::BufferUsages;

/// Performance measurements for a single graph execution.
///
/// Display with `{profile}` for a stage summary or `{profile:#}` to include
/// source locations and individual dispatches. Each percentage is a share
/// of [`Profile::gpu_time`].
#[derive(Debug, Clone)]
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
#[derive(Debug, Clone)]
pub struct StageProfile {
    /// The name of the compiled operation.
    pub name: &'static str,
    /// Call site of the operation that produced this stage, when available.
    /// Fused expressions share the final operation's location.
    /// Use `#[track_caller]` on helper functions to report their caller instead.
    pub location: Option<&'static Location<'static>>,
    /// Compute dispatches in execution order, empty for copy-only stages.
    pub dispatches: Vec<DispatchProfile>,
}

/// Performance measurements for a single compute dispatch.
///
/// GPU timestamps are sampled at the compute pass boundaries.
#[derive(Debug, Clone)]
pub struct DispatchProfile {
    /// The name of the compute dispatch.
    pub name: &'static str,
    /// Start and end relative to the earliest valid GPU pass in this profile.
    /// Unavailable for missing, unsupported or reversed timestamps.
    pub timestamps: Option<Range<Duration>>,
}

impl DispatchProfile {
    /// Time spent executing this compute pass.
    pub fn gpu_time(&self) -> Option<Duration> {
        let range = self.timestamps.as_ref()?;
        range.end.checked_sub(range.start)
    }
}

fn total<'a>(mut dispatches: impl Iterator<Item = &'a DispatchProfile>) -> Option<Duration> {
    let first = dispatches.next()?.gpu_time()?;

    dispatches.try_fold(first, |sum, d| sum.checked_add(d.gpu_time()?))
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
        let total = self.gpu_time();
        let time = |value: Option<Duration>| match value {
            Some(t) => format!("{:.3} ms", t.as_secs_f64() * 1000.0),
            None => "n/a".to_owned(),
        };

        let percent = |value: Option<Duration>| match (value, total) {
            (Some(t), Some(total)) if !total.is_zero() => {
                format!("{:.1}%", t.as_secs_f64() / total.as_secs_f64() * 100.0)
            }
            _ => "n/a".to_owned(),
        };

        let heading = if f.alternate() { "  location" } else { "" };
        writeln!(
            f,
            "{:<32} {:>10} {:>13} {:>10}{heading}",
            "stage", "dispatches", "gpu time", "% total"
        )?;

        for stage in &self.stages {
            let gpu_time = stage.gpu_time();
            write!(
                f,
                "{:<32} {:>10} {:>13} {:>10}",
                stage.name,
                stage.dispatches.len(),
                time(gpu_time),
                percent(gpu_time)
            )?;

            if f.alternate()
                && let Some(location) = stage.location
            {
                write!(f, "  {location}")?;
            }
            writeln!(f)?;

            if f.alternate() {
                for dispatch in &stage.dispatches {
                    let gpu_time = dispatch.gpu_time();
                    writeln!(
                        f,
                        "  {:<30} {:>10} {:>13} {:>10}",
                        dispatch.name,
                        "",
                        time(gpu_time),
                        percent(gpu_time)
                    )?;
                }
            }
        }

        writeln!(
            f,
            "{:<32} {:>10} {:>13} {:>10}",
            "total",
            self.dispatch_count(),
            time(total),
            percent(total)
        )?;
        write!(f, "\nwall time {}", time(Some(self.wall_time)))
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

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, stages: &[Stage]) {
        let mut pairs = self
            .queries
            .iter()
            .flat_map(|set| (0..set.count()).step_by(2).map(move |index| (set, index)));

        for stage in stages {
            let commands = &stage.commands;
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

        let pairs = bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|pair| bytemuck::pod_read_unaligned::<[u64; 2]>(pair));
        for (dispatch, range) in dispatches.zip(relative_timestamps(pairs, period)) {
            dispatch.timestamps = range;
        }

        Ok(())
    }
}

fn relative_timestamps(
    pairs: impl Iterator<Item = [u64; 2]> + Clone,
    period: f32,
) -> impl Iterator<Item = Option<Range<Duration>>> {
    // Ignore unwritten and reversed pairs when finding the earliest pass.
    let valid = pairs.map(|[start, end]| (end != 0 && start <= end).then_some(start..end));
    let origin = valid.clone().flatten().map(|range| range.start).min();

    valid.map(move |range| {
        let range = range?;
        let origin = origin?;
        let relative = |tick: u64| {
            let nanos = (tick - origin) as f64 * f64::from(period);
            Duration::try_from_secs_f64(nanos * 1e-9).ok()
        };
        Some(relative(range.start)?..relative(range.end)?)
    })
}

pub(crate) fn run(gpu: &Gpu, stages: &[Stage], dispatch_count: usize) -> Result<Profile> {
    let timestamps = Timestamps::new(gpu.device(), dispatch_count)?;
    let mut reports = Vec::with_capacity(stages.len());

    for stage in stages {
        let dispatches = match &stage.commands {
            Commands::Compute(items) => items
                .iter()
                .map(|item| DispatchProfile {
                    name: item.name(),
                    timestamps: None,
                })
                .collect(),
            Commands::CopyIdentity { .. } => Vec::new(),
        };

        reports.push(StageProfile {
            name: stage.name,
            location: stage.location,
            dispatches,
        });
    }

    // drain pending uploads and earlier runs outside the measured interval
    gpu.wait()?;
    let start = Instant::now();

    if !stages.is_empty() {
        gpu.submit(|encoder| {
            if let Some(timestamps) = &timestamps {
                timestamps.encode(encoder, stages);
            } else {
                for stage in stages {
                    stage.commands.encode(encoder);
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
    fn detailed_report_shows_each_dispatch_share_of_total_gpu_time() {
        let dispatch = |name, start, end| DispatchProfile {
            name,
            timestamps: Some(Duration::from_millis(start)..Duration::from_millis(end)),
        };
        let profile = Profile {
            wall_time: Duration::from_millis(6),
            stages: vec![
                StageProfile {
                    name: "filter",
                    location: None,
                    dispatches: vec![
                        dispatch("prefix scan of block totals", 0, 1),
                        dispatch("indices", 1, 3),
                    ],
                },
                StageProfile {
                    name: "reduce",
                    location: None,
                    dispatches: vec![dispatch("initial reduction", 4, 5)],
                },
            ],
        };

        let summary = profile.to_string();
        assert!(
            summary
                .contains("filter                                    2      3.000 ms      75.0%")
        );
        assert!(!summary.contains("indices"));
        insta::assert_snapshot!(format!("{profile:#}"), @"
        stage                            dispatches      gpu time    % total  location
        filter                                    2      3.000 ms      75.0%
          prefix scan of block totals                    1.000 ms      25.0%
          indices                                        2.000 ms      50.0%
        reduce                                    1      1.000 ms      25.0%
          initial reduction                              1.000 ms      25.0%
        total                                     3      4.000 ms     100.0%

        wall time 6.000 ms
        ");
    }

    #[test]
    fn percentages_require_a_nonzero_complete_total() {
        for timestamps in [None, Some(Duration::ZERO..Duration::ZERO)] {
            let profile = Profile {
                wall_time: Duration::ZERO,
                stages: vec![StageProfile {
                    name: "map",
                    location: None,
                    dispatches: vec![DispatchProfile {
                        name: "map",
                        timestamps,
                    }],
                }],
            };
            let report = format!("{profile:#}");
            assert_eq!(
                report.lines().filter(|line| line.ends_with("n/a")).count(),
                3
            );
        }
    }

    #[test]
    fn timestamps_use_the_queue_period_and_preserve_small_deltas() {
        let base = u64::MAX - 8;
        let pairs = [[base + 2, base + 8], [base, base + 4], [base + 8, base + 8]];
        let mut ranges = relative_timestamps(pairs.into_iter(), 1.5);
        let ns = Duration::from_nanos;

        // Overlapping passes can start out of submission order.
        assert_eq!(ranges.next().unwrap(), Some(ns(3)..ns(12)));
        assert_eq!(ranges.next().unwrap(), Some(ns(0)..ns(6)));
        assert_eq!(ranges.next().unwrap(), Some(ns(12)..ns(12)));
    }

    #[test]
    fn invalid_timestamps_preserve_dispatch_positions() {
        let pairs = [[0, 0], [6, 5], [10, 15]];
        let mut ranges = relative_timestamps(pairs.into_iter(), 1.0);
        assert_eq!(ranges.next(), Some(None));
        assert_eq!(ranges.next(), Some(None));
        assert_eq!(
            ranges.next().unwrap(),
            Some(Duration::ZERO..Duration::from_nanos(5))
        );
    }

    #[test]
    fn detailed_locations_follow_shared_and_fused_stages() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let mapped = input.iter().map(|x| x + 1);
        let first_line = line!() + 1;
        let first = mapped.exclusive_prefix_scan(SumU32);
        let second_line = line!() + 1;
        let second = first.exclusive_prefix_scan(SumU32);
        let map_line = line!() + 1;
        let values = second.map(|x| x + 1).map(|x| x * 2);
        let gather_line = line!() + 1;
        let gathered = input.iter().gather(&values, 0);
        let graph = (gathered, values, first).compile()?;
        let (_, report) = graph.profile()?;

        let locations = report
            .stages
            .iter()
            .map(|stage| {
                let location = stage.location.unwrap();
                assert_eq!(location.file(), file!());
                location.line()
            })
            .collect::<Vec<_>>();
        assert_eq!(locations, [first_line, second_line, map_line, gather_line]);
        assert!(!report.to_string().contains(file!()));
        let detailed = format!("{report:#}");
        for stage in &report.stages {
            assert!(detailed.contains(&stage.location.unwrap().to_string()));
        }
        Ok(())
    }

    #[test]
    fn filter_and_reduction_keep_their_call_sites() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32, 2, 3])?;
        let filter_line = line!() + 1;
        let filtered = input.iter().filter(|x| x.gt(1));
        let reduce_line = line!() + 1;
        let graph = filtered.reduce(SumU32).compile()?;
        let (_, report) = graph.profile()?;

        assert!(report.stages.iter().any(|stage| stage.name == "filter"));
        assert!(report.stages.iter().any(|stage| stage.name == "reduce"));
        for stage in &report.stages {
            let expected = if stage.name == "reduce" {
                reduce_line
            } else {
                filter_line
            };
            let location = stage.location.unwrap();
            assert_eq!((location.file(), location.line()), (file!(), expected));
        }
        Ok(())
    }

    #[test]
    fn profile_tracks_fusion_sharing_and_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::from_slice(&gpu, &[1u32; 8193])?;
        let sums = input.iter().map(|x| x + 1).inclusive_prefix_scan(SumU32);
        let unzip_line = line!() + 1;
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
        assert_eq!(report.stages[1].location.unwrap().line(), unzip_line);
        assert_eq!(report.stages[1].dispatches.len(), 1);

        assert!(report.to_string().contains("inclusive_prefix_scan"));

        if gpu
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            let earliest = report
                .stages
                .iter()
                .flat_map(|stage| &stage.dispatches)
                .map(|dispatch| dispatch.timestamps.as_ref().unwrap().start)
                .min();
            assert_eq!(earliest, Some(Duration::ZERO));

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
        assert!(
            report
                .stages
                .iter()
                .flat_map(|stage| &stage.dispatches)
                .all(|dispatch| dispatch.timestamps.is_none())
        );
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
