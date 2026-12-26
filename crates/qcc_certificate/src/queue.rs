//! Deterministic FIFO decode queue for latency-tail and backlog experiments.
//!
//! Syndrome rounds arrive every `arrival_interval` cycles. Each round (job)
//! has a service time — a decoder latency, for example the `latency_cycles`
//! written into a certificate — and is assigned to the earliest-free of
//! `servers` parallel decoders in arrival order. The report gives wait and
//! latency percentiles, maximum backlog (jobs arrived but not yet finished),
//! deadline misses, and whether the arrival rate is below the aggregate
//! service capacity.

/// Queue configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueConfig {
    /// Cycles between consecutive syndrome rounds (> 0).
    pub arrival_interval: u32,
    /// Number of parallel decoders (> 0).
    pub servers: usize,
    /// Maximum allowed latency (arrival to completion) in cycles; 0 disables
    /// the deadline check.
    pub deadline_cycles: u32,
}

impl QueueConfig {
    /// Build a queue configuration.
    pub fn new(arrival_interval: u32, servers: usize, deadline_cycles: u32) -> Self {
        assert!(arrival_interval > 0, "arrival interval must be positive");
        assert!(servers > 0, "at least one decoder server is required");
        Self {
            arrival_interval,
            servers,
            deadline_cycles,
        }
    }
}

/// Result of simulating a decode queue over a sequence of jobs.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueReport {
    /// Number of jobs simulated.
    pub jobs: usize,
    /// Arrival interval used (cycles).
    pub arrival_interval: u32,
    /// Number of decoder servers.
    pub servers: usize,
    /// Whether mean service time is below the aggregate capacity per arrival
    /// interval (`mean_service < servers * arrival_interval`).
    pub stable: bool,
    /// Completion time of the last job (cycles).
    pub makespan: u64,
    /// Maximum number of jobs arrived but unfinished at any time.
    pub max_backlog: usize,
    /// Mean service time (cycles).
    pub mean_service: f64,
    /// Mean wait before service starts (cycles).
    pub mean_wait: f64,
    /// Maximum wait before service starts (cycles).
    pub max_wait: u32,
    /// 99th percentile wait (cycles).
    pub p99_wait: u32,
    /// Mean latency from arrival to completion (cycles).
    pub mean_latency: f64,
    /// 99th percentile latency from arrival to completion (cycles).
    pub p99_latency: u32,
    /// Jobs whose arrival-to-completion latency exceeds `deadline_cycles`
    /// (0 when the deadline is disabled).
    pub missed_deadlines: usize,
}

fn p99(values: &[u32]) -> u32 {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let rank = ((sorted.len() as f64) * 0.99).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Per-job outcome of the decode queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobOutcome {
    /// Arrival cycle.
    pub arrival: u64,
    /// Wait before service starts (cycles).
    pub wait: u32,
    /// Arrival-to-completion latency (cycles).
    pub latency: u32,
    /// Whether the job's latency exceeds the configured deadline (always
    /// `false` when the deadline is disabled).
    pub missed_deadline: bool,
}

/// Simulate `service_cycles.len()` jobs arriving every `arrival_interval`
/// cycles on `servers` parallel decoders.
pub fn simulate_queue(service_cycles: &[u32], cfg: QueueConfig) -> QueueReport {
    simulate_queue_jobs(service_cycles, cfg).1
}

/// Like [`simulate_queue`], but also returns the per-job outcomes (arrival,
/// wait, latency, deadline miss) in job order.
pub fn simulate_queue_jobs(
    service_cycles: &[u32],
    cfg: QueueConfig,
) -> (Vec<JobOutcome>, QueueReport) {
    assert!(
        cfg.arrival_interval > 0,
        "arrival interval must be positive"
    );
    assert!(cfg.servers > 0, "at least one decoder server is required");
    let n = service_cycles.len();
    if n == 0 {
        return (
            Vec::new(),
            QueueReport {
                jobs: 0,
                arrival_interval: cfg.arrival_interval,
                servers: cfg.servers,
                stable: true,
                makespan: 0,
                max_backlog: 0,
                mean_service: 0.0,
                mean_wait: 0.0,
                max_wait: 0,
                p99_wait: 0,
                mean_latency: 0.0,
                p99_latency: 0,
                missed_deadlines: 0,
            },
        );
    }

    let interval = u64::from(cfg.arrival_interval);
    let mut free = vec![0u64; cfg.servers];
    let mut waits: Vec<u32> = Vec::with_capacity(n);
    let mut latencies: Vec<u32> = Vec::with_capacity(n);
    let mut outcomes: Vec<JobOutcome> = Vec::with_capacity(n);
    let mut events: Vec<(u64, i32)> = Vec::with_capacity(2 * n);
    let mut makespan = 0u64;
    let mut service_sum = 0u64;

    for (i, &service) in service_cycles.iter().enumerate() {
        let arrival = i as u64 * interval;
        service_sum += u64::from(service);
        // Earliest-free server; lowest index on ties.
        let mut server = 0usize;
        for (j, &f) in free.iter().enumerate().skip(1) {
            if f < free[server] {
                server = j;
            }
        }
        let start = free[server].max(arrival);
        let finish = start + u64::from(service);
        free[server] = finish;
        makespan = makespan.max(finish);
        let wait = (start - arrival) as u32;
        let latency = (finish - arrival) as u32;
        waits.push(wait);
        latencies.push(latency);
        outcomes.push(JobOutcome {
            arrival,
            wait,
            latency,
            missed_deadline: cfg.deadline_cycles != 0 && latency > cfg.deadline_cycles,
        });
        events.push((finish, -1));
        events.push((arrival, 1));
    }

    // Backlog sweep: finish (-1) events sort before arrival (+1) events at
    // the same cycle, matching half-open service intervals.
    events.sort_unstable();
    let mut current = 0i32;
    let mut max_backlog = 0usize;
    for &(_, delta) in &events {
        current += delta;
        if current > max_backlog as i32 {
            max_backlog = current as usize;
        }
    }

    let mean_service = service_sum as f64 / n as f64;
    let mean_wait = waits.iter().map(|&w| f64::from(w)).sum::<f64>() / n as f64;
    let mean_latency = latencies.iter().map(|&l| f64::from(l)).sum::<f64>() / n as f64;
    let max_wait = waits.iter().copied().max().unwrap_or(0);
    let missed_deadlines = outcomes.iter().filter(|o| o.missed_deadline).count();
    let stable = mean_service < (cfg.servers as f64) * (cfg.arrival_interval as f64);

    let report = QueueReport {
        jobs: n,
        arrival_interval: cfg.arrival_interval,
        servers: cfg.servers,
        stable,
        makespan,
        max_backlog,
        mean_service,
        mean_wait,
        max_wait,
        p99_wait: p99(&waits),
        mean_latency,
        p99_latency: p99(&latencies),
        missed_deadlines,
    };
    (outcomes, report)
}
