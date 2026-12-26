//! Latency-tail and backlog experiments on the deterministic decode queue.
//!
//! Service times follow the modelled controller costs from the repeated-round
//! experiments: 8 cycles for a clean decode, 10 for a one-bit syndrome, 76
//! for an escalated weight-2 round (10 + 64).

use qcc_certificate::{Certificate, QueueConfig, simulate_queue};

#[test]
fn clean_rounds_do_not_backlog() {
    let services = vec![8u32; 20];
    let report = simulate_queue(&services, QueueConfig::new(10, 1, 20));
    assert_eq!(report.jobs, 20);
    assert!(report.stable);
    assert_eq!(
        report.max_backlog, 1,
        "only the job in service is outstanding"
    );
    assert_eq!(report.mean_wait, 0.0);
    assert_eq!(report.p99_wait, 0);
    assert_eq!(report.max_wait, 0);
    assert_eq!(report.missed_deadlines, 0);
    assert_eq!(report.makespan, 19 * 10 + 8);
}

#[test]
fn one_escalation_creates_a_long_draining_backlog() {
    // 40 clean rounds with a single 76-cycle escalation at round 5.
    let mut services = vec![8u32; 40];
    services[5] = 76;
    let report = simulate_queue(&services, QueueConfig::new(10, 1, 20));
    println!("one escalation, one server: {report:?}");
    assert!(report.stable, "mean service 9.7 < 10 cycles");
    assert!(
        report.max_backlog >= 7,
        "a 66-cycle overrun at 2 cycles of slack per round queues about 7-8 rounds: {}",
        report.max_backlog
    );
    assert!(report.missed_deadlines > 20);
    assert_eq!(
        report.max_wait, 66,
        "the extra latency persists until the queue drains"
    );
    assert!(report.p99_latency > 20);
    assert!(report.mean_wait > 20.0);

    // A second decoder absorbs the burst without a growing backlog.
    let parallel = simulate_queue(&services, QueueConfig::new(10, 2, 20));
    println!("one escalation, two servers: {parallel:?}");
    assert!(parallel.max_backlog <= 2);
    assert!(
        parallel.missed_deadlines <= 2,
        "only the escalated job and at most one neighbour are late"
    );
    assert!(parallel.mean_wait < report.mean_wait);
}

#[test]
fn overload_is_unstable_and_backlog_grows() {
    let services = vec![15u32; 40];
    let report = simulate_queue(&services, QueueConfig::new(10, 1, 10));
    assert!(
        !report.stable,
        "mean service 15 exceeds 10-cycle arrival interval"
    );
    assert!(
        report.max_backlog >= 10,
        "backlog grows without bound: {}",
        report.max_backlog
    );
    assert_eq!(report.missed_deadlines, 40);
    assert!(report.p99_latency > 100);
}

#[test]
fn two_servers_restore_capacity() {
    let services = vec![15u32; 40];
    let one = simulate_queue(&services, QueueConfig::new(10, 1, 0));
    let two = simulate_queue(&services, QueueConfig::new(10, 2, 0));
    assert!(!one.stable);
    assert!(
        two.stable,
        "two servers give 20 cycles of capacity per 10-cycle arrival"
    );
    assert!(two.max_backlog <= 2);
    assert!(two.mean_wait < one.mean_wait);
    assert!(two.makespan < one.makespan);
}

#[test]
fn empty_sequence_and_deadline_disabled() {
    let empty = simulate_queue(&[], QueueConfig::new(10, 1, 20));
    assert_eq!(empty.jobs, 0);
    assert_eq!(empty.makespan, 0);
    assert_eq!(empty.max_backlog, 0);
    assert_eq!(empty.missed_deadlines, 0);
    assert!(empty.stable);

    let services = vec![8u32, 8, 8];
    let no_deadline = simulate_queue(&services, QueueConfig::new(10, 1, 0));
    assert_eq!(no_deadline.missed_deadlines, 0);
}

#[test]
fn certificate_latency_cycles_feed_the_queue() {
    // Latency recorded in a certificate record is the service time the queue
    // consumes.
    let mut cert = Certificate::new();
    cert.primal_cost = 0;
    cert.dual_bound = 0;
    cert.latency_cycles = 8;
    cert.validate(20).unwrap();
    let mut slow = cert;
    slow.latency_cycles = 76;
    let services: Vec<u32> = [cert, cert, cert, slow, cert, cert, cert, cert, cert, cert]
        .iter()
        .map(|c| u32::from(c.latency_cycles))
        .collect();
    let report = simulate_queue(&services, QueueConfig::new(10, 1, 20));
    assert_eq!(report.mean_service, (9.0 * 8.0 + 76.0) / 10.0);
    assert!(report.missed_deadlines >= 2);
    assert!(report.max_backlog >= 5);
}
