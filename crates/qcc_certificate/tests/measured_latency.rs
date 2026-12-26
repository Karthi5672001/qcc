//! Measured decoder service times feeding the deterministic decode queue.
//!
//! The bench `benches/decode_queue.rs` reports release-mode timings. This
//! test exercises the same path in CI: real wall-clock service times of the
//! plain and certified spacetime decoders are measured on fixed detector
//! slices, converted to modelled cycles at an assumed 1 GHz reference clock
//! (1 ns = 1 cycle), and fed into `simulate_queue`. Assertions are structural
//! (queue accounting identities), not timing thresholds, so the test is not
//! flaky under load.

use qcc_certificate::{QueueConfig, SpacetimeCertifiedDecoder, simulate_queue};
use qcc_decode::{ErrorType, SpacetimeDecoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};
use std::hint::black_box;
use std::time::Instant;

fn mean(values: &[u32]) -> f64 {
    values.iter().map(|&c| f64::from(c)).sum::<f64>() / values.len() as f64
}

#[test]
fn measured_spacetime_decode_times_feed_the_queue() {
    let code = StabilizerCode::repetition(5).unwrap();
    let rounds = 4usize;
    let m = code.stabilizers().len();
    // Two defects: X on q0 at slice 1 and X on q4 at slice 3.
    let mut slices = vec![vec![false; m]; rounds + 1];
    for (slice, q) in [(1usize, 0usize), (3, 4)] {
        let mut err = PauliString::identity(code.n());
        err.set_label(q, 'X').unwrap();
        slices[slice] = syndrome_of(&code, &err);
    }

    let plain = SpacetimeDecoder::new(&code, ErrorType::X, rounds).unwrap();
    let certified =
        SpacetimeCertifiedDecoder::new(&code, ErrorType::X, rounds, &[1; 5], 1, 1).unwrap();

    // Warm up allocator and branch predictors.
    for _ in 0..10 {
        black_box(plain.decode_detectors(&slices).unwrap());
        black_box(certified.decode_certified(&slices, 250).unwrap());
    }

    const BATCHES: usize = 20;
    const ITERS: usize = 10;
    let mut plain_samples = Vec::with_capacity(BATCHES);
    let mut cert_samples = Vec::with_capacity(BATCHES);
    for _ in 0..BATCHES {
        let t0 = Instant::now();
        for _ in 0..ITERS {
            black_box(plain.decode_detectors(&slices).unwrap());
        }
        let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
        plain_samples.push((ns.round() as u32).max(1));

        let t0 = Instant::now();
        for _ in 0..ITERS {
            black_box(certified.decode_certified(&slices, 250).unwrap());
        }
        let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
        cert_samples.push((ns.round() as u32).max(1));
    }
    assert!(plain_samples.iter().all(|&c| c >= 1));
    assert!(cert_samples.iter().all(|&c| c >= 1));

    // 1 GHz reference clock: 1 ns = 1 cycle. Arrival every 5 us, deadline 10 us.
    let arrival = 5_000u32;
    let deadline = 10_000u32;
    let plain_report = simulate_queue(&plain_samples, QueueConfig::new(arrival, 1, deadline));
    let cert_report = simulate_queue(&cert_samples, QueueConfig::new(arrival, 1, deadline));
    println!(
        "measured plain mean={:.1} cyc p99_latency={} cyc missed={} stable={}",
        plain_report.mean_service,
        plain_report.p99_latency,
        plain_report.missed_deadlines,
        plain_report.stable
    );
    println!(
        "measured certified mean={:.1} cyc p99_latency={} cyc missed={} stable={}",
        cert_report.mean_service,
        cert_report.p99_latency,
        cert_report.missed_deadlines,
        cert_report.stable
    );

    for (report, samples) in [
        (&plain_report, &plain_samples),
        (&cert_report, &cert_samples),
    ] {
        assert_eq!(report.jobs, BATCHES);
        assert_eq!(report.servers, 1);
        assert_eq!(report.arrival_interval, arrival);
        assert!(
            (report.mean_service - mean(samples)).abs() < 1e-9,
            "queue mean service must equal the measured mean"
        );
        assert!(
            (report.mean_latency - (report.mean_wait + report.mean_service)).abs() < 1e-9,
            "latency = wait + service"
        );
        assert_eq!(
            report.stable,
            report.mean_service < f64::from(arrival),
            "stability follows from measured mean service vs arrival interval"
        );
        assert!(report.makespan >= BATCHES as u64);
    }
}
