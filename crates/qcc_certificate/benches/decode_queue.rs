//! Decoder service-time and decode-queue bench.
//!
//! Measures real wall-clock service times of the spacetime decoders on fixed
//! detector slices, converts nanoseconds to service cycles at an assumed
//! 1 GHz reference clock, and feeds the measured service times into the
//! deterministic FIFO queue. The cycle numbers are therefore *modelled cycles
//! from a measured wall-clock service time on the benchmark host*, not
//! hardware cycle counts.
//!
//! Run with: `cargo bench -p qcc-certificate --bench decode_queue`

use qcc_certificate::{QueueConfig, SpacetimeCertifiedDecoder, simulate_queue};
use qcc_decode::{ErrorType, SpacetimeDecoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};
use std::hint::black_box;
use std::time::Instant;

const NOMINAL_GHZ: f64 = 1.0;
const ARRIVAL_CYCLES: u32 = 1_000;

fn toric4() -> StabilizerCode {
    let cycle = vec![vec![0usize, 1], vec![1, 2], vec![2, 3], vec![3, 0]];
    StabilizerCode::hypergraph_product("toric", &cycle, 4, &cycle, 4).unwrap()
}

/// Detector slices for X errors at `(slice, qubit)` on a repetition-like code
/// whose Z checks index the first stabilizers.
fn slices_from_errors(
    code: &StabilizerCode,
    rounds: usize,
    errors: &[(usize, usize)],
) -> Vec<Vec<bool>> {
    let m = code.stabilizers().len();
    let mut slices = vec![vec![false; m]; rounds + 1];
    for (r, slice) in slices.iter_mut().enumerate() {
        let qubits: Vec<usize> = errors
            .iter()
            .filter(|&&(slice, _)| slice == r)
            .map(|&(_, q)| q)
            .collect();
        if qubits.is_empty() {
            continue;
        }
        let mut err = PauliString::identity(code.n());
        for q in qubits {
            err.set_label(q, 'X').unwrap();
        }
        *slice = syndrome_of(code, &err);
    }
    slices
}

/// Per-batch mean wall-clock service times in nanoseconds.
fn sample_service_ns<F: FnMut()>(
    iterations_per_batch: usize,
    batches: usize,
    mut f: F,
) -> Vec<f64> {
    for _ in 0..iterations_per_batch.min(50) {
        f();
    }
    let mut samples = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = Instant::now();
        for _ in 0..iterations_per_batch {
            f();
        }
        let dt = t0.elapsed();
        samples.push(dt.as_nanos() as f64 / iterations_per_batch as f64);
    }
    samples
}

fn ns_to_cycles(ns: &[f64]) -> Vec<u32> {
    ns.iter()
        .map(|&x| ((x * NOMINAL_GHZ).round() as u32).max(1))
        .collect()
}

fn summarize(label: &str, ns: &[f64], jobs: usize) {
    let mut sorted = ns.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let best = sorted[0];
    let median = sorted[sorted.len() / 2];
    let p99 = sorted[((sorted.len() as f64 * 0.99).ceil() as usize).clamp(1, sorted.len()) - 1];
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    println!(
        "{label:<52} best={best:>9.1} ns  median={median:>9.1} ns  p99={p99:>9.1} ns  mean={mean:>9.1} ns"
    );
    if jobs == 0 {
        return;
    }
    // Feed the measured service times (one batch mean = one decode job) into
    // the deterministic queue at a 1 GHz reference clock.
    let cycles = ns_to_cycles(ns);
    let mean_cycles = cycles.iter().map(|&c| f64::from(c)).sum::<f64>() / cycles.len() as f64;
    let deadline = (mean_cycles * 2.0).ceil() as u32;
    let report = simulate_queue(&cycles, QueueConfig::new(ARRIVAL_CYCLES, 1, deadline));
    println!(
        "  queue jobs={} arrival={} cycles  service_mean={:.1} cyc  stable={}  backlog={}  p99_latency={} cyc  deadline={} cyc  missed={}",
        report.jobs,
        report.arrival_interval,
        report.mean_service,
        report.stable,
        report.max_backlog,
        report.p99_latency,
        deadline,
        report.missed_deadlines
    );
}

fn main() {
    // Repetition(5), 4 rounds, 2 defects: X q0 at slice 1 and X q4 at
    // slice 3.
    let rep = StabilizerCode::repetition(5).unwrap();
    let rep_slices_2 = slices_from_errors(&rep, 4, &[(1, 0), (3, 4)]);
    // Three weight-1 errors on adjacent qubits in slices 0, 1, 2 give two
    // defects per error: six defects in total.
    let rep_slices_6 = slices_from_errors(&rep, 4, &[(0, 1), (1, 2), (2, 3)]);
    let plain = SpacetimeDecoder::new(&rep, ErrorType::X, 4).unwrap();
    let certified = SpacetimeCertifiedDecoder::new(&rep, ErrorType::X, 4, &[1; 5], 1, 1).unwrap();

    let plain_ns = sample_service_ns(2000, 30, || {
        black_box(plain.decode_detectors(&rep_slices_2).unwrap());
    });
    summarize("repetition(5) r=4 plain 2 defects", &plain_ns, 30);

    let cert2_ns = sample_service_ns(1000, 30, || {
        black_box(certified.decode_certified(&rep_slices_2, 250).unwrap());
    });
    summarize("repetition(5) r=4 certified 2 defects", &cert2_ns, 30);

    let cert6_ns = sample_service_ns(200, 30, || {
        black_box(certified.decode_certified(&rep_slices_6, 250).unwrap());
    });
    summarize("repetition(5) r=4 certified 6 defects", &cert6_ns, 30);

    // Toric(4x4), 1 round, the degenerate 4-error syndrome whose class 1
    // has five minimum-weight matchings and class 0 only one.
    let toric = toric4();
    let toric_decoder =
        SpacetimeCertifiedDecoder::new(&toric, ErrorType::X, 1, &[1; 32], 1, 1).unwrap();
    let toric_slices = slices_from_errors(&toric, 1, &[(0, 0), (0, 1), (0, 4), (0, 12)]);
    let toric_ns = sample_service_ns(100, 30, || {
        black_box(toric_decoder.decode_certified(&toric_slices, 250).unwrap());
    });
    summarize("toric(4x4) r=1 certified 4 defects (tie)", &toric_ns, 30);
}
