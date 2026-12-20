//! Simulator scale bench.
//!
//! Run with: `cargo bench -p qcc-sim --bench sim_scale`

use qcc_core::random::{RandomCircuitConfig, random_circuit, rng};
use qcc_sim::{run_stabilizer, run_statevector};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    for &(nq, gates) in &[(12u32, 2_000usize), (16, 2_000)] {
        let circ = random_circuit(1, &RandomCircuitConfig::general(nq, gates));
        let t0 = Instant::now();
        let sim = run_statevector(&circ, &mut rng(1)).unwrap();
        let dt = t0.elapsed();
        println!(
            "statevector  nq={nq:>3}  gates={gates:>6}  time={:>8.3}s  norm_err={:.2e}",
            dt.as_secs_f64(),
            (sim.state.norm_sqr() - 1.0).abs()
        );
        black_box(sim);
    }

    for &(nq, gates) in &[(64u32, 20_000usize), (256, 20_000)] {
        let circ = random_circuit(2, &RandomCircuitConfig::clifford(nq, gates));
        let t0 = Instant::now();
        let sim = run_stabilizer(&circ, &mut rng(2)).unwrap();
        let dt = t0.elapsed();
        println!(
            "stabilizer   nq={nq:>3}  gates={gates:>6}  time={:>8.3}s  rows={}",
            dt.as_secs_f64(),
            sim.state.num_rows()
        );
        black_box(sim);
    }
}
