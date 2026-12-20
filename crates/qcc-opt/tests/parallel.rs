//! Determinism of parallel planning: output must be byte-identical regardless
//! of the rayon thread count.
#![cfg(feature = "parallel")]

use qcc_core::random::{RandomCircuitConfig, random_circuit};
use qcc_opt::{peephole, peephole_with_rounds};

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build rayon pool")
}

#[test]
fn parallel_planning_matches_serial_planning() {
    let serial = pool(1);
    let parallel = pool(4);
    for seed in 0..6u64 {
        let base = random_circuit(seed, &RandomCircuitConfig::general(4, 500));

        let mut a = base.clone();
        let mut b = base.clone();
        let stats_a = serial.install(|| peephole(&mut a));
        let stats_b = parallel.install(|| peephole(&mut b));
        assert_eq!(a, b, "seed {seed}: circuits differ between 1 and 4 threads");
        assert_eq!(stats_a, stats_b, "seed {seed}: pass stats differ");
        assert!(a.len() < base.len(), "seed {seed}: expected some rewrites");
    }
}

#[test]
fn parallel_planning_is_repeatable() {
    let pool4 = pool(4);
    let base = random_circuit(1234, &RandomCircuitConfig::general(5, 800));
    let mut first = base.clone();
    pool4.install(|| peephole_with_rounds(&mut first, 16));

    for _ in 0..8 {
        let mut again = base.clone();
        pool4.install(|| peephole_with_rounds(&mut again, 16));
        assert_eq!(first, again, "parallel planning is not repeatable");
    }
}
