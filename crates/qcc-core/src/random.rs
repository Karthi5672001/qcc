//! Deterministic random circuit generation for oracles, tests, and benchmarks.
//!
//! All randomness comes from a seeded `ChaCha8` stream, so circuits are fully
//! reproducible across platforms and thread counts.

use crate::circuit::Circuit;
use crate::gate::GateKind;
use rand::{Rng as _, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::{PI, TAU};

/// Deterministic RNG used by tests, oracles, and portfolio seeds.
pub type Rng = ChaCha8Rng;

/// Build a deterministic RNG from a 64-bit seed.
pub fn rng(seed: u64) -> Rng {
    ChaCha8Rng::seed_from_u64(seed)
}

/// Parameters for [`random_circuit`].
#[derive(Clone, Debug)]
pub struct RandomCircuitConfig {
    pub num_qubits: u32,
    pub num_gates: usize,
    /// Restrict gates to the Clifford group.
    pub clifford_only: bool,
    /// Probability that a gate is two-qubit (when at least two qubits exist).
    pub two_qubit_prob: f64,
    /// Probability that an operation is a mid-circuit measurement.
    pub measure_prob: f64,
    /// Probability that an operation is a reset.
    pub reset_prob: f64,
}

impl RandomCircuitConfig {
    /// Random Clifford circuit (unitary, no measurements).
    pub fn clifford(num_qubits: u32, num_gates: usize) -> Self {
        Self {
            num_qubits,
            num_gates,
            clifford_only: true,
            two_qubit_prob: 0.35,
            measure_prob: 0.0,
            reset_prob: 0.0,
        }
    }

    /// Random Clifford+measure+reset circuit (for stabilizer oracle tests).
    pub fn clifford_dynamic(num_qubits: u32, num_gates: usize) -> Self {
        Self {
            num_qubits,
            num_gates,
            clifford_only: true,
            two_qubit_prob: 0.35,
            measure_prob: 0.08,
            reset_prob: 0.04,
        }
    }

    /// Random universal circuit (Clifford, T, and rotations with random angles).
    pub fn general(num_qubits: u32, num_gates: usize) -> Self {
        Self {
            num_qubits,
            num_gates,
            clifford_only: false,
            two_qubit_prob: 0.35,
            measure_prob: 0.0,
            reset_prob: 0.0,
        }
    }
}

const CLIFFORD_1Q: [GateKind; 7] = [
    GateKind::H,
    GateKind::S,
    GateKind::Sdg,
    GateKind::X,
    GateKind::Y,
    GateKind::Z,
    GateKind::S,
];

const GENERAL_1Q: [GateKind; 12] = [
    GateKind::H,
    GateKind::S,
    GateKind::Sdg,
    GateKind::T,
    GateKind::Tdg,
    GateKind::X,
    GateKind::Y,
    GateKind::Z,
    GateKind::Rx,
    GateKind::Ry,
    GateKind::Rz,
    GateKind::U3,
];

const CLIFFORD_2Q: [GateKind; 3] = [GateKind::Cx, GateKind::Cz, GateKind::Swap];
const GENERAL_2Q: [GateKind; 4] = [GateKind::Cx, GateKind::Cz, GateKind::Swap, GateKind::Rzz];

/// Generate a deterministic random circuit according to `cfg`.
pub fn random_circuit(seed: u64, cfg: &RandomCircuitConfig) -> Circuit {
    let mut rng = rng(seed);
    let num_clbits = if cfg.measure_prob > 0.0 {
        cfg.num_qubits
    } else {
        0
    };
    let mut c = Circuit::new(cfg.num_qubits, num_clbits);
    if cfg.num_qubits == 0 {
        return c;
    }

    for _ in 0..cfg.num_gates {
        let r: f64 = rng.random();
        if r < cfg.measure_prob {
            let q = rng.random_range(0..cfg.num_qubits);
            // Clbit equals qubit index by convention here; the simulators in M0
            // do not yet use clbit values.
            c.add_measure(q, q);
            continue;
        }
        if r < cfg.measure_prob + cfg.reset_prob {
            let q = rng.random_range(0..cfg.num_qubits);
            c.add_reset(q);
            continue;
        }

        if cfg.num_qubits >= 2 && rng.random::<f64>() < cfg.two_qubit_prob {
            let a = rng.random_range(0..cfg.num_qubits);
            let mut b = rng.random_range(0..cfg.num_qubits - 1);
            if b >= a {
                b += 1;
            }
            let kinds: &[GateKind] = if cfg.clifford_only {
                &CLIFFORD_2Q
            } else {
                &GENERAL_2Q
            };
            let k = kinds[rng.random_range(0..kinds.len())];
            if k == GateKind::Rzz {
                let theta: f64 = rng.random_range(0.0..TAU);
                c.add_gate(k, &[a, b], &[theta]);
            } else {
                c.add_gate(k, &[a, b], &[]);
            }
        } else {
            let q = rng.random_range(0..cfg.num_qubits);
            let kinds: &[GateKind] = if cfg.clifford_only {
                &CLIFFORD_1Q
            } else {
                &GENERAL_1Q
            };
            let k = kinds[rng.random_range(0..kinds.len())];
            match k.num_params() {
                0 => {
                    c.add_gate(k, &[q], &[]);
                }
                1 => {
                    let theta: f64 = rng.random_range(0.0..TAU);
                    c.add_gate(k, &[q], &[theta]);
                }
                3 => {
                    let theta: f64 = rng.random_range(0.0..PI);
                    let phi: f64 = rng.random_range(0.0..TAU);
                    let lambda: f64 = rng.random_range(0.0..TAU);
                    c.add_gate(k, &[q], &[theta, phi, lambda]);
                }
                _ => unreachable!(),
            }
        }
    }
    c
}

/// Convenience wrapper: random unitary Clifford circuit.
pub fn random_clifford_circuit(seed: u64, num_qubits: u32, num_gates: usize) -> Circuit {
    random_circuit(seed, &RandomCircuitConfig::clifford(num_qubits, num_gates))
}

/// Convenience wrapper: random universal unitary circuit.
pub fn random_general_circuit(seed: u64, num_qubits: u32, num_gates: usize) -> Circuit {
    random_circuit(seed, &RandomCircuitConfig::general(num_qubits, num_gates))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_deterministic_and_valid() {
        let cfg = RandomCircuitConfig::general(5, 300);
        let a = random_circuit(42, &cfg);
        let b = random_circuit(42, &cfg);
        let c = random_circuit(43, &cfg);
        assert_eq!(a, b);
        assert_ne!(a, c);
        a.validate().unwrap();
        c.validate().unwrap();
        assert_eq!(a.len(), 300);
        assert!(a.is_unitary());
    }

    #[test]
    fn clifford_generator_stays_clifford() {
        let c = random_circuit(7, &RandomCircuitConfig::clifford_dynamic(6, 400));
        c.validate().unwrap();
        assert!(c.is_clifford());
    }
}
