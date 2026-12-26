//! Representative materials-simulation workload: a Trotter step of the
//! spin-1/2 Heisenberg chain
//!
//!     H = sum_<ij> (X_i X_j + Y_i Y_j + Z_i Z_j)
//!
//! the canonical model of a magnetic insulator. It is representative of a
//! materials R&D circuit in the ways that matter for a compiler: a local
//! Hamiltonian, many non-Clifford rotations, and a depth that grows with the
//! number of Trotter steps and bonds.
//!
//! The circuit uses only gates in qcc's IR. It is checked against exact
//! matrix evolution, and the first-order Trotter error is checked to scale
//! as expected when the step size is halved.

use num_complex::Complex64;
use qcc_core::{Circuit, GateKind};
use qcc_sim::run_statevector;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

const N: usize = 4;
const DIM: usize = 1 << N;

/// One first-order Trotter step of exp(-i dt H) for the open Heisenberg chain.
///
/// Each bond term is implemented with only IR gates:
/// * `exp(-i dt XX) = CX . Rx(2dt) . CX`
/// * `exp(-i dt YY) = (S S) exp(-i dt XX) (Sdg Sdg)`
/// * `exp(-i dt ZZ) = CX . Rz(2dt) . CX`
fn trotter_step(circuit: &mut Circuit, dt: f64) {
    for a in 0..N - 1 {
        let b = a + 1;
        let (qa, qb) = (a as u32, b as u32);

        // CX X_a CX = X_a X_b, so the rotation goes on the control.
        circuit.add_gate(GateKind::Cx, &[qa, qb], &[]);
        circuit.add_gate(GateKind::Rx, &[qa], &[2.0 * dt]);
        circuit.add_gate(GateKind::Cx, &[qa, qb], &[]);

        // exp(-i dt YY) = (S S) exp(-i dt XX) (Sdg Sdg); circuit order is reversed.
        circuit.add_gate(GateKind::Sdg, &[qa], &[]);
        circuit.add_gate(GateKind::Sdg, &[qb], &[]);
        circuit.add_gate(GateKind::Cx, &[qa, qb], &[]);
        circuit.add_gate(GateKind::Rx, &[qa], &[2.0 * dt]);
        circuit.add_gate(GateKind::Cx, &[qa, qb], &[]);
        circuit.add_gate(GateKind::S, &[qa], &[]);
        circuit.add_gate(GateKind::S, &[qb], &[]);

        circuit.add_gate(GateKind::Cx, &[qa, qb], &[]);
        circuit.add_gate(GateKind::Rz, &[qb], &[2.0 * dt]);
        circuit.add_gate(GateKind::Cx, &[qa, qb], &[]);
    }
}

/// Dense Heisenberg Hamiltonian in the computational basis (real symmetric).
fn heisenberg_matrix() -> Vec<Vec<f64>> {
    let mut h = vec![vec![0.0; DIM]; DIM];
    for a in 0..N - 1 {
        let b = a + 1;
        for s in 0..DIM {
            let flipped = s ^ (1 << a) ^ (1 << b);
            let (sa, sb) = ((s >> a) & 1, (s >> b) & 1);
            // XX
            h[flipped][s] += 1.0;
            // YY: real sign, -1 when the two bits agree
            h[flipped][s] += if sa == sb { -1.0 } else { 1.0 };
            // ZZ: diagonal
            h[s][s] += if sa == sb { 1.0 } else { -1.0 };
        }
    }
    h
}

/// exp(-i H t) applied to `psi0`, by a Taylor series.
fn evolve_exact(h: &[Vec<f64>], psi0: &[Complex64], t: f64) -> Vec<Complex64> {
    let mut result = psi0.to_vec();
    let mut term = psi0.to_vec();
    for k in 1..=40 {
        let mut next = vec![Complex64::new(0.0, 0.0); DIM];
        for (i, row) in h.iter().enumerate() {
            next[i] = row
                .iter()
                .zip(&term)
                .map(|(hij, t)| Complex64::new(hij * t.re, hij * t.im))
                .sum();
        }
        let factor = Complex64::new(0.0, -t / k as f64);
        for x in next.iter_mut() {
            *x *= factor;
        }
        term = next;
        for (r, t) in result.iter_mut().zip(&term) {
            *r += t;
        }
    }
    result
}

/// Neel state |1010...>: one X on every even site. Unlike |+...+>, it is not
/// permutation-symmetric, so the Trotter error does not vanish by symmetry.
fn trotter_state(dt: f64) -> Vec<Complex64> {
    let mut circuit = Circuit::new(N as u32, 0);
    for q in (0..N).step_by(2) {
        circuit.add_gate(GateKind::X, &[q as u32], &[]);
    }
    trotter_step(&mut circuit, dt);
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let run = run_statevector(&circuit, &mut rng).expect("statevector simulation");
    assert!(
        (run.state.norm_sqr() - 1.0).abs() < 1e-12,
        "state must be normalized"
    );
    run.state.amplitudes().to_vec()
}

fn max_error(dt: f64) -> f64 {
    let h = heisenberg_matrix();
    // |1010>: qubits 0 and 2 excited, little-endian index 5.
    let mut psi0 = vec![Complex64::new(0.0, 0.0); DIM];
    psi0[0b0101] = Complex64::new(1.0, 0.0);
    let exact = evolve_exact(&h, &psi0, dt);
    let trotter = trotter_state(dt);
    exact
        .iter()
        .zip(&trotter)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max)
}

#[test]
fn heisenberg_trotter_step_matches_exact_evolution() {
    let e1 = max_error(0.2);
    let e2 = max_error(0.1);

    // First-order Trotter: halving dt should quarter the error (O(dt^2)).
    assert!(e1 < 0.1, "dt=0.2 error too large: {e1}");
    assert!(e2 < 0.03, "dt=0.1 error too large: {e2}");
    assert!(
        e2 < 0.35 * e1,
        "Trotter error did not scale down: {e1} -> {e2}"
    );
}
