use qcc_core::{C64, Circuit, GateKind, GateMatrix, gate_matrix};
use qcc_synth::{
    SynthOp, cx_count, kak_decompose, matrix::reverse_bits, synthesize_to_circuit,
    synthesize_unitary,
};
use qcc_verify::{check_unitary_equiv, compare_unitaries, unitary_matrix};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn circuit_from_ops(num_qubits: u32, ops: &[SynthOp]) -> Circuit {
    let mut c = Circuit::new(num_qubits, 0);
    for op in ops {
        op.add_to(&mut c).unwrap();
    }
    c
}

fn random_unitary(rng: &mut ChaCha8Rng, n: usize) -> Vec<C64> {
    // Random complex Gaussian matrix, then Gram-Schmidt columns.
    let mut cols: Vec<Vec<C64>> = Vec::new();
    for _ in 0..n {
        let mut v: Vec<C64> = (0..n)
            .map(|_| C64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
            .collect();
        for _ in 0..2 {
            for b in &cols {
                let inner: C64 = b.iter().zip(v.iter()).map(|(x, y)| x.conj() * y).sum();
                for (vi, bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= inner * *bi;
                }
            }
        }
        let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        for z in &mut v {
            *z /= norm;
        }
        cols.push(v);
    }
    let mut out = vec![C64::new(0.0, 0.0); n * n];
    for (c, col) in cols.iter().enumerate() {
        for (r, z) in col.iter().enumerate() {
            out[r * n + c] = *z;
        }
    }
    out
}

/// Convert a kron-basis matrix (row-major) to a simulator/LSB matrix.
fn kron_to_lsb(kron: &[C64], n: usize) -> Vec<C64> {
    let dim = 1usize << n;
    let mut out = vec![C64::new(0.0, 0.0); dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            let kr = reverse_bits(r, n);
            let kc = reverse_bits(c, n);
            out[kr * dim + kc] = kron[r * dim + c];
        }
    }
    out
}

fn synth_and_check(unitary: &[C64], qubits: &[u32], tol: f64) -> Vec<SynthOp> {
    let n = qubits.len();
    let ops = synthesize_unitary(unitary, qubits).unwrap();
    let c = circuit_from_ops(n as u32, &ops);
    c.validate().unwrap();
    let out = unitary_matrix(&c).unwrap();
    let dim = 1usize << n;
    assert_eq!(out.len(), dim * dim);
    let report = compare_unitaries(unitary, &out, dim, tol);
    assert!(
        report.equivalent,
        "synthesis error {:e} (overlap {:e})",
        report.max_error, report.overlap
    );
    ops
}

#[test]
fn synthesizes_every_single_qubit_gate() {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for kind in GateKind::ALL {
        if kind.arity() != 1 {
            continue;
        }
        let mut circuits: Vec<Circuit> = Vec::new();
        match kind {
            GateKind::U3 => {
                for _ in 0..4 {
                    let params = [
                        rng.random_range(0.0..std::f64::consts::PI),
                        rng.random_range(-3.0..3.0),
                        rng.random_range(-3.0..3.0),
                    ];
                    let mut c = Circuit::new(1, 0);
                    c.add_gate(kind, &[0], &params);
                    circuits.push(c);
                }
            }
            GateKind::Rx | GateKind::Ry | GateKind::Rz => {
                for theta in [0.0, 0.4, -1.3, std::f64::consts::PI] {
                    let mut c = Circuit::new(1, 0);
                    c.add_gate(kind, &[0], &[theta]);
                    circuits.push(c);
                }
            }
            _ => {
                let mut c = Circuit::new(1, 0);
                c.add_gate(kind, &[0], &[]);
                circuits.push(c);
            }
        }
        for c in circuits {
            let u = unitary_matrix(&c).unwrap();
            let ops = synthesize_unitary(&u, &[0]).unwrap();
            let out_c = circuit_from_ops(1, &ops);
            let out_u = unitary_matrix(&out_c).unwrap();
            let report = compare_unitaries(&u, &out_u, 2, 1e-9);
            assert!(
                report.equivalent,
                "{kind:?} synthesis error {:e}",
                report.max_error
            );
        }
    }
}

#[test]
fn single_qubit_global_phase_identity_is_empty() {
    let m = vec![
        C64::new(-1.0, 0.0),
        C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),
        C64::new(-1.0, 0.0),
    ];
    let ops = synthesize_unitary(&m, &[0]).unwrap();
    assert!(ops.is_empty());
}

#[test]
fn optimal_cx_counts_for_known_two_qubit_gates() {
    // Local product: 0 CX.
    let mut local = Circuit::new(2, 0);
    local.add_gate(GateKind::H, &[0], &[]);
    local.add_gate(GateKind::T, &[1], &[]);
    let u = unitary_matrix(&local).unwrap();
    let ops = synth_and_check(&u, &[0, 1], 1e-9);
    assert_eq!(cx_count(&ops), 0);

    // Cx, reverse Cx, Cz: 1 CX.
    for (ctrl, targ) in [(0, 1), (1, 0)] {
        let mut c = Circuit::new(2, 0);
        c.add_gate(GateKind::Cx, &[ctrl, targ], &[]);
        let u = unitary_matrix(&c).unwrap();
        let ops = synth_and_check(&u, &[0, 1], 1e-9);
        assert_eq!(cx_count(&ops), 1);
    }
    let mut c = Circuit::new(2, 0);
    c.add_gate(GateKind::Cz, &[0, 1], &[]);
    let u = unitary_matrix(&c).unwrap();
    let ops = synth_and_check(&u, &[0, 1], 1e-9);
    assert_eq!(cx_count(&ops), 1);

    // Rzz(theta): 2 CX.
    let mut c = Circuit::new(2, 0);
    c.add_gate(GateKind::Rzz, &[0, 1], &[0.7]);
    let u = unitary_matrix(&c).unwrap();
    let ops = synth_and_check(&u, &[0, 1], 1e-9);
    assert_eq!(cx_count(&ops), 2);

    // iSWAP: 2 CX (the matrix is symmetric under a 2-bit reversal).
    let i = C64::new(0.0, 1.0);
    let one = C64::new(1.0, 0.0);
    let zero = C64::new(0.0, 0.0);
    let iswap = vec![
        one, zero, zero, zero, zero, zero, i, zero, zero, i, zero, zero, zero, zero, zero, one,
    ];
    let ops = synth_and_check(&iswap, &[0, 1], 1e-9);
    assert_eq!(cx_count(&ops), 2);

    // SWAP: 3 CX.
    let mut c = Circuit::new(2, 0);
    c.add_gate(GateKind::Swap, &[0, 1], &[]);
    let u = unitary_matrix(&c).unwrap();
    let ops = synth_and_check(&u, &[0, 1], 1e-9);
    assert_eq!(cx_count(&ops), 3);
}

#[test]
fn random_two_qubit_unitaries_use_three_cx() {
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    for _ in 0..8 {
        let u = random_unitary(&mut rng, 4);
        let ops = synth_and_check(&u, &[0, 1], 1e-9);
        assert_eq!(cx_count(&ops), 3);
    }
}

#[test]
fn kak_decomposition_accepts_kron_matrix() {
    let GateMatrix::Two(m) = gate_matrix(GateKind::Cx, &[]) else {
        unreachable!()
    };
    let flat: Vec<C64> = m.iter().flat_map(|row| row.iter().copied()).collect();
    let d = kak_decompose(&flat).unwrap();
    assert!(d.a.is_finite() && d.b.is_finite() && d.c.is_finite());
}

#[test]
fn kak_handles_degenerate_block_structure() {
    // A real orthogonal unitary whose KAK normal matrix has repeated
    // eigenvalues in both real and imaginary parts. This caught a
    // degenerate-eigenspace mixing bug in the real orthogonal
    // diagonalisation.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let z = C64::new(0.0, 0.0);
    let one = C64::new(1.0, 0.0);
    let r = C64::new(h, 0.0);
    let nr = C64::new(-h, 0.0);
    let q = vec![z, one, z, z, r, z, r, z, nr, z, r, z, z, z, z, one];
    let lsb = kron_to_lsb(&q, 2);
    let ops = synth_and_check(&lsb, &[0, 1], 1e-9);
    assert_eq!(cx_count(&ops), 2);
}

#[test]
fn synthesizes_random_three_and_four_qubit_unitaries() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    for &(n, count) in &[(3usize, 2usize), (4usize, 1usize)] {
        for _ in 0..count {
            let dim = 1usize << n;
            let u = random_unitary(&mut rng, dim);
            let qubits: Vec<u32> = (0..n as u32).collect();
            let ops = synthesize_unitary(&u, &qubits).unwrap();
            let c = circuit_from_ops(n as u32, &ops);
            let out = unitary_matrix(&c).unwrap();
            let tol = if n == 4 { 1e-8 } else { 1e-9 };
            let report = compare_unitaries(&u, &out, dim, tol);
            assert!(report.equivalent, "n={n}: error {:e}", report.max_error);
        }
    }
}

#[test]
fn synthesizes_three_qubit_permutations_and_identity() {
    // Toffoli and Fredkin permutation matrices in simulator/LSB ordering.
    let dim = 8usize;
    let toffoli: Vec<C64> = {
        let mut m = vec![C64::new(0.0, 0.0); dim * dim];
        for x in 0..dim {
            // qubit 0 and 1 control, qubit 2 target (LSB ordering).
            let y = if (x & 0b011) == 0b011 { x ^ 0b100 } else { x };
            m[y * dim + x] = C64::new(1.0, 0.0);
        }
        m
    };
    let fredkin: Vec<C64> = {
        let mut m = vec![C64::new(0.0, 0.0); dim * dim];
        for x in 0..dim {
            let b0 = x & 1;
            let b1 = (x >> 1) & 1;
            let b2 = (x >> 2) & 1;
            // Controlled on qubit 0, swap qubits 1 and 2.
            let y = if b0 == 1 {
                (b1 << 2) | (b2 << 1) | b0
            } else {
                x
            };
            m[y * dim + x] = C64::new(1.0, 0.0);
        }
        m
    };
    for (name, u) in [("toffoli", &toffoli), ("fredkin", &fredkin)] {
        let ops = synthesize_unitary(u, &[0, 1, 2]).unwrap();
        let c = circuit_from_ops(3, &ops);
        let out = unitary_matrix(&c).unwrap();
        let report = compare_unitaries(u, &out, dim, 1e-9);
        assert!(report.equivalent, "{name}: error {:e}", report.max_error);
    }
    let eye = vec![C64::new(0.0, 0.0); dim * dim];
    let mut eye = eye;
    for i in 0..dim {
        eye[i * dim + i] = C64::new(1.0, 0.0);
    }
    let ops = synthesize_unitary(&eye, &[0, 1, 2]).unwrap();
    assert!(ops.is_empty());
}

#[test]
fn synthesizes_on_a_non_contiguous_qubit_subset() {
    // Target acts only on physical qubits 2 and 0; qubit 1 is untouched.
    let mut target = Circuit::new(3, 0);
    target.add_gate(GateKind::U3, &[2], &[0.8, -0.3, 1.1]);
    target.add_gate(GateKind::Cx, &[2, 0], &[]);
    target.add_gate(GateKind::Rz, &[0], &[0.45]);
    target.add_gate(GateKind::U3, &[2], &[1.3, 0.2, -0.7]);
    let full = unitary_matrix(&target).unwrap();

    // Submatrix on qubits [2, 0]: qubits[0] = 2 is the LSB of the submatrix,
    // qubits[1] = 0 is its MSB.
    let map = |idx: usize| -> usize {
        let bit0 = idx & 1;
        let bit1 = (idx >> 1) & 1;
        (bit0 << 2) | bit1
    };
    let mut sub = vec![C64::new(0.0, 0.0); 16];
    for r in 0..4 {
        for c in 0..4 {
            sub[r * 4 + c] = full[map(r) * 8 + map(c)];
        }
    }
    let mut out = Circuit::new(3, 0);
    synthesize_to_circuit(&mut out, &sub, &[2, 0]).unwrap();
    out.validate().unwrap();
    let report = check_unitary_equiv(&target, &out, 1e-9).unwrap();
    assert!(
        report.equivalent,
        "subset synthesis error {:e}",
        report.max_error
    );
}

#[test]
fn kron_to_lsb_helper_round_trips() {
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let u = random_unitary(&mut rng, 4);
    let kron = kron_to_lsb(&u, 2);
    let lsb = kron_to_lsb(&kron, 2);
    assert_eq!(u, lsb);
}
