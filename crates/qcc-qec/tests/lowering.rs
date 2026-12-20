//! End-to-end tests for logical-to-physical lowering.
//!
//! The harness builds the encoded logical basis of a code by projecting
//! `|0...0>` onto the code space, simulates logical programs with a dense
//! logical simulator, lowers them, runs the physical circuit on `qcc-sim`'s
//! statevector simulator, and decodes the physical state back to the logical
//! subspace. Logical states, measurement outcomes, and post-measurement states
//! are compared up to global phase.

use qcc_core::{C64, Circuit, Condition};
use qcc_qec::pauli::PauliString;
use qcc_qec::{LKind, LogicalCircuit, LowerError, PauliLabel, QecLayout, StabilizerCode, lower};
use qcc_sim::{StateVector, condition_holds};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

// ---------------------------------------------------------------------------
// Dense helpers.

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn i_pow(p: u8) -> C64 {
    match p % 4 {
        0 => c(1.0, 0.0),
        1 => c(0.0, 1.0),
        2 => c(-1.0, 0.0),
        _ => c(0.0, -1.0),
    }
}

fn apply_1q(state: &mut [C64], q: usize, m: [[C64; 2]; 2]) {
    let mask = 1usize << q;
    let mut base = 0;
    while base < state.len() {
        if base & mask == 0 {
            let a = state[base];
            let b = state[base | mask];
            state[base] = m[0][0] * a + m[0][1] * b;
            state[base | mask] = m[1][0] * a + m[1][1] * b;
        }
        base += 1;
    }
}

fn mat_x() -> [[C64; 2]; 2] {
    [[c(0.0, 0.0), c(1.0, 0.0)], [c(1.0, 0.0), c(0.0, 0.0)]]
}
fn mat_y() -> [[C64; 2]; 2] {
    [[c(0.0, 0.0), c(0.0, -1.0)], [c(0.0, 1.0), c(0.0, 0.0)]]
}
fn mat_z() -> [[C64; 2]; 2] {
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(-1.0, 0.0)]]
}
fn mat_h() -> [[C64; 2]; 2] {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    [[c(h, 0.0), c(h, 0.0)], [c(h, 0.0), c(-h, 0.0)]]
}
fn mat_s() -> [[C64; 2]; 2] {
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(0.0, 1.0)]]
}
fn mat_sdg() -> [[C64; 2]; 2] {
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(0.0, -1.0)]]
}
fn mat_t() -> [[C64; 2]; 2] {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(w, w)]]
}
fn mat_tdg() -> [[C64; 2]; 2] {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(w, -w)]]
}

fn mat_cx() -> [[C64; 4]; 4] {
    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    [[o, z, z, z], [z, o, z, z], [z, z, z, o], [z, z, o, z]]
}
fn mat_swap() -> [[C64; 4]; 4] {
    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    [[o, z, z, z], [z, z, o, z], [z, o, z, z], [z, z, z, o]]
}
fn mat_cz() -> [[C64; 4]; 4] {
    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    let m = c(-1.0, 0.0);
    [[o, z, z, z], [z, o, z, z], [z, z, o, z], [z, z, z, m]]
}

fn apply_2q(state: &mut [C64], a: usize, b: usize, m: [[C64; 4]; 4]) {
    let ma = 1usize << a;
    let mb = 1usize << b;
    for idx in 0..state.len() {
        if idx & ma != 0 || idx & mb != 0 {
            continue;
        }
        let idxs = [idx, idx | mb, idx | ma, idx | ma | mb];
        let old = [
            state[idxs[0]],
            state[idxs[1]],
            state[idxs[2]],
            state[idxs[3]],
        ];
        for r in 0..4 {
            let mut acc = c(0.0, 0.0);
            for cc in 0..4 {
                acc += m[r][cc] * old[cc];
            }
            state[idxs[r]] = acc;
        }
    }
}

/// Apply the exact Pauli operator `i^phase X^x Z^z`.
fn apply_pauli_operator(state: &mut [C64], p: &PauliString) {
    for q in 0..p.num_qubits() {
        if p.x(q) {
            apply_1q(state, q, mat_x());
        }
        if p.z(q) {
            apply_1q(state, q, mat_z());
        }
    }
    let factor = i_pow(p.phase_exponent());
    for a in state.iter_mut() {
        *a *= factor;
    }
}

fn norm(state: &[C64]) -> f64 {
    state.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

fn normalize(state: &mut [C64]) {
    let n = norm(state);
    assert!(n > 1e-12, "state has zero norm");
    for z in state.iter_mut() {
        *z /= n;
    }
}

fn phase_error(a: &[C64], b: &[C64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut inner = c(0.0, 0.0);
    let mut na = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        inner += x.conj() * y;
        na += x.norm_sqr();
    }
    if inner.norm() < 1e-14 || na < 1e-14 {
        return f64::INFINITY;
    }
    let phase = inner / na;
    let phase = phase / phase.norm();
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (y - phase * x).norm())
        .fold(0.0, f64::max)
}

/// The `2^k` encoded computational basis states of a code block, each a
/// `2^n`-dimensional vector.
fn encoded_basis(code: &StabilizerCode) -> Vec<Vec<C64>> {
    let n = code.n();
    let dim = 1usize << n;
    let mut zero = vec![c(0.0, 0.0); dim];
    zero[0] = c(1.0, 0.0);
    for s in code.stabilizers() {
        let mut image = zero.clone();
        apply_pauli_operator(&mut image, s);
        for (a, b) in zero.iter_mut().zip(image.iter()) {
            *a = (*a + *b) * 0.5;
        }
    }
    normalize(&mut zero);
    // |0_L> must have logical Z = +1 for CSS codes.
    if code.is_css() {
        for l in code.logical_z() {
            let mut image = zero.clone();
            apply_pauli_operator(&mut image, l);
            assert!(phase_error(&zero, &image) < 1e-9, "|0_L> is not Z=+1");
        }
    }
    let mut basis = vec![zero.clone()];
    for b in 1..(1usize << code.k()) {
        let mut st = zero.clone();
        for j in 0..code.k() {
            if (b >> j) & 1 == 1 {
                apply_pauli_operator(&mut st, &code.logical_x()[j]);
            }
        }
        basis.push(st);
    }
    basis
}

/// Decode a physical state (ancillas in |0>) into logical amplitudes.
fn decode_logical(psi: &[C64], layout: &QecLayout, block_bases: &[Vec<Vec<C64>>]) -> Vec<C64> {
    let num_blocks = layout.num_blocks();
    let k = layout.code().k();
    let n = layout.code().n();
    let num_logical = layout.num_logical();
    // Data bit positions in the physical index, in block-major order.
    let mut data_positions: Vec<usize> = Vec::new();
    for block in 0..num_blocks {
        for q in 0..n {
            data_positions.push(layout.data(block, q) as usize);
        }
    }
    let nd = data_positions.len();
    assert!(nd < usize::BITS as usize);
    // Full physical index for every data pattern.
    let mut full_index = vec![0usize; 1usize << nd];
    for (d, slot) in full_index.iter_mut().enumerate() {
        let mut idx = 0usize;
        for (bit, &pos) in data_positions.iter().enumerate() {
            if (d >> bit) & 1 == 1 {
                idx |= 1 << pos;
            }
        }
        *slot = idx;
    }
    let mut out = vec![c(0.0, 0.0); 1usize << num_logical];
    for (b, slot) in out.iter_mut().enumerate() {
        // Kron the per-block basis vectors for this global logical index.
        let mut combined: Vec<C64> = vec![c(1.0, 0.0)];
        for block in (0..num_blocks).rev() {
            let mut local = 0usize;
            for j in 0..k {
                let global = block * k + j;
                if (b >> global) & 1 == 1 {
                    local |= 1 << j;
                }
            }
            let block_vec = &block_bases[block][local];
            let mut next = Vec::with_capacity(combined.len() * block_vec.len());
            for a in &combined {
                for v in block_vec {
                    next.push(*a * *v);
                }
            }
            combined = next;
        }
        assert_eq!(combined.len(), 1usize << nd);
        let mut acc = c(0.0, 0.0);
        for (d, amp) in combined.iter().enumerate() {
            acc += amp.conj() * psi[full_index[d]];
        }
        *slot = acc;
    }
    out
}

fn block_bases(code: &StabilizerCode, num_blocks: usize) -> Vec<Vec<Vec<C64>>> {
    let base = encoded_basis(code);
    (0..num_blocks).map(|_| base.clone()).collect()
}

// ---------------------------------------------------------------------------
// Logical simulator.

fn apply_gate(state: &mut [C64], n: usize, kind: LKind, q: usize) {
    let _ = n;
    match kind {
        LKind::H => apply_1q(state, q, mat_h()),
        LKind::S => apply_1q(state, q, mat_s()),
        LKind::Sdg => apply_1q(state, q, mat_sdg()),
        LKind::X => apply_1q(state, q, mat_x()),
        LKind::Y => apply_1q(state, q, mat_y()),
        LKind::Z => apply_1q(state, q, mat_z()),
        LKind::T => apply_1q(state, q, mat_t()),
        LKind::Tdg => apply_1q(state, q, mat_tdg()),
        _ => unreachable!("not a single-qubit gate"),
    }
}

fn measure_z(state: &mut [C64], q: usize, rng: &mut ChaCha8Rng) -> bool {
    let mask = 1usize << q;
    let p1: f64 = state
        .iter()
        .enumerate()
        .filter(|(idx, _)| idx & mask != 0)
        .map(|(_, a)| a.norm_sqr())
        .sum();
    let outcome = rng.random::<f64>() < p1;
    for (idx, a) in state.iter_mut().enumerate() {
        let bit = idx & mask != 0;
        if bit != outcome {
            *a = c(0.0, 0.0);
        }
    }
    normalize(state);
    outcome
}

fn measure_x(state: &mut [C64], q: usize, rng: &mut ChaCha8Rng) -> bool {
    apply_1q(state, q, mat_h());
    let m = measure_z(state, q, rng);
    apply_1q(state, q, mat_h());
    m
}

fn measure_y(state: &mut [C64], q: usize, rng: &mut ChaCha8Rng) -> bool {
    apply_1q(state, q, mat_sdg());
    let m = measure_x(state, q, rng);
    apply_1q(state, q, mat_s());
    m
}

/// Projective measurement of a Hermitian Pauli product, returning the
/// eigenvalue bit (0 = +1, 1 = -1).
fn measure_pauli_product(
    state: &mut [C64],
    num_qubits: usize,
    targets: &[(u32, PauliLabel)],
    rng: &mut ChaCha8Rng,
) -> bool {
    // Build the dense operator as a function on basis states.
    let dim = 1usize << num_qubits;
    let mut op = vec![c(0.0, 0.0); dim * dim];
    for col in 0..dim {
        let mut img = vec![c(0.0, 0.0); dim];
        img[col] = c(1.0, 0.0);
        for &(q, label) in targets {
            let m = match label {
                PauliLabel::X => mat_x(),
                PauliLabel::Y => mat_y(),
                PauliLabel::Z => mat_z(),
            };
            apply_1q(&mut img, q as usize, m);
        }
        for row in 0..dim {
            op[row * dim + col] = img[row];
        }
    }
    // Projectors (I ± P)/2.
    let mut plus = vec![c(0.0, 0.0); dim];
    let mut minus = vec![c(0.0, 0.0); dim];
    for row in 0..dim {
        let mut p = c(0.0, 0.0);
        let mut m = c(0.0, 0.0);
        for col in 0..dim {
            p += op[row * dim + col] * state[col];
            m += op[row * dim + col] * state[col];
        }
        plus[row] = (state[row] + p) * 0.5;
        minus[row] = (state[row] - m) * 0.5;
    }
    let p_plus: f64 = plus.iter().map(|z| z.norm_sqr()).sum();
    let p_minus: f64 = minus.iter().map(|z| z.norm_sqr()).sum();
    let outcome = rng.random::<f64>() >= p_plus / (p_plus + p_minus).max(1e-300);
    if outcome {
        state.copy_from_slice(&minus);
    } else {
        state.copy_from_slice(&plus);
    }
    normalize(state);
    outcome
}

#[derive(Default)]
struct LogicalRun {
    state: Vec<C64>,
    outcomes: Vec<(u32, bool)>,
}

fn run_logical(logical: &LogicalCircuit, rng: &mut ChaCha8Rng) -> LogicalRun {
    let n = logical.num_qubits() as usize;
    let mut state = vec![c(0.0, 0.0); 1 << n];
    state[0] = c(1.0, 0.0);
    let mut clbits = vec![false; logical.num_clbits() as usize];
    let mut outcomes = Vec::new();
    let mut skip_depth = 0usize;
    for op in logical.iter() {
        if op.kind == LKind::If {
            if skip_depth > 0 {
                skip_depth += 1;
            } else if let Some(cond) = op.condition {
                if !condition_holds(&cond, &clbits) {
                    skip_depth = 1;
                }
            }
            continue;
        }
        if op.kind == LKind::EndIf {
            skip_depth = skip_depth.saturating_sub(1);
            continue;
        }
        if skip_depth > 0 {
            continue;
        }
        match op.kind {
            LKind::PrepZ | LKind::ResetZ => {
                let q = op.qubits[0] as usize;
                if measure_z(&mut state, q, rng) {
                    apply_1q(&mut state, q, mat_x());
                }
            }
            LKind::PrepX | LKind::ResetX => {
                let q = op.qubits[0] as usize;
                if measure_x(&mut state, q, rng) {
                    apply_1q(&mut state, q, mat_z());
                }
            }
            LKind::H | LKind::S | LKind::Sdg | LKind::X | LKind::Y | LKind::Z => {
                apply_gate(&mut state, n, op.kind, op.qubits[0] as usize);
            }
            LKind::Cx => apply_2q(
                &mut state,
                op.qubits[0] as usize,
                op.qubits[1] as usize,
                mat_cx(),
            ),
            LKind::Cz => apply_2q(
                &mut state,
                op.qubits[0] as usize,
                op.qubits[1] as usize,
                mat_cz(),
            ),
            LKind::Swap => apply_2q(
                &mut state,
                op.qubits[0] as usize,
                op.qubits[1] as usize,
                mat_swap(),
            ),
            LKind::MeasureZ | LKind::MeasureX | LKind::MeasureY => {
                let q = op.qubits[0] as usize;
                let m = match op.kind {
                    LKind::MeasureZ => measure_z(&mut state, q, rng),
                    LKind::MeasureX => measure_x(&mut state, q, rng),
                    _ => measure_y(&mut state, q, rng),
                };
                let clbit = op.clbits[0];
                clbits[clbit as usize] = m;
                outcomes.push((clbit, m));
            }
            LKind::PauliProductMeasure => {
                let targets: Vec<(u32, PauliLabel)> = op
                    .qubits
                    .iter()
                    .zip(op.paulis.iter())
                    .map(|(&q, &p)| (q, PauliLabel::from_u32(p).unwrap()))
                    .collect();
                let m = measure_pauli_product(&mut state, n, &targets, rng);
                let clbit = op.clbits[0];
                clbits[clbit as usize] = m;
                outcomes.push((clbit, m));
            }
            LKind::Barrier => {}
            LKind::T | LKind::Tdg => apply_gate(&mut state, n, op.kind, op.qubits[0] as usize),
            LKind::If | LKind::EndIf => unreachable!("handled above"),
        }
    }
    LogicalRun { state, outcomes }
}

// ---------------------------------------------------------------------------
// Comparison driver.

fn check_program(code: StabilizerCode, num_logical: usize, logical: &LogicalCircuit, seed: u64) {
    let layout = QecLayout::new(code, num_logical).unwrap();
    check_program_with_layout(layout, logical, seed);
}

fn check_program_with_layout(layout: QecLayout, logical: &LogicalCircuit, seed: u64) {
    let lowered = lower(logical, &layout).expect("lowering succeeds");
    lowered.circuit.validate().unwrap();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let expected = run_logical(logical, &mut rng);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let physical = qcc_sim::run_statevector(&lowered.circuit, &mut rng).expect("simulate");

    let user_outcomes: Vec<(u32, bool)> = physical
        .outcomes
        .iter()
        .filter(|o| (o.clbit as usize) < logical.num_clbits() as usize)
        .map(|o| (o.clbit, o.outcome))
        .collect();
    assert_eq!(
        user_outcomes, expected.outcomes,
        "measurement outcomes differ"
    );

    let bases = block_bases(layout.code(), layout.num_blocks());
    let decoded = decode_logical(physical.state.amplitudes(), &layout, &bases);
    let err = phase_error(&expected.state, &decoded);
    assert!(
        err < 1e-8,
        "logical state differs: max error {err:e}\n expected {:?}\n decoded {:?}",
        expected.state,
        decoded
    );
}

// ---------------------------------------------------------------------------
// Tests.

fn steane_program_identity(seed: u64) {
    let mut p = LogicalCircuit::new(1, 0);
    p.prep_z(0).unwrap();
    p.prep_x(0).unwrap();
    p.prep_z(0).unwrap();
    check_program(StabilizerCode::steane().unwrap(), 1, &p, seed);
}

#[test]
fn steane_preparations_return_to_a_code_state() {
    steane_program_identity(1);
}

#[test]
fn steane_transversal_gates_match_logical_gates() {
    let code = StabilizerCode::steane().unwrap();
    for gate in [LKind::X, LKind::Y, LKind::Z, LKind::H] {
        let mut p = LogicalCircuit::new(1, 0);
        p.prep_z(0).unwrap();
        p.add_gate(gate, 0).unwrap();
        p.prep_x(0).unwrap();
        p.add_gate(gate, 0).unwrap();
        p.add_gate(gate, 0).unwrap();
        check_program(code.clone(), 1, &p, 7);
    }
}

#[test]
fn steane_measurements_are_deterministic_after_prep() {
    for measure in [LKind::MeasureZ, LKind::MeasureX] {
        let mut p = LogicalCircuit::new(1, 1);
        match measure {
            LKind::MeasureZ => {
                p.prep_z(0).unwrap();
            }
            _ => {
                p.prep_x(0).unwrap();
            }
        }
        p.measure(measure, 0, 0).unwrap();
        check_program(StabilizerCode::steane().unwrap(), 1, &p, 3);
    }
    // X then measure Z gives 1; H then measure X gives 0.
    let mut p = LogicalCircuit::new(1, 1);
    p.prep_z(0).unwrap();
    p.add_gate(LKind::X, 0).unwrap();
    p.measure(LKind::MeasureZ, 0, 0).unwrap();
    check_program(StabilizerCode::steane().unwrap(), 1, &p, 4);
    let mut p = LogicalCircuit::new(1, 1);
    p.prep_x(0).unwrap();
    p.measure(LKind::MeasureX, 0, 0).unwrap();
    check_program(StabilizerCode::steane().unwrap(), 1, &p, 4);
}

#[test]
fn steane_pauli_product_measurements() {
    let code = StabilizerCode::steane().unwrap();
    // Deterministic cases: prepare the +1 eigenstate of the measured
    // operator (or its -1 eigenstate after a known gate).
    type PpmCase = (Vec<(u32, PauliLabel)>, Option<LKind>);
    let cases: Vec<PpmCase> = vec![
        (vec![(0, PauliLabel::Z)], None),
        (vec![(0, PauliLabel::X)], None),
        (vec![(0, PauliLabel::Z)], Some(LKind::X)),
    ];
    for (targets, gate) in cases {
        let mut p = LogicalCircuit::new(1, 1);
        // Prepare the +1 eigenstate of the first measured Pauli.
        match targets[0].1 {
            PauliLabel::Z => {
                p.prep_z(0).unwrap();
            }
            PauliLabel::X => {
                p.prep_x(0).unwrap();
            }
            PauliLabel::Y => unreachable!("Y cases use the consistency check"),
        }
        if let Some(g) = gate {
            p.add_gate(g, 0).unwrap();
        }
        p.measure_pauli(&targets, 0).unwrap();
        check_program(code.clone(), 1, &p, 5);
    }
}

#[test]
fn steane_guarded_feedback_executes_conditionally() {
    let code = StabilizerCode::steane().unwrap();
    let mut p = LogicalCircuit::new(1, 2);
    p.prep_z(0).unwrap();
    p.add_gate(LKind::X, 0).unwrap();
    p.measure(LKind::MeasureZ, 0, 0).unwrap();
    p.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    })
    .unwrap();
    p.add_gate(LKind::X, 0).unwrap();
    p.add_gate(LKind::H, 0).unwrap();
    p.add_gate(LKind::H, 0).unwrap();
    p.add_end_if().unwrap();
    p.measure(LKind::MeasureZ, 0, 1).unwrap();
    check_program(code, 1, &p, 6);
}

#[test]
fn steane_resets_work_in_both_bases() {
    let code = StabilizerCode::steane().unwrap();
    let mut p = LogicalCircuit::new(1, 1);
    p.prep_x(0).unwrap();
    p.reset_z(0).unwrap();
    p.measure(LKind::MeasureZ, 0, 0).unwrap();
    p.reset_x(0).unwrap();
    p.measure(LKind::MeasureX, 0, 0).unwrap();
    check_program(code, 1, &p, 8);
}

#[test]
fn multi_logical_blocks_reject_prep_but_allow_measurement() {
    let code = StabilizerCode::four_two_two().unwrap();
    let layout = QecLayout::new(code, 2).unwrap();
    let mut p = LogicalCircuit::new(2, 1);
    p.prep_z(0).unwrap();
    assert!(matches!(
        lower(&p, &layout),
        Err(LowerError::UnsupportedGate { .. })
    ));
    // Measurements need no preparation and lower fine.
    let mut p = LogicalCircuit::new(2, 1);
    p.measure_pauli(&[(0, PauliLabel::Z), (1, PauliLabel::Z)], 0)
        .unwrap();
    lower(&p, &layout).unwrap();
}

#[test]
fn repetition_blocks_support_transversal_two_qubit_gates() {
    let code = StabilizerCode::repetition(3).unwrap();
    for gate in [LKind::Cx, LKind::Cz, LKind::Swap] {
        let mut p = LogicalCircuit::new(2, 2);
        p.prep_z(0).unwrap();
        p.prep_z(1).unwrap();
        p.add_gate(LKind::X, 0).unwrap();
        p.add_two_qubit(gate, 0, 1).unwrap();
        p.measure(LKind::MeasureZ, 0, 0).unwrap();
        p.measure(LKind::MeasureZ, 1, 1).unwrap();
        check_program(code.clone(), 2, &p, 10);
    }
}

#[test]
fn rejects_t_gates_and_non_css_preparations() {
    let code = StabilizerCode::steane().unwrap();
    let layout = QecLayout::new(code, 1).unwrap();
    let mut p = LogicalCircuit::new(1, 0);
    p.prep_z(0).unwrap();
    p.add_gate(LKind::T, 0).unwrap();
    let err = lower(&p, &layout).unwrap_err();
    assert!(matches!(err, LowerError::UnsupportedGate { .. }));
    assert!(err.to_string().contains("scratch block"));

    // Non-CSS [[5,1,3]] code: preparation is rejected but logging is clean.
    let stabs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"];
    let stabilizers: Vec<PauliString> = stabs
        .iter()
        .map(|s| PauliString::parse(s).unwrap())
        .collect();
    let non_css = StabilizerCode::new(
        "five-one-three",
        5,
        1,
        stabilizers,
        vec![PauliString::parse("XXXXX").unwrap()],
        vec![PauliString::parse("ZZZZZ").unwrap()],
    )
    .unwrap();
    assert!(!non_css.is_css());
    let layout = QecLayout::new(non_css, 1).unwrap();
    let mut p = LogicalCircuit::new(1, 0);
    p.prep_z(0).unwrap();
    assert!(matches!(lower(&p, &layout), Err(LowerError::NotCss { .. })));
    // Measurement is code-independent and still lowers.
    let mut p = LogicalCircuit::new(1, 1);
    p.measure(LKind::MeasureZ, 0, 0).unwrap();
    lower(&p, &layout).unwrap();
}

#[test]
fn encoded_code_space_is_orthonormal_and_stabilized() {
    for code in [
        StabilizerCode::steane().unwrap(),
        StabilizerCode::shor().unwrap(),
        StabilizerCode::four_two_two().unwrap(),
        StabilizerCode::repetition(3).unwrap(),
    ] {
        let basis = encoded_basis(&code);
        assert_eq!(basis.len(), 1 << code.k());
        for (a, va) in basis.iter().enumerate() {
            assert!((norm(va) - 1.0).abs() < 1e-12);
            for (b, vb) in basis.iter().enumerate() {
                let mut inner = c(0.0, 0.0);
                for (x, y) in va.iter().zip(vb.iter()) {
                    inner += x.conj() * y;
                }
                if a == b {
                    assert!((inner.norm() - 1.0).abs() < 1e-12);
                } else {
                    assert!(inner.norm() < 1e-12, "{} basis not orthogonal", code.name());
                }
            }
            for s in code.stabilizers() {
                let mut image = va.clone();
                apply_pauli_operator(&mut image, s);
                assert!(phase_error(va, &image) < 1e-9);
            }
        }
    }
}

#[test]
fn statevector_simulator_agrees_on_lowered_prep() {
    // Sanity check that the lowered prep circuit is unitary and runs.
    let code = StabilizerCode::steane().unwrap();
    let layout = QecLayout::new(code, 1).unwrap();
    let mut p = LogicalCircuit::new(1, 0);
    p.prep_z(0).unwrap();
    let lowered = lower(&p, &layout).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let run = qcc_sim::run_statevector(&lowered.circuit, &mut rng).unwrap();
    assert!((run.state.norm_sqr() - 1.0).abs() < 1e-9);
    let _ = StateVector::zero_state(1);
    let _ = Circuit::new(1, 0);
}

#[test]
fn y_measurement_is_consistent_with_post_measurement_state() {
    // Y outcomes after prep_z + H are random; check the recorded bit matches
    // the decoded post-measurement state's Y expectation instead.
    let code = StabilizerCode::steane().unwrap();
    let layout = QecLayout::new(code, 1).unwrap();
    let mut p = LogicalCircuit::new(1, 1);
    p.prep_z(0).unwrap();
    p.add_gate(LKind::H, 0).unwrap();
    p.measure(LKind::MeasureY, 0, 0).unwrap();
    let lowered = lower(&p, &layout).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(21);
    let run = qcc_sim::run_statevector(&lowered.circuit, &mut rng).unwrap();
    let bit = run
        .outcomes
        .iter()
        .find(|o| o.clbit == 0)
        .expect("logical outcome")
        .outcome;
    let bases = block_bases(layout.code(), layout.num_blocks());
    let decoded = decode_logical(run.state.amplitudes(), &layout, &bases);
    let mut y_image = decoded.clone();
    apply_1q(&mut y_image, 0, mat_y());
    let mut expectation = c(0.0, 0.0);
    for (a, b) in decoded.iter().zip(y_image.iter()) {
        expectation += a.conj() * b;
    }
    let expected = if bit { -1.0 } else { 1.0 };
    assert!(
        (expectation.re - expected).abs() < 1e-8 && expectation.im.abs() < 1e-8,
        "Y expectation {} does not match recorded bit {bit}",
        expectation.re
    );
}

#[test]
fn pauli_product_measurement_across_two_blocks() {
    let code = StabilizerCode::repetition(3).unwrap();
    // Z0 Z1 = -1 after flipping logical 0.
    let mut p = LogicalCircuit::new(2, 1);
    p.prep_z(0).unwrap();
    p.prep_z(1).unwrap();
    p.add_gate(LKind::X, 0).unwrap();
    p.measure_pauli(&[(0, PauliLabel::Z), (1, PauliLabel::Z)], 0)
        .unwrap();
    check_program(code.clone(), 2, &p, 12);
    // X0 X1 = +1 after preparing both in |+>.
    let mut p = LogicalCircuit::new(2, 1);
    p.prep_x(0).unwrap();
    p.prep_x(1).unwrap();
    p.measure_pauli(&[(0, PauliLabel::X), (1, PauliLabel::X)], 0)
        .unwrap();
    check_program(code, 2, &p, 13);
}

#[test]
fn t_lowering_on_steane_builds_a_valid_circuit() {
    // Full dense simulation of two Steane blocks (28 qubits) is infeasible;
    // the repetition-code test below checks the T semantics end to end.
    let code = StabilizerCode::steane().unwrap();
    let layout = QecLayout::with_scratch_blocks(code, 1, 1).unwrap();
    let mut p = LogicalCircuit::new(1, 0);
    p.prep_z(0).unwrap();
    p.add_gate(LKind::H, 0).unwrap();
    p.add_gate(LKind::T, 0).unwrap();
    p.add_gate(LKind::Tdg, 0).unwrap();
    let lowered = lower(&p, &layout).unwrap();
    lowered.circuit.validate().unwrap();
    let physical_t = lowered
        .circuit
        .iter()
        .filter(|node| {
            matches!(
                node.op.as_gate(),
                Some(qcc_core::GateKind::T | qcc_core::GateKind::Tdg)
            )
        })
        .count();
    assert_eq!(physical_t, 2, "each logical T injects one physical T");
}

#[test]
fn t_matches_logical_gates_on_repetition() {
    let code = StabilizerCode::repetition(3).unwrap();
    let layout = QecLayout::with_scratch_blocks(code, 1, 1).unwrap();
    for (sequence, seed) in [
        (vec![LKind::T], 41u64),
        (vec![LKind::Tdg], 42),
        (vec![LKind::T, LKind::T], 43),
        (vec![LKind::T, LKind::T, LKind::T, LKind::T], 44),
    ] {
        let mut p = LogicalCircuit::new(1, 0);
        p.prep_x(0).unwrap();
        for gate in &sequence {
            p.add_gate(*gate, 0).unwrap();
        }
        check_program_with_layout(layout.clone(), &p, seed);
    }
}
