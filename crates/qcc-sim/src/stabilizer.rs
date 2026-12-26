//! Aaronson–Gottesman stabilizer tableau simulator.
//!
//! The tableau has `2n` rows: rows `0..n` are destabilizers and rows `n..2n`
//! are stabilizers. Each row is stored as bit-packed `x` and `z` vectors plus
//! a sign bit `r`. Gates are the standard CHP updates; measurement handles
//! both the random (row-sum) and deterministic cases in O(n) word operations.

use crate::{MeasurementOutcome, SimError};
use qcc_core::{Circuit, GateKind};
use rand::Rng;

/// Stabilizer tableau for `num_qubits` qubits.
#[derive(Clone, Debug)]
pub struct StabilizerState {
    num_qubits: u32,
    words: usize,
    /// `2n` rows of `words` 64-bit words, X part.
    x: Vec<u64>,
    /// `2n` rows of `words` 64-bit words, Z part.
    z: Vec<u64>,
    /// Sign bits for the `2n` rows (`1` means negative).
    r: Vec<u8>,
}

/// Result of simulating a circuit on the stabilizer simulator.
#[derive(Clone, Debug)]
pub struct StabilizerSimulation {
    pub state: StabilizerState,
    pub outcomes: Vec<MeasurementOutcome>,
}

/// Per-qubit contribution to the sign correction when multiplying two
/// Hermitian Paulis in the `(x, z) -> {I, X, Z, Y}` convention.
///
/// Rows represent `(-1)^r H(x, z)` with `H(x, z) = i^{x.z} X^x Z^z`, so
/// `H(1,1) = Y`. For two commuting rows, `T = sum_q term` is even and the
/// product picks up an extra sign `(-1)^(T/2)` on top of `(-1)^(r1 ^ r2)`.
/// That extra sign must be counted explicitly; it is zero for some pairs
/// (e.g. `X * Z`) and non-zero for others (e.g. `(Y⊗Y) * (X⊗X)`).
#[inline]
fn pair_phase_term(x1: bool, z1: bool, x2: bool, z2: bool) -> i64 {
    match (x1, z1) {
        (false, false) => 0,
        (true, false) => {
            if z2 {
                if x2 { 1 } else { -1 }
            } else {
                0
            }
        }
        (false, true) => {
            if x2 {
                if z2 { 3 } else { 1 }
            } else {
                0
            }
        }
        (true, true) => 3 * i64::from(x2) + i64::from(z2),
    }
}

impl StabilizerState {
    /// Tableau for the state `|0...0>`.
    pub fn new(num_qubits: u32) -> Self {
        let n = num_qubits as usize;
        let words = n.div_ceil(64);
        let mut st = Self {
            num_qubits,
            words,
            x: vec![0; 2 * n * words],
            z: vec![0; 2 * n * words],
            r: vec![0; 2 * n],
        };
        for k in 0..n {
            // Destabilizer row k: X_k. Stabilizer row n+k: Z_k.
            st.x[k * words + (k >> 6)] |= 1u64 << (k & 63);
            st.z[(n + k) * words + (k >> 6)] |= 1u64 << (k & 63);
        }
        st
    }

    /// Number of qubits.
    pub fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    /// Number of tableau rows (`2 * num_qubits`).
    pub fn num_rows(&self) -> usize {
        self.r.len()
    }

    /// X bit of tableau row `row` on `qubit`.
    pub fn row_x(&self, row: usize, qubit: u32) -> bool {
        let q = qubit as usize;
        self.x[row * self.words + (q >> 6)] & (1u64 << (q & 63)) != 0
    }

    /// Z bit of tableau row `row` on `qubit`.
    pub fn row_z(&self, row: usize, qubit: u32) -> bool {
        let q = qubit as usize;
        self.z[row * self.words + (q >> 6)] & (1u64 << (q & 63)) != 0
    }

    /// Sign bit of tableau row `row` (`true` means `-1`).
    pub fn row_sign(&self, row: usize) -> bool {
        self.r[row] != 0
    }

    #[inline]
    fn get_x(&self, row: usize, q: usize) -> bool {
        self.x[row * self.words + (q >> 6)] & (1u64 << (q & 63)) != 0
    }

    #[inline]
    fn get_z(&self, row: usize, q: usize) -> bool {
        self.z[row * self.words + (q >> 6)] & (1u64 << (q & 63)) != 0
    }

    #[inline]
    fn flip_x(&mut self, row: usize, q: usize) {
        self.x[row * self.words + (q >> 6)] ^= 1u64 << (q & 63);
    }

    #[inline]
    fn flip_z(&mut self, row: usize, q: usize) {
        self.z[row * self.words + (q >> 6)] ^= 1u64 << (q & 63);
    }

    fn clear_row(&mut self, row: usize) {
        for w in 0..self.words {
            self.x[row * self.words + w] = 0;
            self.z[row * self.words + w] = 0;
        }
        self.r[row] = 0;
    }

    fn swap_rows(&mut self, a: usize, b: usize) {
        for w in 0..self.words {
            self.x.swap(a * self.words + w, b * self.words + w);
            self.z.swap(a * self.words + w, b * self.words + w);
        }
        self.r.swap(a, b);
    }

    /// row `i` <- row `i` * row `p`
    ///
    /// Rows are Hermitian Paulis `(-1)^r H(x,z)` with `H(1,1) = Y`, so the
    /// product of two commuting rows can pick up an extra sign beyond
    /// `r_i ^ r_p`. The per-qubit correction terms below count that sign.
    /// It is only needed when both rows are stabilizers: stabilizer rows are
    /// multiplied with stabilizers, and destabilizer signs are never read.
    fn rowsum(&mut self, i: usize, p: usize) {
        let n = self.num_qubits as usize;
        let mut sign = self.r[i] ^ self.r[p];
        if i >= n && p >= n {
            // T = sum_q t_q, always even for commuting rows; the extra sign
            // is (T / 2) mod 2.
            let mut t: i64 = 0;
            for q in 0..n {
                t += pair_phase_term(
                    self.get_x(i, q),
                    self.get_z(i, q),
                    self.get_x(p, q),
                    self.get_z(p, q),
                );
            }
            debug_assert!(t % 2 == 0, "stabilizer rows must commute");
            if (t >> 1) & 1 != 0 {
                sign ^= 1;
            }
        }
        for w in 0..self.words {
            self.x[i * self.words + w] ^= self.x[p * self.words + w];
            self.z[i * self.words + w] ^= self.z[p * self.words + w];
        }
        self.r[i] = sign;
    }

    fn h_gate(&mut self, a: usize) {
        for i in 0..self.num_rows() {
            let xa = self.get_x(i, a);
            let za = self.get_z(i, a);
            if xa && za {
                self.r[i] ^= 1;
            }
            if xa != za {
                self.flip_x(i, a);
                self.flip_z(i, a);
            }
        }
    }

    fn s_gate(&mut self, a: usize) {
        for i in 0..self.num_rows() {
            let xa = self.get_x(i, a);
            let za = self.get_z(i, a);
            if xa && za {
                self.r[i] ^= 1;
            }
            if xa {
                self.flip_z(i, a);
            }
        }
    }

    fn sdg_gate(&mut self, a: usize) {
        for i in 0..self.num_rows() {
            let xa = self.get_x(i, a);
            let za = self.get_z(i, a);
            if xa && !za {
                self.r[i] ^= 1;
            }
            if xa {
                self.flip_z(i, a);
            }
        }
    }

    fn x_gate(&mut self, a: usize) {
        for i in 0..self.num_rows() {
            let za = self.get_z(i, a);
            if za {
                self.r[i] ^= 1;
            }
        }
    }

    fn z_gate(&mut self, a: usize) {
        for i in 0..self.num_rows() {
            let xa = self.get_x(i, a);
            if xa {
                self.r[i] ^= 1;
            }
        }
    }

    fn y_gate(&mut self, a: usize) {
        for i in 0..self.num_rows() {
            let xa = self.get_x(i, a);
            let za = self.get_z(i, a);
            if xa ^ za {
                self.r[i] ^= 1;
            }
        }
    }

    fn cnot_gate(&mut self, a: usize, b: usize) {
        for i in 0..self.num_rows() {
            let xa = self.get_x(i, a);
            let za = self.get_z(i, a);
            let xb = self.get_x(i, b);
            let zb = self.get_z(i, b);
            if xa && zb && (xb == za) {
                self.r[i] ^= 1;
            }
            if xa {
                self.flip_x(i, b);
            }
            if zb {
                self.flip_z(i, a);
            }
        }
    }

    fn cz_gate(&mut self, a: usize, b: usize) {
        self.h_gate(b);
        self.cnot_gate(a, b);
        self.h_gate(b);
    }

    fn swap_gate(&mut self, a: usize, b: usize) {
        self.cnot_gate(a, b);
        self.cnot_gate(b, a);
        self.cnot_gate(a, b);
    }

    /// Apply a Clifford gate.
    pub fn apply_gate(
        &mut self,
        kind: GateKind,
        qubits: &[u32],
        _params: &[f64],
    ) -> Result<(), SimError> {
        if !kind.is_clifford() {
            return Err(SimError::NotClifford(kind));
        }
        if qubits.len() != kind.arity() as usize {
            return Err(SimError::WrongArity {
                op: kind.name(),
                expected: kind.arity(),
                got: qubits.len(),
            });
        }
        for &q in qubits {
            if q >= self.num_qubits {
                return Err(SimError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
        }
        if qubits.len() == 2 && qubits[0] == qubits[1] {
            return Err(SimError::DuplicateQubit { qubit: qubits[0] });
        }
        match kind {
            GateKind::I => {}
            GateKind::H => self.h_gate(qubits[0] as usize),
            GateKind::X => self.x_gate(qubits[0] as usize),
            GateKind::Y => self.y_gate(qubits[0] as usize),
            GateKind::Z => self.z_gate(qubits[0] as usize),
            GateKind::S => self.s_gate(qubits[0] as usize),
            GateKind::Sdg => self.sdg_gate(qubits[0] as usize),
            GateKind::Cx => self.cnot_gate(qubits[0] as usize, qubits[1] as usize),
            GateKind::Cz => self.cz_gate(qubits[0] as usize, qubits[1] as usize),
            GateKind::Swap => self.swap_gate(qubits[0] as usize, qubits[1] as usize),
            _ => return Err(SimError::NotClifford(kind)),
        }
        Ok(())
    }

    /// Measure `qubit` in the computational basis.
    ///
    /// Follows the Aaronson–Gottesman measurement procedure. In the random
    /// case the outcome is drawn from `rng`; in the deterministic case a draw
    /// is still consumed (and discarded) so RNG streams stay aligned with the
    /// statevector simulator.
    pub fn measure(&mut self, qubit: u32, rng: &mut impl Rng) -> bool {
        let a = qubit as usize;
        let n = self.num_qubits as usize;

        let p = (n..2 * n).find(|&i| self.get_x(i, a));
        let Some(p) = p else {
            // All stabilizers commute with Z_a: Z_a = +- prod g_k^{c_k}
            // where c_k = x bit of destabilizer k on a. Accumulate the
            // product of the selected stabilizer rows with exact signs; the
            // naive XOR of row signs is wrong because pairwise Pauli products
            // can carry extra -1 factors.
            let mut acc_x = vec![0u64; self.words];
            let mut acc_z = vec![0u64; self.words];
            let mut outcome = false;
            for k in 0..n {
                if !self.get_x(k, a) {
                    continue;
                }
                let g = n + k;
                outcome ^= self.r[g] != 0;
                let mut t: i64 = 0;
                for q in 0..n {
                    let x1 = acc_x[q >> 6] & (1u64 << (q & 63)) != 0;
                    let z1 = acc_z[q >> 6] & (1u64 << (q & 63)) != 0;
                    t += pair_phase_term(x1, z1, self.get_x(g, q), self.get_z(g, q));
                }
                debug_assert!(t % 2 == 0, "stabilizers must commute");
                if (t >> 1) & 1 != 0 {
                    outcome = !outcome;
                }
                for w in 0..self.words {
                    acc_x[w] ^= self.x[g * self.words + w];
                    acc_z[w] ^= self.z[g * self.words + w];
                }
            }
            let _ = rng.random::<f64>();
            return outcome;
        };

        // Random outcome: eliminate x[a] from every other row.
        for i in 0..2 * n {
            if i != p && self.get_x(i, a) {
                self.rowsum(i, p);
            }
        }
        let outcome = rng.random::<f64>() < 0.5;

        // Swap the chosen stabilizer with its destabilizer, then install
        // (-1)^outcome Z_a as the new stabilizer row p.
        self.swap_rows(p, p - n);
        self.clear_row(p);
        let shift = 1u64 << (a & 63);
        self.z[p * self.words + (a >> 6)] |= shift;
        self.r[p] = u8::from(outcome);
        outcome
    }

    /// Measure `qubit` and flip it if the outcome is `1`.
    pub fn reset(&mut self, qubit: u32, rng: &mut impl Rng) {
        if self.measure(qubit, rng) {
            self.x_gate(qubit as usize);
        }
    }
}

/// Run `circuit` on the stabilizer simulator starting from `|0...0>`.
///
/// Tracks classical bits written by measurements and honours `if` guards
/// (including nested ones). Nodes inside a skipped region are not executed
/// and consume no randomness, matching the statevector simulator.
pub fn run_stabilizer(
    circuit: &Circuit,
    rng: &mut impl Rng,
) -> Result<StabilizerSimulation, SimError> {
    let mut state = StabilizerState::new(circuit.num_qubits());
    let mut clbits = vec![false; circuit.num_clbits() as usize];
    let outcomes = run_stabilizer_segment(&mut state, &mut clbits, circuit, rng)?;
    Ok(StabilizerSimulation { state, outcomes })
}

/// Run one fragment of a circuit on an existing stabilizer state.
///
/// `state` must have the same width as `circuit`, and `clbits` must cover
/// every classical bit the fragment reads or writes. Fragments must not split
/// an `if ... endif` region: guard tracking is local to the call.
pub fn run_stabilizer_segment(
    state: &mut StabilizerState,
    clbits: &mut [bool],
    circuit: &Circuit,
    rng: &mut impl Rng,
) -> Result<Vec<MeasurementOutcome>, SimError> {
    run_stabilizer_segment_with(state, clbits, circuit, rng, None)
}

/// Like [`run_stabilizer_segment`], but invokes `handler` at every `decode`
/// node and applies the correction gates it returns.
pub fn run_stabilizer_segment_with(
    state: &mut StabilizerState,
    clbits: &mut [bool],
    circuit: &Circuit,
    rng: &mut impl Rng,
    mut handler: Option<&mut dyn crate::DecodeHandler>,
) -> Result<Vec<MeasurementOutcome>, SimError> {
    assert_eq!(
        state.num_qubits(),
        circuit.num_qubits(),
        "segment state width must match the fragment"
    );
    assert!(
        clbits.len() >= circuit.num_clbits() as usize,
        "clbit record must cover the fragment"
    );
    let mut outcomes = Vec::new();
    let mut since_decode: Vec<MeasurementOutcome> = Vec::new();
    let mut skip_depth: usize = 0;
    for node in circuit.iter() {
        if node.op.is_if() {
            if skip_depth > 0 {
                skip_depth += 1;
            } else if let Some(cond) = node.condition {
                if !crate::condition_holds(&cond, clbits) {
                    skip_depth = 1;
                }
            }
            continue;
        }
        if node.op.is_end_if() {
            skip_depth = skip_depth.saturating_sub(1);
            continue;
        }
        if skip_depth > 0 {
            continue;
        }
        if let Some(g) = node.op.as_gate() {
            state.apply_gate(g, node.qubits, node.params)?;
        } else if node.op.is_measure() {
            let q = node.qubits[0];
            let outcome = state.measure(q, rng);
            let c = node.clbits[0];
            clbits[c as usize] = outcome;
            let record = MeasurementOutcome {
                qubit: q,
                clbit: c,
                outcome,
            };
            outcomes.push(record);
            since_decode.push(record);
        } else if node.op.is_reset() {
            state.reset(node.qubits[0], rng);
        } else if node.op.is_barrier() {
            // Compiler fence only; no effect on the simulated state.
        } else if node.is_decode() {
            if let Some(h) = handler.as_deref_mut() {
                let event = crate::DecodeEvent {
                    node: node.id,
                    policy: node.cert_policy,
                    qubits: node.qubits.to_vec(),
                    outcomes: std::mem::take(&mut since_decode),
                    clbits: clbits.to_vec(),
                };
                for (kind, qubits, params) in h.on_decode(&event)? {
                    state.apply_gate(kind, &qubits, &params)?;
                }
            } else {
                since_decode.clear();
            }
        } else {
            return Err(SimError::UnsupportedOp(node.op));
        }
    }
    Ok(outcomes)
}
