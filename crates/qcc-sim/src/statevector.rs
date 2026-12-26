//! Dense statevector simulator.
//!
//! Qubit `q` corresponds to bit `q` of the basis-state index (little-endian
//! qubit ordering). Two-qubit gates follow the matrix convention documented in
//! `qcc_core::gate`.

use crate::SimError;
use num_complex::Complex64;
use qcc_core::{C64, Circuit, GateKind, GateMatrix, gate_matrix};
use rand::Rng;

const MAX_QUBITS: u32 = 30;

/// Dense statevector of `num_qubits` qubits.
#[derive(Clone, Debug)]
pub struct StateVector {
    num_qubits: u32,
    amps: Vec<C64>,
}

/// Record of one measurement performed during simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeasurementOutcome {
    pub qubit: u32,
    pub clbit: u32,
    pub outcome: bool,
}

/// Result of simulating a circuit on the statevector simulator.
#[derive(Clone, Debug)]
pub struct Simulation {
    pub state: StateVector,
    pub outcomes: Vec<MeasurementOutcome>,
}

impl StateVector {
    /// The all-zero state `|0...0>`.
    ///
    /// # Panics
    /// Panics if `num_qubits > 30`.
    pub fn zero_state(num_qubits: u32) -> Self {
        assert!(
            num_qubits <= MAX_QUBITS,
            "statevector simulation supports at most {MAX_QUBITS} qubits"
        );
        let dim = 1usize << num_qubits;
        let mut amps = vec![Complex64::new(0.0, 0.0); dim];
        amps[0] = Complex64::new(1.0, 0.0);
        Self { num_qubits, amps }
    }

    /// The computational basis state `|index>`.
    pub fn basis_state(num_qubits: u32, index: usize) -> Self {
        let mut sv = Self::zero_state(num_qubits);
        sv.set_basis_state(index);
        sv
    }

    /// Number of qubits.
    pub fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    /// All amplitudes, indexed by basis state.
    pub fn amplitudes(&self) -> &[C64] {
        &self.amps
    }

    /// Amplitude of one basis state.
    pub fn amplitude(&self, index: usize) -> C64 {
        self.amps[index]
    }

    /// Squared norm of the state.
    pub fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(|a| a.norm_sqr()).sum()
    }

    /// Reset to the computational basis state `|index>`.
    pub fn set_basis_state(&mut self, index: usize) {
        self.amps.fill(Complex64::new(0.0, 0.0));
        self.amps[index] = Complex64::new(1.0, 0.0);
    }

    /// Probability of measuring `1` on `qubit`.
    pub fn probability_one(&self, qubit: u32) -> f64 {
        let mask = 1usize << qubit;
        let p1: f64 = self
            .amps
            .iter()
            .enumerate()
            .filter(|(i, _)| i & mask != 0)
            .map(|(_, a)| a.norm_sqr())
            .sum();
        p1.clamp(0.0, 1.0)
    }

    /// Apply a unitary gate.
    pub fn apply_gate(
        &mut self,
        kind: GateKind,
        qubits: &[u32],
        params: &[f64],
    ) -> Result<(), SimError> {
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
        match gate_matrix(kind, params) {
            GateMatrix::One(m) => self.apply_1q(qubits[0], &m),
            GateMatrix::Two(m) => self.apply_2q(qubits[0], qubits[1], &m),
        }
        Ok(())
    }

    fn apply_1q(&mut self, q: u32, m: &[[C64; 2]; 2]) {
        let stride = 1usize << q;
        let block = stride << 1;
        let dim = self.amps.len();
        let mut base = 0;
        while base < dim {
            for off in 0..stride {
                let i0 = base + off;
                let i1 = i0 + stride;
                let a0 = self.amps[i0];
                let a1 = self.amps[i1];
                self.amps[i0] = m[0][0] * a0 + m[0][1] * a1;
                self.amps[i1] = m[1][0] * a0 + m[1][1] * a1;
            }
            base += block;
        }
    }

    fn apply_2q(&mut self, qa: u32, qb: u32, m: &[[C64; 4]; 4]) {
        let ia = 1usize << qa;
        let ib = 1usize << qb;
        let mask = ia | ib;
        let dim = self.amps.len();
        for i in 0..dim {
            if i & mask != 0 {
                continue;
            }
            // Row index = 2 * bit_a + bit_b.
            let idx = [i, i | ib, i | ia, i | ia | ib];
            let v = [
                self.amps[idx[0]],
                self.amps[idx[1]],
                self.amps[idx[2]],
                self.amps[idx[3]],
            ];
            for (r, &ir) in idx.iter().enumerate() {
                let mut acc = C64::new(0.0, 0.0);
                for (c, &vc) in v.iter().enumerate() {
                    acc += m[r][c] * vc;
                }
                self.amps[ir] = acc;
            }
        }
    }

    /// Measure `qubit` in the computational basis, collapsing the state.
    ///
    /// Consumes exactly one `f64` RNG draw, even when the outcome is
    /// deterministic, so that RNG streams line up with the stabilizer
    /// simulator.
    pub fn measure(&mut self, qubit: u32, rng: &mut impl Rng) -> bool {
        let p1 = self.probability_one(qubit);
        let u: f64 = rng.random();
        let outcome = u < p1;
        let mask = 1usize << qubit;
        let keep = if outcome { p1 } else { 1.0 - p1 };
        if keep > 0.0 {
            let scale = 1.0 / keep.sqrt();
            for (i, a) in self.amps.iter_mut().enumerate() {
                let bit = i & mask != 0;
                if bit == outcome {
                    *a *= scale;
                } else {
                    *a = C64::new(0.0, 0.0);
                }
            }
        }
        outcome
    }

    /// Measure `qubit` and, if the outcome is `1`, flip it with `X`.
    pub fn reset(&mut self, qubit: u32, rng: &mut impl Rng) {
        if self.measure(qubit, rng) {
            let x = [
                [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
                [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            ];
            self.apply_1q(qubit, &x);
        }
    }
}

/// Run `circuit` on the statevector simulator starting from `|0...0>`.
///
/// Tracks classical bits written by measurements and honours `if` guards.
/// Nodes inside a skipped region are not executed and consume no randomness.
pub fn run_statevector(circuit: &Circuit, rng: &mut impl Rng) -> Result<Simulation, SimError> {
    let mut state = StateVector::zero_state(circuit.num_qubits());
    let mut clbits = vec![false; circuit.num_clbits() as usize];
    let outcomes = run_statevector_segment(&mut state, &mut clbits, circuit, rng)?;
    Ok(Simulation { state, outcomes })
}

/// Run one fragment of a circuit on an existing statevector.
///
/// `state` must have the same width as `circuit`, and `clbits` must cover
/// every classical bit the fragment reads or writes. Fragments must not split
/// an `if ... endif` region: guard tracking is local to the call. This is the
/// segment primitive a simulated controller uses to intervene between rounds.
pub fn run_statevector_segment(
    state: &mut StateVector,
    clbits: &mut [bool],
    circuit: &Circuit,
    rng: &mut impl Rng,
) -> Result<Vec<MeasurementOutcome>, SimError> {
    run_statevector_segment_with(state, clbits, circuit, rng, None)
}

/// Like [`run_statevector_segment`], but invokes `handler` at every `decode`
/// node (outside skipped guarded regions) and applies the correction gates
/// it returns before continuing.
pub fn run_statevector_segment_with(
    state: &mut StateVector,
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
