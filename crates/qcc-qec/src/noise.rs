//! Fault injection: stochastic Pauli noise on physical circuits.
//!
//! A [`NoiseModel`] assigns error rates to every location of a circuit. Two
//! interfaces are provided:
//!
//! * [`sample_faults`] samples a [`Fault`] list without simulating; this is
//!   useful for fault-count statistics and for decoder experiments.
//! * [`run_noisy`] runs the circuit on the statevector simulator with faults
//!   injected in-line (the same seeded noise for analysis).
//! * [`run_noisy_segment`] runs one fragment on a caller-owned state, which
//!   is the primitive for simulated decode/correct loops.
//!
//! # Noise semantics
//!
//! * After every one-qubit gate, a non-identity Pauli is applied with
//!   probability `depolarize_1q` (uniform over X, Y, Z); after every two-qubit
//!   gate, one of the 15 non-identity two-qubit Paulis with probability
//!   `depolarize_2q`.
//! * `bit_flip` / `phase_flip` independently apply X / Z to every qubit
//!   operand of a gate.
//! * `measurement_flip` inverts the **reported** outcome of a measurement
//!   while the quantum state collapses to the true outcome (the realistic
//!   model).
//! * `reset_flip` applies X after a reset with that probability.
//!
//! Operations inside a classically guarded region that is not executed
//! receive no faults, and `if`/`endif`/`barrier` markers receive none.

use qcc_core::{Circuit, GateKind, NodeId};
use qcc_sim::{
    DecodeEvent, DecodeHandler, MeasurementOutcome, SimError, StabilizerState, StateVector,
};
use rand::Rng;
use std::fmt;

/// Error rates for fault injection.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoiseModel {
    /// Depolarizing probability after each one-qubit gate.
    pub depolarize_1q: f64,
    /// Depolarizing probability after each two-qubit gate.
    pub depolarize_2q: f64,
    /// Independent X error probability on every gate operand.
    pub bit_flip: f64,
    /// Independent Z error probability on every gate operand.
    pub phase_flip: f64,
    /// Probability that a measurement reports the wrong outcome.
    pub measurement_flip: f64,
    /// Probability of an X error after a reset.
    pub reset_flip: f64,
}

impl NoiseModel {
    /// The noiseless model.
    pub fn none() -> Self {
        Self::default()
    }

    /// Uniform depolarizing noise with probability `p` on every gate, plus
    /// measurement and reset errors of the same rate.
    pub fn uniform(p: f64) -> Self {
        Self {
            depolarize_1q: p,
            depolarize_2q: p,
            bit_flip: 0.0,
            phase_flip: 0.0,
            measurement_flip: p,
            reset_flip: p,
        }
    }

    /// Set the one-qubit depolarizing rate.
    pub fn with_depolarize_1q(mut self, p: f64) -> Self {
        self.depolarize_1q = p;
        self
    }

    /// Set the two-qubit depolarizing rate.
    pub fn with_depolarize_2q(mut self, p: f64) -> Self {
        self.depolarize_2q = p;
        self
    }

    /// Set the bit-flip rate.
    pub fn with_bit_flip(mut self, p: f64) -> Self {
        self.bit_flip = p;
        self
    }

    /// Set the phase-flip rate.
    pub fn with_phase_flip(mut self, p: f64) -> Self {
        self.phase_flip = p;
        self
    }

    /// Set the measurement-error rate.
    pub fn with_measurement_flip(mut self, p: f64) -> Self {
        self.measurement_flip = p;
        self
    }

    /// Set the reset-error rate.
    pub fn with_reset_flip(mut self, p: f64) -> Self {
        self.reset_flip = p;
        self
    }

    /// Whether every rate is zero.
    pub fn is_noiseless(&self) -> bool {
        *self == Self::none()
    }

    /// Validate that every rate lies in `[0, 1]`.
    pub fn validate(&self) -> Result<(), NoiseError> {
        for (name, value) in [
            ("depolarize_1q", self.depolarize_1q),
            ("depolarize_2q", self.depolarize_2q),
            ("bit_flip", self.bit_flip),
            ("phase_flip", self.phase_flip),
            ("measurement_flip", self.measurement_flip),
            ("reset_flip", self.reset_flip),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(NoiseError::InvalidRate { name, value });
            }
        }
        Ok(())
    }
}

/// Errors from noisy simulation.
#[derive(Clone, Debug, PartialEq)]
pub enum NoiseError {
    /// A noise rate is outside `[0, 1]` (or NaN).
    InvalidRate { name: &'static str, value: f64 },
    /// The underlying statevector simulation failed.
    Sim(SimError),
}

impl fmt::Display for NoiseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NoiseError::InvalidRate { name, value } => {
                write!(f, "noise rate {name} = {value} is outside [0, 1]")
            }
            NoiseError::Sim(e) => write!(f, "simulation error: {e}"),
        }
    }
}

impl std::error::Error for NoiseError {}

impl From<SimError> for NoiseError {
    fn from(e: SimError) -> Self {
        NoiseError::Sim(e)
    }
}

/// One injected fault at one circuit location.
#[derive(Clone, Debug, PartialEq)]
pub struct Fault {
    /// The node the fault follows (or coincides with, for measurement/reset).
    pub node: NodeId,
    /// What went wrong.
    pub kind: FaultKind,
}

/// The kind of an injected fault.
#[derive(Clone, Debug, PartialEq)]
pub enum FaultKind {
    /// A Pauli error on the listed physical qubits.
    Pauli(Vec<(u32, char)>),
    /// The measurement outcome written to `clbit` was inverted.
    MeasurementFlip { clbit: u32 },
    /// An X error after a reset of `qubit`.
    ResetFlip { qubit: u32 },
}

fn sample_pauli(rng: &mut impl Rng) -> Option<char> {
    match rng.random_range(0..3) {
        0 => Some('X'),
        1 => Some('Y'),
        _ => Some('Z'),
    }
}

fn sample_pauli_weight(rng: &mut impl Rng, weight: usize) -> Vec<(usize, char)> {
    // Uniform over the 4^weight - 1 non-identity Paulis on `weight` qubits.
    let total = 4usize.pow(weight as u32) - 1;
    let mut choice = rng.random_range(0..total) + 1;
    let mut out = Vec::with_capacity(weight);
    for slot in 0..weight {
        let label = choice % 4;
        choice /= 4;
        let ch = match label {
            1 => 'X',
            2 => 'Z',
            3 => 'Y',
            _ => 'I',
        };
        if ch != 'I' {
            out.push((slot, ch));
        }
    }
    out
}

fn sample_gate_faults(model: &NoiseModel, qubits: &[u32], rng: &mut impl Rng) -> Option<FaultKind> {
    let mut paulis: Vec<(u32, char)> = Vec::new();
    if qubits.len() == 1 {
        if model.depolarize_1q > 0.0 && rng.random::<f64>() < model.depolarize_1q {
            if let Some(ch) = sample_pauli(rng) {
                paulis.push((qubits[0], ch));
            }
        }
    } else if qubits.len() == 2
        && model.depolarize_2q > 0.0
        && rng.random::<f64>() < model.depolarize_2q
    {
        for (slot, ch) in sample_pauli_weight(rng, 2) {
            paulis.push((qubits[slot], ch));
        }
    }
    for &q in qubits {
        if model.bit_flip > 0.0 && rng.random::<f64>() < model.bit_flip {
            paulis.push((q, 'X'));
        }
        if model.phase_flip > 0.0 && rng.random::<f64>() < model.phase_flip {
            paulis.push((q, 'Z'));
        }
    }
    if paulis.is_empty() {
        None
    } else {
        Some(FaultKind::Pauli(paulis))
    }
}

/// Sample faults for `circuit` without simulating it.
pub fn sample_faults(
    circuit: &Circuit,
    model: &NoiseModel,
    rng: &mut impl Rng,
) -> Result<Vec<Fault>, NoiseError> {
    model.validate()?;
    let mut faults = Vec::new();
    for node in circuit.iter() {
        if node.op.as_gate().is_some() {
            if let Some(fault) = sample_gate_faults(model, node.qubits, rng) {
                faults.push(Fault {
                    node: node.id,
                    kind: fault,
                });
            }
        } else if node.is_measure() {
            if model.measurement_flip > 0.0 && rng.random::<f64>() < model.measurement_flip {
                faults.push(Fault {
                    node: node.id,
                    kind: FaultKind::MeasurementFlip {
                        clbit: node.clbits[0],
                    },
                });
            }
        } else if node.is_reset()
            && model.reset_flip > 0.0
            && rng.random::<f64>() < model.reset_flip
        {
            faults.push(Fault {
                node: node.id,
                kind: FaultKind::ResetFlip {
                    qubit: node.qubits[0],
                },
            });
        }
    }
    Ok(faults)
}

/// Result of a noisy simulation.
#[derive(Clone, Debug)]
pub struct NoisySimulation {
    /// Final statevector.
    pub state: StateVector,
    /// Recorded measurement outcomes (reported, i.e. after measurement flips).
    pub outcomes: Vec<MeasurementOutcome>,
    /// Every injected fault in execution order.
    pub faults: Vec<Fault>,
}

fn apply_pauli(state: &mut StateVector, qubit: u32, ch: char) {
    let kind = match ch {
        'X' => GateKind::X,
        'Y' => GateKind::Y,
        'Z' => GateKind::Z,
        _ => return,
    };
    state
        .apply_gate(kind, &[qubit], &[])
        .expect("Pauli gates are valid on any statevector");
}

/// Result of one noisy segment: the outcomes and injected faults from that
/// fragment only (the quantum/classical state itself is carried by the
/// caller-owned `state`/`clbits`).
#[derive(Clone, Debug)]
pub struct NoisySegment {
    /// Recorded measurement outcomes (reported, after measurement flips).
    pub outcomes: Vec<MeasurementOutcome>,
    /// Every fault injected while running this fragment, in execution order.
    pub faults: Vec<Fault>,
}

/// Run `circuit` with stochastic faults from `model` on the statevector
/// simulator, tracking classical bits and `if` guards exactly like
/// [`qcc_sim::run_statevector`].
pub fn run_noisy(
    circuit: &Circuit,
    model: &NoiseModel,
    rng: &mut impl Rng,
) -> Result<NoisySimulation, NoiseError> {
    model.validate()?;
    let mut state = StateVector::zero_state(circuit.num_qubits());
    let mut clbits = vec![false; circuit.num_clbits() as usize];
    let segment = run_noisy_segment(&mut state, &mut clbits, circuit, model, rng)?;
    Ok(NoisySimulation {
        state,
        outcomes: segment.outcomes,
        faults: segment.faults,
    })
}

/// Run one fragment of `circuit` with faults on an existing state.
///
/// `state` must have the same width as `circuit`, and `clbits` must cover
/// every classical bit the fragment reads or writes. Fragments must not split
/// an `if ... endif` region. This is the primitive a simulated
/// controller/codec loop uses to intervene between syndrome rounds: run a
/// segment, decode, apply a correction, then continue with the same state.
pub fn run_noisy_segment(
    state: &mut StateVector,
    clbits: &mut [bool],
    circuit: &Circuit,
    model: &NoiseModel,
    rng: &mut impl Rng,
) -> Result<NoisySegment, NoiseError> {
    run_noisy_segment_with(state, clbits, circuit, model, rng, None)
}

/// Like [`run_noisy_segment`], but invokes `handler` at every `decode` node
/// and applies the correction gates it returns. Correction gates are
/// classical control actions: they are applied fault-free.
pub fn run_noisy_segment_with(
    state: &mut StateVector,
    clbits: &mut [bool],
    circuit: &Circuit,
    model: &NoiseModel,
    rng: &mut impl Rng,
    mut handler: Option<&mut dyn DecodeHandler>,
) -> Result<NoisySegment, NoiseError> {
    model.validate()?;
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
    let mut faults = Vec::new();
    let mut since_decode: Vec<MeasurementOutcome> = Vec::new();
    let mut skip_depth = 0usize;
    for node in circuit.iter() {
        if node.op.is_if() {
            if skip_depth > 0 {
                skip_depth += 1;
            } else if let Some(cond) = node.condition {
                if !qcc_sim::condition_holds(&cond, clbits) {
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
        if let Some(kind) = node.op.as_gate() {
            state.apply_gate(kind, node.qubits, node.params)?;
            if let Some(fault) = sample_gate_faults(model, node.qubits, rng) {
                if let FaultKind::Pauli(ref paulis) = fault {
                    for &(q, ch) in paulis {
                        apply_pauli(state, q, ch);
                    }
                }
                faults.push(Fault {
                    node: node.id,
                    kind: fault,
                });
            }
        } else if node.is_measure() {
            let q = node.qubits[0];
            let c = node.clbits[0];
            let true_outcome = state.measure(q, rng);
            let flipped =
                model.measurement_flip > 0.0 && rng.random::<f64>() < model.measurement_flip;
            let reported = true_outcome ^ flipped;
            if flipped {
                faults.push(Fault {
                    node: node.id,
                    kind: FaultKind::MeasurementFlip { clbit: c },
                });
            }
            clbits[c as usize] = reported;
            let record = MeasurementOutcome {
                qubit: q,
                clbit: c,
                outcome: reported,
            };
            outcomes.push(record);
            since_decode.push(record);
        } else if node.is_reset() {
            let q = node.qubits[0];
            state.reset(q, rng);
            if model.reset_flip > 0.0 && rng.random::<f64>() < model.reset_flip {
                apply_pauli(state, q, 'X');
                faults.push(Fault {
                    node: node.id,
                    kind: FaultKind::ResetFlip { qubit: q },
                });
            }
        } else if node.is_barrier() {
            // Compiler fence only.
        } else if node.is_decode() {
            if let Some(h) = handler.as_deref_mut() {
                let event = DecodeEvent {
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
            unreachable!("unknown opcode in validated circuit");
        }
    }
    Ok(NoisySegment { outcomes, faults })
}

/// Result of a noisy simulation on the stabilizer simulator.
#[derive(Clone, Debug)]
pub struct NoisyStabilizerSimulation {
    /// Final stabilizer tableau.
    pub state: StabilizerState,
    /// Recorded measurement outcomes (reported, i.e. after measurement flips).
    pub outcomes: Vec<MeasurementOutcome>,
    /// Every injected fault in execution order.
    pub faults: Vec<Fault>,
}

/// Run `circuit` with stochastic faults from `model` on the stabilizer
/// simulator, tracking classical bits and `if` guards exactly like
/// [`run_noisy`]. Only Clifford circuits are supported.
///
/// Fault sampling and RNG consumption mirror the statevector runner, so for a
/// Clifford circuit the same seed yields the same `outcomes` and `faults` in
/// both simulators.
pub fn run_noisy_stabilizer(
    circuit: &Circuit,
    model: &NoiseModel,
    rng: &mut impl Rng,
) -> Result<NoisyStabilizerSimulation, NoiseError> {
    model.validate()?;
    let mut state = StabilizerState::new(circuit.num_qubits());
    let mut clbits = vec![false; circuit.num_clbits() as usize];
    let segment =
        run_noisy_stabilizer_segment_with(&mut state, &mut clbits, circuit, model, rng, None)?;
    Ok(NoisyStabilizerSimulation {
        state,
        outcomes: segment.outcomes,
        faults: segment.faults,
    })
}

/// Run one fragment of a Clifford circuit with faults on an existing
/// stabilizer state.
///
/// `state` must have the same width as `circuit`, and `clbits` must cover
/// every classical bit the fragment reads or writes. Fragments must not split
/// an `if ... endif` region. This is the stabilizer counterpart of
/// [`run_noisy_segment`] for scalable memory experiments.
pub fn run_noisy_stabilizer_segment(
    state: &mut StabilizerState,
    clbits: &mut [bool],
    circuit: &Circuit,
    model: &NoiseModel,
    rng: &mut impl Rng,
) -> Result<NoisySegment, NoiseError> {
    run_noisy_stabilizer_segment_with(state, clbits, circuit, model, rng, None)
}

/// Like [`run_noisy_stabilizer_segment`], but invokes `handler` at every
/// `decode` node and applies the correction gates it returns.
///
/// Noise semantics match [`run_noisy_segment_with`]: gate faults are Pauli
/// errors applied after the gate, measurement flips invert only the reported
/// outcome, reset flips apply X after the reset, and corrections are applied
/// fault-free.
pub fn run_noisy_stabilizer_segment_with(
    state: &mut StabilizerState,
    clbits: &mut [bool],
    circuit: &Circuit,
    model: &NoiseModel,
    rng: &mut impl Rng,
    mut handler: Option<&mut dyn DecodeHandler>,
) -> Result<NoisySegment, NoiseError> {
    model.validate()?;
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
    let mut faults = Vec::new();
    let mut since_decode: Vec<MeasurementOutcome> = Vec::new();
    let mut skip_depth = 0usize;
    for node in circuit.iter() {
        if node.op.is_if() {
            if skip_depth > 0 {
                skip_depth += 1;
            } else if let Some(cond) = node.condition {
                if !qcc_sim::condition_holds(&cond, clbits) {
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
        if let Some(kind) = node.op.as_gate() {
            state.apply_gate(kind, node.qubits, node.params)?;
            if let Some(fault) = sample_gate_faults(model, node.qubits, rng) {
                if let FaultKind::Pauli(ref paulis) = fault {
                    for &(q, ch) in paulis {
                        let kind = match ch {
                            'X' => GateKind::X,
                            'Y' => GateKind::Y,
                            'Z' => GateKind::Z,
                            _ => continue,
                        };
                        state.apply_gate(kind, &[q], &[])?;
                    }
                }
                faults.push(Fault {
                    node: node.id,
                    kind: fault,
                });
            }
        } else if node.is_measure() {
            let q = node.qubits[0];
            let c = node.clbits[0];
            let true_outcome = state.measure(q, rng);
            let flipped =
                model.measurement_flip > 0.0 && rng.random::<f64>() < model.measurement_flip;
            let reported = true_outcome ^ flipped;
            if flipped {
                faults.push(Fault {
                    node: node.id,
                    kind: FaultKind::MeasurementFlip { clbit: c },
                });
            }
            clbits[c as usize] = reported;
            let record = MeasurementOutcome {
                qubit: q,
                clbit: c,
                outcome: reported,
            };
            outcomes.push(record);
            since_decode.push(record);
        } else if node.is_reset() {
            let q = node.qubits[0];
            state.reset(q, rng);
            if model.reset_flip > 0.0 && rng.random::<f64>() < model.reset_flip {
                state.apply_gate(GateKind::X, &[q], &[])?;
                faults.push(Fault {
                    node: node.id,
                    kind: FaultKind::ResetFlip { qubit: q },
                });
            }
        } else if node.is_barrier() {
            // Compiler fence only.
        } else if node.is_decode() {
            if let Some(h) = handler.as_deref_mut() {
                let event = DecodeEvent {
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
            unreachable!("unknown opcode in validated circuit");
        }
    }
    Ok(NoisySegment { outcomes, faults })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;

    #[test]
    fn model_validation_and_builders() {
        let m = NoiseModel::uniform(0.1)
            .with_depolarize_1q(0.2)
            .with_bit_flip(0.3)
            .with_phase_flip(0.4)
            .with_measurement_flip(0.5)
            .with_reset_flip(0.6);
        assert_eq!(m.depolarize_1q, 0.2);
        assert_eq!(m.depolarize_2q, 0.1);
        assert_eq!(m.bit_flip, 0.3);
        assert_eq!(m.phase_flip, 0.4);
        assert_eq!(m.measurement_flip, 0.5);
        assert_eq!(m.reset_flip, 0.6);
        m.validate().unwrap();
        assert!(!m.is_noiseless());
        assert!(NoiseModel::none().is_noiseless());
        assert!(matches!(
            NoiseModel::uniform(1.5).validate(),
            Err(NoiseError::InvalidRate { .. })
        ));
        assert!(matches!(
            NoiseModel {
                bit_flip: f64::NAN,
                ..NoiseModel::none()
            }
            .validate(),
            Err(NoiseError::InvalidRate { .. })
        ));
        let e = NoiseError::InvalidRate {
            name: "bit_flip",
            value: 2.0,
        };
        assert!(e.to_string().contains("bit_flip"));
    }

    #[test]
    fn sampling_is_deterministic() {
        use qcc_core::Condition;
        let mut circuit = Circuit::new(2, 1);
        for _ in 0..20 {
            circuit.add_gate(GateKind::H, &[0], &[]);
            circuit.add_gate(GateKind::Cx, &[0, 1], &[]);
        }
        circuit.add_if(Condition {
            offset: 0,
            width: 1,
            value: 1,
        });
        for _ in 0..20 {
            circuit.add_gate(GateKind::H, &[0], &[]);
        }
        circuit.add_end_if();
        let model = NoiseModel::uniform(1.0);
        let mut a = ChaCha8Rng::seed_from_u64(5);
        let mut b = ChaCha8Rng::seed_from_u64(5);
        let fa = sample_faults(&circuit, &model, &mut a).unwrap();
        let fb = sample_faults(&circuit, &model, &mut b).unwrap();
        assert_eq!(fa, fb);
        // 20 H + 20 CX outside the guard + 20 guarded H = 60 potential faults.
        assert_eq!(fa.len(), 60);
        let mut c = ChaCha8Rng::seed_from_u64(6);
        let fc = sample_faults(&circuit, &model, &mut c).unwrap();
        assert_ne!(fa, fc);
    }
}
