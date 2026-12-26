//! Program-driven certificate controller on a compiled `decode` node.
//!
//! A three-qubit repetition-code memory circuit is built from IR primitives:
//! an optional injected X, two ancilla-assisted Z-check measurements (clbits
//! 0 and 1), a `decode` node, and the final data readout (clbits 2..4). The
//! `CertController` handler runs at the decode node, reads the syndrome from
//! the measurement record, calls `CertifiedDecoder`, inspects the certificate
//! status/gap and either commits the fast correction, escalates to the strong
//! decoder, or flags the shot (declining to return a correction).
//!
//! The syndrome extraction here is deliberately non-fault-tolerant: the point
//! is the controller loop, not a threshold experiment.

use qcc_certificate::{
    Certificate, CertificateError, CertifiedDecoder, PauliChannel, STATUS_AMBIGUOUS,
    STATUS_OPTIMAL, from_q16_16,
};
use qcc_core::{CertPolicy, Circuit, GateKind};
use qcc_decode::{Decoder, LookupDecoder};
use qcc_qec::noise::{NoiseModel, run_noisy_segment_with};
use qcc_qec::{PauliString, StabilizerCode};
use qcc_sim::{CorrectionGate, DecodeEvent, DecodeHandler, SimError, StateVector};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

const SYNDROME_BITS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq)]
enum LoopPolicy {
    AlwaysCommit,
    CertGated { gap_threshold: f64 },
    AbortOnAmbiguous,
    DeadlineAware { deadline_cycles: u32 },
}

/// Syndrome-valid decoder in the wrong logical class (same pattern used in
/// the certificate unit tests): it exercises the AMBIGUOUS path.
struct WrongClassDecoder {
    inner: LookupDecoder,
    logical_x: PauliString,
}

impl Decoder for WrongClassDecoder {
    fn syndrome_len(&self) -> usize {
        self.inner.syndrome_len()
    }

    fn decode(&self, syndrome: &[bool]) -> Result<PauliString, qcc_decode::DecodeError> {
        let base = self.inner.decode(syndrome)?;
        if syndrome.iter().any(|b| *b) {
            base.mul(&self.logical_x)
                .map_err(|e| qcc_decode::DecodeError::InvalidCode(e.to_string()))
        } else {
            Ok(base)
        }
    }
}

enum FastDecoder {
    Good(CertifiedDecoder<LookupDecoder>),
    WrongClass(CertifiedDecoder<WrongClassDecoder>),
}

impl FastDecoder {
    fn certified(
        &self,
        syndrome: &[bool],
        deadline: u16,
    ) -> Result<(PauliString, Certificate), CertificateError> {
        match self {
            FastDecoder::Good(d) => d.decode_certified(syndrome, deadline),
            FastDecoder::WrongClass(d) => d.decode_certified(syndrome, deadline),
        }
    }
}

struct CertController {
    fast: FastDecoder,
    strong: CertifiedDecoder<LookupDecoder>,
    policy: LoopPolicy,
    base_cost: u32,
    per_bit_cost: u32,
    escalate_cost: u32,
    // Metrics
    calls: usize,
    commits: usize,
    aborts: usize,
    escalations: usize,
    deadline_misses: usize,
    last_status: Option<u8>,
    last_latency: u16,
}

fn correction_gates(correction: &PauliString) -> Vec<CorrectionGate> {
    (0..correction.num_qubits())
        .filter_map(|q| match correction.label(q) {
            'X' => Some((GateKind::X, vec![q as u32], Vec::new())),
            'Z' => Some((GateKind::Z, vec![q as u32], Vec::new())),
            'Y' => Some((GateKind::Y, vec![q as u32], Vec::new())),
            _ => None,
        })
        .collect()
}

impl CertController {
    fn new(code: &StabilizerCode, fast_wrong: bool, policy: LoopPolicy) -> Self {
        let channel = PauliChannel::depolarizing(0.02);
        let fast = if fast_wrong {
            let wrong = WrongClassDecoder {
                inner: LookupDecoder::from_code(code, 1).unwrap(),
                logical_x: code.logical_x()[0].clone(),
            };
            FastDecoder::WrongClass(CertifiedDecoder::new(
                code.clone(),
                channel.clone(),
                wrong,
                1,
            ))
        } else {
            FastDecoder::Good(CertifiedDecoder::new(
                code.clone(),
                channel.clone(),
                LookupDecoder::from_code(code, 1).unwrap(),
                1,
            ))
        };
        let strong = CertifiedDecoder::new(
            code.clone(),
            channel,
            LookupDecoder::from_code(code, 1).unwrap(),
            2,
        );
        Self {
            fast,
            strong,
            policy,
            base_cost: 8,
            per_bit_cost: 2,
            escalate_cost: 64,
            calls: 0,
            commits: 0,
            aborts: 0,
            escalations: 0,
            deadline_misses: 0,
            last_status: None,
            last_latency: 0,
        }
    }
}

impl DecodeHandler for CertController {
    fn on_decode(&mut self, event: &DecodeEvent) -> Result<Vec<CorrectionGate>, SimError> {
        self.calls += 1;
        let syndrome: Vec<bool> = (0..SYNDROME_BITS).map(|i| event.clbits[i]).collect();
        let weight = syndrome.iter().filter(|b| **b).count() as u32;
        let fast_cost = self.base_cost + self.per_bit_cost * weight;

        let (mut correction, cert) = match self.fast.certified(&syndrome, u16::MAX) {
            Ok(pair) => pair,
            Err(_) => {
                self.aborts += 1;
                return Ok(Vec::new());
            }
        };
        self.last_status = Some(cert.status);
        let gap = from_q16_16(cert.gap());
        let ambiguous = cert.status == STATUS_AMBIGUOUS;

        let want_escalate = match self.policy {
            LoopPolicy::AlwaysCommit => false,
            LoopPolicy::CertGated { gap_threshold } => ambiguous || gap > gap_threshold,
            LoopPolicy::AbortOnAmbiguous => false,
            LoopPolicy::DeadlineAware { deadline_cycles } => {
                ambiguous && fast_cost + self.escalate_cost <= deadline_cycles
            }
        };

        if want_escalate {
            self.escalations += 1;
            if let Ok((strong_correction, _cert)) =
                self.strong.decode_certified(&syndrome, u16::MAX)
            {
                correction = strong_correction;
                self.last_latency = (fast_cost + self.escalate_cost).min(u16::MAX as u32) as u16;
            }
        } else if ambiguous {
            match self.policy {
                LoopPolicy::AbortOnAmbiguous => {
                    self.aborts += 1;
                    return Ok(Vec::new());
                }
                LoopPolicy::DeadlineAware { .. } => {
                    self.deadline_misses += 1;
                    return Ok(Vec::new());
                }
                _ => {
                    self.last_latency = fast_cost.min(u16::MAX as u32) as u16;
                }
            }
        } else {
            self.last_latency = fast_cost.min(u16::MAX as u32) as u16;
        }
        self.commits += 1;
        Ok(correction_gates(&correction))
    }
}

fn policy() -> CertPolicy {
    CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 2,
        model_id: 7,
        deadline_cycles: 250,
        gap_threshold_q16: 0,
    }
}

/// Repetition-code memory circuit: data q0..q2, check ancillas q3 (Z0Z1) and
/// q4 (Z1Z2), syndrome clbits 0..1, data readout clbits 2..4.
fn memory_circuit(inject_x: Option<u32>) -> Circuit {
    let mut c = Circuit::new(5, 5);
    if let Some(q) = inject_x {
        c.add_gate(GateKind::X, &[q], &[]);
    }
    for (data, ancilla) in [(0, 3), (1, 3), (1, 4), (2, 4)] {
        c.add_gate(GateKind::Cx, &[data, ancilla], &[]);
    }
    c.add_measure(3, 0);
    c.add_measure(4, 1);
    let p = c.add_cert_policy(policy());
    c.add_decode(p, &[0, 1, 2, 3, 4]);
    c.add_measure(0, 2);
    c.add_measure(1, 3);
    c.add_measure(2, 4);
    c
}

/// Run the circuit with `controller`; returns the clbit record.
fn run(controller: &mut CertController, inject_x: Option<u32>) -> Vec<bool> {
    let circuit = memory_circuit(inject_x);
    let mut state = StateVector::zero_state(5);
    let mut clbits = vec![false; 5];
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    run_noisy_segment_with(
        &mut state,
        &mut clbits,
        &circuit,
        &NoiseModel::none(),
        &mut rng,
        Some(controller),
    )
    .unwrap();
    clbits
}

fn repetition() -> StabilizerCode {
    StabilizerCode::repetition(3).unwrap()
}

#[test]
fn optimal_fast_decode_commits_without_escalation() {
    let code = repetition();
    let mut ctrl = CertController::new(&code, false, LoopPolicy::CertGated { gap_threshold: 0.0 });
    let clbits = run(&mut ctrl, Some(0));
    assert_eq!(ctrl.calls, 1);
    assert_eq!(ctrl.last_status, Some(STATUS_OPTIMAL));
    assert_eq!(ctrl.escalations, 0);
    assert_eq!(ctrl.commits, 1);
    assert_eq!(ctrl.last_latency, 10, "base 8 + 2 per syndrome bit");
    assert!(clbits[0] && !clbits[1], "X on q0 flips check 0 only");
    assert!(!clbits[2], "logical Z readout is 0 after correction");
}

#[test]
fn ambiguous_certificate_triggers_escalation_and_corrects() {
    let code = repetition();
    let mut ctrl = CertController::new(&code, true, LoopPolicy::CertGated { gap_threshold: 0.0 });
    let clbits = run(&mut ctrl, Some(0));
    assert_eq!(ctrl.last_status, Some(STATUS_AMBIGUOUS));
    assert_eq!(ctrl.escalations, 1);
    assert_eq!(ctrl.commits, 1);
    assert_eq!(ctrl.last_latency, 74, "fast 10 + escalation 64");
    assert!(!clbits[2], "escalated decoder restores logical |0>");
}

#[test]
fn always_commit_fails_on_wrong_class_fast_decoder() {
    let code = repetition();
    let mut ctrl = CertController::new(&code, true, LoopPolicy::AlwaysCommit);
    let clbits = run(&mut ctrl, Some(0));
    assert_eq!(ctrl.last_status, Some(STATUS_AMBIGUOUS));
    assert_eq!(ctrl.escalations, 0);
    assert_eq!(ctrl.commits, 1);
    assert!(
        clbits[2],
        "committing the wrong class flips the logical readout"
    );
}

#[test]
fn abort_and_deadline_policies_decline_when_required() {
    let code = repetition();

    let mut abort = CertController::new(&code, true, LoopPolicy::AbortOnAmbiguous);
    let clbits = run(&mut abort, Some(0));
    assert_eq!(abort.aborts, 1);
    assert_eq!(abort.commits, 0);
    assert!(clbits[2], "no correction was applied");

    // Fast decoder alone costs 10 cycles: no time to escalate inside 20.
    let mut late = CertController::new(
        &code,
        true,
        LoopPolicy::DeadlineAware {
            deadline_cycles: 20,
        },
    );
    let clbits = run(&mut late, Some(0));
    assert_eq!(late.deadline_misses, 1);
    assert_eq!(late.escalations, 0);
    assert_eq!(late.commits, 0);
    assert!(clbits[2]);

    // With enough time the same ambiguity is escalated and corrected.
    let mut in_time = CertController::new(
        &code,
        true,
        LoopPolicy::DeadlineAware {
            deadline_cycles: 100,
        },
    );
    let clbits = run(&mut in_time, Some(0));
    assert_eq!(in_time.escalations, 1);
    assert_eq!(in_time.commits, 1);
    assert!(!clbits[2]);
}

#[test]
fn zero_syndrome_commits_identity_optimally() {
    let code = repetition();
    let mut ctrl = CertController::new(&code, false, LoopPolicy::CertGated { gap_threshold: 0.0 });
    let clbits = run(&mut ctrl, None);
    assert_eq!(ctrl.last_status, Some(STATUS_OPTIMAL));
    assert_eq!(ctrl.escalations, 0);
    assert_eq!(ctrl.commits, 1);
    assert!(
        clbits[..3].iter().all(|b| !b),
        "no syndrome, logical readout 0"
    );
}
