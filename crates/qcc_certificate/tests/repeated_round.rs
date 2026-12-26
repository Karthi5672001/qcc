//! Repeated-round QEC memory with per-round certificate decode points.
//!
//! A CSS code's Z-type stabilizers are measured with ancillas for several
//! rounds. Every round ends in a `decode` node; `RoundController` implements
//! `DecodeHandler`, reconstructs the current syndrome from `detection_events`
//! over the round history, decodes and certifies with `CertifiedDecoder`,
//! writes the modelled latency into `Certificate.latency_cycles`, and then
//! commits, escalates, aborts or flags as its policy dictates.
//!
//! The repetition code `[[3,1,3]]` is corrected with `GreedyMatchingDecoder`;
//! the Steane code is corrected with `LookupDecoder` (it is hyperedge, so the
//! graph decoder rejects it). Syndrome extraction is idealised (noiseless
//! ancillas, data X errors only); this is a controller-mechanics experiment,
//! not a circuit-level threshold study.

use qcc_certificate::{
    Certificate, CertificateError, CertifiedDecoder, PauliChannel, STATUS_AMBIGUOUS,
    STATUS_OPTIMAL, STATUS_TIMEOUT, STATUS_UNVERIFIED, from_q16_16,
};
use qcc_core::{CertPolicy, Circuit, GateKind};
use qcc_decode::{DecodeError, Decoder, GreedyMatchingDecoder, LookupDecoder, detection_events};
use qcc_qec::noise::{NoiseModel, run_noisy_segment_with};
use qcc_qec::{PauliString, StabilizerCode};
use qcc_sim::{CorrectionGate, DecodeEvent, DecodeHandler, SimError, StateVector};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

const BASE_COST: u32 = 8;
const PER_BIT_COST: u32 = 2;
const ESCALATE_COST: u32 = 64;

/// Object-safe view of `CertifiedDecoder<D>` so a controller can hold two
/// different decoder types.
trait Certifier {
    fn certify(
        &self,
        syndrome: &[bool],
        deadline: u16,
    ) -> Result<(PauliString, Certificate), CertificateError>;
}

impl<D: Decoder> Certifier for CertifiedDecoder<D> {
    fn certify(
        &self,
        syndrome: &[bool],
        deadline: u16,
    ) -> Result<(PauliString, Certificate), CertificateError> {
        self.decode_certified(syndrome, deadline)
    }
}

/// Syndrome-valid decoder in the wrong logical class; exercises escalation.
struct WrongClassDecoder<D> {
    inner: D,
    logical_x: PauliString,
}

impl<D: Decoder> Decoder for WrongClassDecoder<D> {
    fn syndrome_len(&self) -> usize {
        self.inner.syndrome_len()
    }

    fn decode(&self, syndrome: &[bool]) -> Result<PauliString, DecodeError> {
        let base = self.inner.decode(syndrome)?;
        if syndrome.iter().any(|b| *b) {
            base.mul(&self.logical_x)
                .map_err(|e| DecodeError::InvalidCode(e.to_string()))
        } else {
            Ok(base)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum LoopPolicy {
    AlwaysCommit,
    CertGated {
        gap_threshold: f64,
    },
    AbortOnAmbiguous,
    /// Escalate an ambiguous certificate only if the escalation fits the
    /// deadline; otherwise flag the round as a timeout.
    DeadlineAware,
}

struct RoundController {
    z_indices: Vec<usize>,
    total_syndrome_bits: usize,
    fast: Box<dyn Certifier>,
    strong: Box<dyn Certifier>,
    policy: LoopPolicy,
    deadline_cycles: u16,
    // Per-round history of measured Z-check syndromes.
    history: Vec<Vec<bool>>,
    // Observations
    calls: usize,
    commits: usize,
    aborts: usize,
    escalations: usize,
    timeouts: usize,
    statuses: Vec<u8>,
    latencies: Vec<u16>,
    last_cert: Option<Certificate>,
}

impl RoundController {
    fn new(
        total_syndrome_bits: usize,
        z_indices: Vec<usize>,
        fast: Box<dyn Certifier>,
        strong: Box<dyn Certifier>,
        policy: LoopPolicy,
        deadline_cycles: u16,
    ) -> Self {
        Self {
            z_indices,
            total_syndrome_bits,
            fast,
            strong,
            policy,
            deadline_cycles,
            history: Vec::new(),
            calls: 0,
            commits: 0,
            aborts: 0,
            escalations: 0,
            timeouts: 0,
            statuses: Vec::new(),
            latencies: Vec::new(),
            last_cert: None,
        }
    }

    fn record(&mut self, cert: Option<Certificate>) {
        match cert {
            Some(c) => {
                self.statuses.push(c.status);
                self.latencies.push(c.latency_cycles);
                self.last_cert = Some(c);
            }
            None => {
                self.statuses.push(STATUS_UNVERIFIED);
                self.latencies.push(0);
            }
        }
    }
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

impl DecodeHandler for RoundController {
    fn on_decode(&mut self, event: &DecodeEvent) -> Result<Vec<CorrectionGate>, SimError> {
        self.calls += 1;
        let m = self.z_indices.len();

        // Measurements since the previous decode point are this round's Z
        // checks, in stabilizer order.
        let z_round: Vec<bool> = event.outcomes.iter().map(|o| o.outcome).collect();
        assert_eq!(z_round.len(), m, "one ancilla measurement per Z check");
        self.history.push(z_round);

        // Reconstruct the current Z-check syndrome as the cumulative XOR of
        // detection events across the round history.
        let detectors = detection_events(&self.history, &vec![false; m]);
        let current: Vec<bool> = (0..m)
            .map(|j| {
                detectors
                    .iter()
                    .skip(j)
                    .step_by(m)
                    .fold(false, |acc, &b| acc ^ b)
            })
            .collect();

        // Place the measured Z-check bits at their positions in the full
        // stabilizer list; X-check bits are unmeasured (false) for X errors.
        let mut syndrome = vec![false; self.total_syndrome_bits];
        for (j, &sidx) in self.z_indices.iter().enumerate() {
            syndrome[sidx] = current[j];
        }

        let weight = current.iter().filter(|b| **b).count() as u32;
        let fast_cost = BASE_COST + PER_BIT_COST * weight;

        let (mut correction, mut cert) = match self.fast.certify(&syndrome, u16::MAX) {
            Ok(pair) => pair,
            Err(_) => {
                self.aborts += 1;
                self.record(None);
                return Ok(Vec::new());
            }
        };
        let gap = from_q16_16(cert.gap());
        let ambiguous = cert.status == STATUS_AMBIGUOUS;
        let wants_escalation = match self.policy {
            LoopPolicy::AlwaysCommit | LoopPolicy::AbortOnAmbiguous => false,
            LoopPolicy::CertGated { gap_threshold } => ambiguous || gap > gap_threshold,
            LoopPolicy::DeadlineAware => ambiguous,
        };

        if wants_escalation {
            let cost = fast_cost + ESCALATE_COST;
            if cost <= self.deadline_cycles as u32 {
                let (strong_correction, strong_cert) = self
                    .strong
                    .certify(&syndrome, u16::MAX)
                    .expect("strong decoder must decode");
                let mut cert = strong_cert;
                cert.latency_cycles = cost as u16;
                cert.validate(self.deadline_cycles)
                    .expect("escalated certificate must validate");
                correction = strong_correction;
                self.escalations += 1;
                self.commits += 1;
                self.record(Some(cert));
                return Ok(correction_gates(&correction));
            }
            // Ambiguous and no time to escalate: flag the round as a timeout.
            self.timeouts += 1;
            cert.status = STATUS_TIMEOUT;
            cert.latency_cycles = cost.min(u16::MAX as u32) as u16;
            cert.validate(self.deadline_cycles)
                .expect("timeout certificate must validate");
            self.record(Some(cert));
            return Ok(Vec::new());
        }

        if ambiguous && self.policy == LoopPolicy::AbortOnAmbiguous {
            self.aborts += 1;
            self.record(Some(cert));
            return Ok(Vec::new());
        }

        // Commit the fast correction.
        if fast_cost > self.deadline_cycles as u32 {
            self.timeouts += 1;
            cert.status = STATUS_TIMEOUT;
            cert.latency_cycles = fast_cost.min(u16::MAX as u32) as u16;
            cert.validate(self.deadline_cycles)
                .expect("timeout certificate must validate");
            self.record(Some(cert));
            return Ok(Vec::new());
        }
        cert.latency_cycles = fast_cost as u16;
        cert.validate(self.deadline_cycles)
            .expect("committed certificate must validate");
        self.commits += 1;
        self.record(Some(cert));
        Ok(correction_gates(&correction))
    }
}

/// (stabilizer index, data support) for every pure-Z stabilizer of a CSS code.
fn z_checks(code: &StabilizerCode) -> Vec<(usize, Vec<usize>)> {
    let n = code.n();
    code.stabilizers()
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| {
            if (0..n).all(|q| !s.x(q)) {
                Some((idx, (0..n).filter(|&q| s.z(q)).collect()))
            } else {
                None
            }
        })
        .collect()
}

struct MemoryLayout {
    readout_start: usize,
    num_qubits: usize,
    num_clbits: usize,
}

fn policy(deadline_cycles: u16) -> CertPolicy {
    CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 2,
        model_id: 7,
        deadline_cycles,
        gap_threshold_q16: 0,
    }
}

/// Repeated-round memory circuit: data `0..n`, one ancilla per Z check,
/// reset + CNOT checks + ancilla measure + `decode` node per round, then a
/// final Z-basis data readout. `injections` are `(round, data qubit)` X errors
/// applied at the start of that round.
fn build_memory(
    code: &StabilizerCode,
    rounds: usize,
    injections: &[(usize, usize)],
    policy: CertPolicy,
) -> (Circuit, MemoryLayout) {
    let n = code.n();
    let zc = z_checks(code);
    let m = zc.len();
    let nq = n + m;
    let readout_start = rounds * m;
    let nc = readout_start + n;
    let mut c = Circuit::new(nq as u32, nc as u32);
    let p = c.add_cert_policy(policy);
    let all_qubits: Vec<u32> = (0..nq as u32).collect();

    for r in 0..rounds {
        for q in 0..n {
            if injections.contains(&(r, q)) {
                c.add_gate(GateKind::X, &[q as u32], &[]);
            }
        }
        for j in 0..m {
            c.add_reset((n + j) as u32);
        }
        for (j, (_, support)) in zc.iter().enumerate() {
            for &q in support {
                c.add_gate(GateKind::Cx, &[q as u32, (n + j) as u32], &[]);
            }
        }
        for j in 0..m {
            c.add_measure((n + j) as u32, (r * m + j) as u32);
        }
        c.add_decode(p, &all_qubits);
    }
    for q in 0..n {
        c.add_measure(q as u32, (readout_start + q) as u32);
    }
    let layout = MemoryLayout {
        readout_start,
        num_qubits: nq,
        num_clbits: nc,
    };
    (c, layout)
}

fn z_count(code: &StabilizerCode) -> usize {
    z_checks(code).len()
}

/// Run one memory trial through the program-driven decoder callback.
fn run_memory(
    code: &StabilizerCode,
    rounds: usize,
    injections: &[(usize, usize)],
    controller: Option<&mut RoundController>,
    deadline_cycles: u16,
) -> Vec<bool> {
    let (circuit, layout) = build_memory(code, rounds, injections, policy(deadline_cycles));
    let mut state = StateVector::zero_state(layout.num_qubits as u32);
    let mut clbits = vec![false; layout.num_clbits];
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let handler: Option<&mut dyn DecodeHandler> = controller.map(|c| c as &mut dyn DecodeHandler);
    run_noisy_segment_with(
        &mut state,
        &mut clbits,
        &circuit,
        &NoiseModel::none(),
        &mut rng,
        handler,
    )
    .unwrap();
    clbits
}

fn logical_failure(code: &StabilizerCode, clbits: &[bool], layout: &MemoryLayout) -> bool {
    let lz = &code.logical_z()[0];
    let parity = (0..code.n())
        .filter(|&q| lz.z(q) && clbits[layout.readout_start + q])
        .count()
        % 2;
    parity == 1
}

fn x_channel() -> PauliChannel {
    PauliChannel {
        p_x: 0.02,
        p_y: 0.0,
        p_z: 0.0,
    }
}

fn greedy(code: &StabilizerCode) -> CertifiedDecoder<GreedyMatchingDecoder> {
    CertifiedDecoder::new(
        code.clone(),
        x_channel(),
        GreedyMatchingDecoder::new(code).unwrap(),
        1,
    )
}

fn wrong_greedy(
    code: &StabilizerCode,
) -> CertifiedDecoder<WrongClassDecoder<GreedyMatchingDecoder>> {
    let wrong = WrongClassDecoder {
        inner: GreedyMatchingDecoder::new(code).unwrap(),
        logical_x: code.logical_x()[0].clone(),
    };
    CertifiedDecoder::new(code.clone(), x_channel(), wrong, 1)
}

fn lookup(code: &StabilizerCode) -> CertifiedDecoder<LookupDecoder> {
    CertifiedDecoder::new(
        code.clone(),
        x_channel(),
        LookupDecoder::from_code(code, 1).unwrap(),
        1,
    )
}

fn repetition_controller(
    code: &StabilizerCode,
    fast: Box<dyn Certifier>,
    policy: LoopPolicy,
    deadline_cycles: u16,
) -> RoundController {
    let strong = Box::new(greedy(code));
    RoundController::new(
        code.stabilizers().len(),
        z_checks(code).iter().map(|(i, _)| *i).collect(),
        fast,
        strong,
        policy,
        deadline_cycles,
    )
}

#[test]
fn repetition_rounds_correct_injected_error_and_record_latency() {
    let code = StabilizerCode::repetition(3).unwrap();
    assert_eq!(z_count(&code), 2);
    let rounds = 3;
    // X error on data qubit 0 at the start of round 1 (after round 0).
    let injections = [(1usize, 0usize)];
    let (circuit, layout) = build_memory(&code, rounds, &injections, policy(250));

    // One decode node per round, then one readout per data qubit.
    let decodes: Vec<_> = circuit.iter().filter(|n| n.is_decode()).collect();
    assert_eq!(decodes.len(), rounds);
    assert_eq!(decodes[0].qubits, &[0, 1, 2, 3, 4]);
    assert_eq!(circuit.num_clbits() as usize, rounds * 2 + 3);

    let mut ctrl = repetition_controller(
        &code,
        Box::new(greedy(&code)),
        LoopPolicy::CertGated { gap_threshold: 0.0 },
        250,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut ctrl), 250);

    assert_eq!(ctrl.calls, rounds);
    assert_eq!(ctrl.commits, rounds);
    assert_eq!(ctrl.escalations, 0);
    assert_eq!(ctrl.timeouts, 0);
    assert_eq!(
        ctrl.history,
        vec![vec![false, false], vec![true, false], vec![false, false]]
    );

    // Detection events: syndrome opens at round 1 and closes at round 2.
    let detectors = detection_events(&ctrl.history, &[false, false]);
    assert_eq!(detectors, vec![false, false, true, false, true, false]);

    // Latency is recorded in the certificate: 8 cycles for a clean round,
    // 8 + 2 per set syndrome bit for the faulty round.
    assert_eq!(ctrl.latencies, vec![8, 10, 8]);
    assert_eq!(ctrl.statuses, vec![STATUS_OPTIMAL; rounds]);
    assert_eq!(ctrl.last_cert.unwrap().latency_cycles, 8);
    assert!(!logical_failure(&code, &clbits, &layout));
}

#[test]
fn wrong_fast_decoder_escalates_on_affected_round_only() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 3;
    let injections = [(0usize, 1usize)];
    let (_, layout) = build_memory(&code, rounds, &injections, policy(250));
    let mut ctrl = repetition_controller(
        &code,
        Box::new(wrong_greedy(&code)),
        LoopPolicy::CertGated { gap_threshold: 0.0 },
        250,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut ctrl), 250);

    assert_eq!(ctrl.calls, rounds);
    assert_eq!(ctrl.escalations, 1, "only the faulty round is ambiguous");
    assert_eq!(ctrl.commits, rounds);
    assert_eq!(ctrl.statuses, vec![STATUS_OPTIMAL; rounds]);
    // Faulty round paid fast cost (8 + 2 per set syndrome bit, weight 2)
    // plus escalation (64).
    assert_eq!(ctrl.latencies, vec![76, 8, 8]);
    assert!(!logical_failure(&code, &clbits, &layout));
}

#[test]
fn always_commit_fails_with_wrong_fast_decoder() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 2;
    let injections = [(0usize, 1usize)];
    let (_, layout) = build_memory(&code, rounds, &injections, policy(250));
    let mut ctrl = repetition_controller(
        &code,
        Box::new(wrong_greedy(&code)),
        LoopPolicy::AlwaysCommit,
        250,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut ctrl), 250);
    assert_eq!(ctrl.escalations, 0);
    assert_eq!(ctrl.commits, rounds);
    assert_eq!(ctrl.statuses, vec![STATUS_AMBIGUOUS, STATUS_OPTIMAL]);
    assert!(logical_failure(&code, &clbits, &layout));
}

#[test]
fn deadline_policy_flags_timeout_when_decode_does_not_fit() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 3;
    let injections = [(1usize, 0usize)];
    let (_, layout) = build_memory(&code, rounds, &injections, policy(2));
    // Fast cost is at least 8 cycles; deadline 2 means every round times out.
    let mut ctrl = repetition_controller(
        &code,
        Box::new(greedy(&code)),
        LoopPolicy::CertGated { gap_threshold: 0.0 },
        2,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut ctrl), 2);

    assert_eq!(ctrl.calls, rounds);
    assert_eq!(ctrl.timeouts, rounds);
    assert_eq!(ctrl.commits, 0);
    assert_eq!(ctrl.statuses, vec![STATUS_TIMEOUT; rounds]);
    assert_eq!(ctrl.latencies, vec![8, 10, 10]);
    assert_eq!(ctrl.last_cert.unwrap().status, STATUS_TIMEOUT);
    // No correction was ever applied.
    assert!(logical_failure(&code, &clbits, &layout));
}

#[test]
fn deadline_aware_declines_escalation_and_flags_timeout() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 2;
    let injections = [(0usize, 0usize)];
    let (_, layout) = build_memory(&code, rounds, &injections, policy(20));

    // Deadline 20: fast cost 10 fits, escalation cost 10 + 64 does not.
    let mut late = repetition_controller(
        &code,
        Box::new(wrong_greedy(&code)),
        LoopPolicy::DeadlineAware,
        20,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut late), 20);
    assert_eq!(late.escalations, 0);
    assert_eq!(
        late.timeouts, rounds,
        "the persistent error stays ambiguous"
    );
    assert_eq!(late.commits, 0);
    assert!(logical_failure(&code, &clbits, &layout));

    // Same ambiguity with enough time is escalated and corrected.
    let mut in_time = repetition_controller(
        &code,
        Box::new(wrong_greedy(&code)),
        LoopPolicy::DeadlineAware,
        250,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut in_time), 250);
    assert_eq!(in_time.escalations, 1);
    assert_eq!(in_time.timeouts, 0);
    assert_eq!(in_time.commits, rounds);
    assert!(!logical_failure(&code, &clbits, &layout));
}

#[test]
fn abort_on_ambiguous_declines_wrong_class_correction() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 2;
    // q0 is the qubit whose X error flips the repetition code's logical Z (= Z0).
    let injections = [(0usize, 0usize)];
    let (_, layout) = build_memory(&code, rounds, &injections, policy(250));
    let mut ctrl = repetition_controller(
        &code,
        Box::new(wrong_greedy(&code)),
        LoopPolicy::AbortOnAmbiguous,
        250,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut ctrl), 250);
    assert_eq!(ctrl.aborts, rounds);
    assert_eq!(ctrl.commits, 0);
    assert_eq!(ctrl.escalations, 0);
    assert!(logical_failure(&code, &clbits, &layout));
}

#[test]
fn steane_rounds_correct_a_single_x_error() {
    let code = StabilizerCode::steane().unwrap();
    assert_eq!(z_count(&code), 3);
    let rounds = 2;
    let injections = [(0usize, 0usize)];
    let (circuit, layout) = build_memory(&code, rounds, &injections, policy(250));
    assert_eq!(
        circuit.len(),
        2 * (3 + 4 * 3 + 3 + 1) + 7 + 1,
        "per round: reset+CNOTs+measure+decode, plus the injected X and readout"
    );
    assert_eq!(circuit.iter().filter(|n| n.is_decode()).count(), rounds);

    let strong = Box::new(lookup(&code));
    let mut ctrl = RoundController::new(
        code.stabilizers().len(),
        z_checks(&code).iter().map(|(i, _)| *i).collect(),
        Box::new(lookup(&code)),
        strong,
        LoopPolicy::CertGated { gap_threshold: 0.0 },
        250,
    );
    let clbits = run_memory(&code, rounds, &injections, Some(&mut ctrl), 250);
    assert_eq!(ctrl.calls, rounds);
    assert_eq!(ctrl.commits, rounds);
    assert_eq!(ctrl.escalations, 0);
    assert_eq!(ctrl.statuses, vec![STATUS_OPTIMAL; rounds]);
    assert!(!logical_failure(&code, &clbits, &layout));
}

#[test]
fn repeated_rounds_suppress_logical_failure() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 4;
    let trials = 1000usize;
    let p = 0.02f64;
    let mut rng = ChaCha8Rng::seed_from_u64(2026);

    let mut unprotected_failures = 0usize;
    let mut protected_failures = 0usize;
    let mut decoded_rounds = 0usize;
    let mut total_escalations = 0usize;

    for _ in 0..trials {
        let mut injections = Vec::new();
        for r in 0..rounds {
            for q in 0..code.n() {
                if rng.random::<f64>() < p {
                    injections.push((r, q));
                }
            }
        }
        let (_, layout) = build_memory(&code, rounds, &injections, policy(250));
        let bare = run_memory(&code, rounds, &injections, None, 250);
        if logical_failure(&code, &bare, &layout) {
            unprotected_failures += 1;
        }
        let mut ctrl = repetition_controller(
            &code,
            Box::new(greedy(&code)),
            LoopPolicy::CertGated { gap_threshold: 0.0 },
            250,
        );
        let clbits = run_memory(&code, rounds, &injections, Some(&mut ctrl), 250);
        if logical_failure(&code, &clbits, &layout) {
            protected_failures += 1;
        }
        decoded_rounds += ctrl.calls;
        total_escalations += ctrl.escalations;
    }

    println!(
        "trials={trials} unprotected={unprotected_failures} protected={protected_failures} decoded_rounds={decoded_rounds} escalations={total_escalations}"
    );
    assert_eq!(decoded_rounds, trials * rounds);
    assert!(
        protected_failures * 5 < unprotected_failures,
        "controller should suppress logical failures: {protected_failures} vs {unprotected_failures}"
    );
    assert!(
        protected_failures * 50 < trials,
        "residual failure rate should stay small: {protected_failures}/{trials}"
    );
}
