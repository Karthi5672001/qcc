//! Host-loop controller simulation.
//!
//! The physical memory circuit is split into segments
//! (encode | readout). Between segments a simulated controller:
//!
//! 1. builds the syndrome from the readout record,
//! 2. decodes with `CertifiedDecoder` (exact small-code certificates),
//! 3. reads the certificate and chooses an action
//!    (commit / escalate / discard), and
//! 4. scores the committed result against the hidden fault stream.
//!
//! The correction is never inserted as gates here; its logical effect is
//! tracked in a Pauli frame, exactly as a real-time controller would. The
//! certificate model is code-capacity (i.i.d. Pauli channel on the data
//! qubits) while the injected faults are circuit-level, so this is a
//! controller-mechanics harness, not a circuit-level threshold study.
//! Latency is a deterministic cost model (cycles), not a measurement.

use qcc_certificate::{CertifiedDecoder, PauliChannel, STATUS_AMBIGUOUS, from_q16_16};
use qcc_core::{Circuit, GateKind};
use qcc_decode::{Decoder, LookupDecoder, syndrome_of};
use qcc_qec::noise::{NoiseModel, run_noisy_segment};
use qcc_qec::{LogicalCircuit, PauliString, QecLayout, StabilizerCode, lower};
use qcc_sim::StateVector;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

/// Simulated fast-decode cost: base cycles plus a term per syndrome bit set.
const FAST_BASE: u32 = 8;
const FAST_PER_BIT: u32 = 2;
/// Simulated extra cost of an escalation decode.
const ESCALATE_COST: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Policy {
    AlwaysCommit,
    CertGated { gap_threshold: f64 },
    AbortOnAmbiguous,
    DeadlineAware { deadline_cycles: u32 },
}

#[derive(Clone, Copy, Debug, Default)]
struct Metrics {
    trials: usize,
    committed: usize,
    failures: usize,
    discarded: usize,
    escalations: usize,
}

#[derive(Clone, Debug)]
struct Outcome {
    committed: bool,
    failed: bool,
    escalated: bool,
    initial_status: Option<u8>,
}

struct Env {
    code: StabilizerCode,
    layout: QecLayout,
    encode: Circuit,
    data_clbit0: u32,
    total_qubits: u32,
    total_clbits: u32,
}

fn setup() -> Env {
    let code = StabilizerCode::steane().unwrap();
    let layout = QecLayout::new(code.clone(), 1).unwrap();

    let mut program = LogicalCircuit::new(1, 0);
    program.prep_z(0).unwrap();
    let lowered = lower(&program, &layout).unwrap();
    let data_clbit0 = lowered.circuit.num_clbits();
    let total_clbits = data_clbit0 + code.n() as u32;
    let total_qubits = lowered.circuit.num_qubits();

    // Segment A: encoding circuit, verbatim node copy.
    let mut encode = Circuit::new(total_qubits, total_clbits);
    copy_nodes(&lowered.circuit, &mut encode);

    Env {
        code,
        layout,
        encode,
        data_clbit0,
        total_qubits,
        total_clbits,
    }
}

fn copy_nodes(src: &Circuit, dst: &mut Circuit) {
    for node in src.iter() {
        if let Some(kind) = node.op.as_gate() {
            dst.add_gate(kind, node.qubits, node.params);
        } else if node.is_measure() {
            dst.add_measure(node.qubits[0], node.clbits[0]);
        } else if node.is_reset() {
            dst.add_reset(node.qubits[0]);
        } else if node.is_barrier() {
            dst.add_barrier(node.qubits);
        } else if node.is_if() {
            dst.add_if(node.condition.expect("if node has a condition"));
        } else if node.is_end_if() {
            dst.add_end_if();
        }
    }
}

/// Deliberately wrong-class fast decoder for exercising escalation: returns
/// a syndrome-valid correction in the wrong logical class (the same pattern
/// as the unit test in `exact.rs`).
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

/// One segmented trial with an explicit X-injection set (readout segment).
fn trial(env: &Env, inject: &[usize], noise: &NoiseModel, policy: Policy, seed: u64) -> Outcome {
    trial_inner(env, inject, noise, policy, seed, false)
}

fn trial_inner(
    env: &Env,
    inject: &[usize],
    noise: &NoiseModel,
    policy: Policy,
    seed: u64,
    fast_wrong: bool,
) -> Outcome {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut state = StateVector::zero_state(env.total_qubits);
    let mut clbits = vec![false; env.total_clbits as usize];

    // Segment A: encode |0_L>.
    run_noisy_segment(&mut state, &mut clbits, &env.encode, noise, &mut rng).unwrap();

    // Segment B: optional injected X errors, then data readout.
    let mut readout = Circuit::new(env.total_qubits, env.total_clbits);
    for q in 0..env.code.n() {
        if inject.contains(&q) {
            readout.add_gate(GateKind::X, &[env.layout.data(0, q)], &[]);
        }
        readout.add_measure(env.layout.data(0, q), env.data_clbit0 + q as u32);
    }
    run_noisy_segment(&mut state, &mut clbits, &readout, noise, &mut rng).unwrap();

    let data: Vec<bool> = (0..env.code.n())
        .map(|q| clbits[env.data_clbit0 as usize + q])
        .collect();
    let mut x_error = PauliString::identity(env.code.n());
    for (q, &bit) in data.iter().enumerate() {
        if bit {
            x_error.set_label(q, 'X').unwrap();
        }
    }
    let syndrome = syndrome_of(&env.code, &x_error);
    let syndrome_weight = syndrome.iter().filter(|b| **b).count() as u32;
    let fast_cost = FAST_BASE + FAST_PER_BIT * syndrome_weight;

    let channel = PauliChannel::depolarizing(0.05);
    let strong = CertifiedDecoder::new(
        env.code.clone(),
        channel.clone(),
        LookupDecoder::from_code(&env.code, 2).unwrap(),
        2,
    );

    let fast_result = if fast_wrong {
        let wrong = WrongClassDecoder {
            inner: LookupDecoder::from_code(&env.code, 1).unwrap(),
            logical_x: env.code.logical_x()[0].clone(),
        };
        CertifiedDecoder::new(env.code.clone(), channel, wrong, 1)
            .decode_certified(&syndrome, u16::MAX)
    } else {
        CertifiedDecoder::new(
            env.code.clone(),
            channel,
            LookupDecoder::from_code(&env.code, 1).unwrap(),
            1,
        )
        .decode_certified(&syndrome, u16::MAX)
    };
    let (correction, mut cert) = match fast_result {
        Ok((c, mut cert)) => {
            cert.latency_cycles = fast_cost.min(u16::MAX as u32) as u16;
            (c, cert)
        }
        Err(_) => {
            // Fast decoder has no answer for this syndrome; treat it as the
            // most ambiguous case and let the policy decide.
            return match policy {
                Policy::AlwaysCommit => Outcome {
                    committed: false,
                    failed: false,
                    escalated: false,
                    initial_status: None,
                },
                _ => escalate(env, &strong, &syndrome, data, fast_cost, None),
            };
        }
    };

    let ambiguous = cert.status == STATUS_AMBIGUOUS;
    let gap = from_q16_16(cert.gap());
    let mut escalated = false;

    let want_escalate = match policy {
        Policy::AlwaysCommit => false,
        Policy::CertGated { gap_threshold } => ambiguous || gap > gap_threshold,
        Policy::AbortOnAmbiguous => false,
        Policy::DeadlineAware { deadline_cycles } => {
            ambiguous && fast_cost + ESCALATE_COST <= deadline_cycles
        }
    };

    if want_escalate {
        return escalate(env, &strong, &syndrome, data, fast_cost, Some(cert.status));
    }
    if policy == Policy::AbortOnAmbiguous && ambiguous {
        return Outcome {
            committed: false,
            failed: false,
            escalated,
            initial_status: Some(cert.status),
        };
    }
    if matches!(policy, Policy::DeadlineAware { .. }) && ambiguous {
        // Ambiguous and no time to escalate: flag instead of committing.
        return Outcome {
            committed: false,
            failed: false,
            escalated,
            initial_status: Some(cert.status),
        };
    }

    let _ = &mut cert;
    escalated = false;
    commit(env, correction, data, escalated, Some(cert.status))
}

fn escalate(
    env: &Env,
    strong: &CertifiedDecoder<LookupDecoder>,
    syndrome: &[bool],
    data: Vec<bool>,
    fast_cost: u32,
    initial_status: Option<u8>,
) -> Outcome {
    match strong.decode_certified(syndrome, u16::MAX) {
        Ok((correction, _cert)) => {
            let _simulated_latency = fast_cost + ESCALATE_COST;
            commit(env, correction, data, true, initial_status)
        }
        Err(_) => Outcome {
            committed: false,
            failed: false,
            escalated: true,
            initial_status,
        },
    }
}

fn commit(
    env: &Env,
    correction: PauliString,
    data: Vec<bool>,
    escalated: bool,
    initial_status: Option<u8>,
) -> Outcome {
    // Pauli-frame accounting: the frame is the committed correction itself
    // (single decode point), and the corrected logical outcome flips iff the
    // frame anticommutes with logical Z.
    let frame = PauliString::identity(env.code.n())
        .mul(&correction)
        .unwrap();
    let z_l = &env.code.logical_z()[0];
    let measured = (0..env.code.n()).filter(|&q| z_l.z(q) && data[q]).count() % 2 == 1;
    let corrected = measured ^ !frame.commutes_with(z_l);
    Outcome {
        committed: true,
        failed: corrected,
        escalated,
        initial_status,
    }
}

fn run_policy(env: &Env, policy: Policy, noise: &NoiseModel, trials: usize, seed: u64) -> Metrics {
    let mut m = Metrics {
        trials,
        ..Default::default()
    };
    for t in 0..trials {
        let out = trial(env, &[], noise, policy, seed + t as u64);
        if out.committed {
            m.committed += 1;
            if out.failed {
                m.failures += 1;
            }
        } else {
            m.discarded += 1;
        }
        if out.escalated {
            m.escalations += 1;
        }
    }
    m
}

#[test]
fn single_error_commits_optimally() {
    let env = setup();
    let out = trial(
        &env,
        &[0],
        &NoiseModel::none(),
        Policy::CertGated { gap_threshold: 0.0 },
        5,
    );
    assert!(out.committed, "single error should be committed");
    assert!(!out.failed, "single error should be corrected");
    assert!(!out.escalated, "optimal fast decode should not escalate");
    assert_eq!(
        out.initial_status,
        Some(qcc_certificate::STATUS_OPTIMAL),
        "exact certificate should prove the ML class"
    );
}

#[test]
fn wrong_class_fast_decode_escalates_and_is_corrected() {
    // The genuine lookup decoder's class is already ML-optimal on every
    // weight-2 pattern we tried, so exercise escalation with a fast decoder
    // that is syndrome-valid but in the wrong logical class. The exact
    // certificate must flag it, and the controller must escalate to the
    // strong decoder and commit a corrected outcome.
    let env = setup();
    let out = trial_inner(
        &env,
        &[0],
        &NoiseModel::none(),
        Policy::CertGated { gap_threshold: 0.0 },
        5,
        true,
    );
    assert_eq!(
        out.initial_status,
        Some(STATUS_AMBIGUOUS),
        "exact certificate must flag the wrong-class fast correction"
    );
    assert!(out.escalated, "controller should escalate on AMBIGUOUS");
    assert!(
        out.committed && !out.failed,
        "escalated decode should correct"
    );
}

#[test]
fn policies_have_sane_paired_metrics() {
    let env = setup();
    let noise = NoiseModel::uniform(0.01);
    let trials = 120;
    let seed = 42;

    let always = run_policy(&env, Policy::AlwaysCommit, &noise, trials, seed);
    let gated = run_policy(
        &env,
        Policy::CertGated { gap_threshold: 0.0 },
        &noise,
        trials,
        seed,
    );
    let abort = run_policy(&env, Policy::AbortOnAmbiguous, &noise, trials, seed);
    let deadline = run_policy(
        &env,
        Policy::DeadlineAware {
            deadline_cycles: 40,
        },
        &noise,
        trials,
        seed,
    );
    println!("always={always:?} gated={gated:?} abort={abort:?} deadline={deadline:?}");

    for m in [&always, &gated, &abort, &deadline] {
        assert_eq!(m.trials, trials);
        assert_eq!(m.committed + m.discarded, trials);
        assert!(m.committed > 0);
    }
    assert_eq!(always.escalations, 0);
    assert_eq!(abort.escalations, 0);
    assert!(
        deadline.escalations <= gated.escalations,
        "deadline policy must not escalate more than the ungated one"
    );
}

struct FlipBack {
    calls: usize,
}

impl qcc_sim::DecodeHandler for FlipBack {
    fn on_decode(
        &mut self,
        event: &qcc_sim::DecodeEvent,
    ) -> Result<Vec<qcc_sim::CorrectionGate>, qcc_sim::SimError> {
        self.calls += 1;
        Ok(vec![(GateKind::X, vec![event.qubits[0]], Vec::new())])
    }
}

#[test]
fn program_decode_node_invokes_noisy_handler() {
    let mut c = Circuit::new(1, 2);
    let policy = qcc_core::CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 0,
        model_id: 0,
        deadline_cycles: 250,
        gap_threshold_q16: 0,
    };
    let p = c.add_cert_policy(policy);
    c.add_gate(GateKind::X, &[0], &[]);
    c.add_measure(0, 0);
    c.add_decode(p, &[0]);
    c.add_measure(0, 1);

    let mut state = StateVector::zero_state(1);
    let mut clbits = vec![false; 2];
    let mut handler = FlipBack { calls: 0 };
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let seg = qcc_qec::noise::run_noisy_segment_with(
        &mut state,
        &mut clbits,
        &c,
        &NoiseModel::none(),
        &mut rng,
        Some(&mut handler),
    )
    .unwrap();
    assert_eq!(handler.calls, 1);
    assert!(clbits[0], "first measurement sees the injected X");
    assert!(
        !clbits[1],
        "handler correction is applied before the second measurement"
    );
    assert_eq!(seg.outcomes.len(), 2);
}
