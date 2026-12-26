//! `decode` nodes invoke the handler mid-circuit (step 5 callback path).

use qcc_core::{CertPolicy, Circuit, GateKind};
use qcc_sim::{
    CorrectionGate, DecodeEvent, DecodeHandler, SimError, StateVector, run_statevector_segment_with,
};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

struct FlipOnce {
    calls: usize,
    policies: Vec<Option<usize>>,
    outcome_counts: Vec<usize>,
}

impl DecodeHandler for FlipOnce {
    fn on_decode(&mut self, event: &DecodeEvent) -> Result<Vec<CorrectionGate>, SimError> {
        self.calls += 1;
        self.policies.push(event.policy);
        self.outcome_counts.push(event.outcomes.len());
        Ok(vec![(GateKind::X, vec![event.qubits[0]], Vec::new())])
    }
}

fn circuit_with_decode() -> Circuit {
    let mut c = Circuit::new(1, 1);
    let policy = c.add_cert_policy(CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 0,
        model_id: 1,
        deadline_cycles: 250,
        gap_threshold_q16: 0,
    });
    c.add_gate(GateKind::X, &[0], &[]);
    c.add_measure(0, 0);
    c.add_decode(policy, &[0]);
    c
}

#[test]
fn handler_runs_at_decode_and_applies_correction() {
    let circuit = circuit_with_decode();
    let mut state = StateVector::zero_state(1);
    let mut clbits = vec![false];
    let mut handler = FlipOnce {
        calls: 0,
        policies: Vec::new(),
        outcome_counts: Vec::new(),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let outcomes = run_statevector_segment_with(
        &mut state,
        &mut clbits,
        &circuit,
        &mut rng,
        Some(&mut handler),
    )
    .unwrap();
    assert_eq!(handler.calls, 1);
    assert_eq!(handler.policies, vec![Some(0)]);
    assert_eq!(handler.outcome_counts, vec![1]);
    assert_eq!(outcomes.len(), 1);
    assert!(outcomes[0].outcome, "X then measure must report 1");
    // Handler flipped the measured |1> back to |0>.
    assert!(
        state.probability_one(0) < 1e-12,
        "correction gate was not applied"
    );
}

#[test]
fn decode_is_noop_without_handler() {
    let circuit = circuit_with_decode();
    let mut state = StateVector::zero_state(1);
    let mut clbits = vec![false];
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    qcc_sim::run_statevector_segment(&mut state, &mut clbits, &circuit, &mut rng).unwrap();
    assert!(
        state.probability_one(0) > 1.0 - 1e-12,
        "without a handler the decode node must be a fence"
    );
}
