//! Fault-injection tests: clean equivalence, measurement/reset error
//! semantics, statistics, guarded regions, and noisy runs of lowered QEC
//! circuits.

use qcc_core::random::{RandomCircuitConfig, random_circuit};
use qcc_core::{Circuit, Condition, GateKind};
use qcc_qec::noise::{FaultKind, NoiseModel, run_noisy, sample_faults};
use qcc_qec::{LKind, LogicalCircuit, QecLayout, StabilizerCode, lower};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn assert_states_close(a: &[qcc_core::C64], b: &[qcc_core::C64]) {
    assert_eq!(a.len(), b.len());
    let mut inner = qcc_core::C64::new(0.0, 0.0);
    for (x, y) in a.iter().zip(b.iter()) {
        inner += x.conj() * y;
    }
    if inner.norm() < 1e-12 {
        // Both may be zero.
        assert!(a.iter().all(|z| z.norm() < 1e-9) && b.iter().all(|z| z.norm() < 1e-9));
        return;
    }
    let phase = inner / inner.norm();
    for (x, y) in a.iter().zip(b.iter()) {
        assert!((y - phase * x).norm() < 1e-12, "states differ");
    }
}

#[test]
fn zero_noise_matches_clean_statevector_simulation() {
    let circuit = random_circuit(11, &RandomCircuitConfig::clifford_dynamic(4, 80));
    for seed in 0..5u64 {
        let mut rng_clean = ChaCha8Rng::seed_from_u64(seed);
        let clean = qcc_sim::run_statevector(&circuit, &mut rng_clean).unwrap();
        let mut rng_noisy = ChaCha8Rng::seed_from_u64(seed);
        let noisy = run_noisy(&circuit, &NoiseModel::none(), &mut rng_noisy).unwrap();
        assert!(noisy.faults.is_empty());
        assert_eq!(noisy.outcomes, clean.outcomes);
        assert_states_close(noisy.state.amplitudes(), clean.state.amplitudes());
    }
}

#[test]
fn measurement_flip_inverts_only_the_reported_bit() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(GateKind::X, &[0], &[]);
    circuit.add_measure(0, 0);
    let model = NoiseModel::none().with_measurement_flip(1.0);
    for seed in 0..4u64 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let run = run_noisy(&circuit, &model, &mut rng).unwrap();
        // True outcome is 1 (state was |1>), reported is 0.
        assert!(!run.outcomes[0].outcome);
        assert_eq!(run.faults.len(), 1);
        assert!(matches!(
            run.faults[0].kind,
            FaultKind::MeasurementFlip { clbit: 0 }
        ));
        // The state collapsed to the true outcome |1>.
        assert!((run.state.amplitude(1).norm() - 1.0).abs() < 1e-12);
    }
}

#[test]
fn reset_flip_leaves_the_qubit_excited() {
    let mut circuit = Circuit::new(1, 0);
    circuit.add_reset(0);
    let model = NoiseModel::none().with_reset_flip(1.0);
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let run = run_noisy(&circuit, &model, &mut rng).unwrap();
    assert!((run.state.amplitude(1).norm() - 1.0).abs() < 1e-12);
    assert!(matches!(
        run.faults[0].kind,
        FaultKind::ResetFlip { qubit: 0 }
    ));
}

#[test]
fn depolarizing_rates_match_empirical_frequencies() {
    let mut circuit = Circuit::new(1, 0);
    circuit.add_gate(GateKind::H, &[0], &[]);
    let model = NoiseModel::none().with_depolarize_1q(0.3);
    let trials = 4000;
    let mut faulted = 0;
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    for _ in 0..trials {
        let faults = sample_faults(&circuit, &model, &mut rng).unwrap();
        if !faults.is_empty() {
            faulted += 1;
        }
    }
    let rate = faulted as f64 / trials as f64;
    assert!((rate - 0.3).abs() < 0.03, "empirical rate {rate}");
}

#[test]
fn two_qubit_depolarizing_acts_on_both_operands() {
    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(GateKind::Cx, &[0, 1], &[]);
    let model = NoiseModel::none().with_depolarize_2q(1.0);
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let faults = sample_faults(&circuit, &model, &mut rng).unwrap();
    assert_eq!(faults.len(), 1);
    let FaultKind::Pauli(paulis) = &faults[0].kind else {
        panic!("expected a Pauli fault");
    };
    assert!(!paulis.is_empty());
    for (q, ch) in paulis {
        assert!(*q < 2);
        assert!(matches!(ch, 'X' | 'Y' | 'Z'));
    }
}

#[test]
fn guarded_regions_only_receive_faults_when_executed() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_reset(0);
    circuit.add_measure(0, 0); // deterministic 0
    circuit.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    circuit.add_gate(GateKind::H, &[1], &[]);
    circuit.add_end_if();
    circuit.add_gate(GateKind::H, &[1], &[]);
    let model = NoiseModel::none().with_depolarize_1q(1.0);
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let run = run_noisy(&circuit, &model, &mut rng).unwrap();
    assert_eq!(
        run.faults.len(),
        1,
        "guard is false, only the trailing H faults"
    );
    assert_eq!(run.faults[0].node.0, circuit.len() as u32 - 1);

    // Force the guard true and both H gates fault.
    let mut circuit2 = Circuit::new(2, 2);
    circuit2.add_reset(0);
    circuit2.add_measure(0, 0);
    circuit2.add_if(Condition {
        offset: 0,
        width: 1,
        value: 0,
    });
    circuit2.add_gate(GateKind::H, &[1], &[]);
    circuit2.add_end_if();
    let run = run_noisy(&circuit2, &model, &mut rng).unwrap();
    assert_eq!(run.faults.len(), 1);
}

#[test]
fn noisy_runs_of_lowered_qec_circuits_stay_normalized() {
    let code = StabilizerCode::steane().unwrap();
    let layout = QecLayout::new(code, 1).unwrap();
    let mut p = LogicalCircuit::new(1, 1);
    p.prep_z(0).unwrap();
    p.add_gate(LKind::H, 0).unwrap();
    p.measure(LKind::MeasureZ, 0, 0).unwrap();
    let lowered = lower(&p, &layout).unwrap();
    for p_rate in [0.001, 0.01, 0.05] {
        let model = NoiseModel::uniform(p_rate);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let run = run_noisy(&lowered.circuit, &model, &mut rng).unwrap();
        assert!((run.state.norm_sqr() - 1.0).abs() < 1e-9);
        if p_rate >= 0.05 {
            assert!(!run.faults.is_empty(), "high noise should inject faults");
        }
    }
}

#[test]
fn noisy_measurement_statistics_on_a_superposition() {
    // H|0> measured in Z: 50/50 outcomes; with a 20% measurement flip the
    // reported distribution stays 50/50 but the post-state follows the true
    // outcome.
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(GateKind::H, &[0], &[]);
    circuit.add_measure(0, 0);
    let model = NoiseModel::none().with_measurement_flip(0.2);
    let trials = 2000;
    let mut rng = ChaCha8Rng::seed_from_u64(13);
    let mut ones = 0;
    let mut flips = 0;
    for _ in 0..trials {
        let run = run_noisy(&circuit, &model, &mut rng).unwrap();
        if run.outcomes[0].outcome {
            ones += 1;
        }
        flips += run.faults.len();
    }
    let rate = ones as f64 / trials as f64;
    assert!((rate - 0.5).abs() < 0.05, "reported 1-rate {rate}");
    let flip_rate = flips as f64 / trials as f64;
    assert!((flip_rate - 0.2).abs() < 0.04, "flip rate {flip_rate}");
}
