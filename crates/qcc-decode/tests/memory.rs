//! Memory-experiment decoding tests: encode a logical state, let noise act,
//! read out the data qubits, decode the syndrome, and decide whether the
//! logical outcome was recovered.

use qcc_core::{Circuit, GateKind};
use qcc_decode::{Decoder, LookupDecoder, syndrome_of};
use qcc_qec::noise::{NoiseModel, run_noisy};
use qcc_qec::{LogicalCircuit, PauliString, QecLayout, StabilizerCode, lower};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

struct Env {
    code: StabilizerCode,
    layout: QecLayout,
}

fn setup(code: StabilizerCode) -> Env {
    let layout = QecLayout::new(code.clone(), 1).unwrap();
    Env { code, layout }
}

/// Physical memory circuit: encode `|0_L>`, then measure every data qubit in
/// the Z basis. Optionally injects an `X` error on `inject` right before that
/// qubit is measured.
fn memory_circuit(env: &Env, inject: Option<u32>) -> Circuit {
    let mut program = LogicalCircuit::new(1, 0);
    program.prep_z(0).unwrap();
    let lowered = lower(&program, &env.layout).unwrap();
    let first_data_clbit = lowered.circuit.num_clbits();
    let mut circuit = Circuit::new(
        lowered.circuit.num_qubits(),
        first_data_clbit + env.code.n() as u32,
    );
    for node in lowered.circuit.iter() {
        if let Some(kind) = node.op.as_gate() {
            circuit.add_gate(kind, node.qubits, node.params);
        } else if node.is_measure() {
            circuit.add_measure(node.qubits[0], node.clbits[0]);
        } else if node.is_reset() {
            circuit.add_reset(node.qubits[0]);
        } else if node.is_barrier() {
            circuit.add_barrier(node.qubits);
        } else if node.is_if() {
            circuit.add_if(node.condition.expect("if node has a condition"));
        } else if node.is_end_if() {
            circuit.add_end_if();
        }
    }
    for q in 0..env.code.n() {
        if inject == Some(q as u32) {
            circuit.add_gate(GateKind::X, &[env.layout.data(0, q)], &[]);
        }
        circuit.add_measure(env.layout.data(0, q), first_data_clbit + q as u32);
    }
    circuit
}

fn clbit_record(outcomes: &[qcc_sim::MeasurementOutcome], num_clbits: u32) -> Vec<bool> {
    let mut record = vec![false; num_clbits as usize];
    for o in outcomes {
        record[o.clbit as usize] = o.outcome;
    }
    record
}

/// Run one memory experiment; returns `true` on a logical failure.
fn trial(
    env: &Env,
    circuit: &Circuit,
    decoder: &LookupDecoder,
    noise: &NoiseModel,
    rng: &mut ChaCha8Rng,
) -> bool {
    let run = run_noisy(circuit, noise, rng).unwrap();
    let record = clbit_record(&run.outcomes, circuit.num_clbits());
    let first = circuit.num_clbits() - env.code.n() as u32;
    let data: Vec<bool> = (0..env.code.n())
        .map(|q| record[(first + q as u32) as usize])
        .collect();
    // The Z-basis readout reveals the X part of the error up to a codeword.
    // Feed its true Pauli syndrome to the decoder (stabilizers have trivial
    // syndrome, so the codeword ambiguity does not matter).
    let mut x_error = PauliString::identity(env.code.n());
    for (q, &bit) in data.iter().enumerate() {
        if bit {
            x_error.set_label(q, 'X').unwrap();
        }
    }
    let syndrome = syndrome_of(&env.code, &x_error);
    let z_l = &env.code.logical_z()[0];
    let measured = (0..env.code.n()).filter(|&q| z_l.z(q) && data[q]).count() % 2 == 1;
    match decoder.decode(&syndrome) {
        Ok(correction) => measured ^ !correction.commutes_with(z_l),
        Err(_) => true,
    }
}

fn failure_rate(env: &Env, noise: &NoiseModel, trials: usize, seed: u64) -> f64 {
    let decoder = LookupDecoder::from_code(&env.code, 1).unwrap();
    let circuit = memory_circuit(env, None);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut failures = 0usize;
    for _ in 0..trials {
        if trial(env, &circuit, &decoder, noise, &mut rng) {
            failures += 1;
        }
    }
    failures as f64 / trials as f64
}

#[test]
fn noiseless_memory_has_no_failures() {
    for code in [
        StabilizerCode::steane().unwrap(),
        StabilizerCode::shor().unwrap(),
        StabilizerCode::repetition(3).unwrap(),
    ] {
        let env = setup(code);
        assert_eq!(failure_rate(&env, &NoiseModel::none(), 4, 1), 0.0);
    }
}

#[test]
fn single_qubit_errors_are_always_corrected() {
    let env = setup(StabilizerCode::steane().unwrap());
    let decoder = LookupDecoder::from_code(&env.code, 1).unwrap();
    for q in 0..env.code.n() {
        let circuit = memory_circuit(&env, Some(q as u32));
        let mut rng = ChaCha8Rng::seed_from_u64(q as u64);
        let failed = trial(&env, &circuit, &decoder, &NoiseModel::none(), &mut rng);
        assert!(!failed, "X error on qubit {q} was not corrected");
    }
}

#[test]
fn logical_failure_rate_is_suppressed_below_the_physical_rate() {
    let env = setup(StabilizerCode::repetition(3).unwrap());
    let trials = 1000;
    let low = failure_rate(&env, &NoiseModel::uniform(0.001), trials, 7);
    let high = failure_rate(&env, &NoiseModel::uniform(0.05), trials, 7);
    assert_eq!(
        low, 0.0,
        "distance-3 code should correct almost all low-noise runs"
    );
    assert!(high > 0.0, "high noise should produce some failures");
    assert!(
        high < 0.05,
        "logical failure rate {high} should stay below the physical rate"
    );
}

#[test]
fn decoding_is_deterministic_for_a_fixed_seed() {
    let env = setup(StabilizerCode::repetition(3).unwrap());
    let noise = NoiseModel::uniform(0.01);
    let a = failure_rate(&env, &noise, 500, 3);
    let b = failure_rate(&env, &noise, 500, 3);
    assert_eq!(a, b);
}

#[test]
fn correction_syndrome_matches_for_all_codes() {
    for code in [
        StabilizerCode::steane().unwrap(),
        StabilizerCode::shor().unwrap(),
        StabilizerCode::four_two_two().unwrap(),
        StabilizerCode::repetition(3).unwrap(),
    ] {
        let decoder = LookupDecoder::from_code(&code, 1).unwrap();
        assert_eq!(decoder.syndrome_len(), code.n() - code.k());
        assert!(decoder.known_syndromes() > 0);
        for q in 0..code.n() {
            for label in ['X', 'Z', 'Y'] {
                let mut labels = vec!['I'; code.n()];
                labels[q] = label;
                let err = PauliString::parse(&labels.iter().collect::<String>()).unwrap();
                let syn = syndrome_of(&code, &err);
                if let Ok(corr) = decoder.decode(&syn) {
                    assert_eq!(
                        syndrome_of(&code, &corr),
                        syn,
                        "{} q{q} {label}",
                        code.name()
                    );
                }
            }
        }
    }
}
