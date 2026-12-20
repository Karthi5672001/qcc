//! M0 oracle tests: unitary equivalence, stabilizer-vs-statevector checks,
//! and randomized equivalence testing.

use qcc_core::random::{RandomCircuitConfig, random_circuit, rng};
use qcc_core::{Circuit, Condition, GateKind, OpCode};
use qcc_sim::{StabilizerState, StateVector, condition_holds, run_stabilizer, run_statevector};
use qcc_verify::{
    VerifyError, check_unitary_equiv, is_equivalent, stabilizer_state_matches, unitary_matrix,
};
use std::f64::consts::{PI, TAU};

fn c(n: u32) -> Circuit {
    Circuit::new(n, 0)
}

fn one(g: GateKind, q: u32, p: &[f64], circuit: &mut Circuit) {
    circuit.add_gate(g, &[q], p);
}

fn two(g: GateKind, a: u32, b: u32, p: &[f64], circuit: &mut Circuit) {
    circuit.add_gate(g, &[a, b], p);
}

fn assert_equiv(a: &Circuit, b: &Circuit, what: &str) {
    let report = check_unitary_equiv(a, b, 1e-9).unwrap();
    assert!(
        report.equivalent,
        "{what}: not equivalent (max_error = {:.3e}, phase = {:.3}, overlap = {:.6})",
        report.max_error, report.phase, report.overlap
    );
}

fn assert_not_equiv(a: &Circuit, b: &Circuit, what: &str) {
    let report = check_unitary_equiv(a, b, 1e-9).unwrap();
    assert!(
        !report.equivalent,
        "{what}: unexpectedly equivalent (max_error = {:.3e})",
        report.max_error
    );
}

#[test]
fn known_gate_identities() {
    use GateKind::*;

    // 1-qubit relations (all equal up to global phase).
    let cases: Vec<(&str, Circuit, Circuit)> = vec![
        (
            "H H = I",
            {
                let mut a = c(1);
                one(H, 0, &[], &mut a);
                one(H, 0, &[], &mut a);
                a
            },
            c(1),
        ),
        (
            "X X = I",
            {
                let mut a = c(1);
                one(X, 0, &[], &mut a);
                one(X, 0, &[], &mut a);
                a
            },
            c(1),
        ),
        (
            "S Sdg = I",
            {
                let mut a = c(1);
                one(S, 0, &[], &mut a);
                one(Sdg, 0, &[], &mut a);
                a
            },
            c(1),
        ),
        (
            "T Tdg = I",
            {
                let mut a = c(1);
                one(T, 0, &[], &mut a);
                one(Tdg, 0, &[], &mut a);
                a
            },
            c(1),
        ),
        (
            "Rz(2pi) = -I ~ I",
            {
                let mut a = c(1);
                one(Rz, 0, &[TAU], &mut a);
                a
            },
            c(1),
        ),
        (
            "H X H = Z",
            {
                let mut a = c(1);
                one(H, 0, &[], &mut a);
                one(X, 0, &[], &mut a);
                one(H, 0, &[], &mut a);
                a
            },
            {
                let mut b = c(1);
                one(Z, 0, &[], &mut b);
                b
            },
        ),
        (
            "S X Sdg = Y",
            {
                let mut a = c(1);
                one(S, 0, &[], &mut a);
                one(X, 0, &[], &mut a);
                one(Sdg, 0, &[], &mut a);
                a
            },
            {
                let mut b = c(1);
                one(Y, 0, &[], &mut b);
                b
            },
        ),
        (
            "U3(t,0,0) = Ry(t)",
            {
                let mut a = c(1);
                one(U3, 0, &[0.73, 0.0, 0.0], &mut a);
                a
            },
            {
                let mut b = c(1);
                one(Ry, 0, &[0.73], &mut b);
                b
            },
        ),
        (
            "U3(t,-pi/2,pi/2) = Rx(t)",
            {
                let mut a = c(1);
                one(U3, 0, &[0.73, -PI / 2.0, PI / 2.0], &mut a);
                a
            },
            {
                let mut b = c(1);
                one(Rx, 0, &[0.73], &mut b);
                b
            },
        ),
        (
            "Rz(a) Rz(b) = Rz(a+b)",
            {
                let mut a = c(1);
                one(Rz, 0, &[0.4], &mut a);
                one(Rz, 0, &[0.9], &mut a);
                a
            },
            {
                let mut b = c(1);
                one(Rz, 0, &[1.3], &mut b);
                b
            },
        ),
        (
            "Rx(pi) = -i X",
            {
                let mut a = c(1);
                one(Rx, 0, &[PI], &mut a);
                a
            },
            {
                let mut b = c(1);
                one(X, 0, &[], &mut b);
                b
            },
        ),
    ];

    for (name, a, b) in cases {
        assert_equiv(&a, &b, name);
    }

    // 2-qubit relations.
    for theta in [0.0, 0.37, 1.9, -2.4] {
        let mut a = c(2);
        two(Rzz, 0, 1, &[theta], &mut a);
        let mut b = c(2);
        two(Cx, 0, 1, &[], &mut b);
        one(Rz, 1, &[theta], &mut b);
        two(Cx, 0, 1, &[], &mut b);
        assert_equiv(&a, &b, &format!("Rzz({theta}) = CX Rz CX"));
    }

    let mut a = c(2);
    two(Swap, 0, 1, &[], &mut a);
    let mut b = c(2);
    two(Cx, 0, 1, &[], &mut b);
    two(Cx, 1, 0, &[], &mut b);
    two(Cx, 0, 1, &[], &mut b);
    assert_equiv(&a, &b, "Swap = 3 CX");

    let mut a = c(2);
    two(Cz, 0, 1, &[], &mut a);
    let mut b = c(2);
    one(H, 1, &[], &mut b);
    two(Cx, 0, 1, &[], &mut b);
    one(H, 1, &[], &mut b);
    assert_equiv(&a, &b, "Cz = H CX H");

    let mut a = c(2);
    two(Cx, 0, 1, &[], &mut a);
    two(Cx, 0, 1, &[], &mut a);
    assert_equiv(&a, &c(2), "CX CX = I");

    // SWAP really swaps: SWAP followed by X on 0 equals X on 1 followed by SWAP.
    let mut a = c(2);
    two(Swap, 0, 1, &[], &mut a);
    one(X, 0, &[], &mut a);
    let mut b = c(2);
    one(X, 1, &[], &mut b);
    two(Swap, 0, 1, &[], &mut b);
    assert_equiv(&a, &b, "SWAP then X_0 = X_1 then SWAP");
}

#[test]
fn non_equivalent_circuits_are_rejected() {
    use GateKind::*;

    let mut a = c(1);
    one(X, 0, &[], &mut a);
    let mut b = c(1);
    one(Z, 0, &[], &mut b);
    assert_not_equiv(&a, &b, "X vs Z");

    assert_not_equiv(&a, &c(1), "X vs I");

    let mut h = c(1);
    one(H, 0, &[], &mut h);
    assert_not_equiv(&h, &c(1), "H vs I");

    // Appending X to a random circuit always changes the unitary.
    let base = random_circuit(11, &RandomCircuitConfig::general(4, 40));
    let mut modified = base.clone();
    one(X, 3, &[], &mut modified);
    assert_not_equiv(&base, &modified, "random vs random + X");
}

#[test]
fn random_circuits_with_inserted_identities_are_equivalent() {
    use GateKind::*;

    let _ = rng(9001); // keep the deterministic RNG helper imported for reuse
    for seed in 0..12u64 {
        let nq = 2 + (seed as u32 % 3);
        let base = random_circuit(seed, &RandomCircuitConfig::general(nq, 30));
        let mut modified = base.clone();

        // Append a random collection of identity pairs (possibly with random angles).
        for _ in 0..5 {
            let pick = (seed as usize + modified.len()) % 8;
            match pick {
                0 => {
                    one(H, 0, &[], &mut modified);
                    one(H, 0, &[], &mut modified);
                }
                1 => {
                    two(Cx, 0, 1, &[], &mut modified);
                    two(Cx, 0, 1, &[], &mut modified);
                }
                2 => {
                    let theta = 0.1 + 0.37 * (modified.len() as f64);
                    one(Rx, 1, &[theta], &mut modified);
                    one(Rx, 1, &[-theta], &mut modified);
                }
                3 => {
                    one(S, 0, &[], &mut modified);
                    one(Sdg, 0, &[], &mut modified);
                }
                4 => {
                    let theta = 0.2 + 0.11 * (modified.len() as f64);
                    two(Rzz, 0, 1, &[theta], &mut modified);
                    two(Rzz, 0, 1, &[-theta], &mut modified);
                }
                5 => {
                    one(T, 1, &[], &mut modified);
                    one(Tdg, 1, &[], &mut modified);
                }
                6 => {
                    two(Swap, 0, 1, &[], &mut modified);
                    two(Swap, 0, 1, &[], &mut modified);
                }
                _ => {
                    let theta = 0.5 + 0.7 * (seed as f64);
                    one(U3, 0, &[theta, 0.3, 1.1], &mut modified);
                    // U3(t, p, l)^dagger = U3(-t, -l, -p), up to global phase.
                    one(U3, 0, &[-theta, -1.1, -0.3], &mut modified);
                }
            }
        }

        let report = check_unitary_equiv(&base, &modified, 1e-9).unwrap();
        assert!(
            report.equivalent,
            "seed {seed}: identity insertion changed unitary (max_error={:.3e})",
            report.max_error
        );
    }
}

#[test]
fn barriers_are_semantically_transparent() {
    use GateKind::*;

    let mut a = c(2);
    one(H, 0, &[], &mut a);
    two(Cx, 0, 1, &[], &mut a);
    let mut b = a.clone();
    b.add_barrier(&[0, 1]);
    assert_equiv(&a, &b, "barrier is transparent to the unitary");

    // Both simulators skip barriers (and draw no randomness for them).
    let mut m = Circuit::new(2, 2);
    one(H, 0, &[], &mut m);
    two(Cx, 0, 1, &[], &mut m);
    m.add_barrier(&[0, 1]);
    m.add_measure(0, 0);
    m.add_measure(1, 1);
    let sv = run_statevector(&m, &mut rng(0)).unwrap();
    let st = run_stabilizer(&m, &mut rng(0)).unwrap();
    assert_eq!(sv.outcomes, st.outcomes);
    assert!(stabilizer_state_matches(&st.state, &sv.state, 1e-9).unwrap());
}

#[test]
fn conditionals_execute_with_classical_state() {
    use GateKind::*;

    // c[0] = 1 from measuring X|0>. The first guard (value 1) fires, the
    // second (value 2) does not, so q1 is flipped exactly once.
    let mut c = Circuit::new(2, 2);
    c.add_gate(X, &[0], &[]);
    c.add_measure(0, 0);
    c.add_if(Condition {
        offset: 0,
        width: 2,
        value: 1,
    });
    c.add_gate(X, &[1], &[]);
    c.add_end_if();
    c.add_if(Condition {
        offset: 0,
        width: 2,
        value: 2,
    });
    c.add_gate(X, &[1], &[]);
    c.add_end_if();
    c.add_measure(1, 1);
    c.validate().unwrap();

    let sv = run_statevector(&c, &mut rng(5)).unwrap();
    let st = run_stabilizer(&c, &mut rng(5)).unwrap();
    assert_eq!(sv.outcomes, st.outcomes);
    assert_eq!(sv.outcomes.len(), 2);
    assert!(sv.outcomes[0].outcome && sv.outcomes[1].outcome);
    assert!(stabilizer_state_matches(&st.state, &sv.state, 1e-9).unwrap());
    assert!((sv.state.amplitude(3) - qcc_core::C64::new(1.0, 0.0)).norm() < 1e-12);

    // Little-endian register value: setting c[1] gives value 2.
    let mut c = Circuit::new(2, 2);
    c.add_gate(X, &[1], &[]);
    c.add_measure(1, 1);
    c.add_if(Condition {
        offset: 0,
        width: 2,
        value: 2,
    });
    c.add_gate(X, &[0], &[]);
    c.add_end_if();
    c.add_measure(0, 0);
    let sim = run_statevector(&c, &mut rng(6)).unwrap();
    assert_eq!(sim.outcomes.len(), 2);
    assert!(sim.outcomes.iter().all(|o| o.outcome));

    // A skipped branch does not run its measurements.
    let mut skipped = Circuit::new(1, 2);
    skipped.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    skipped.add_measure(0, 1);
    skipped.add_end_if();
    let sim = run_statevector(&skipped, &mut rng(9)).unwrap();
    assert!(sim.outcomes.is_empty());
}

#[test]
fn nested_conditionals_skip_correctly() {
    use GateKind::*;

    // Outer false, inner true: everything in the outer region is skipped.
    let mut c = Circuit::new(1, 1);
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 0,
    });
    c.add_gate(X, &[0], &[]);
    c.add_end_if();
    c.add_gate(X, &[0], &[]);
    c.add_end_if();
    c.validate().unwrap();
    let sv = run_statevector(&c, &mut rng(0)).unwrap();
    let st = run_stabilizer(&c, &mut rng(0)).unwrap();
    assert!((sv.state.amplitude(0) - qcc_core::C64::new(1.0, 0.0)).norm() < 1e-12);
    assert!(stabilizer_state_matches(&st.state, &sv.state, 1e-9).unwrap());

    // Outer true, inner false: only the inner region is skipped, the rest runs.
    let mut c = Circuit::new(1, 1);
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 0,
    });
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    c.add_gate(X, &[0], &[]);
    c.add_end_if();
    c.add_gate(X, &[0], &[]);
    c.add_end_if();
    c.validate().unwrap();
    let sv = run_statevector(&c, &mut rng(0)).unwrap();
    let st = run_stabilizer(&c, &mut rng(0)).unwrap();
    assert!((sv.state.amplitude(1) - qcc_core::C64::new(1.0, 0.0)).norm() < 1e-12);
    assert!(stabilizer_state_matches(&st.state, &sv.state, 1e-9).unwrap());
}

#[test]
fn condition_holds_handles_wide_registers() {
    let mut bits = vec![false; 70];
    assert!(condition_holds(
        &Condition {
            offset: 0,
            width: 70,
            value: 0
        },
        &bits
    ));
    // A set bit above 63 can never match a u64 value.
    bits[69] = true;
    assert!(!condition_holds(
        &Condition {
            offset: 0,
            width: 70,
            value: 0
        },
        &bits
    ));
    bits[69] = false;
    bits[65] = true;
    bits[2] = true;
    assert!(!condition_holds(
        &Condition {
            offset: 0,
            width: 70,
            value: 4
        },
        &bits
    ));
    bits[65] = false;
    assert!(condition_holds(
        &Condition {
            offset: 0,
            width: 70,
            value: 4
        },
        &bits
    ));
    // Offset sub-registers.
    assert!(condition_holds(
        &Condition {
            offset: 2,
            width: 1,
            value: 1
        },
        &bits
    ));
}

#[test]
fn unitary_matrix_rejects_conditionals() {
    let mut c = Circuit::new(1, 1);
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 0,
    });
    c.add_gate(GateKind::X, &[0], &[]);
    c.add_end_if();
    let err = unitary_matrix(&c).unwrap_err();
    assert!(matches!(err, VerifyError::NonUnitary(op) if op == OpCode::IF));
}

#[test]
fn unitary_matrix_rejects_dynamic_circuits() {
    let mut a = Circuit::new(2, 1);
    a.add_measure(0, 0);
    assert!(matches!(
        unitary_matrix(&a),
        Err(VerifyError::NonUnitary(_))
    ));

    let mut r = Circuit::new(1, 0);
    r.add_reset(0);
    assert!(matches!(
        unitary_matrix(&r),
        Err(VerifyError::NonUnitary(_))
    ));
}

#[test]
fn statevector_basics() {
    use GateKind::*;

    // Bell state.
    let mut b = c(2);
    one(H, 0, &[], &mut b);
    two(Cx, 0, 1, &[], &mut b);
    let sim = run_statevector(&b, &mut rng(1)).unwrap();
    let amps = sim.state.amplitudes();
    let s = std::f64::consts::FRAC_1_SQRT_2;
    assert!((amps[0] - qcc_core::C64::new(s, 0.0)).norm() < 1e-12);
    assert!((amps[3] - qcc_core::C64::new(s, 0.0)).norm() < 1e-12);
    assert!(amps[1].norm() < 1e-12 && amps[2].norm() < 1e-12);
    assert!((sim.state.norm_sqr() - 1.0).abs() < 1e-12);

    // Bell measurement correlation across seeds.
    for seed in 0..20u64 {
        let mut m = Circuit::new(2, 2);
        one(H, 0, &[], &mut m);
        two(Cx, 0, 1, &[], &mut m);
        m.add_measure(0, 0);
        m.add_measure(1, 1);
        let sim = run_statevector(&m, &mut rng(seed)).unwrap();
        assert_eq!(sim.outcomes.len(), 2);
        assert_eq!(sim.outcomes[0].outcome, sim.outcomes[1].outcome);
    }

    // X then reset is always |0>, regardless of RNG stream.
    for seed in 0..10u64 {
        let mut r = c(1);
        one(X, 0, &[], &mut r);
        r.add_reset(0);
        let sim = run_statevector(&r, &mut rng(seed)).unwrap();
        assert!((sim.state.amplitude(0) - qcc_core::C64::new(1.0, 0.0)).norm() < 1e-12);
    }

    // Deterministic measurement on |0>.
    let mut m = Circuit::new(1, 1);
    m.add_measure(0, 0);
    let sim = run_statevector(&m, &mut rng(2)).unwrap();
    assert!(!sim.outcomes[0].outcome);
}

#[test]
fn random_circuits_preserve_norm() {
    for seed in 0..10u64 {
        let circ = random_circuit(seed, &RandomCircuitConfig::general(6, 150));
        let sim = run_statevector(&circ, &mut rng(seed ^ 0xABCD)).unwrap();
        let norm = sim.state.norm_sqr();
        assert!(
            (norm - 1.0).abs() < 1e-9,
            "seed {seed}: norm drifted to {norm}"
        );
    }
}

#[test]
fn stabilizer_rejects_non_clifford_gates() {
    let mut circ = c(1);
    one(GateKind::T, 0, &[], &mut circ);
    let err = run_stabilizer(&circ, &mut rng(0)).unwrap_err();
    assert!(matches!(err, qcc_sim::SimError::NotClifford(GateKind::T)));
}

#[test]
fn stabilizer_deterministic_measurements() {
    // |0> measures 0; X|0> measures 1.
    let mut s = StabilizerState::new(1);
    assert!(!s.measure(0, &mut rng(0)));
    s.apply_gate(GateKind::X, &[0], &[]).unwrap();
    assert!(s.measure(0, &mut rng(0)));
    // Reset brings it back to |0>.
    s.reset(0, &mut rng(0));
    assert!(!s.measure(0, &mut rng(0)));
}

#[test]
fn stabilizer_matches_statevector_on_random_dynamic_circuits() {
    // Mix qubit counts, many seeds, and both random and deterministic
    // measurement branches. This is the main oracle for the tableau code,
    // including its sign bookkeeping.
    for seed in 0..200u64 {
        let nq = 2 + (seed as u32 % 5);
        let cfg = RandomCircuitConfig::clifford_dynamic(nq, 150);
        let circ = random_circuit(seed, &cfg);

        let sv_sim = run_statevector(&circ, &mut rng(seed)).unwrap();
        let st_sim = run_stabilizer(&circ, &mut rng(seed)).unwrap();

        assert_eq!(
            sv_sim.outcomes, st_sim.outcomes,
            "seed {seed} (nq={nq}): measurement records differ"
        );
        let matches = stabilizer_state_matches(&st_sim.state, &sv_sim.state, 1e-9).unwrap();
        assert!(
            matches,
            "seed {seed} (nq={nq}): stabilizer tableau disagrees with statevector"
        );
    }
}

#[test]
fn stabilizer_handles_many_qubits() {
    // 64 qubits: GHZ state, then measure all qubits; all outcomes must agree.
    let n = 64u32;
    let mut circ = Circuit::new(n, n);
    circ.add_gate(GateKind::H, &[0], &[]);
    for q in 1..n {
        circ.add_gate(GateKind::Cx, &[q - 1, q], &[]);
    }
    for q in 0..n {
        circ.add_measure(q, q);
    }
    let sim = run_stabilizer(&circ, &mut rng(77)).unwrap();
    let first = sim.outcomes[0].outcome;
    assert!(sim.outcomes.iter().all(|o| o.outcome == first));
    assert_eq!(sim.outcomes.len() as u32, n);
}

#[test]
fn stabilizer_state_vector_check_detects_wrong_state() {
    // Compare |0> tableau against |1> statevector: must not match.
    let st = StabilizerState::new(1);
    let sv0 = StateVector::zero_state(1);
    let sv1 = StateVector::basis_state(1, 1);
    assert!(stabilizer_state_matches(&st, &sv0, 1e-9).unwrap());
    assert!(!stabilizer_state_matches(&st, &sv1, 1e-9).unwrap());
}

#[test]
fn is_equivalent_wrapper() {
    let mut a = c(1);
    one(GateKind::H, 0, &[], &mut a);
    let mut b = c(1);
    one(GateKind::Z, 0, &[], &mut b);
    one(GateKind::H, 0, &[], &mut b);
    one(GateKind::Z, 0, &[], &mut b);
    // H Z H Z = X Z = -i Y != H
    assert!(!is_equivalent(&a, &b, 1e-9).unwrap());
}
