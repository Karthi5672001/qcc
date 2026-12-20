//! Semantic checks of parsed QASM programs through the M0 oracle.

use qcc_core::Circuit;
use qcc_core::random::rng;
use qcc_parse::parse_str;
use qcc_sim::{run_stabilizer, run_statevector};
use qcc_verify::{check_unitary_equiv, stabilizer_state_matches};

fn parse_ok(src: &str) -> Circuit {
    let c = parse_str(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsource:\n{src}"));
    c.validate().unwrap();
    c
}

fn program(body: &str) -> String {
    format!("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\n{body}")
}

fn assert_equiv(a: &str, b: &str) {
    let ca = parse_ok(&program(a));
    let cb = parse_ok(&program(b));
    let report = check_unitary_equiv(&ca, &cb, 1e-9).unwrap();
    assert!(
        report.equivalent,
        "{a:?} vs {b:?}: max_error = {:.3e}",
        report.max_error
    );
}

#[test]
fn parsed_gates_match_known_identities() {
    assert_equiv(
        "rzz(0.6) q[0], q[1];",
        "cx q[0], q[1]; rz(0.6) q[1]; cx q[0], q[1];",
    );
    assert_equiv("cx q[0], q[2];", "h q[2]; cz q[0], q[2]; h q[2];");
    assert_equiv("u1(0.4) q[1];", "u3(0.0, 0.0, 0.4) q[1];");
    assert_equiv("x q[0];", "u3(pi, 0, pi) q[0];");
    assert_equiv("h q[0]; h q[0];", "");
    assert_equiv("rz(0.25) q[0]; rz(0.5) q[0];", "rz(0.75) q[0];");
    assert_equiv(
        "swap q[0], q[1];",
        "cx q[0], q[1]; cx q[1], q[0]; cx q[0], q[1];",
    );
    assert_equiv("s q[0]; sdg q[0];", "");
    assert_equiv("cy q[0], q[1]; cy q[0], q[1];", "");
    assert_equiv("ccx q[0], q[1], q[2]; ccx q[0], q[1], q[2];", "");
}

#[test]
fn measurement_circuits_are_rejected_by_unitary_checker() {
    let src = "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\n";
    let with_measure = parse_ok(src);
    assert!(check_unitary_equiv(&with_measure, &with_measure, 1e-9).is_err());
}

/// Parse QASM, run both simulators with the same seed, and check that they
/// agree on measurement outcomes and on the final state.
fn simulate_both(src: &str) -> qcc_sim::Simulation {
    let c = parse_ok(src);
    let seed = 0x5eed;
    let sv = run_statevector(&c, &mut rng(seed)).unwrap();
    let st = run_stabilizer(&c, &mut rng(seed)).unwrap();
    assert_eq!(
        sv.outcomes, st.outcomes,
        "simulator outcomes differ for:\n{src}"
    );
    assert!(
        stabilizer_state_matches(&st.state, &sv.state, 1e-9).unwrap(),
        "final states differ for:\n{src}"
    );
    sv
}

#[test]
fn qasm_if_condition_true_and_false() {
    // c = 1 after measuring X|0>; the guard fires, flipping q1.
    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[2];
creg c[2];
x q[0];
measure q[0] -> c[0];
if (c == 1) x q[1];
measure q[1] -> c[1];
",
    );
    assert_eq!(sim.outcomes.len(), 2);
    assert!(sim.outcomes.iter().all(|o| o.outcome));

    // Value 2 never matches c == 1, so q1 stays |0>.
    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[2];
creg c[2];
x q[0];
measure q[0] -> c[0];
if (c == 2) x q[1];
measure q[1] -> c[1];
",
    );
    assert_eq!(sim.outcomes.len(), 2);
    assert!(sim.outcomes[0].outcome);
    assert!(!sim.outcomes[1].outcome);
}

#[test]
fn qasm_if_register_bits_are_little_endian() {
    // c[1] = 1 means the register value is 2, not 1.
    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[2];
creg c[2];
x q[1];
measure q[1] -> c[1];
if (c == 1) x q[0];
measure q[0] -> c[0];
",
    );
    assert_eq!(sim.outcomes.len(), 2);
    assert!(sim.outcomes[0].outcome);
    assert!(!sim.outcomes[1].outcome);

    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[2];
creg c[2];
x q[1];
measure q[1] -> c[1];
if (c == 2) x q[0];
measure q[0] -> c[0];
",
    );
    assert_eq!(sim.outcomes.len(), 2);
    assert!(sim.outcomes.iter().all(|o| o.outcome));
}

#[test]
fn qasm_if_guards_broadcast_and_user_gate_expansions() {
    // `if (c == 1) x q;` guards all three broadcast copies.
    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[3];
creg c[3];
x q[0];
measure q[0] -> c[0];
if (c == 1) x q;
measure q -> c;
",
    );
    // First measurement sets c[0]. Then X flips all three qubits (q0: 1->0,
    // q1: 0->1, q2: 0->1) and the broadcast measurements read c again.
    let bits: Vec<bool> = sim.outcomes.iter().map(|o| o.outcome).collect();
    assert_eq!(bits, vec![true, false, true, true]);

    // A user-defined gate under `if` executes only when the condition holds.
    let base = "\
OPENQASM 2.0;
gate flip a { x a; }
qreg q[1];
creg c[1];
if (c == COND) flip q[0];
measure q[0] -> c[0];
";
    let sim = simulate_both(&base.replace("COND", "0"));
    assert_eq!(sim.outcomes.len(), 1);
    assert!(sim.outcomes[0].outcome);
    let sim = simulate_both(&base.replace("COND", "1"));
    assert_eq!(sim.outcomes.len(), 1);
    assert!(!sim.outcomes[0].outcome);
}

#[test]
fn qasm_if_guards_measure_and_reset() {
    // Guarded measure runs when the condition holds.
    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[1];
creg c[2];
if (c == 0) measure q[0] -> c[1];
",
    );
    assert_eq!(sim.outcomes.len(), 1);
    assert!(!sim.outcomes[0].outcome);
    assert_eq!(sim.outcomes[0].clbit, 1);

    // Guarded measure is skipped when the condition does not hold.
    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[1];
creg c[1];
x q[0];
measure q[0] -> c[0];
if (c == 0) measure q[0] -> c[0];
",
    );
    assert_eq!(sim.outcomes.len(), 1);

    // Guarded reset: c == 0 fires; reset |+> then measure (random) still works.
    let sim = simulate_both(
        "\
OPENQASM 2.0;
qreg q[1];
creg c[1];
h q[0];
if (c == 0) reset q[0];
if (c == 0) x q[0];
measure q[0] -> c[0];
",
    );
    assert_eq!(sim.outcomes.len(), 1);
    assert!(sim.outcomes[0].outcome);
}
