//! Semantic checks of parsed QASM programs through the M0 oracle.

use qcc_core::Circuit;
use qcc_parse::parse_str;
use qcc_verify::check_unitary_equiv;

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
