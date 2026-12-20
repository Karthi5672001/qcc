//! Printer and parse -> print -> parse round-trip tests.

use qcc_core::Circuit;
use qcc_parse::{parse_str, to_qasm, write_qasm};
use std::io;

const GOLDEN: &str = include_str!("golden/bell.qasm");

fn parse_ok(src: &str) -> Circuit {
    parse_str(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsource:\n{src}"))
}

#[test]
fn golden_program_prints_exactly() {
    let c1 = parse_ok(GOLDEN);
    let printed = to_qasm(&c1);
    assert_eq!(
        printed, GOLDEN,
        "printer output drifted from the golden file"
    );
    let c2 = parse_ok(&printed);
    assert_eq!(c1, c2);
    assert_eq!(to_qasm(&c2), printed);
}

#[test]
fn parse_print_parse_is_stable() {
    let sources: &[&str] = &[
        // Empty circuit.
        "OPENQASM 2.0;",
        // Registers only (including unused classical bits).
        "OPENQASM 2.0;\nqreg q[3];\ncreg c[2];\n",
        // Multiple registers flatten to q / c.
        "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg a[2];
qreg b[3];
creg x[1];
creg y[2];
h a;
cx a[1], b[2];
measure a -> y;
reset b;
barrier a, b[0];
barrier;
",
        // Every gate alias is expanded and stays expanded.
        "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[3];
creg c[3];
u1(0.5) q[0];
u2(0.3, 1.1) q[1];
p(-0.7) q[2];
cy q[0], q[1];
ch q[1], q[2];
crz(0.4) q[2], q[0];
ccx q[0], q[1], q[2];
rx(pi/3) q[0];
ry(2*pi) q[1];
rz(sqrt(2)) q[2];
u3(0.1, -0.2, pi) q[0];
cz q[0], q[2];
swap q[0], q[1];
rzz(-0.6) q[1], q[2];
measure q -> c;
",
        // Comments and blank statements vanish.
        "// c1\nOPENQASM 2.0; /* c2 */\n\nqreg q[1];;\nh q[0]; // tail\n",
        // Float formatting edge cases.
        "\
OPENQASM 2.0;
qreg q[4];
rx(1e300) q[0];
rx(1e-300) q[1];
ry(-0.0) q[2];
rz(0.1) q[3];
u3(1.0, 2.0, 3.0) q[0];
",
    ];

    for src in sources {
        let c1 = parse_ok(src);
        c1.validate().unwrap();
        let printed = to_qasm(&c1);
        let c2 = parse_ok(&printed);
        assert_eq!(
            c1, c2,
            "round-trip changed the circuit for:\n{src}\nprinted:\n{printed}"
        );
        let printed2 = to_qasm(&c2);
        assert_eq!(printed, printed2, "printer is not idempotent for:\n{src}");
    }
}

#[test]
fn write_qasm_matches_to_qasm() {
    let c = parse_ok(GOLDEN);
    let mut out = Vec::new();
    write_qasm(&c, &mut out).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), to_qasm(&c));
}

#[test]
fn non_finite_parameters_are_rejected() {
    for expr in ["0/0", "1/0", "-1/0"] {
        let src = format!("OPENQASM 2.0;\nqreg q[1];\nrx({expr}) q[0];\n");
        let c = parse_ok(&src);
        let mut out = Vec::new();
        let err = write_qasm(&c, &mut out).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "expr {expr}");
    }
}

#[test]
fn printed_header_omits_empty_registers() {
    let c = parse_ok("OPENQASM 2.0;");
    let text = to_qasm(&c);
    assert_eq!(text, "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n");
    assert_eq!(parse_ok(&text), c);
}
