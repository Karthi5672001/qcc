//! Parser and lowering tests for the QASM 2 subset.

use qcc_core::{Circuit, GateKind, GateKind::*, MAX_BARRIER_QUBITS};
use qcc_parse::parser::{parse_reader, parse_str};
use qcc_parse::{ParseError, Span};
use std::f64::consts::{FRAC_PI_2, PI};

fn parse_ok(src: &str) -> Circuit {
    let c = parse_str(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsource:\n{src}"));
    c.validate().unwrap();
    c
}

fn err(src: &str) -> ParseError {
    parse_str(src).expect_err(&format!("expected an error for:\n{src}"))
}

fn program(body: &str) -> String {
    format!("OPENQASM 2.0;\ninclude \"qelib1.inc\";\n{body}")
}

fn kinds(c: &Circuit) -> Vec<GateKind> {
    c.iter().filter_map(|n| n.op.as_gate()).collect()
}

fn assert_close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
        "got {got}, want {want}"
    );
}

#[test]
fn minimal_programs() {
    let empty = parse_ok("OPENQASM 2.0;");
    assert_eq!(empty.num_qubits(), 0);
    assert_eq!(empty.num_clbits(), 0);
    assert_eq!(empty.len(), 0);

    let commented = parse_ok("// header\nOPENQASM 2.0; // v2\n/* nothing else */\n");
    assert_eq!(commented.len(), 0);

    let with_semis = parse_ok("OPENQASM 2.0;;; qreg q[1];; h q[0]; ;");
    assert_eq!(with_semis.num_qubits(), 1);
    assert_eq!(kinds(&with_semis), vec![H]);
}

#[test]
fn header_errors() {
    assert_eq!(err("").span, Span::new(1, 1));
    assert_eq!(err("qreg q[1];").span, Span::new(1, 1));
    assert_eq!(
        err("include \"qelib1.inc\";\nOPENQASM 2.0;").span,
        Span::new(1, 1)
    );
    // Unsupported version, at the version token.
    assert_eq!(err("OPENQASM 3.0;").span, Span::new(1, 10));
    assert_eq!(err("OPENQASM 2;").span, Span::new(1, 10));
    assert_eq!(err("OPENQASM 2.0").span, Span::new(1, 13));
    assert_eq!(err("OPENQASM 2.0; foo").span, Span::new(1, 15));
}

#[test]
fn bell_circuit_matches_hand_built_ir() {
    let src = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
";
    let parsed = parse_ok(src);

    let mut expected = Circuit::new(2, 2);
    expected.add_gate(H, &[0], &[]);
    expected.add_gate(Cx, &[0, 1], &[]);
    expected.add_measure(0, 0);
    expected.add_measure(1, 1);
    assert_eq!(parsed, expected);
}

#[test]
fn registers_flatten_in_declaration_order() {
    let src = program(
        "\
qreg a[2];
qreg b[3];
creg x[1];
creg y[4];
h a[1];
cx b[2], a[0];
",
    );
    let c = parse_ok(&src);
    assert_eq!(c.num_qubits(), 5);
    assert_eq!(c.num_clbits(), 5);
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 2);
    assert_eq!(nodes[0].gate(), Some(H));
    assert_eq!(nodes[0].qubits, &[1]);
    assert_eq!(nodes[1].gate(), Some(Cx));
    assert_eq!(nodes[1].qubits, &[4, 0]);
}

#[test]
fn gate_parameters_are_evaluated() {
    let src = program(
        "\
qreg q[4];
u3(0.1, -0.2, pi/2) q[0];
rz(2*pi) q[1];
rx(pi) q[2];
ry(1e-2) q[3];
",
    );
    let c = parse_ok(&src);
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 4);
    assert_eq!(nodes[0].gate(), Some(U3));
    assert_eq!(nodes[0].params.len(), 3);
    assert_close(nodes[0].params[0], 0.1);
    assert_close(nodes[0].params[1], -0.2);
    assert_close(nodes[0].params[2], PI / 2.0);
    assert_close(nodes[1].params[0], 2.0 * PI);
    assert_close(nodes[2].params[0], PI);
    assert_close(nodes[3].params[0], 1e-2);
}

#[test]
fn qelib_aliases_expand() {
    let c = parse_ok(&program("qreg q[3];\nu1(0.5) q[0];\n"));
    let n = c.get(c.iter().next().unwrap().id);
    assert_eq!(n.gate(), Some(U3));
    assert_close(n.params[0], 0.0);
    assert_close(n.params[1], 0.0);
    assert_close(n.params[2], 0.5);

    let c = parse_ok(&program("qreg q[3];\nu2(0.3, 1.1) q[1];\n"));
    let n = c.iter().next().unwrap();
    assert_eq!(n.gate(), Some(U3));
    assert_close(n.params[0], FRAC_PI_2);
    assert_close(n.params[1], 0.3);
    assert_close(n.params[2], 1.1);

    let c = parse_ok(&program("qreg q[3];\np(0.5) q[2];\n"));
    let n = c.iter().next().unwrap();
    assert_eq!(n.gate(), Some(U3));
    assert_eq!(n.params[2], 0.5);

    let c = parse_ok(&program("qreg q[2];\ncy q[0], q[1];\n"));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 3);
    assert_eq!(nodes[0].gate(), Some(Sdg));
    assert_eq!(nodes[0].qubits, &[1]);
    assert_eq!(nodes[1].gate(), Some(Cx));
    assert_eq!(nodes[1].qubits, &[0, 1]);
    assert_eq!(nodes[2].gate(), Some(S));
    assert_eq!(nodes[2].qubits, &[1]);

    let c = parse_ok(&program("qreg q[2];\nch q[0], q[1];\n"));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 3);
    assert_eq!(nodes[0].gate(), Some(Ry));
    assert_eq!(nodes[1].gate(), Some(Cx));
    assert_eq!(nodes[2].gate(), Some(Ry));
    assert_close(nodes[0].params[0], std::f64::consts::FRAC_PI_4);
    assert_close(nodes[2].params[0], -std::f64::consts::FRAC_PI_4);

    let c = parse_ok(&program("qreg q[2];\ncrz(0.4) q[0], q[1];\n"));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 2);
    assert_eq!(nodes[0].gate(), Some(Rz));
    assert_eq!(nodes[0].qubits, &[1]);
    assert_close(nodes[0].params[0], 0.2);
    assert_eq!(nodes[1].gate(), Some(Rzz));
    assert_eq!(nodes[1].qubits, &[0, 1]);
    assert_close(nodes[1].params[0], -0.2);

    let c = parse_ok(&program("qreg q[3];\nccx q[0], q[2], q[1];\n"));
    assert_eq!(c.len(), 15);
    assert_eq!(c.iter().filter(|n| n.gate() == Some(Cx)).count(), 6);
}

#[test]
fn register_broadcast() {
    let c = parse_ok(&program("qreg q[3];\nqreg r[3];\nh q;\ncx q, r;\n"));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 6);
    for (i, n) in nodes[..3].iter().enumerate() {
        assert_eq!(n.gate(), Some(H));
        assert_eq!(n.qubits, &[i as u32]);
    }
    for i in 0..3u32 {
        let n = &nodes[3 + i as usize];
        assert_eq!(n.gate(), Some(Cx));
        assert_eq!(n.qubits, &[i, i + 3]);
    }

    // Parameter expressions apply to every broadcast copy.
    let c = parse_ok(&program("qreg q[2];\nrz(pi/2) q;\n"));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 2);
    for n in &nodes {
        assert_close(n.params[0], PI / 2.0);
    }
}

#[test]
fn measure_reset_barrier() {
    let src = program(
        "\
qreg q[3];
creg c[3];
measure q -> c;
measure q[1] -> c[2];
reset q;
reset q[2];
barrier q;
barrier q[2], q[0];
barrier;
",
    );
    let c = parse_ok(&src);
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 11);

    for i in 0..3u32 {
        assert!(nodes[i as usize].is_measure());
        assert_eq!(nodes[i as usize].qubits, &[i]);
        assert_eq!(nodes[i as usize].clbits, &[i]);
    }
    assert_eq!(nodes[3].qubits, &[1]);
    assert_eq!(nodes[3].clbits, &[2]);

    for i in 0..3u32 {
        let n = &nodes[4 + i as usize];
        assert!(n.is_reset());
        assert_eq!(n.qubits, &[i]);
    }
    assert_eq!(nodes[7].qubits, &[2]);

    assert!(nodes[8].is_barrier());
    assert_eq!(nodes[8].qubits, &[0, 1, 2]);
    assert_eq!(nodes[8].op, qcc_core::OpCode::BARRIER);
    assert!(nodes[9].is_barrier());
    assert_eq!(nodes[9].qubits, &[2, 0]);
    assert!(nodes[10].is_barrier());
    assert!(nodes[10].qubits.is_empty());
    assert_eq!(c.len(), nodes.len());
}

#[test]
fn wide_barriers_are_split_into_chunks() {
    let src = program("qreg q[70000];\nbarrier q;\n");
    let c = parse_ok(&src);
    assert_eq!(c.num_qubits(), 70_000);
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 2);
    assert_eq!(nodes[0].qubits.len(), MAX_BARRIER_QUBITS);
    assert_eq!(nodes[0].qubits[0], 0);
    assert_eq!(
        nodes[0].qubits[MAX_BARRIER_QUBITS - 1] as usize,
        MAX_BARRIER_QUBITS - 1
    );
    let rest = 70_000 - MAX_BARRIER_QUBITS;
    assert_eq!(nodes[1].qubits.len(), rest);
    assert_eq!(nodes[1].qubits[0] as usize, MAX_BARRIER_QUBITS);
    assert_eq!(nodes[1].qubits[rest - 1], 69_999);
}

#[test]
fn deferred_statements_have_clear_errors() {
    assert_eq!(err("OPENQASM 2.0;\ngate foo a { }").span, Span::new(2, 1));
    assert_eq!(err("OPENQASM 2.0;\nopaque foo;").span, Span::new(2, 1));
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 1) x q[0];").span,
        Span::new(4, 1)
    );
}

#[test]
fn unknown_gate_and_include_errors() {
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nfoo q[0];").span,
        Span::new(3, 1)
    );
    // Gate names are case-sensitive.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nH q[0];").span,
        Span::new(3, 1)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ninclude \"other.inc\";").span,
        Span::new(2, 9)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ninclude qelib1.inc;").span,
        Span::new(2, 9)
    );
    assert_eq!(err("OPENQASM 2.0;\ninclude;").span, Span::new(2, 8));
}

#[test]
fn register_declaration_errors() {
    // Declarations must precede operations.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nh q[0];\nqreg r[1];").span,
        Span::new(4, 1)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nh q[0];\ncreg c[1];").span,
        Span::new(4, 1)
    );
    // Duplicate name across qreg and creg (shared namespace).
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg q[1];").span,
        Span::new(3, 6)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nqreg q[2];").span,
        Span::new(3, 6)
    );
    // Size problems.
    assert_eq!(err("OPENQASM 2.0;\nqreg q[0];").span, Span::new(2, 8));
    assert_eq!(err("OPENQASM 2.0;\nqreg q[a];").span, Span::new(2, 8));
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[4294967296];").span,
        Span::new(2, 8)
    );
    assert_eq!(err("OPENQASM 2.0;\nqreg q;").span, Span::new(2, 7));
    assert_eq!(err("OPENQASM 2.0;\nqreg 5[2];").span, Span::new(2, 6));
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\ncreg c[4294967296];").span,
        Span::new(3, 8)
    );
    // Total qubit count overflow.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg a[4294967295];\nqreg b[2];").span,
        Span::new(3, 8)
    );
}

#[test]
fn operand_and_parameter_errors() {
    // Out-of-bounds qubit index: reported at the argument (`q[2]`).
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\nh q[2];").span,
        Span::new(3, 3)
    );
    assert_eq!(err("OPENQASM 2.0;\nh r[0];").span, Span::new(2, 3));
    // Non-integer index, and a negative sign where an index was expected.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\nh q[x];").span,
        Span::new(3, 5)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\nh q[-1];").span,
        Span::new(3, 5)
    );
    // Arity and parameter count errors point at the gate name.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\ncx q[0];").span,
        Span::new(3, 1)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nrx q[0];").span,
        Span::new(3, 1)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nh(1) q[0];").span,
        Span::new(3, 1)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nu3(0.1, 0.2) q[0];").span,
        Span::new(3, 1)
    );
    // Bad expressions inside gate parameters: position inside the expression.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nrx(theta) q[0];").span,
        Span::new(3, 4)
    );
    // `rx()` is a zero-parameter call, so the count error points at the gate.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nrx() q[0];").span,
        Span::new(3, 1)
    );
    // A missing comma leaves `cx` with one operand, so the arity error fires
    // first, at the gate name.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\ncx q[0] q[1];").span,
        Span::new(3, 1)
    );
    // `barrier` has no fixed arity, so the missing comma shows up at the token
    // found where `;` was expected.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\nbarrier q[0] q[1];").span,
        Span::new(3, 14)
    );
    // Missing semicolon at end of input: reported at EOF.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nh q[0]").span,
        Span::new(3, 7)
    );
}

#[test]
fn broadcasting_and_measure_errors() {
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\nqreg r[3];\ncx q, r;").span,
        Span::new(4, 7)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\nqreg r[2];\ncx q[0], r;").span,
        Span::new(4, 10)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\nqreg r[2];\ncx q, r[0];").span,
        Span::new(4, 7)
    );
    // Whole-register gates on classical registers are rejected.
    assert_eq!(err("OPENQASM 2.0;\ncreg c[2];\nh c;").span, Span::new(3, 3));
    // measure: mismatched register sizes -> at `measure`.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\ncreg c[3];\nmeasure q -> c;").span,
        Span::new(4, 1)
    );
    // measure: mixed register / indexed -> at second argument.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\ncreg c[2];\nmeasure q -> c[0];").span,
        Span::new(4, 14)
    );
    // measure: wrong register kinds.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[2];\ncreg c[2];\nmeasure c -> q;").span,
        Span::new(4, 9)
    );
    // measure: missing arrow -> at the token found instead.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[0] c[0];").span,
        Span::new(4, 14)
    );
    // reset: must be a qubit.
    assert_eq!(
        err("OPENQASM 2.0;\ncreg c[1];\nreset c[0];").span,
        Span::new(3, 7)
    );
}

#[test]
fn parse_reader_matches_parse_str() {
    let src = program("qreg q[2];\ncreg c[2];\nh q[0];\ncx q[0], q[1];\nmeasure q -> c;\n");
    let a = parse_ok(&src);
    let b = parse_reader(src.as_bytes()).unwrap();
    assert_eq!(a, b);
}
