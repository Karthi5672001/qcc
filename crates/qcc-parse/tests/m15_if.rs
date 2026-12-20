//! M1.5: `if (creg == N) op;` parsing, lowering, printing, and semantics.

use qcc_core::{Circuit, Condition, GateKind::*, OpCode};
use qcc_parse::{ParseError, Span, parse_str, to_qasm, write_qasm};
use std::io;

fn parse_ok(src: &str) -> Circuit {
    let c = parse_str(src).unwrap_or_else(|e| panic!("parse failed: {e}\nsource:\n{src}"));
    c.validate().unwrap();
    c
}

fn err(src: &str) -> ParseError {
    parse_str(src).expect_err(&format!("expected an error for:\n{src}"))
}

fn program(body: &str) -> String {
    format!("OPENQASM 2.0;\n{body}")
}

#[test]
fn if_lowers_to_guard_markers_around_the_operation() {
    let c = parse_ok(&program(
        "\
qreg q[2];
creg c[2];
measure q[0] -> c[0];
measure q[1] -> c[1];
if (c == 1) x q[0];
",
    ));
    assert_eq!(c.num_qubits(), 2);
    assert_eq!(c.num_clbits(), 2);
    assert_eq!(c.len(), 5);
    let nodes: Vec<_> = c.iter().collect();
    assert!(nodes[0].is_measure());
    assert!(nodes[1].is_measure());
    assert!(nodes[2].is_if());
    assert_eq!(nodes[2].op, OpCode::IF);
    assert_eq!(
        nodes[2].condition,
        Some(Condition {
            offset: 0,
            width: 2,
            value: 1
        })
    );
    assert!(nodes[2].qubits.is_empty());
    assert_eq!(nodes[3].gate(), Some(X));
    assert_eq!(nodes[3].qubits, &[0]);
    assert_eq!(nodes[3].condition, None);
    assert!(nodes[4].is_end_if());
    assert_eq!(nodes[4].op, OpCode::END_IF);
    assert!(!c.is_unitary());
    assert!(c.is_clifford());
}

#[test]
fn if_can_guard_measure_reset_and_broadcasts() {
    // Guarded measure.
    let c = parse_ok(&program(
        "qreg q[1];\ncreg c[2];\nif (c == 0) measure q[0] -> c[1];\n",
    ));
    let nodes: Vec<_> = c.iter().collect();
    let ops: Vec<OpCode> = nodes.iter().map(|n| n.op).collect();
    assert_eq!(ops, vec![OpCode::IF, OpCode::MEASURE, OpCode::END_IF]);
    assert_eq!(nodes[0].condition.unwrap().value, 0);
    assert_eq!(nodes[1].clbits, &[1]);

    // Guarded reset.
    let c = parse_ok(&program(
        "qreg q[2];\ncreg c[1];\nif (c == 1) reset q[1];\n",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 3);
    assert!(nodes[0].is_if());
    assert!(nodes[1].is_reset());
    assert_eq!(nodes[1].qubits, &[1]);
    assert!(nodes[2].is_end_if());

    // Guarded broadcast gate: one guard around all emitted nodes.
    let c = parse_ok(&program("qreg q[3];\ncreg c[1];\nif (c == 1) x q;\n"));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 5);
    assert!(nodes[0].is_if());
    for (i, n) in nodes[1..4].iter().enumerate() {
        assert_eq!(n.gate(), Some(X));
        assert_eq!(n.qubits, &[i as u32]);
    }
    assert!(nodes[4].is_end_if());

    // Guarded broadcast measure.
    let c = parse_ok(&program(
        "qreg q[2];\ncreg a[2];\ncreg b[2];\nif (b == 0) measure q -> b;\n",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 4);
    assert!(nodes[0].is_if());
    assert_eq!(
        nodes[0].condition,
        Some(Condition {
            offset: 2,
            width: 2,
            value: 0
        })
    );
    for i in 0..2u32 {
        assert!(nodes[1 + i as usize].is_measure());
        assert_eq!(nodes[1 + i as usize].qubits, &[i]);
        assert_eq!(nodes[1 + i as usize].clbits, &[2 + i]);
    }
    assert!(nodes[3].is_end_if());
}

#[test]
fn if_guards_multi_node_expansions() {
    // Alias `cy` expands to three nodes, all inside one guard.
    let c = parse_ok(&program(
        "qreg q[2];\ncreg c[1];\nif (c == 0) cy q[0], q[1];\n",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 5);
    assert!(nodes[0].is_if());
    assert_eq!(nodes[1].gate(), Some(Sdg));
    assert_eq!(nodes[2].gate(), Some(Cx));
    assert_eq!(nodes[3].gate(), Some(S));
    assert!(nodes[4].is_end_if());

    // Toffoli expands to 15 nodes in one guard.
    let c = parse_ok(&program(
        "qreg q[3];\ncreg c[1];\nif (c == 0) ccx q[0], q[1], q[2];\n",
    ));
    assert_eq!(c.len(), 17);

    // User-defined gate expansions are guarded as a whole.
    let c = parse_ok(&program(
        "\
gate bell a, b { h a; cx a, b; }
qreg q[2];
creg c[1];
if (c == 1) bell q[0], q[1];
",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 4);
    assert!(nodes[0].is_if());
    assert_eq!(nodes[1].gate(), Some(H));
    assert_eq!(nodes[2].gate(), Some(Cx));
    assert!(nodes[3].is_end_if());
}

#[test]
fn if_condition_uses_the_flattened_clbit_range() {
    // Second classical register starts at offset 1 in the flattened space.
    let c = parse_ok(&program(
        "qreg q[1];\ncreg a[1];\ncreg b[3];\nif (b == 5) x q[0];\n",
    ));
    let if_node = c.iter().next().unwrap();
    assert!(if_node.is_if());
    assert_eq!(
        if_node.condition,
        Some(Condition {
            offset: 1,
            width: 3,
            value: 5
        })
    );
}

#[test]
fn if_is_forbidden_inside_gate_bodies() {
    let e = err("OPENQASM 2.0;\ngate f a { if (c == 1) h a; }");
    assert_eq!(e.span, Span::new(2, 12));
}

#[test]
fn if_syntax_errors() {
    // Non-classical or unknown register in the condition.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nif (q == 1) x q[0];").span,
        Span::new(3, 5)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\nif (nope == 1) x q[0];").span,
        Span::new(3, 5)
    );
    // Value does not fit in the register.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 2) x q[0];").span,
        Span::new(4, 10)
    );
    // Non-integer or negative condition values.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[2];\nif (c == 1.0) x q[0];").span,
        Span::new(4, 10)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[2];\nif (c == -1) x q[0];").span,
        Span::new(4, 10)
    );
    // Lone `=` is a lex error at the `=`.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c = 1) x q[0];").span,
        Span::new(4, 7)
    );
    // Missing parenthesis / missing operation.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0 x q[0];").span,
        Span::new(4, 12)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0);").span,
        Span::new(4, 12)
    );
    // Barrier under if.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0) barrier q[0];").span,
        Span::new(4, 13)
    );
    // Nested if (not QASM 2).
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0) if (c == 1) x q[0];").span,
        Span::new(4, 13)
    );
    // Unknown gate under if.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0) nope q[0];").span,
        Span::new(4, 13)
    );
    // Errors inside the guarded operation keep their own spans.
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0) x q[1];").span,
        Span::new(4, 15)
    );
    assert_eq!(
        err("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0) x q[0]").span,
        Span::new(4, 19)
    );
}

#[test]
fn if_round_trips_through_the_printer() {
    let sources = [
        // Single guarded native gate on the whole classical register.
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\nif (c == 1) x q[0];\n",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\nif (c == 1) rz(0.5) q[1];\n",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\nif (c == 3) cx q[0], q[1];\n",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\nif (c == 0) measure q[0] -> c[0];\n",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\nif (c == 0) reset q[0];\n",
        // Several guarded statements.
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\nif (c == 0) x q[0];\nif (c == 1) z q[0];\n",
    ];
    for src in sources {
        let c1 = parse_ok(src);
        let printed = to_qasm(&c1);
        assert_eq!(printed, src, "printer drifted from source");
        let c2 = parse_ok(&printed);
        assert_eq!(c1, c2);
        assert_eq!(to_qasm(&c2), printed);
    }
}

#[test]
fn printer_rejects_inexpressible_conditionals() {
    let inexpressible = [
        // Broadcast (multiple operations) under one guard.
        "OPENQASM 2.0;\nqreg q[2];\ncreg c[1];\nif (c == 1) x q;\n",
        // Alias expansion (three operations) under one guard.
        "OPENQASM 2.0;\nqreg q[2];\ncreg c[1];\nif (c == 0) cy q[0], q[1];\n",
        // User gate expansion under one guard.
        "OPENQASM 2.0;\ngate flip a { x a; z a; }\nqreg q[1];\ncreg c[1];\nif (c == 0) flip q[0];\n",
        // Condition on a sub-register (second classical register).
        "OPENQASM 2.0;\nqreg q[2];\ncreg a[1];\ncreg b[1];\nif (b == 1) x q[0];\n",
    ];
    for src in inexpressible {
        let c = parse_ok(src);
        let mut out = Vec::new();
        let e = write_qasm(&c, &mut out).expect_err(&format!("expected printer error for:\n{src}"));
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
    }
}

#[test]
fn if_condition_errors_in_hand_built_circuits_are_rejected() {
    // Constructing an `if` with an invalid condition fails loudly.
    let mut c = Circuit::new(1, 1);
    assert!(
        c.try_add_if(Condition {
            offset: 0,
            width: 2,
            value: 0
        })
        .is_err()
    );
    assert!(
        c.try_add_if(Condition {
            offset: 0,
            width: 1,
            value: 2
        })
        .is_err()
    );
}
