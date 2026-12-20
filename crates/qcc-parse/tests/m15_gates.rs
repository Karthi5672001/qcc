//! M1.5: user-defined `gate` declarations and `opaque`.

use qcc_core::{Circuit, GateKind, GateKind::*, OpCode};
use qcc_parse::parse_str;
use qcc_parse::{ParseError, Span};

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
fn simple_gate_declaration_expands_at_calls() {
    let c = parse_ok(&program(
        "\
gate bell a, b {
  h a;
  cx a, b;
}
qreg q[2];
bell q[0], q[1];
",
    ));
    assert_eq!(c.num_qubits(), 2);
    assert_eq!(kinds(&c), vec![H, Cx]);
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes[0].qubits, &[0]);
    assert_eq!(nodes[1].qubits, &[0, 1]);
}

#[test]
fn parameter_expressions_substitute_at_call_time() {
    let c = parse_ok(&program(
        "\
gate rot(theta, phi) a, b {
  rx(theta / 2) a;
  rz(2 * phi) b;
  cx a, b;
  ry(-theta) a;
}
qreg q[2];
rot(1.0, 0.25) q[0], q[1];
",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 4);
    assert_eq!(nodes[0].gate(), Some(Rx));
    assert_eq!(nodes[0].qubits, &[0]);
    assert_close(nodes[0].params[0], 0.5);
    assert_eq!(nodes[1].gate(), Some(Rz));
    assert_eq!(nodes[1].qubits, &[1]);
    assert_close(nodes[1].params[0], 0.5);
    assert_eq!(nodes[2].gate(), Some(Cx));
    assert_eq!(nodes[2].qubits, &[0, 1]);
    assert_eq!(nodes[3].gate(), Some(Ry));
    assert_eq!(nodes[3].qubits, &[0]);
    assert_close(nodes[3].params[0], -1.0);

    // Calling the same gate twice with different arguments gives different
    // lowered parameters.
    let c = parse_ok(&program(
        "\
gate rot(theta) a { rx(theta) a; }
qreg q[2];
rot(pi / 2) q[0];
rot(0.3) q[1];
",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_close(nodes[0].params[0], std::f64::consts::FRAC_PI_2);
    assert_eq!(nodes[0].qubits, &[0]);
    assert_close(nodes[1].params[0], 0.3);
    assert_eq!(nodes[1].qubits, &[1]);
}

#[test]
fn gate_bodies_may_use_functions_pi_and_nested_gates() {
    let c = parse_ok(&program(
        "\
gate inner(t) x { rx(sin(t) + pi) x; }
gate outer(t) a, b {
  inner(t) a;
  inner(t / 2) b;
  cx a, b;
}
qreg q[2];
outer(1.0) q[0], q[1];
",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 3);
    assert_close(nodes[0].params[0], 1.0_f64.sin() + std::f64::consts::PI);
    assert_eq!(nodes[0].qubits, &[0]);
    assert_close(nodes[1].params[0], 0.5_f64.sin() + std::f64::consts::PI);
    assert_eq!(nodes[1].qubits, &[1]);
    assert_eq!(nodes[2].gate(), Some(Cx));
    assert_eq!(nodes[2].qubits, &[0, 1]);
}

#[test]
fn argument_order_and_permutation_are_respected() {
    let c = parse_ok(&program(
        "\
gate rev a, b { cx b, a; }
gate dup a, b { h a; h b; }
qreg q[2];
rev q[0], q[1];
dup q[1], q[0];
",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(kinds(&c), vec![Cx, H, H]);
    assert_eq!(nodes[0].qubits, &[1, 0]);
    assert_eq!(nodes[1].qubits, &[1]);
    assert_eq!(nodes[2].qubits, &[0]);
}

#[test]
fn user_gate_calls_broadcast_over_registers() {
    let c = parse_ok(&program(
        "\
gate myh a { h a; }
gate mycx a, b { cx a, b; }
qreg q[3];
qreg r[3];
myh q;
mycx q, r;
",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 6);
    for i in 0..3u32 {
        assert_eq!(nodes[i as usize].gate(), Some(H));
        assert_eq!(nodes[i as usize].qubits, &[i]);
        let n = &nodes[3 + i as usize];
        assert_eq!(n.gate(), Some(Cx));
        assert_eq!(n.qubits, &[i, i + 3]);
    }
}

#[test]
fn expanded_builtins_inside_user_gates() {
    // `ccx` is itself an expansion in the builtin table; a user gate can call it.
    let c = parse_ok(&program(
        "\
gate flip_if_both a, b, c { ccx a, b, c; }
qreg q[3];
flip_if_both q[2], q[0], q[1];
",
    ));
    assert_eq!(c.len(), 15);
    let nodes: Vec<_> = c.iter().collect();
    // First operation of the Toffoli expansion is `h` on the target (third arg).
    assert_eq!(nodes[0].gate(), Some(H));
    assert_eq!(nodes[0].qubits, &[1]);
    // Last operation is cx on the two controls (first and second args).
    assert_eq!(nodes[14].gate(), Some(Cx));
    assert_eq!(nodes[14].qubits, &[2, 0]);
}

#[test]
fn barriers_in_gate_bodies_expand() {
    let c = parse_ok(&program(
        "\
gate sep a, b { h a; barrier a, b; cx a, b; }
qreg q[2];
sep q[1], q[0];
",
    ));
    let nodes: Vec<_> = c.iter().collect();
    assert_eq!(nodes.len(), 3);
    assert_eq!(nodes[0].gate(), Some(H));
    assert_eq!(nodes[0].qubits, &[1]);
    assert!(nodes[1].is_barrier());
    assert_eq!(nodes[1].op, OpCode::BARRIER);
    assert_eq!(nodes[1].qubits, &[1, 0]);
    assert_eq!(nodes[2].gate(), Some(Cx));
    assert_eq!(nodes[2].qubits, &[1, 0]);
}

#[test]
fn empty_body_and_redefinition_errors() {
    // Empty body expands to nothing.
    let c = parse_ok(&program(
        "gate noop a { }\nqreg q[1];\nnoop q[0];\nh q[0];\n",
    ));
    assert_eq!(kinds(&c), vec![H]);

    // Duplicate user gate name: error at the second name.
    assert_eq!(
        err("OPENQASM 2.0;\ngate g a { h a; }\ngate g b { x b; }").span,
        Span::new(3, 6)
    );
    // Redefining a built-in or keyword is rejected at the name.
    assert_eq!(
        err("OPENQASM 2.0;\ngate h a { x a; }").span,
        Span::new(2, 6)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate ccx a, b, c { cx a, b; }").span,
        Span::new(2, 6)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate measure a { h a; }").span,
        Span::new(2, 6)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate pi a { h a; }").span,
        Span::new(2, 6)
    );
}

#[test]
fn declaration_errors() {
    // Recursion / self-reference / forward reference: unknown gate.
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { f a; }").span,
        Span::new(2, 12)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { g a; }\ngate g a { h a; }").span,
        Span::new(2, 12)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { nosuch a; }").span,
        Span::new(2, 12)
    );
    // Disallowed statements in a body.
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { measure a; }").span,
        Span::new(2, 12)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { reset a; }").span,
        Span::new(2, 12)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { if (c == 1) h a; }").span,
        Span::new(2, 12)
    );
    // Unknown qubit argument.
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { h b; }").span,
        Span::new(2, 14)
    );
    // Wrong arity / parameter count inside a body (reported at the callee).
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a, b { cx a; }").span,
        Span::new(2, 15)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { rx a; }").span,
        Span::new(2, 12)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { h(1) a; }").span,
        Span::new(2, 12)
    );
    // Duplicate and reserved formal names.
    assert_eq!(
        err("OPENQASM 2.0;\ngate f(x, x) a { rx(x) a; }").span,
        Span::new(2, 11)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a, a { h a; }").span,
        Span::new(2, 11)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f(a) a { rx(a) a; }").span,
        Span::new(2, 11)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f(pi) a { rx(pi) a; }").span,
        Span::new(2, 8)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate f(sin) a { rx(sin) a; }").span,
        Span::new(2, 8)
    );
    // At least one qubit argument.
    assert_eq!(err("OPENQASM 2.0;\ngate f { }").span, Span::new(2, 8));
    assert_eq!(err("OPENQASM 2.0;\ngate f() { }").span, Span::new(2, 10));
    // Unknown identifier in a body parameter expression.
    assert_eq!(
        err("OPENQASM 2.0;\ngate f a { rx(theta) a; }").span,
        Span::new(2, 15)
    );
    // Missing closing brace: reported at EOF.
    assert_eq!(err("OPENQASM 2.0;\ngate f a { h a;").span, Span::new(2, 16));
    // Body calls a gate declared later: unknown.
    assert_eq!(
        err("OPENQASM 2.0;\ngate outer a { inner a; }\ngate inner a { h a; }").span,
        Span::new(2, 16)
    );
}

#[test]
fn call_site_errors_for_user_gates() {
    // header (line 1), gate decl (line 2), qreg (line 3), call (line 4).
    let src = |stmt: &str| {
        program(&format!(
            "gate g(t) a, b {{ rx(t) a; cx a, b; }}\nqreg q[2];\n{stmt}"
        ))
    };
    // Wrong parameter count / arity at the call: reported at the gate name.
    assert_eq!(err(&src("g q[0], q[1];")).span, Span::new(4, 1));
    assert_eq!(err(&src("g(1.0) q[0];")).span, Span::new(4, 1));
    // Out of range index in a call argument.
    assert_eq!(err(&src("g(1.0) q[2], q[1];")).span, Span::new(4, 8));
    // Unknown register.
    assert_eq!(err(&src("g(1.0) r[0], q[1];")).span, Span::new(4, 8));
}

#[test]
fn deep_gate_chains_are_rejected() {
    // Build a chain of gates deeper than MAX_GATE_DEPTH (32).
    let mut src = String::from("OPENQASM 2.0;\ngate g0 a { h a; }\n");
    for i in 1..=40 {
        src.push_str(&format!("gate g{i} a {{ g{} a; }}\n", i - 1));
    }
    let e = err(&src);
    // The error is reported at the name of the gate that crosses the limit.
    assert_eq!(e.span.line, 2 + 32);
    assert_eq!(e.span.col, 6);

    // A chain within the limit works.
    let mut ok_src = String::from("OPENQASM 2.0;\ngate g0 a { h a; }\n");
    for i in 1..=30 {
        ok_src.push_str(&format!("gate g{i} a {{ g{} a; }}\n", i - 1));
    }
    ok_src.push_str("qreg q[1];\ng30 q[0];\n");
    let c = parse_ok(&ok_src);
    assert_eq!(kinds(&c), vec![H]);
}

#[test]
fn expansion_size_is_capped() {
    // g_i calls g_{i-1} twice, so g_i expands to 2^i native nodes.
    // 2^20 = 1,048,576 exceeds the 1,000,000-node cap, on line 2 + 20 = 22.
    let mut src = String::from("OPENQASM 2.0;\ngate g0 a { h a; }\n");
    for i in 1..=25 {
        src.push_str(&format!("gate g{i} a {{ g{} a; g{} a; }}\n", i - 1, i - 1));
    }
    let e = err(&src);
    assert_eq!(e.span, Span::new(22, 6));
    assert!(
        e.message.contains("expands to more"),
        "message: {}",
        e.message
    );

    // A bounded chain (2^10 nodes per call) is accepted.
    let mut ok_src = String::from("OPENQASM 2.0;\ngate g0 a { h a; }\n");
    for i in 1..=10 {
        ok_src.push_str(&format!("gate g{i} a {{ g{} a; g{} a; }}\n", i - 1, i - 1));
    }
    ok_src.push_str("qreg q[1];\ng10 q[0];\n");
    let c = parse_ok(&ok_src);
    assert_eq!(c.len(), 1024);
}

#[test]
fn opaque_declarations_parse_but_cannot_be_called() {
    // Declarations alone are accepted.
    parse_ok(&program("opaque blackbox(a, b) q0, q1;\nopaque plain q;\n"));

    // Calling an opaque gate is an error at the call gate name.
    let e = err(&program(
        "opaque blackbox(a) q;\nqreg q[1];\nblackbox(0.5) q[0];\n",
    ));
    assert_eq!(e.span, Span::new(4, 1));
    assert!(e.message.contains("opaque"), "message: {}", e.message);

    // Also inside another gate body.
    let e = err(&program(
        "opaque blackbox(a) q;\ngate wrap a { blackbox(1.0) a; }\n",
    ));
    assert_eq!(e.span, Span::new(3, 15));
    assert!(e.message.contains("opaque"), "message: {}", e.message);

    // Also under `if`.
    let e = err(&program(
        "opaque blackbox(a) q;\nqreg q[1];\ncreg c[1];\nif (c == 0) blackbox(1.0) q[0];\n",
    ));
    assert_eq!(e.span, Span::new(5, 13));

    // Opaque names participate in duplicate / reserved checks.
    assert_eq!(
        err("OPENQASM 2.0;\nopaque g q;\ngate g a { h a; }").span,
        Span::new(3, 6)
    );
    assert_eq!(
        err("OPENQASM 2.0;\ngate g a { h a; }\nopaque g q;").span,
        Span::new(3, 8)
    );
    assert_eq!(err("OPENQASM 2.0;\nopaque h q;").span, Span::new(2, 8));
    // Opaque declaration syntax errors.
    assert_eq!(err("OPENQASM 2.0;\nopaque g;").span, Span::new(2, 9));
    assert_eq!(err("OPENQASM 2.0;\nopaque g q").span, Span::new(2, 11));
}

#[test]
fn user_gates_work_through_print_round_trip() {
    // User gates are fully expanded in the IR, so the printed program equals
    // the expanded native circuit.
    let src = program(
        "\
gate bell a, b { h a; cx a, b; }
qreg q[2];
bell q[0], q[1];
",
    );
    let c = parse_ok(&src);
    let printed = qcc_parse::to_qasm(&c);
    let expected = "\
OPENQASM 2.0;
include \"qelib1.inc\";
qreg q[2];
h q[0];
cx q[0], q[1];
";
    assert_eq!(printed, expected);
    assert_eq!(parse_ok(&printed), c);
}
