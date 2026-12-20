//! The built-in gate table is verified against its defining matrices.

use qcc_core::{C64, Circuit, GateKind, GateMatrix, gate_matrix};
use qcc_parse::qelib::Builtin;
use qcc_verify::{check_unitary_equiv, compare_unitaries, unitary_matrix};
use std::f64::consts::FRAC_PI_2;

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn circuit_of(b: Builtin, qubits: &[u32], params: &[f64], num_qubits: u32) -> Circuit {
    let mut c = Circuit::new(num_qubits, 0);
    b.emit(qubits, params, &mut c);
    c.validate().unwrap();
    c
}

fn one_matrix(kind: GateKind, params: &[f64]) -> [[C64; 2]; 2] {
    let GateMatrix::One(m) = gate_matrix(kind, params) else {
        unreachable!()
    };
    m
}

/// 4x4 matrix of a gate controlled by qubit 0 acting as `u` on qubit 1.
/// Circuit basis index = bit0 (qubit 0) + 2 * bit1 (qubit 1).
fn controlled_matrix(u: [[C64; 2]; 2]) -> Vec<C64> {
    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    let mut m = vec![z; 16];
    // Row-major: m[row * 4 + col].
    m[0] = o; // |00> -> |00>
    m[10] = o; // q0=0, q1=1 unchanged
    m[5] = u[0][0];
    m[7] = u[0][1];
    m[13] = u[1][0];
    m[15] = u[1][1];
    m
}

#[test]
fn native_names_match_gate_kinds() {
    for kind in GateKind::ALL {
        let builtin = Builtin::lookup(kind.name())
            .unwrap_or_else(|| panic!("gate `{}` is missing from the library", kind.name()));
        assert_eq!(builtin, Builtin::Native(kind));
        assert_eq!(builtin.name(), kind.name());
        assert_eq!(builtin.arity(), kind.arity());
        assert_eq!(builtin.num_params(), kind.num_params());
    }
}

#[test]
fn alias_signatures() {
    use Builtin::*;
    for b in [U1, U2, P] {
        assert_eq!(b.arity(), 1);
    }
    assert_eq!(U1.num_params(), 1);
    assert_eq!(U2.num_params(), 2);
    assert_eq!(P.num_params(), 1);
    for b in [Cy, Ch, Crz] {
        assert_eq!(b.arity(), 2);
    }
    assert_eq!(Cy.num_params(), 0);
    assert_eq!(Ch.num_params(), 0);
    assert_eq!(Crz.num_params(), 1);
    assert_eq!(Ccx.arity(), 3);
    assert_eq!(Ccx.num_params(), 0);

    for b in [U1, U2, P, Cy, Ch, Crz, Ccx] {
        assert_eq!(Builtin::lookup(b.name()), Some(b));
    }
    assert_eq!(Builtin::lookup("not_a_gate"), None);
    assert_eq!(Builtin::lookup("H"), None, "gate names are case-sensitive");
}

#[test]
fn u1_p_and_u2_expand_to_u3() {
    for lambda in [0.0, 0.7, -2.1, std::f64::consts::PI] {
        let via_u1 = circuit_of(Builtin::U1, &[0], &[lambda], 2);
        let via_u3 = circuit_of(Builtin::Native(GateKind::U3), &[0], &[0.0, 0.0, lambda], 2);
        let report = check_unitary_equiv(&via_u1, &via_u3, 1e-12).unwrap();
        assert!(
            report.equivalent,
            "u1({lambda}) vs u3: max_error = {:.3e}",
            report.max_error
        );

        let via_p = circuit_of(Builtin::P, &[0], &[lambda], 2);
        let report = check_unitary_equiv(&via_u1, &via_p, 1e-12).unwrap();
        assert!(report.equivalent, "p({lambda}) vs u1");
    }

    let via_u2 = circuit_of(Builtin::U2, &[1], &[0.3, 1.1], 2);
    let via_u3 = circuit_of(
        Builtin::Native(GateKind::U3),
        &[1],
        &[FRAC_PI_2, 0.3, 1.1],
        2,
    );
    let report = check_unitary_equiv(&via_u2, &via_u3, 1e-12).unwrap();
    assert!(
        report.equivalent,
        "u2 vs u3: max_error = {:.3e}",
        report.max_error
    );
}

#[test]
fn controlled_gates_match_their_defining_matrices() {
    let check = |b: Builtin, params: &[f64], u: [[C64; 2]; 2], what: &str| {
        let circ = circuit_of(b, &[0, 1], params, 2);
        let got = unitary_matrix(&circ).unwrap();
        let want = controlled_matrix(u);
        let report = compare_unitaries(&got, &want, 4, 1e-9);
        assert!(
            report.equivalent,
            "{what}: max_error = {:.3e}",
            report.max_error
        );
    };

    check(Builtin::Cy, &[], one_matrix(GateKind::Y, &[]), "cy");

    check(Builtin::Ch, &[], one_matrix(GateKind::H, &[]), "ch");

    for theta in [0.0, 0.73, -2.4] {
        check(
            Builtin::Crz,
            &[theta],
            one_matrix(GateKind::Rz, &[theta]),
            &format!("crz({theta})"),
        );
    }
}

#[test]
fn ccx_matches_the_toffoli_permutation() {
    // Controls are qubits 0 and 1, target is qubit 2.
    let circ = circuit_of(Builtin::Ccx, &[0, 1, 2], &[], 3);
    assert_eq!(circ.len(), 15, "expected the 6-CX, 7-T decomposition");
    let got = unitary_matrix(&circ).unwrap();

    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    let mut want = vec![z; 64];
    for i in 0..8 {
        let out = if (i & 0b011) == 0b011 { i ^ 0b100 } else { i };
        want[out * 8 + i] = o;
    }
    let report = compare_unitaries(&got, &want, 8, 1e-9);
    assert!(
        report.equivalent,
        "ccx: max_error = {:.3e}",
        report.max_error
    );
}
