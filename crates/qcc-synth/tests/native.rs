use qcc_core::{Circuit, Condition, GateKind};
use qcc_synth::native::{NativeBasis, OneQubitBasis, TwoQubitBasis, lower_to_basis};
use qcc_verify::check_unitary_equiv;

fn all_gates_circuit() -> Circuit {
    let mut c = Circuit::new(4, 0);
    for kind in [
        GateKind::I,
        GateKind::H,
        GateKind::X,
        GateKind::Y,
        GateKind::Z,
        GateKind::S,
        GateKind::Sdg,
        GateKind::T,
        GateKind::Tdg,
    ] {
        c.add_gate(kind, &[0], &[]);
    }
    c.add_gate(GateKind::Rx, &[0], &[0.7]);
    c.add_gate(GateKind::Ry, &[1], &[-1.1]);
    c.add_gate(GateKind::Rz, &[2], &[2.3]);
    c.add_gate(GateKind::U3, &[3], &[0.9, -0.4, 1.7]);
    c.add_gate(GateKind::Cx, &[0, 1], &[]);
    c.add_gate(GateKind::Cz, &[1, 2], &[]);
    c.add_gate(GateKind::Swap, &[2, 3], &[]);
    c.add_gate(GateKind::Rzz, &[0, 2], &[0.6]);
    c
}

fn allowed_one(kind: GateKind, basis: OneQubitBasis) -> bool {
    match basis {
        OneQubitBasis::U3 => kind == GateKind::U3,
        OneQubitBasis::RzRy => matches!(kind, GateKind::Rz | GateKind::Ry),
        OneQubitBasis::RzRx => matches!(kind, GateKind::Rz | GateKind::Rx),
    }
}

#[test]
fn lowers_all_gates_to_each_native_basis() {
    let original = all_gates_circuit();
    let bases = [
        NativeBasis::u3_cx(),
        NativeBasis::new(OneQubitBasis::U3, TwoQubitBasis::Cz),
        NativeBasis::rz_ry_cx(),
        NativeBasis::rz_ry_cz(),
        NativeBasis::rz_rx_cx(),
        NativeBasis::rz_rx_cz(),
    ];
    for basis in bases {
        let lowered = lower_to_basis(&original, basis);
        lowered.validate().unwrap();
        let report = check_unitary_equiv(&original, &lowered, 1e-9).unwrap();
        assert!(
            report.equivalent,
            "basis {basis:?}: max error {:e}",
            report.max_error
        );
        for node in lowered.iter() {
            let Some(kind) = node.op.as_gate() else {
                continue;
            };
            if kind.arity() == 1 {
                assert!(
                    allowed_one(kind, basis.one_qubit),
                    "basis {basis:?}: illegal 1q gate {kind:?}"
                );
            } else {
                let expected = match basis.two_qubit {
                    TwoQubitBasis::Cx => GateKind::Cx,
                    TwoQubitBasis::Cz => GateKind::Cz,
                };
                assert_eq!(kind, expected, "basis {basis:?}: illegal 2q gate {kind:?}");
            }
        }
    }
}

#[test]
fn lowering_preserves_control_flow_and_classical_ops() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(GateKind::H, &[0], &[]);
    c.add_barrier(&[0, 1]);
    c.add_measure(0, 0);
    c.add_reset(0);
    let cond = Condition {
        offset: 0,
        width: 1,
        value: 1,
    };
    c.add_if(cond);
    c.add_gate(GateKind::X, &[1], &[]);
    c.add_gate(GateKind::Cz, &[0, 1], &[]);
    c.add_end_if();
    c.add_gate(GateKind::Cx, &[0, 1], &[]);
    c.add_barrier(&[1]);

    let lowered = lower_to_basis(&c, NativeBasis::rz_rx_cz());
    lowered.validate().unwrap();
    assert_eq!(lowered.num_qubits(), 2);
    assert_eq!(lowered.num_clbits(), 1);
    assert_eq!(lowered.iter().filter(|n| n.is_barrier()).count(), 2);
    let measures: Vec<_> = lowered.iter().filter(|n| n.is_measure()).collect();
    assert_eq!(measures.len(), 1);
    assert_eq!(measures[0].qubits, &[0]);
    assert_eq!(measures[0].clbits, &[0]);
    assert_eq!(lowered.iter().filter(|n| n.is_reset()).count(), 1);
    let ifs: Vec<_> = lowered.iter().filter(|n| n.is_if()).collect();
    assert_eq!(ifs.len(), 1);
    assert_eq!(ifs[0].condition, Some(cond));
    assert_eq!(lowered.iter().filter(|n| n.is_end_if()).count(), 1);
    // The original Cx after the guarded region stays a Cx (or is expanded with
    // H + Cz + H); in either case it must be present as one entangler.
    assert_eq!(
        lowered
            .iter()
            .filter(|n| n.op.as_gate() == Some(GateKind::Cz))
            .count(),
        2
    );
}

#[test]
fn custom_basis_constructor_matches_presets() {
    assert_eq!(
        NativeBasis::new(OneQubitBasis::RzRy, TwoQubitBasis::Cx),
        NativeBasis::rz_ry_cx()
    );
    assert_eq!(
        NativeBasis::new(OneQubitBasis::U3, TwoQubitBasis::Cx),
        NativeBasis::u3_cx()
    );
}
