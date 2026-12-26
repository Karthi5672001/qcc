//! Peephole optimizer tests: exact cancellations, fusion, fences, oracle
//! equivalence, idempotence, and determinism.

use qcc_core::random::{RandomCircuitConfig, random_circuit};
use qcc_core::{Circuit, Condition, GateKind, GateKind::*, OpCode};
use qcc_opt::peephole;
use qcc_verify::check_unitary_equiv;

fn one(c: &mut Circuit, kind: GateKind, q: u32, params: &[f64]) {
    c.add_gate(kind, &[q], params);
}

fn two(c: &mut Circuit, kind: GateKind, a: u32, b: u32, params: &[f64]) {
    c.add_gate(kind, &[a, b], params);
}

fn kinds(c: &Circuit) -> Vec<GateKind> {
    c.iter().filter_map(|n| n.op.as_gate()).collect()
}

fn assert_equiv(orig: &Circuit, opt: &Circuit, what: &str) {
    let report =
        check_unitary_equiv(orig, opt, 1e-9).unwrap_or_else(|e| panic!("{what}: oracle error {e}"));
    assert!(
        report.equivalent,
        "{what}: not equivalent (max_error = {:.3e})",
        report.max_error
    );
}

#[test]
fn cancels_single_qubit_pairs() {
    for kind in [H, X, Y, Z] {
        let mut c = Circuit::new(1, 0);
        one(&mut c, kind, 0, &[]);
        one(&mut c, kind, 0, &[]);
        peephole(&mut c);
        assert_eq!(c.len(), 0, "{kind:?} {kind:?} should cancel");
    }
    for (a, b) in [(S, Sdg), (Sdg, S), (T, Tdg), (Tdg, T)] {
        let mut c = Circuit::new(1, 0);
        one(&mut c, a, 0, &[]);
        one(&mut c, b, 0, &[]);
        peephole(&mut c);
        assert_eq!(c.len(), 0, "{a:?} {b:?} should cancel");
    }
    // Rotations that sum to zero cancel through fusion.
    for kind in [Rx, Ry, Rz] {
        let mut c = Circuit::new(1, 0);
        one(&mut c, kind, 0, &[0.7]);
        one(&mut c, kind, 0, &[-0.7]);
        peephole(&mut c);
        assert_eq!(c.len(), 0, "{kind:?} pair should cancel");
    }
    // Longer chains that multiply to the identity.
    let mut c = Circuit::new(1, 0);
    for kind in [H, S, Sdg, H, T, Tdg] {
        one(&mut c, kind, 0, &[]);
    }
    peephole(&mut c);
    assert_eq!(c.len(), 0);
}

#[test]
fn removes_identity_gates() {
    let mut c = Circuit::new(1, 0);
    one(&mut c, I, 0, &[]);
    one(&mut c, I, 0, &[]);
    peephole(&mut c);
    assert!(c.is_empty());

    // An `id` between two real gates disappears without disturbing them.
    let mut c = Circuit::new(1, 0);
    one(&mut c, H, 0, &[]);
    one(&mut c, I, 0, &[]);
    one(&mut c, X, 0, &[]);
    let orig = c.clone();
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![U3]);
    assert_equiv(&orig, &c, "H I X");
}

#[test]
fn cancels_two_qubit_pairs() {
    for kind in [Cx, Cz, Swap] {
        let mut c = Circuit::new(2, 0);
        two(&mut c, kind, 0, 1, &[]);
        two(&mut c, kind, 0, 1, &[]);
        peephole(&mut c);
        assert_eq!(c.len(), 0, "{kind:?} pair should cancel");
    }
    // Directed cx: reversed operands do not cancel.
    let mut c = Circuit::new(2, 0);
    two(&mut c, Cx, 0, 1, &[]);
    two(&mut c, Cx, 1, 0, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 2);

    // Symmetric cz/swap: reversed operands still cancel.
    for kind in [Cz, Swap] {
        let mut c = Circuit::new(2, 0);
        two(&mut c, kind, 0, 1, &[]);
        two(&mut c, kind, 1, 0, &[]);
        peephole(&mut c);
        assert_eq!(c.len(), 0, "{kind:?} reversed pair should cancel");
    }

    // Runs of four cancel pairwise; odd runs leave one.
    let mut c = Circuit::new(2, 0);
    for _ in 0..4 {
        two(&mut c, Cx, 0, 1, &[]);
    }
    peephole(&mut c);
    assert!(c.is_empty());

    let mut c = Circuit::new(2, 0);
    for _ in 0..3 {
        two(&mut c, Cx, 0, 1, &[]);
    }
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![Cx]);
}

#[test]
fn commutes_past_gates_on_disjoint_qubits() {
    // X q0 ; Z q1 ; X q0  ->  Z q1
    let mut c = Circuit::new(2, 0);
    one(&mut c, X, 0, &[]);
    one(&mut c, Z, 1, &[]);
    one(&mut c, X, 0, &[]);
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![Z]);
    assert_eq!(c.get(qcc_core::NodeId(0)).qubits, &[1]);

    // Cx(0,1) ; H(2) ; Cx(0,1)  ->  H(2)
    let mut c = Circuit::new(3, 0);
    two(&mut c, Cx, 0, 1, &[]);
    one(&mut c, H, 2, &[]);
    two(&mut c, Cx, 0, 1, &[]);
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![H]);
    assert_eq!(c.get(qcc_core::NodeId(0)).qubits, &[2]);

    // H(0) ; X(1) ; H(0)  ->  X(1)
    let mut c = Circuit::new(2, 0);
    one(&mut c, H, 0, &[]);
    one(&mut c, X, 1, &[]);
    one(&mut c, H, 0, &[]);
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![X]);
    assert_eq!(c.get(qcc_core::NodeId(0)).qubits, &[1]);

    // Chains that interleave on different qubits fuse independently
    // (S·S = Z up to phase, so the q1 chain survives as one U3).
    let mut c = Circuit::new(2, 0);
    one(&mut c, H, 0, &[]);
    one(&mut c, S, 1, &[]);
    one(&mut c, X, 0, &[]);
    one(&mut c, S, 1, &[]);
    let orig = c.clone();
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![U3, U3]);
    assert_eq!(c.get(qcc_core::NodeId(0)).qubits, &[0]);
    assert_eq!(c.get(qcc_core::NodeId(1)).qubits, &[1]);
    assert_equiv(&orig, &c, "interleaved chains");

    // A chain whose product is the identity (S·Sdg) is dropped entirely.
    let mut c = Circuit::new(2, 0);
    one(&mut c, H, 0, &[]);
    one(&mut c, S, 1, &[]);
    one(&mut c, X, 0, &[]);
    one(&mut c, Sdg, 1, &[]);
    let orig = c.clone();
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![U3]);
    assert_eq!(c.get(qcc_core::NodeId(0)).qubits, &[0]);
    assert_equiv(&orig, &c, "identity chain dropped");
}

#[test]
fn does_not_cancel_non_adjacent_or_non_inverse_gates() {
    // Different gates on the same qubit: fused to one U3 (not empty).
    let mut c = Circuit::new(1, 0);
    one(&mut c, X, 0, &[]);
    one(&mut c, Z, 0, &[]);
    let orig = c.clone();
    peephole(&mut c);
    assert_eq!(kinds(&c), vec![U3]);
    assert_equiv(&orig, &c, "X then Z");

    // Cx(0,1) ; H(0) ; Cx(0,1): H is on the control wire between them.
    let mut c = Circuit::new(2, 0);
    two(&mut c, Cx, 0, 1, &[]);
    one(&mut c, H, 0, &[]);
    two(&mut c, Cx, 0, 1, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 3);

    // Cx(0,1) ; Cx(0,2) share the control but are different operations.
    let mut c = Circuit::new(3, 0);
    two(&mut c, Cx, 0, 1, &[]);
    two(&mut c, Cx, 0, 2, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 2);

    // Z on a control commutes with Cx, but our conservative peephole does not
    // remove it (it is still a 1q chain of length one).
    let mut c = Circuit::new(2, 0);
    one(&mut c, Z, 0, &[]);
    two(&mut c, Cx, 0, 1, &[]);
    one(&mut c, Z, 0, &[]);
    let orig = c.clone();
    peephole(&mut c);
    assert_eq!(c.len(), 3);
    assert_equiv(&orig, &c, "Z Cx Z");
}

#[test]
fn barriers_measurements_resets_and_guards_fence() {
    // Barrier on the qubit blocks cancellation.
    let mut c = Circuit::new(1, 0);
    one(&mut c, X, 0, &[]);
    c.add_barrier(&[0]);
    one(&mut c, X, 0, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 3);
    assert_eq!(kinds(&c), vec![X, X]);

    // Barrier on another qubit does not block.
    let mut c = Circuit::new(2, 0);
    one(&mut c, X, 0, &[]);
    c.add_barrier(&[1]);
    one(&mut c, X, 0, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 1);
    assert!(c.get(qcc_core::NodeId(0)).is_barrier());

    // Measurement and reset block cancellation.
    let mut c = Circuit::new(1, 1);
    one(&mut c, X, 0, &[]);
    c.add_measure(0, 0);
    one(&mut c, X, 0, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 3);

    let mut c = Circuit::new(1, 0);
    one(&mut c, X, 0, &[]);
    c.add_reset(0);
    one(&mut c, X, 0, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 3);

    // Guarded regions are left completely untouched.
    let mut c = Circuit::new(1, 1);
    one(&mut c, H, 0, &[]);
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 1,
    });
    one(&mut c, X, 0, &[]);
    one(&mut c, X, 0, &[]);
    c.add_end_if();
    one(&mut c, H, 0, &[]);
    let before = c.clone();
    let stats = peephole(&mut c);
    assert_eq!(c, before, "nothing outside or inside the guard may change");
    assert!(stats.iter().all(|s| !s.changed));

    // Gates outside a guard are not adjacent across it.
    let mut c = Circuit::new(1, 1);
    one(&mut c, X, 0, &[]);
    c.add_if(Condition {
        offset: 0,
        width: 1,
        value: 0,
    });
    one(&mut c, Z, 0, &[]);
    c.add_end_if();
    one(&mut c, X, 0, &[]);
    let before = c.clone();
    peephole(&mut c);
    assert_eq!(c, before);
}

#[test]
fn random_circuits_stay_equivalent_and_idempotent() {
    for seed in 0..12u64 {
        let nq = 2 + (seed as u32 % 3);
        let orig = random_circuit(seed, &RandomCircuitConfig::general(nq, 60));
        let mut opt = orig.clone();
        let stats = peephole(&mut opt);

        assert!(opt.len() <= orig.len(), "seed {seed}: grew");
        assert_equiv(&orig, &opt, &format!("seed {seed}"));
        opt.validate().unwrap();

        // Every reported change matches the size bookkeeping.
        for s in &stats {
            if s.changed {
                assert!(s.nodes_after <= s.nodes_before, "seed {seed}: {:?}", s);
            } else {
                assert_eq!(s.nodes_before, s.nodes_after);
            }
        }

        // Idempotent: a second run reports no changes and leaves the circuit
        // untouched.
        let snapshot = opt.clone();
        let stats2 = peephole(&mut opt);
        assert!(
            stats2.iter().all(|s| !s.changed),
            "seed {seed}: not a fixpoint"
        );
        assert_eq!(opt, snapshot);
    }
}

#[test]
fn dynamic_and_barrier_circuits_optimize_safely() {
    // Circuits with guards, barriers, measures and resets: check structural
    // invariants, validation, and idempotence. (Unitary oracle does not apply.)
    for variant in 0..3u32 {
        let mut c = Circuit::new(3, 3);
        match variant {
            0 => {
                one(&mut c, X, 0, &[]);
                one(&mut c, X, 0, &[]);
                c.add_measure(0, 0);
                two(&mut c, Cx, 0, 1, &[]);
                two(&mut c, Cx, 0, 1, &[]);
            }
            1 => {
                c.add_barrier(&[0, 1, 2]);
                one(&mut c, H, 1, &[]);
                one(&mut c, H, 1, &[]);
                one(&mut c, H, 2, &[]);
            }
            _ => {
                c.add_if(Condition {
                    offset: 0,
                    width: 1,
                    value: 1,
                });
                one(&mut c, H, 0, &[]);
                one(&mut c, H, 0, &[]);
                c.add_end_if();
                one(&mut c, X, 1, &[]);
                c.add_reset(1);
                one(&mut c, X, 1, &[]);
            }
        }
        let orig_len = c.len();
        peephole(&mut c);
        assert!(c.len() <= orig_len);
        c.validate().unwrap();
        let snapshot = c.clone();
        let stats2 = peephole(&mut c);
        assert!(stats2.iter().all(|s| !s.changed));
        assert_eq!(c, snapshot);
    }

    // The X pair cancels, the measurement stays, and the Cx pair after the
    // measurement cancels too (the measurement is before both of them).
    let mut c = Circuit::new(3, 3);
    one(&mut c, X, 0, &[]);
    one(&mut c, X, 0, &[]);
    c.add_measure(0, 0);
    two(&mut c, Cx, 0, 1, &[]);
    two(&mut c, Cx, 0, 1, &[]);
    peephole(&mut c);
    let ops: Vec<OpCode> = c.iter().map(|n| n.op).collect();
    assert_eq!(ops, vec![OpCode::MEASURE]);

    // A measurement between two Cx gates blocks their cancellation.
    let mut c = Circuit::new(2, 1);
    two(&mut c, Cx, 0, 1, &[]);
    c.add_measure(0, 0);
    two(&mut c, Cx, 0, 1, &[]);
    peephole(&mut c);
    assert_eq!(c.len(), 3);
}

#[test]
fn opcode_sequence_preserved_for_static_rewrites() {
    // Removing an X X pair does not disturb surrounding measurements/barriers.
    let mut c = Circuit::new(1, 1);
    c.add_barrier(&[0]);
    one(&mut c, X, 0, &[]);
    one(&mut c, X, 0, &[]);
    c.add_measure(0, 0);
    peephole(&mut c);
    let ops: Vec<OpCode> = c.iter().map(|n| n.op).collect();
    assert_eq!(ops, vec![OpCode::BARRIER, OpCode::MEASURE]);
}

#[test]
fn decode_point_is_a_fence_for_peephole() {
    let mut c = Circuit::new(1, 0);
    let policy = qcc_core::CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 0,
        model_id: 1,
        deadline_cycles: 250,
        gap_threshold_q16: 0,
    };
    let p = c.add_cert_policy(policy);
    one(&mut c, H, 0, &[]);
    c.add_decode(p, &[0]);
    one(&mut c, H, 0, &[]);
    peephole(&mut c);
    assert_eq!(
        kinds(&c),
        vec![H, H],
        "peephole must not cancel or fuse across a decode fence"
    );
    assert_eq!(c.cert_policies(), &[policy]);
    let decode_nodes: Vec<_> = c.iter().filter(|n| n.is_decode()).collect();
    assert_eq!(decode_nodes.len(), 1);
    assert_eq!(decode_nodes[0].cert_policy, Some(0));
}
