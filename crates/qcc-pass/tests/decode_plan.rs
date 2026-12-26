//! Certificate decode points: `DecodePlan` analysis and insertion.

use qcc_core::{CertPolicy, Circuit, GateKind};
use qcc_pass::{AnalysisCache, DecodePlan, WireIndex, decode_points, insert_decode_points};

fn policy() -> CertPolicy {
    CertPolicy {
        block_id: 0,
        decoder_id: 1,
        escalate_to: 2,
        model_id: 5,
        deadline_cycles: 250,
        gap_threshold_q16: 32768,
    }
}

#[test]
fn decode_plan_finds_and_inserts_points() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(GateKind::H, &[0], &[]);
    c.add_barrier(&[0, 1]);
    c.add_measure(0, 0);

    let inserted = insert_decode_points(&mut c, policy(), true);
    assert_eq!(
        inserted,
        vec![2, 4],
        "one point after the barrier, one at the end"
    );
    c.validate().unwrap();
    assert_eq!(c.cert_policies(), &[policy()]);

    let points = decode_points(&c);
    assert_eq!(points.len(), 2);
    assert_eq!(points[0].node.0 as usize, 2);
    assert_eq!(points[1].node.0 as usize, 4);
    assert!(points.iter().all(|p| p.policy == 0));

    let mut cache = AnalysisCache::new();
    let plan = cache.get::<DecodePlan>(&c);
    assert_eq!(plan.points.len(), 2);
}

#[test]
fn wire_index_treats_decode_as_fence() {
    let mut c = Circuit::new(2, 0);
    let p = c.add_cert_policy(policy());
    let h0 = c.add_gate(GateKind::H, &[0], &[]);
    let h1 = c.add_gate(GateKind::H, &[1], &[]);
    c.add_decode(p, &[0]);
    let h0b = c.add_gate(GateKind::H, &[0], &[]);
    let h1b = c.add_gate(GateKind::H, &[1], &[]);

    let w = WireIndex::build(&c);
    assert_eq!(w.next(h0, 0), None, "decode fences qubit 0");
    assert_eq!(
        w.prev(h0b, 0),
        None,
        "decode fences qubit 0 on the other side"
    );
    assert_eq!(
        w.next(h1, 0),
        Some(h1b),
        "qubit 1 is not covered by this decode"
    );
    assert_eq!(w.prev(h1b, 0), Some(h1));
}
