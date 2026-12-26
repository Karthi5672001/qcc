//! Level-2 spacetime class certificates: optimal classes, degenerate toric
//! ties flagged as ambiguous, and model/configuration integrity.

use qcc_certificate::{
    LEVEL_CLASS, STATUS_AMBIGUOUS, STATUS_OPTIMAL, SpacetimeCertifiedDecoder, flags,
    flatten_detector_slices, from_q16_16,
};
use qcc_decode::{ErrorType, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};

fn repetition() -> StabilizerCode {
    StabilizerCode::repetition(3).unwrap()
}

fn toric4() -> StabilizerCode {
    let cycle = vec![vec![0usize, 1], vec![1, 2], vec![2, 3], vec![3, 0]];
    StabilizerCode::hypergraph_product("toric", &cycle, 4, &cycle, 4).unwrap()
}

fn certified(
    code: &StabilizerCode,
    rounds: usize,
    data_cost: u32,
    meas_cost: u32,
) -> SpacetimeCertifiedDecoder {
    SpacetimeCertifiedDecoder::new(
        code,
        ErrorType::X,
        rounds,
        &vec![data_cost; code.n()],
        meas_cost,
        9,
    )
    .unwrap()
}

fn empty_slices(count: usize, len: usize) -> Vec<Vec<bool>> {
    vec![vec![false; len]; count]
}

#[test]
fn repetition_data_error_gets_optimal_class_certificate() {
    let code = repetition();
    let m = code.stabilizers().len();
    let dec = certified(&code, 3, 1, 1);
    // X on q0 at round 1: single defect at slice 1, check 0.
    let mut slices = empty_slices(4, m);
    slices[1][0] = true;
    let (classified, cert) = dec.decode_certified(&slices, 250).unwrap();
    cert.validate(250).unwrap();
    cert.check_integrity(
        &flatten_detector_slices(&slices),
        &classified.correction.data,
    )
    .unwrap();
    assert_eq!(cert.level, LEVEL_CLASS);
    assert_eq!(cert.status, STATUS_OPTIMAL);
    assert_eq!(cert.decoder_id, 9);
    assert!(cert.flags & flags::RESIDUAL_OK != 0);
    assert!(cert.flags & flags::CLASS_AMBIGUOUS == 0);
    assert_eq!(cert.primal_cost, cert.dual_bound);
    assert_eq!(classified.best_class, 1);
    assert_eq!(classified.best_weight, 1);
    assert_eq!(classified.second_weight, Some(2));
    assert!(!classified.is_weight_tied());
    assert_eq!(from_q16_16(cert.primal_cost), 1.0);
    assert_eq!(from_q16_16(cert.class_margin), 1.0);
    assert_eq!(classified.correction.data.label(0), 'X');
}

#[test]
fn measurement_error_is_certified_in_class_zero() {
    let code = repetition();
    let m = code.stabilizers().len();
    let dec = certified(&code, 3, 1, 1);
    // Measurement flip on check 0 at round 1: detectors in slices 1 and 2.
    let mut slices = empty_slices(4, m);
    slices[1][0] = true;
    slices[2][0] = true;
    let (classified, cert) = dec.decode_certified(&slices, 250).unwrap();
    cert.validate(250).unwrap();
    cert.check_integrity(
        &flatten_detector_slices(&slices),
        &classified.correction.data,
    )
    .unwrap();
    assert_eq!(cert.status, STATUS_OPTIMAL);
    assert_eq!(classified.best_class, 0);
    assert_eq!(classified.best_weight, 1);
    assert!(classified.correction.data.is_identity());
    assert_eq!(
        classified.correction.measurement_flips[1],
        vec![true, false]
    );
}

#[test]
fn toric_degenerate_equal_weight_classes_are_flagged_ambiguous() {
    let code = toric4();
    let m = code.stabilizers().len();
    let dec = certified(&code, 1, 1, 1);
    // Four X errors in slice 0: class 1 has 5 minimum-weight matchings,
    // class 0 only 1. Both cost 4, so the class is decided by multiplicity
    // and the certificate must not claim optimality.
    let mut err = PauliString::identity(code.n());
    for q in [0usize, 1, 4, 12] {
        err.set_label(q, 'X').unwrap();
    }
    let mut slices = empty_slices(2, m);
    slices[0] = syndrome_of(&code, &err);
    let (classified, cert) = dec.decode_certified(&slices, 250).unwrap();
    cert.validate(250).unwrap();
    cert.check_integrity(
        &flatten_detector_slices(&slices),
        &classified.correction.data,
    )
    .unwrap();
    assert!(classified.is_weight_tied());
    assert_eq!(classified.best_class, 1);
    assert_eq!(classified.best_weight, 4);
    assert_eq!(classified.best_count, 5);
    assert_eq!(classified.second_class, Some(0));
    assert_eq!(classified.second_weight, Some(4));
    assert_eq!(classified.second_count, Some(1));
    assert_eq!(cert.status, STATUS_AMBIGUOUS);
    assert!(cert.flags & flags::CLASS_AMBIGUOUS != 0);
    assert!(cert.flags & flags::RESIDUAL_OK != 0);
    assert_eq!(from_q16_16(cert.class_margin), 0.0);
    assert_eq!(from_q16_16(cert.primal_cost), 4.0);
}

#[test]
fn toric_unique_minimum_class_is_optimal_with_positive_margin() {
    let code = toric4();
    let m = code.stabilizers().len();
    let dec = certified(&code, 1, 1, 1);
    let mut err = PauliString::identity(code.n());
    err.set_label(0, 'X').unwrap();
    let mut slices = empty_slices(2, m);
    slices[0] = syndrome_of(&code, &err);
    let (classified, cert) = dec.decode_certified(&slices, 250).unwrap();
    cert.validate(250).unwrap();
    assert!(!classified.is_weight_tied());
    assert_eq!(cert.status, STATUS_OPTIMAL);
    assert!(cert.flags & flags::CLASS_AMBIGUOUS == 0);
    assert!(from_q16_16(cert.class_margin) > 0.0);
    assert_eq!(classified.best_weight, 1);
    assert_eq!(
        from_q16_16(cert.class_margin),
        (classified.second_weight.unwrap() - classified.best_weight) as f64
    );
}

#[test]
fn configuration_is_checked_and_model_id_is_deterministic() {
    let code = repetition();
    let a = certified(&code, 3, 450, 300);
    let b = certified(&code, 3, 450, 300);
    let c = certified(&code, 3, 450, 100);
    let m = code.stabilizers().len();
    let mut slices = empty_slices(4, m);
    slices[1][0] = true;
    let (_, cert_a) = a.decode_certified(&slices, 250).unwrap();
    let (_, cert_b) = b.decode_certified(&slices, 250).unwrap();
    let (_, cert_c) = c.decode_certified(&slices, 250).unwrap();
    assert_eq!(cert_a.model_id, cert_b.model_id);
    assert_ne!(cert_a.model_id, cert_c.model_id);

    assert!(
        SpacetimeCertifiedDecoder::new(&code, ErrorType::X, 3, &[0; 3], 1, 9).is_err(),
        "zero data cost is rejected"
    );
    assert!(
        SpacetimeCertifiedDecoder::new(&code, ErrorType::X, 0, &[1; 3], 1, 9).is_err(),
        "zero rounds is rejected"
    );
    let steane = StabilizerCode::steane().unwrap();
    assert!(
        SpacetimeCertifiedDecoder::new(&steane, ErrorType::X, 2, &[1; 7], 1, 9).is_err(),
        "hyperedge codes are rejected"
    );
}
