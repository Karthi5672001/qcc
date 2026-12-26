//! Spacetime decoder tests: data errors, measurement errors, and mixtures.

use qcc_decode::{ErrorType, SpacetimeDecoder, syndrome_of};
use qcc_qec::StabilizerCode;

fn repetition() -> StabilizerCode {
    StabilizerCode::repetition(3).unwrap()
}

fn empty_slices(count: usize, len: usize) -> Vec<Vec<bool>> {
    vec![vec![false; len]; count]
}

#[test]
fn data_error_pairs_to_boundary_at_its_round() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    assert_eq!(dec.detector_slices(), 4);
    // X on qubit 0 at round 1 gives detector check 0 in slice 1 only.
    let mut slices = empty_slices(4, 2);
    slices[1][0] = true;
    let out = dec.decode_detectors(&slices).unwrap();
    assert_eq!(out.detectors, 1);
    assert_eq!(out.data.label(0), 'X');
    assert_eq!(out.data.weight(), 1);
    assert!(out.measurement_flips.iter().all(|r| r.iter().all(|b| !b)));
    assert_eq!(syndrome_of(&code, &out.data), vec![true, false]);
}

#[test]
fn data_error_on_inner_qubit_pairs_two_checks() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    // X on qubit 1 flips both Z checks; correction should be X on qubit 1.
    let mut slices = empty_slices(4, 2);
    slices[2] = vec![true, true];
    let out = dec.decode_detectors(&slices).unwrap();
    assert_eq!(out.data.label(1), 'X');
    assert_eq!(out.data.weight(), 1);
    assert!(out.measurement_flips.iter().all(|r| r.iter().all(|b| !b)));
}

#[test]
fn measurement_error_pairs_across_time() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    // Measurement flip on check 0 at round 1: detectors in slices 1 and 2.
    let mut slices = empty_slices(4, 2);
    slices[1][0] = true;
    slices[2][0] = true;
    let out = dec.decode_detectors(&slices).unwrap();
    assert!(
        out.data.is_identity(),
        "measurement error needs no data correction"
    );
    assert_eq!(out.measurement_flips[1], vec![true, false]);
    assert_eq!(out.measurement_flips[0], vec![false, false]);
    assert_eq!(out.measurement_flips[2], vec![false, false]);
}

#[test]
fn measurement_error_on_last_noisy_round_uses_final_slice() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    // Flip on check 1 at round 2 (last noisy round): detectors in slices 2, 3.
    let mut slices = empty_slices(4, 2);
    slices[3][1] = true;
    slices[2][1] = true;
    let out = dec.decode_detectors(&slices).unwrap();
    assert!(out.data.is_identity());
    assert_eq!(out.measurement_flips[2], vec![false, true]);
}

#[test]
fn data_and_measurement_errors_decode_together() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    // Data X on q0 at round 0, plus a measurement flip on check 1 at round 2.
    let mut slices = empty_slices(4, 2);
    slices[0][0] = true;
    slices[2][1] = true;
    slices[3][1] = true;
    let out = dec.decode_detectors(&slices).unwrap();
    assert_eq!(out.detectors, 3);
    assert_eq!(out.data.label(0), 'X');
    assert_eq!(out.data.weight(), 1);
    assert_eq!(out.measurement_flips[2], vec![false, true]);
}

#[test]
fn two_data_errors_in_different_rounds() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    let mut slices = empty_slices(4, 2);
    slices[0][0] = true;
    slices[2][1] = true;
    let out = dec.decode_detectors(&slices).unwrap();
    assert_eq!(out.data.label(0), 'X');
    assert_eq!(out.data.label(2), 'X');
    assert_eq!(out.data.weight(), 2);
    assert!(out.measurement_flips.iter().all(|r| r.iter().all(|b| !b)));
}

#[test]
fn rejects_bad_inputs_and_hyperedge_codes() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    assert!(dec.decode_detectors(&empty_slices(3, 2)).is_err());
    assert!(dec.decode_detectors(&empty_slices(4, 5)).is_err());
    assert!(SpacetimeDecoder::new(&code, ErrorType::X, 0).is_err());

    let steane = StabilizerCode::steane().unwrap();
    assert!(
        SpacetimeDecoder::new(&steane, ErrorType::X, 2).is_err(),
        "Steane is a hyperedge code for matching"
    );
}

#[test]
fn zero_detectors_give_identity() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 2).unwrap();
    let out = dec.decode_detectors(&empty_slices(3, 2)).unwrap();
    assert_eq!(out.detectors, 0);
    assert!(out.data.is_identity());
    assert!(out.measurement_flips.iter().all(|r| r.iter().all(|b| !b)));
    assert_eq!(dec.rounds(), 2);
}
