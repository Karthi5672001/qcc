//! Level-3 statistical reliability records built from sampled class intervals.

use qcc_certificate::{
    LEVEL_RELIABILITY, STATUS_AMBIGUOUS, STATUS_BOUNDED, STATUS_UNVERIFIED, flags, from_q0_16,
    from_q16_16, interval_certificate_record, sampled_interval_certificate,
};
use qcc_decode::syndrome_of;
use qcc_qec::{PauliString, StabilizerCode};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn repetition() -> StabilizerCode {
    StabilizerCode::repetition(3).unwrap()
}

fn x_channel(p: f64) -> qcc_certificate::PauliChannel {
    qcc_certificate::PauliChannel {
        p_x: p,
        p_y: 0.0,
        p_z: 0.0,
    }
}

/// Exact logical-class distribution for the zero syndrome of repetition(3)
/// under an X-only channel: class 0 from I, class 1 from XXX.
fn zero_syndrome_weights() -> Vec<f64> {
    let code = repetition();
    let summary =
        qcc_certificate::exact_class_weights(&code, &[false, false], &x_channel(0.2)).unwrap();
    let total: f64 = summary.class_weights.iter().sum();
    summary.class_weights.iter().map(|w| w / total).collect()
}

#[test]
fn interval_record_certifies_separated_best_class() {
    let code = repetition();
    let weights = zero_syndrome_weights();
    assert!(weights[0] > 0.5, "class 0 dominates: {weights:?}");
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let intervals = sampled_interval_certificate(&weights, 4096, 0.05, &mut rng);
    assert_eq!(intervals.best_class(), Some(0));
    let margin = intervals
        .margin_lower_bound()
        .expect("large sample separates class 0");
    assert!(margin > 0.0);

    let syn = [false, false];
    let correction = PauliString::identity(3);
    let cert =
        interval_certificate_record(&code, &intervals, 0, &syn, &correction, 777, 250).unwrap();

    assert_eq!(cert.level, LEVEL_RELIABILITY);
    assert_eq!(cert.status, STATUS_BOUNDED);
    assert!(cert.flags & flags::RESIDUAL_OK != 0);
    assert!(cert.flags & flags::CLASS_AMBIGUOUS == 0);
    assert_eq!(cert.confidence, qcc_certificate::q0_16(0.95));
    assert_eq!(cert.ess, 4096);
    assert_eq!(cert.model_id, 777);
    assert!(from_q0_16(cert.confidence) > 0.94);
    let stored_margin = from_q16_16(cert.class_margin);
    assert!(
        (stored_margin - margin).abs() < 1e-3,
        "{stored_margin} vs {margin}"
    );
    cert.validate(250).unwrap();
    cert.check_integrity(&syn, &correction).unwrap();

    // The lower bound cannot exceed the true log margin of the exact weights.
    let true_margin = (weights[0] / weights[1]).ln();
    assert!(
        stored_margin <= true_margin + 1e-9,
        "{stored_margin} > {true_margin}"
    );
}

#[test]
fn wrong_chosen_class_is_flagged_ambiguous() {
    let code = repetition();
    let weights = zero_syndrome_weights();
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let intervals = sampled_interval_certificate(&weights, 4096, 0.05, &mut rng);
    let syn = [false, false];
    let correction = PauliString::identity(3);
    // Choose class 1 although the intervals separate class 0 as best.
    let cert =
        interval_certificate_record(&code, &intervals, 1, &syn, &correction, 777, 250).unwrap();
    assert_eq!(cert.status, STATUS_AMBIGUOUS);
    assert!(cert.flags & flags::CLASS_AMBIGUOUS != 0);
    assert!(cert.flags & flags::RESIDUAL_OK != 0);
    cert.validate(250).unwrap();
    cert.check_integrity(&syn, &correction).unwrap();
}

#[test]
fn overlapping_intervals_are_ambiguous_with_zero_margin() {
    let code = repetition();
    let weights = zero_syndrome_weights();
    let mut rng = ChaCha8Rng::seed_from_u64(6);
    // Tiny sample: Hoeffding radius ~0.48, so intervals overlap.
    let intervals = sampled_interval_certificate(&weights, 8, 0.01, &mut rng);
    assert!(intervals.margin_lower_bound().is_none());
    let syn = [false, false];
    let correction = PauliString::identity(3);
    let cert =
        interval_certificate_record(&code, &intervals, 0, &syn, &correction, 777, 250).unwrap();
    assert_eq!(cert.status, STATUS_AMBIGUOUS);
    assert!(cert.flags & flags::CLASS_AMBIGUOUS != 0);
    assert_eq!(cert.class_margin, 0);
    assert_eq!(cert.ess, 8);
}

#[test]
fn invalid_residual_is_unverified_regardless_of_intervals() {
    let code = repetition();
    let weights = zero_syndrome_weights();
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let intervals = sampled_interval_certificate(&weights, 4096, 0.05, &mut rng);
    let syn = [false, false];
    // X on qubit 0 has syndrome [true, false], not the zero syndrome.
    let mut bad = PauliString::identity(3);
    bad.set_label(0, 'X').unwrap();
    assert_ne!(syndrome_of(&code, &bad), syn);
    let cert = interval_certificate_record(&code, &intervals, 0, &syn, &bad, 777, 250).unwrap();
    assert_eq!(cert.status, STATUS_UNVERIFIED);
    assert!(cert.flags & flags::RESIDUAL_OK == 0);
    cert.validate(250).unwrap();
    cert.check_integrity(&syn, &bad).unwrap();
}

#[test]
fn best_class_and_covers_helpers() {
    let weights = zero_syndrome_weights();
    let mut rng = ChaCha8Rng::seed_from_u64(8);
    let intervals = sampled_interval_certificate(&weights, 4096, 0.05, &mut rng);
    assert_eq!(intervals.best_class(), Some(0));
    assert!(intervals.covers(0, weights[0]));
}
