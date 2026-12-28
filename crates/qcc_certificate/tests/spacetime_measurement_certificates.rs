//! Measurement-error-aware certificates: spacetime level-1 dual records,
//! two-sector CSS certificates, and level-3 statistical records built from
//! exact repeated-round class distributions.

use qcc_certificate::{
    CssSpacetimeCertifiedDecoder, LEVEL_CLASS, LEVEL_DUAL, LEVEL_RELIABILITY, STATUS_AMBIGUOUS,
    STATUS_BOUNDED, STATUS_OPTIMAL, STATUS_UNVERIFIED, SpacetimeCertifiedDecoder,
    coverage_experiment, flags, flatten_detector_slices, from_q16_16, q0_16,
    spacetime_statistical_record,
};
use qcc_decode::{ErrorType, SpacetimeDecoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn repetition(d: usize) -> StabilizerCode {
    StabilizerCode::repetition(d).unwrap()
}

fn shor() -> StabilizerCode {
    StabilizerCode::shor().unwrap()
}

fn toric4() -> StabilizerCode {
    let cycle = vec![vec![0usize, 1], vec![1, 2], vec![2, 3], vec![3, 0]];
    StabilizerCode::hypergraph_product("toric", &cycle, 4, &cycle, 4).unwrap()
}

fn empty_slices(count: usize, len: usize) -> Vec<Vec<bool>> {
    vec![vec![false; len]; count]
}

fn labeled_error(code: &StabilizerCode, q: usize, label: char) -> PauliString {
    let mut e = PauliString::identity(code.n());
    e.set_label(q, label).unwrap();
    e
}

#[test]
fn spacetime_dual_certificate_is_optimal_when_exact() {
    let code = repetition(5);
    let m = code.stabilizers().len();
    let rounds = 3usize;
    let dec = SpacetimeCertifiedDecoder::new(&code, ErrorType::X, rounds, &[1; 5], 1, 9).unwrap();
    // X on q0 at slice 1 plus a measurement flip on check 1 at round 2.
    let mut slices = empty_slices(rounds + 1, m);
    slices[1][0] = true;
    slices[2][1] = true;
    slices[3][1] = true;
    let (corr, cert) = dec.decode_dual_certified(&slices, 250).unwrap();
    // Weight 2: one data edge (q0, slice 1) and one timelike measurement edge.
    assert_eq!(corr.weight, 2);
    cert.validate(250).unwrap();
    cert.check_integrity(&flatten_detector_slices(&slices), &corr.data)
        .unwrap();
    assert_eq!(cert.level, LEVEL_DUAL);
    assert_eq!(cert.status, STATUS_OPTIMAL);
    assert_eq!(cert.decoder_id, 9);
    assert!(cert.flags & flags::DUAL_FEASIBLE != 0);
    assert!(cert.flags & flags::RESIDUAL_OK != 0);
    assert_eq!(cert.primal_cost, cert.dual_bound);
    assert_eq!(from_q16_16(cert.primal_cost), 2.0);
    assert_eq!(cert.gap(), 0);
    assert!(dec.decoder().residuals_match(&corr, &slices));

    // Zero syndrome: zero cost, optimal.
    let zero = empty_slices(rounds + 1, m);
    let (corr, cert) = dec.decode_dual_certified(&zero, 250).unwrap();
    assert!(corr.data.is_identity());
    assert_eq!(corr.weight, 0);
    assert_eq!(cert.status, STATUS_OPTIMAL);
    assert_eq!(cert.primal_cost, 0);
    assert_eq!(cert.dual_bound, 0);

    // Malformed slices propagate the decode error.
    assert!(dec.decode_dual_certified(&empty_slices(2, m), 250).is_err());
    assert!(
        dec.decode_dual_certified(&empty_slices(rounds + 1, 1), 250)
            .is_err()
    );
}

#[test]
fn spacetime_dual_certificate_uses_fallback_for_large_defect_sets() {
    let code = repetition(19);
    let m = code.stabilizers().len();
    let rounds = 1usize;
    let dec = SpacetimeCertifiedDecoder::new(&code, ErrorType::X, rounds, &[1; 19], 1, 9).unwrap();
    let mut slices = empty_slices(rounds + 1, m);
    slices[0] = vec![true; m]; // 18 defects > EXACT_MATCH_LIMIT (16)
    let (corr, cert) = dec.decode_dual_certified(&slices, 250).unwrap();
    cert.validate(250).unwrap();
    cert.check_integrity(&flatten_detector_slices(&slices), &corr.data)
        .unwrap();
    assert_eq!(from_q16_16(cert.dual_bound), 9.0);
    assert!(from_q16_16(cert.primal_cost) >= 9.0);
    assert_eq!(from_q16_16(cert.primal_cost), corr.weight as f64);
    assert_eq!(
        cert.status,
        if cert.gap() == 0 {
            STATUS_OPTIMAL
        } else {
            STATUS_BOUNDED
        }
    );
    assert!(from_q16_16(cert.primal_cost) - from_q16_16(cert.dual_bound) >= 0.0);
}

#[test]
fn css_spacetime_certificate_covers_x_z_and_y_errors_on_shor() {
    let code = shor();
    let n = code.n();
    let m = code.stabilizers().len();
    let rounds = 2usize;
    let dec = CssSpacetimeCertifiedDecoder::new(&code, rounds, &[1; 9], 1, 7).unwrap();

    for (q, label) in [(0usize, 'X'), (1, 'Z'), (4, 'Y'), (8, 'Z')] {
        let err = labeled_error(&code, q, label);
        let mut slices = empty_slices(rounds + 1, m);
        slices[0] = syndrome_of(&code, &err);
        let decision = dec.decode_certified(&slices, 250).unwrap();
        let flat = flatten_detector_slices(&slices);
        for cert in [&decision.x_certificate, &decision.z_certificate] {
            cert.validate(250).unwrap();
            assert_eq!(cert.level, LEVEL_CLASS);
            assert_eq!(cert.decoder_id, 7);
            assert!(cert.flags & flags::RESIDUAL_OK != 0);
        }
        // Each sector's model id hashes its error type, so the two model ids
        // differ; both records bind the same flattened detector slices.
        assert_ne!(
            decision.x_certificate.model_id,
            decision.z_certificate.model_id
        );
        assert_eq!(
            decision.x_certificate.syndrome_crc,
            decision.z_certificate.syndrome_crc
        );
        decision
            .x_certificate
            .check_integrity(&flat, &decision.correction.x.data)
            .unwrap();
        decision
            .z_certificate
            .check_integrity(&flat, &decision.correction.z.data)
            .unwrap();
        let residual = decision.correction.correction.mul(&err).unwrap();
        assert!(
            code.in_stabilizer_group(&residual),
            "{label} on q{q} not corrected: {}",
            decision.correction.correction
        );
        match label {
            'X' => {
                assert!(!decision.correction.x.data.is_identity());
                assert!(decision.correction.z.data.is_identity());
            }
            'Z' => {
                assert!(decision.correction.x.data.is_identity());
                assert!(!decision.correction.z.data.is_identity());
            }
            'Y' => {
                assert!(!decision.correction.x.data.is_identity());
                assert!(!decision.correction.z.data.is_identity());
            }
            _ => unreachable!(),
        }
        assert_eq!(
            decision.is_ambiguous(),
            decision.x_certificate.status == STATUS_AMBIGUOUS
                || decision.z_certificate.status == STATUS_AMBIGUOUS
        );
        assert_eq!(
            decision.is_optimal(),
            decision.x_certificate.status == STATUS_OPTIMAL
                && decision.z_certificate.status == STATUS_OPTIMAL
        );
    }

    // Measurement flips in both sectors: one pure-Z check (X sector) and one
    // pure-X check (Z sector), in slices 0 and 1.
    let pure_z: Vec<usize> = (0..m)
        .filter(|&i| (0..n).all(|q| !code.stabilizers()[i].x(q)))
        .collect();
    let pure_x: Vec<usize> = (0..m)
        .filter(|&i| (0..n).all(|q| !code.stabilizers()[i].z(q)))
        .collect();
    let z_idx = pure_z[0];
    let x_idx = pure_x[0];
    let z_local = 0;
    let x_local = 0;
    let mut slices = empty_slices(rounds + 1, m);
    for sidx in [z_idx, x_idx] {
        slices[0][sidx] = true;
        slices[1][sidx] = true;
    }
    let decision = dec.decode_certified(&slices, 250).unwrap();
    assert!(decision.correction.correction.is_identity());
    assert!(
        decision.is_optimal(),
        "measurement flips in both sectors should be diagnosed with optimal certificates"
    );
    assert!(decision.correction.x.measurement_flips[0][z_local]);
    assert!(decision.correction.z.measurement_flips[0][x_local]);
}

#[test]
fn css_spacetime_certificate_flags_ambiguous_sector() {
    let code = toric4();
    let m = code.stabilizers().len();
    let dec = CssSpacetimeCertifiedDecoder::new(&code, 1, &[1; 32], 1, 7).unwrap();
    let mut err = PauliString::identity(code.n());
    for q in [0usize, 1, 4, 12] {
        err.set_label(q, 'X').unwrap();
    }
    let mut slices = empty_slices(2, m);
    slices[0] = syndrome_of(&code, &err);
    let decision = dec.decode_certified(&slices, 250).unwrap();
    decision.x_certificate.validate(250).unwrap();
    decision.z_certificate.validate(250).unwrap();
    assert_eq!(decision.x_certificate.status, STATUS_AMBIGUOUS);
    assert!(decision.x_certificate.flags & flags::CLASS_AMBIGUOUS != 0);
    assert_eq!(decision.z_certificate.status, STATUS_OPTIMAL);
    assert!(decision.is_ambiguous());
    assert!(!decision.is_optimal());

    // Repetition codes have no X-type checks, so the Z sector cannot be built.
    let rep = repetition(5);
    assert!(CssSpacetimeCertifiedDecoder::new(&rep, 2, &[1; 5], 1, 7).is_err());
}

#[test]
fn spacetime_level3_record_from_exact_distribution() {
    let code = repetition(3);
    let rounds = 2usize;
    let m = code.stabilizers().len();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, rounds).unwrap();
    // X on q0 at slice 1.
    let mut slices = empty_slices(rounds + 1, m);
    slices[1][0] = true;
    let p_data = 0.05f64;
    let p_meas = 0.03f64;
    let dist = dec.exact_class_weights(&slices, p_data, p_meas).unwrap();
    let classified = dec.decode_classified(&slices).unwrap();
    assert_eq!(classified.best_class, dist.best_class);
    assert_eq!(dist.best_class, 1);

    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let (cert, table) = spacetime_statistical_record(
        &dec,
        &slices,
        &dist,
        classified.best_class,
        &classified.correction,
        4096,
        0.05,
        4242,
        77,
        250,
        &mut rng,
    )
    .unwrap();
    let flat = flatten_detector_slices(&slices);
    cert.validate(250).unwrap();
    cert.check_integrity(&flat, &classified.correction.data)
        .unwrap();
    assert_eq!(cert.level, LEVEL_RELIABILITY);
    assert_eq!(cert.status, STATUS_BOUNDED);
    assert!(cert.flags & flags::RESIDUAL_OK != 0);
    assert!(cert.flags & flags::CLASS_AMBIGUOUS == 0);
    assert_eq!(cert.confidence, q0_16(0.95));
    assert_eq!(cert.ess, 4096);
    assert_eq!(cert.model_id, 4242);
    assert_eq!(cert.parent_id, 77);
    assert_eq!(table.parent_id, cert.parent_id);
    assert_eq!(table.len(), dist.class_weights.len());
    let stored_margin = from_q16_16(cert.class_margin);
    assert!(stored_margin > 0.0);
    assert!(
        stored_margin <= dist.margin + 1e-9,
        "stored margin {stored_margin} exceeds exact margin {}",
        dist.margin
    );
    let (lo, hi) = table.for_class(dist.best_class).unwrap();
    let best_prob = dist.probability(dist.best_class);
    assert!((lo - best_prob).abs() <= hi - lo + 1e-6);
    assert!((0.0..=1.0).contains(&lo) && (0.0..=1.0).contains(&hi));

    // A wrong chosen class is flagged ambiguous.
    let other = 1 - classified.best_class;
    let (wrong, _) = spacetime_statistical_record(
        &dec,
        &slices,
        &dist,
        other,
        &classified.correction,
        4096,
        0.05,
        4242,
        77,
        250,
        &mut rng,
    )
    .unwrap();
    wrong.validate(250).unwrap();
    assert_eq!(wrong.status, STATUS_AMBIGUOUS);
    assert!(wrong.flags & flags::CLASS_AMBIGUOUS != 0);

    // A correction from a different syndrome fails the residual check.
    let mut other_slices = empty_slices(rounds + 1, m);
    other_slices[0][1] = true;
    let wrong_corr = dec.decode_detectors(&other_slices).unwrap();
    let (unverified, _) = spacetime_statistical_record(
        &dec,
        &slices,
        &dist,
        classified.best_class,
        &wrong_corr,
        4096,
        0.05,
        4242,
        77,
        250,
        &mut rng,
    )
    .unwrap();
    unverified.validate(250).unwrap();
    unverified.check_integrity(&flat, &wrong_corr.data).unwrap();
    assert_eq!(unverified.status, STATUS_UNVERIFIED);
    assert!(unverified.flags & flags::RESIDUAL_OK == 0);

    // Invalid sampling arguments are rejected, not panicked on.
    assert!(
        spacetime_statistical_record(
            &dec,
            &slices,
            &dist,
            classified.best_class,
            &classified.correction,
            0,
            0.05,
            1,
            1,
            250,
            &mut rng,
        )
        .is_err()
    );
    assert!(
        spacetime_statistical_record(
            &dec,
            &slices,
            &dist,
            classified.best_class,
            &classified.correction,
            100,
            1.0,
            1,
            1,
            250,
            &mut rng,
        )
        .is_err()
    );
}

#[test]
fn spacetime_exact_distribution_coverage_is_consistent_with_confidence() {
    let code = repetition(3);
    let rounds = 2usize;
    let m = code.stabilizers().len();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, rounds).unwrap();
    let mut slices = empty_slices(rounds + 1, m);
    slices[1][0] = true;
    let dist = dec.exact_class_weights(&slices, 0.05, 0.03).unwrap();
    let weights = dist.normalized_weights();
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let report = coverage_experiment(&weights, 4096, 0.05, 200, &mut rng);
    assert_eq!(report.trials, 200);
    assert!(
        report.covered as f64 / 200.0 >= 0.85,
        "coverage too low: {report:?}"
    );
    assert!(report.mean_width < 0.2, "intervals should be informative");
}
