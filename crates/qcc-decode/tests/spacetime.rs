//! Spacetime decoder tests: data errors, measurement errors, and mixtures.

use qcc_decode::{ErrorType, SpacetimeDecoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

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

fn toric4() -> StabilizerCode {
    let cycle = vec![vec![0usize, 1], vec![1, 2], vec![2, 3], vec![3, 0]];
    StabilizerCode::hypergraph_product("toric", &cycle, 4, &cycle, 4).unwrap()
}

/// Logical class of a pure-X correction: bit `j` is 1 iff the correction
/// anticommutes with the `j`-th logical Z operator.
fn x_correction_class(code: &StabilizerCode, correction: &qcc_qec::PauliString) -> u32 {
    code.logical_z()
        .iter()
        .enumerate()
        .fold(0u32, |class, (j, lz)| {
            if !correction.commutes_with(lz) {
                class | (1 << j)
            } else {
                class
            }
        })
}

#[test]
fn class_aware_repetition_matches_minimum_weight_and_reports_class_margin() {
    let code = repetition();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 3).unwrap();
    let m = code.stabilizers().len();
    // X on q0 at round 1: class 1 (q0 has logical support), weight 1.
    let mut slices = empty_slices(4, m);
    slices[1][0] = true;
    let plain = dec.decode_detectors(&slices).unwrap();
    let out = dec.decode_classified(&slices).unwrap();
    assert_eq!(out.correction.weight, plain.weight);
    assert_eq!(out.correction.data, plain.data);
    assert_eq!(out.correction.data.label(0), 'X');
    assert_eq!(out.best_weight, 1);
    assert_eq!(out.best_class, 1);
    assert_eq!(out.best_count, 1);
    assert_eq!(out.second_weight, Some(2));
    assert_eq!(out.second_class, Some(0));
    assert!(!out.is_weight_tied());
    assert!(out.classes.windows(2).all(|w| w[0].class < w[1].class));
    assert!(dec.residuals_match(&out.correction, &slices));
    assert_eq!(
        x_correction_class(&code, &out.correction.data),
        out.best_class
    );

    // A measurement flip on check 0 between rounds 1 and 2 costs 1 and needs
    // no data correction (class 0).
    let mut slices = empty_slices(4, m);
    slices[1][0] = true;
    slices[2][0] = true;
    let out = dec.decode_classified(&slices).unwrap();
    assert_eq!(out.best_class, 0);
    assert_eq!(out.best_weight, 1);
    assert!(out.correction.data.is_identity());
    let seconds: Vec<u64> = out
        .classes
        .iter()
        .filter(|c| c.class != 0)
        .map(|c| c.weight)
        .collect();
    assert!(seconds.iter().all(|&w| w > out.best_weight));
}

#[test]
fn class_aware_toric_breaks_equal_weight_by_matching_multiplicity() {
    let code = toric4();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 1).unwrap();
    let m = code.stabilizers().len();
    let mut err = qcc_qec::PauliString::identity(code.n());
    for q in [0usize, 1, 4, 12] {
        err.set_label(q, 'X').unwrap();
    }
    let mut slices = empty_slices(2, m);
    slices[0] = syndrome_of(&code, &err);

    let plain = dec.decode_detectors(&slices).unwrap();
    let out = dec.decode_classified(&slices).unwrap();
    assert_eq!(out.best_weight, plain.weight);
    assert_eq!(out.best_weight, 4);
    // Class 1 has 5 minimum-weight matchings, class 0 only 1; the naive
    // class-id tie-break would pick class 0, the multiplicity tie-break
    // picks class 1.
    assert_eq!(out.best_class, 1);
    assert_eq!(out.best_count, 5);
    assert_eq!(out.second_class, Some(0));
    assert_eq!(out.second_weight, Some(4));
    assert_eq!(out.second_count, Some(1));
    assert!(out.is_weight_tied());
    assert_eq!(out.classes.len(), 4);
    assert_eq!(out.classes[0].class, 0);
    assert_eq!(out.classes[0].count, 1);
    assert_eq!(out.classes[1].count, 5);
    assert!(dec.residuals_match(&out.correction, &slices));
    assert_eq!(
        x_correction_class(&code, &out.correction.data),
        out.best_class
    );
}

#[test]
fn class_aware_toric_reports_two_way_weight_ties_as_ambiguous() {
    let code = toric4();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 1).unwrap();
    let m = code.stabilizers().len();
    let mut err = qcc_qec::PauliString::identity(code.n());
    for q in [0usize, 1] {
        err.set_label(q, 'X').unwrap();
    }
    let mut slices = empty_slices(2, m);
    slices[0] = syndrome_of(&code, &err);
    let out = dec.decode_classified(&slices).unwrap();
    assert!(out.is_weight_tied());
    assert_eq!(out.best_weight, 2);
    assert_eq!(out.second_weight, Some(2));
    assert_eq!(out.best_count, 1);
    assert_eq!(out.second_count, Some(1));
    // Classes 2 and 3 need weight 6: wrapping around the torus.
    assert!(out.classes[2].weight >= 6);
    assert!(out.classes[3].weight >= 6);
    assert!(dec.residuals_match(&out.correction, &slices));
}

#[test]
fn class_aware_rejects_too_many_defects() {
    let code = StabilizerCode::repetition(15).unwrap();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 1).unwrap();
    let m = code.stabilizers().len();
    let mut slices = empty_slices(2, m);
    slices[0] = vec![true; m]; // 14 defects > EXACT_CLASS_MATCH_LIMIT (12)
    let err = dec.decode_classified(&slices).unwrap_err();
    assert!(err.to_string().contains("at most 12 defects"));
}

fn pure_z_check(code: &StabilizerCode, idx: usize) -> bool {
    let s = &code.stabilizers()[idx];
    (0..code.n()).all(|q| !s.x(q)) && (0..code.n()).any(|q| s.z(q))
}

fn x_error_on(n: usize, qubits: &[usize]) -> PauliString {
    let mut e = PauliString::identity(n);
    for &q in qubits {
        e.set_label(q, 'X').unwrap();
    }
    e
}

fn logical_x_failure(code: &StabilizerCode, residual: &PauliString) -> bool {
    code.logical_z()
        .iter()
        .any(|lz| !residual.commutes_with(lz))
}

#[test]
fn class_aware_toric_monte_carlo_reduces_logical_failures() {
    // Degenerate minimum-weight class decoding on the 4x4 toric code with
    // spacelike data errors and timelike measurement errors. Equal-weight
    // matching ties are broken by matching multiplicity instead of the
    // plain decoder's first-found choice.
    let code = toric4();
    let n = code.n();
    let m = code.stabilizers().len();
    let z_checks: Vec<usize> = (0..m).filter(|&i| pure_z_check(&code, i)).collect();
    let rounds = 3usize;
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, rounds).unwrap();
    let p_data = 0.015f64;
    let p_meas = 0.03f64;
    let trials = 1000usize;
    let mut rng = ChaCha8Rng::seed_from_u64(2026);

    let mut plain_failures = 0usize;
    let mut class_failures = 0usize;
    let mut tied = 0usize;
    let mut tie_changed = 0usize;
    let mut fallbacks = 0usize;

    for _ in 0..trials {
        let mut actual = vec![false; n];
        let mut data: Vec<Vec<bool>> = (0..rounds)
            .map(|_| {
                let mut row = vec![false; n];
                for q in 0..n {
                    if rng.random::<f64>() < p_data {
                        row[q] = true;
                        actual[q] ^= true;
                    }
                }
                row
            })
            .collect();
        data.push(vec![false; n]); // final slice has a perfect readout
        let mut slices: Vec<Vec<bool>> = (0..=rounds)
            .map(|r| {
                let errs: Vec<usize> = (0..n).filter(|&q| data[r][q]).collect();
                syndrome_of(&code, &x_error_on(n, &errs))
            })
            .collect();
        for r in 0..rounds {
            for &sidx in &z_checks {
                if rng.random::<f64>() < p_meas {
                    slices[r][sidx] ^= true;
                    slices[r + 1][sidx] ^= true;
                }
            }
        }

        let plain = dec.decode_detectors(&slices).unwrap();
        let (class_correction, is_tied) = match dec.decode_classified(&slices) {
            Ok(c) => {
                assert!(dec.residuals_match(&c.correction, &slices));
                assert_eq!(x_correction_class(&code, &c.correction.data), c.best_class);
                let is_tied = c.is_weight_tied();
                if is_tied {
                    tied += 1;
                }
                (c.correction, is_tied)
            }
            Err(e) => {
                assert!(
                    e.to_string().contains("at most 12 defects"),
                    "unexpected class-aware failure: {e}"
                );
                fallbacks += 1;
                (plain.clone(), false)
            }
        };
        let actual_error = x_error_on(n, &(0..n).filter(|&q| actual[q]).collect::<Vec<_>>());
        let plain_residual = actual_error.mul(&plain.data).unwrap();
        let class_residual = actual_error.mul(&class_correction.data).unwrap();
        if logical_x_failure(&code, &plain_residual) {
            plain_failures += 1;
        }
        if logical_x_failure(&code, &class_residual) {
            class_failures += 1;
        }
        if is_tied && plain.data != class_correction.data {
            tie_changed += 1;
        }
    }

    println!(
        "toric4 trials={trials} plain_failures={plain_failures} class_failures={class_failures} tied={tied} tie_changed={tie_changed} fallbacks={fallbacks}"
    );
    assert!(plain_failures > 0, "the noise level should cause failures");
    assert!(tied > 0, "equal-weight class ties should occur");
    assert!(
        tie_changed > 0,
        "multiplicity tie-breaks should change corrections"
    );
    assert!(
        class_failures < plain_failures,
        "class-aware multiplicity tie-breaking should reduce logical failures: {class_failures} vs {plain_failures}"
    );
}
