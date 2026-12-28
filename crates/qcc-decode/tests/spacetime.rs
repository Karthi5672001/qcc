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

#[test]
fn spacetime_dual_bound_is_exact_for_small_defect_sets() {
    let code = StabilizerCode::repetition(5).unwrap();
    let m = code.stabilizers().len();
    let rounds = 3usize;
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, rounds).unwrap();
    type ErrorCase = (Vec<(usize, usize)>, Vec<(usize, usize)>);
    let cases: Vec<ErrorCase> = vec![
        (vec![], vec![]),
        (vec![(0, 0)], vec![]),
        (vec![(1, 2)], vec![]),
        (vec![(0, 0), (2, 4)], vec![]),
        (vec![], vec![(1, 0)]),
        (vec![(1, 1)], vec![(2, 3)]),
        (vec![(0, 1), (3, 2)], vec![(1, 0), (2, 3)]),
    ];
    for (data, meas) in cases {
        let mut slices = empty_slices(rounds + 1, m);
        for (r, slice) in slices.iter_mut().enumerate() {
            let qubits: Vec<usize> = data
                .iter()
                .filter(|&&(s, _)| s == r)
                .map(|&(_, q)| q)
                .collect();
            if !qubits.is_empty() {
                *slice = syndrome_of(&code, &x_error_on(code.n(), &qubits));
            }
        }
        for &(round, check) in &meas {
            slices[round][check] ^= true;
            slices[round + 1][check] ^= true;
        }
        let plain = dec.decode_detectors(&slices).unwrap();
        let bound = dec.dual_lower_bound(&slices).unwrap();
        assert_eq!(
            bound, plain.weight as f64,
            "exact spacetime bound should equal the DP weight for data={data:?} meas={meas:?}"
        );
        assert!(bound <= plain.weight as f64);
        assert!(dec.residuals_match(&plain, &slices));
    }
    // Malformed inputs are rejected the same way as decoding.
    assert!(dec.dual_lower_bound(&empty_slices(2, m)).is_err());
    assert!(dec.dual_lower_bound(&empty_slices(rounds + 1, 1)).is_err());
}

#[test]
fn spacetime_dual_bound_large_defect_sets_use_nearest_defect_fallback() {
    let code = StabilizerCode::repetition(19).unwrap();
    let m = code.stabilizers().len();
    assert_eq!(m, 18);
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 1).unwrap();
    let mut slices = empty_slices(2, m);
    slices[0] = vec![true; m]; // 18 defects > EXACT_MATCH_LIMIT (16)
    let bound = dec.dual_lower_bound(&slices).unwrap();
    let plain = dec.decode_detectors(&slices).unwrap();
    // Every defect has a nearest other defect one edge away, so each gets
    // y = 0.5: bound = 9.0.
    assert_eq!(bound, 9.0);
    assert!(
        bound <= plain.weight as f64,
        "bound {bound} vs weight {}",
        plain.weight
    );
}

#[test]
fn exact_spacetime_class_weights_match_direct_enumeration() {
    // repetition(3), 1 noisy round: 6 data-edge variables + 2 measurement
    // variables; 256 configurations can be enumerated directly in the test.
    let code = StabilizerCode::repetition(3).unwrap();
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, 1).unwrap();
    assert_eq!(dec.exact_edge_count(), 8);
    let p_data = 0.07f64;
    let p_meas = 0.04f64;
    let target = vec![vec![true, false], vec![false, false]];

    let mut expected = [0.0f64; 2];
    let mut expected_total = 0.0;
    for mask in 0..(1u32 << 8) {
        let mut k_data = 0u32;
        let mut k_meas = 0u32;
        let mut slice_bits = [[false; 2]; 2];
        let mut parity = [false; 3];
        for (slice, bits) in slice_bits.iter_mut().enumerate() {
            for (q, p) in parity.iter_mut().enumerate() {
                let bit = slice * 3 + q;
                if (mask >> bit) & 1 == 1 {
                    k_data += 1;
                    *p ^= true;
                    // repetition(3): q0 touches check 0; q1 touches 0 and 1;
                    // q2 touches check 1.
                    match q {
                        0 => bits[0] ^= true,
                        1 => {
                            bits[0] ^= true;
                            bits[1] ^= true;
                        }
                        _ => bits[1] ^= true,
                    }
                }
            }
        }
        for check in 0..2usize {
            let bit = 6 + check;
            if (mask >> bit) & 1 == 1 {
                k_meas += 1;
                slice_bits[0][check] ^= true;
                slice_bits[1][check] ^= true;
            }
        }
        if slice_bits[0] != [true, false] || slice_bits[1] != [false, false] {
            continue;
        }
        let qubits: Vec<usize> = (0..3).filter(|&q| parity[q]).collect();
        let class = x_correction_class(&code, &x_error_on(3, &qubits));
        let prob = p_data.powi(k_data as i32)
            * (1.0 - p_data).powi((6 - k_data) as i32)
            * p_meas.powi(k_meas as i32)
            * (1.0 - p_meas).powi((2 - k_meas) as i32);
        expected[class as usize] += prob;
        expected_total += prob;
    }

    let dist = dec.exact_class_weights(&target, p_data, p_meas).unwrap();
    assert_eq!(dist.edges, 8);
    assert_eq!(dist.class_weights.len(), 2);
    assert!((dist.total - expected_total).abs() < 1e-12);
    for class in 0..2usize {
        assert!(
            (dist.class_weights[class] - expected[class]).abs() < 1e-12,
            "class {class}: {} vs {}",
            dist.class_weights[class],
            expected[class]
        );
    }
    let normalized = dist.normalized_weights();
    assert!((normalized.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(dist.best_class, 1, "single X on q0 class dominates");
    assert!((dist.probability(0) + dist.probability(1) - 1.0).abs() < 1e-12);
}

#[test]
fn exact_spacetime_class_weights_data_and_measurement_examples() {
    let code = StabilizerCode::repetition(3).unwrap();
    let rounds = 2usize;
    let dec = SpacetimeDecoder::new(&code, ErrorType::X, rounds).unwrap();
    assert_eq!(dec.exact_edge_count(), 13);
    let p_data = 0.05f64;
    let p_meas = 0.03f64;

    // X on q0 at slice 1: two single-error paths put it in class 1.
    let mut slices = empty_slices(rounds + 1, code.stabilizers().len());
    slices[1][0] = true;
    let dist = dec.exact_class_weights(&slices, p_data, p_meas).unwrap();
    assert_eq!(dist.best_class, 1);
    assert_eq!(dist.second_class, Some(0));
    assert!(dist.margin > 0.0);
    assert!(dist.probability(1) > dist.probability(0));
    let single_error_prob = p_data * (1.0 - p_data).powi(8) * (1.0 - p_meas).powi(4);
    assert!(dist.class_weights[1] >= single_error_prob - 1e-15);
    let classified = dec.decode_classified(&slices).unwrap();
    assert_eq!(classified.best_class, dist.best_class);

    // Measurement flip on check 0 at round 1: detectors in slices 1 and 2.
    let mut slices = empty_slices(rounds + 1, code.stabilizers().len());
    slices[1][0] = true;
    slices[2][0] = true;
    let dist = dec.exact_class_weights(&slices, p_data, p_meas).unwrap();
    assert_eq!(dist.best_class, 0);
    assert!(dist.probability(0) > 0.5);
    let classified = dec.decode_classified(&slices).unwrap();
    assert_eq!(classified.best_class, 0);
}

#[test]
fn exact_spacetime_class_weights_reject_bad_inputs_and_caps() {
    let code = StabilizerCode::repetition(3).unwrap();
    let m = code.stabilizers().len();
    let dec2 = SpacetimeDecoder::new(&code, ErrorType::X, 2).unwrap();
    let slices = empty_slices(3, m);
    assert!(dec2.exact_class_weights(&slices, 1.5, 0.5).is_err());
    assert!(dec2.exact_class_weights(&slices, 0.5, -0.1).is_err());
    assert!(
        dec2.exact_class_weights(&empty_slices(2, m), 0.1, 0.1)
            .is_err()
    );
    // Zero error probability with a non-zero syndrome has total probability 0.
    let mut non_zero = empty_slices(3, m);
    non_zero[0][0] = true;
    assert!(dec2.exact_class_weights(&non_zero, 0.0, 0.0).is_err());

    // repetition(3) with 4 rounds: 3*5 + 2*4 = 23 edge variables > cap 20.
    let dec4 = SpacetimeDecoder::new(&code, ErrorType::X, 4).unwrap();
    assert_eq!(dec4.exact_edge_count(), 23);
    let err = dec4
        .exact_class_weights(&empty_slices(5, m), 0.1, 0.1)
        .unwrap_err();
    assert!(err.to_string().contains("at most 20 edge variables"));
}
