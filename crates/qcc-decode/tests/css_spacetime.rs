//! Combined X/Z (CSS) spacetime decoding: Shor code single faults,
//! measurement flips, depolarizing noise suppression, and rejection of
//! single-sector or hyperedge codes.

use qcc_decode::{CssSpacetimeDecoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn shor() -> StabilizerCode {
    StabilizerCode::shor().unwrap()
}

fn empty_slices(count: usize, len: usize) -> Vec<Vec<bool>> {
    vec![vec![false; len]; count]
}

fn label_error(code: &StabilizerCode, q: usize, label: char) -> PauliString {
    let mut e = PauliString::identity(code.n());
    e.set_label(q, label).unwrap();
    e
}

fn logical_failure(code: &StabilizerCode, residual: &PauliString) -> bool {
    code.logical_x()
        .iter()
        .any(|lx| !residual.commutes_with(lx))
        || code
            .logical_z()
            .iter()
            .any(|lz| !residual.commutes_with(lz))
}

#[test]
fn shor_single_x_z_and_y_errors_are_corrected() {
    let code = shor();
    let m = code.stabilizers().len();
    let dec = CssSpacetimeDecoder::new(&code, 2).unwrap();
    assert_eq!(dec.rounds(), 2);
    assert_eq!(dec.detector_slices(), 3);

    for (q, label) in [(0usize, 'X'), (1, 'Z'), (4, 'Y'), (8, 'Z')] {
        let err = label_error(&code, q, label);
        let mut slices = empty_slices(3, m);
        slices[0] = syndrome_of(&code, &err);
        let out = dec.decode_detectors(&slices).unwrap();
        assert!(
            dec.residuals_match(&out, &slices),
            "{label} on q{q} must reproduce the detectors"
        );
        let residual = out.correction.mul(&err).unwrap();
        assert!(
            code.in_stabilizer_group(&residual),
            "{label} on q{q} not corrected: {}",
            out.correction
        );
        match label {
            'X' => assert!(out.z.data.is_identity()),
            'Z' => assert!(out.x.data.is_identity()),
            'Y' => {
                assert!(!out.x.data.is_identity());
                assert!(!out.z.data.is_identity());
            }
            _ => unreachable!(),
        }
        assert_eq!(out.weight(), out.x.weight + out.z.weight);
    }
}

#[test]
fn shor_measurement_flips_in_both_sectors_need_no_data_correction() {
    let code = shor();
    let m = code.stabilizers().len();
    let dec = CssSpacetimeDecoder::new(&code, 2).unwrap();
    // Find one pure-Z and one pure-X check index.
    let n = code.n();
    let z_idx = (0..m)
        .find(|&i| (0..n).all(|q| !code.stabilizers()[i].x(q)))
        .unwrap();
    let x_idx = (0..m)
        .find(|&i| (0..n).all(|q| !code.stabilizers()[i].z(q)))
        .unwrap();
    let mut slices = empty_slices(3, m);
    for sidx in [z_idx, x_idx] {
        slices[0][sidx] = true;
        slices[1][sidx] = true;
    }
    let out = dec.decode_detectors(&slices).unwrap();
    assert!(out.x.data.is_identity());
    assert!(out.z.data.is_identity());
    assert!(out.correction.is_identity());
    assert_eq!(out.detectors(), 4);
    assert!(dec.residuals_match(&out, &slices));
}

#[test]
fn css_decoder_rejects_single_sector_and_hyperedge_codes() {
    let repetition = StabilizerCode::repetition(3).unwrap();
    assert!(
        CssSpacetimeDecoder::new(&repetition, 2).is_err(),
        "repetition code has no X-type checks for Z errors"
    );
    let steane = StabilizerCode::steane().unwrap();
    assert!(
        CssSpacetimeDecoder::new(&steane, 2).is_err(),
        "Steane is a hyperedge code for matching"
    );
    let code = shor();
    let dec = CssSpacetimeDecoder::new(&code, 2).unwrap();
    let m = code.stabilizers().len();
    assert!(dec.decode_detectors(&empty_slices(2, m)).is_err());
    assert!(
        CssSpacetimeDecoder::with_costs(&code, 2, &[1; 9], 0).is_err(),
        "zero measurement cost is rejected"
    );
}

#[test]
fn shor_css_spacetime_suppresses_depolarizing_failures() {
    // Circuit-level-inspired detector noise: depolarizing data errors on each
    // slice (X, Y or Z with probability p) plus measurement flips on every
    // check between adjacent slices. Both sectors must be decoded.
    let code = shor();
    let n = code.n();
    let m = code.stabilizers().len();
    let rounds = 2usize;
    let dec = CssSpacetimeDecoder::new(&code, rounds).unwrap();
    let p_data = 0.02f64;
    let p_meas = 0.02f64;
    let trials = 1000usize;
    let mut rng = ChaCha8Rng::seed_from_u64(77);

    let mut uncorrected_failures = 0usize;
    let mut corrected_failures = 0usize;

    for _ in 0..trials {
        let mut slices = empty_slices(rounds + 1, m);
        let mut actual = PauliString::identity(n);
        for slice in slices.iter_mut() {
            let mut err = PauliString::identity(n);
            let mut any = false;
            for q in 0..n {
                if rng.random::<f64>() < p_data {
                    let label = match rng.random_range(0..3) {
                        0 => 'X',
                        1 => 'Y',
                        _ => 'Z',
                    };
                    err.set_label(q, label).unwrap();
                    any = true;
                }
            }
            if any {
                *slice = syndrome_of(&code, &err);
                actual = actual.mul(&err).unwrap();
            }
        }
        for r in 0..rounds {
            for j in 0..m {
                if rng.random::<f64>() < p_meas {
                    slices[r][j] ^= true;
                    slices[r + 1][j] ^= true;
                }
            }
        }

        if logical_failure(&code, &actual) {
            uncorrected_failures += 1;
        }
        let out = dec.decode_detectors(&slices).unwrap();
        assert!(dec.residuals_match(&out, &slices));
        let residual = actual.mul(&out.correction).unwrap();
        if logical_failure(&code, &residual) {
            corrected_failures += 1;
        }
    }

    println!(
        "shor[[9,1,3]] trials={trials} uncorrected={uncorrected_failures} css_spacetime={corrected_failures}"
    );
    assert!(
        uncorrected_failures > 50,
        "noise level should cause failures"
    );
    assert!(
        corrected_failures * 3 < uncorrected_failures,
        "combined X/Z spacetime decoding should suppress logical failures: {corrected_failures} vs {uncorrected_failures}"
    );
}

fn toric(l: usize) -> StabilizerCode {
    let mut cycle = Vec::with_capacity(l);
    for i in 0..l {
        cycle.push(vec![i, (i + 1) % l]);
    }
    StabilizerCode::hypergraph_product(format!("toric-{l}"), &cycle, l, &cycle, l).unwrap()
}

#[test]
fn toric_depolarizing_distance_scaling() {
    // Code-capacity depolarizing data noise on odd-distance toric codes of
    // side L = 3, 5, 7 (distance L, 2 logical qubits). Even distances are
    // skipped because their smallest logical operators have even weight, so
    // two-error failure paths do not order monotonically between L=3 and L=4.
    // Both X and Z sectors are decoded; a shot fails if the residual
    // anticommutes with any logical operator.
    let p = 0.03f64;
    let trials = 1000usize;
    let mut failures = Vec::new();
    for l in [3usize, 5, 7] {
        let code = toric(l);
        assert_eq!(code.k(), 2, "toric code has two logical qubits");
        let n = code.n();
        let m = code.stabilizers().len();
        let dec = CssSpacetimeDecoder::new(&code, 1).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(500 + l as u64);
        let mut failed = 0usize;
        let mut skipped = 0usize;
        for _ in 0..trials {
            let mut err = PauliString::identity(n);
            let mut any = false;
            for q in 0..n {
                if rng.random::<f64>() < p {
                    let label = match rng.random_range(0..3) {
                        0 => 'X',
                        1 => 'Y',
                        _ => 'Z',
                    };
                    err.set_label(q, label).unwrap();
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let syndrome = syndrome_of(&code, &err);
            // With rounds = 1 the final slice is clean and the error is in
            // slice 0.
            let slices = vec![syndrome, vec![false; m]];
            let out = match dec.decode_detectors(&slices) {
                Ok(out) => out,
                Err(e) if e.to_string().contains("at most 16 defects") => {
                    skipped += 1;
                    continue;
                }
                Err(e) => panic!("unexpected decode error: {e}"),
            };
            let residual = err.mul(&out.correction).unwrap();
            if logical_failure(&code, &residual) {
                failed += 1;
            }
        }
        println!("toric L={l} n={n} trials={trials} skipped={skipped} failures={failed}");
        failures.push(failed);
    }
    assert!(failures[0] > 0, "L=3 should fail sometimes");
    assert!(
        failures[1] < failures[0],
        "L=5 should fail less than L=3: {failures:?}"
    );
    assert!(
        failures[2] < failures[1],
        "L=7 should fail less than L=5: {failures:?}"
    );
}
