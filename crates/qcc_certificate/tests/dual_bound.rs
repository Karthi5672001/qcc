//! Level-1 dual-bound certificates: validity against brute force, tight and
//! loose cases, single-qubit optimality, weighted costs.

use qcc_certificate::{
    DualCertifiedDecoder, LEVEL_DUAL, STATUS_BOUNDED, STATUS_OPTIMAL, flags, from_q16_16,
};
use qcc_decode::{ErrorType, GreedyMatchingDecoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};

fn toric() -> StabilizerCode {
    let cycle3 = vec![vec![0usize, 1], vec![1, 2], vec![2, 0]];
    StabilizerCode::hypergraph_product("toric", &cycle3, 3, &cycle3, 3).unwrap()
}

fn syndrome_bits(mask: u32, m: usize) -> Vec<bool> {
    (0..m).map(|i| (mask >> i) & 1 == 1).collect()
}

fn x_error(code: &StabilizerCode, q: usize) -> PauliString {
    let mut e = PauliString::identity(code.n());
    e.set_label(q, 'X').unwrap();
    e
}

fn brute_force_min_x_weight(code: &StabilizerCode, syndrome: &[bool]) -> usize {
    let n = code.n();
    let mut best = usize::MAX;
    for mask in 0..(1usize << n) {
        let weight = mask.count_ones() as usize;
        if weight >= best {
            continue;
        }
        let mut err = PauliString::identity(n);
        for q in 0..n {
            if (mask >> q) & 1 == 1 {
                err.set_label(q, 'X').unwrap();
            }
        }
        if syndrome_of(code, &err) == syndrome {
            best = weight;
        }
    }
    best
}

fn repetition_decoder(
    code: &StabilizerCode,
    costs: Vec<u32>,
) -> DualCertifiedDecoder<GreedyMatchingDecoder> {
    DualCertifiedDecoder::new(
        code,
        ErrorType::X,
        costs,
        GreedyMatchingDecoder::new(code).unwrap(),
        1,
    )
    .unwrap()
}

#[test]
fn dual_certificates_are_valid_for_every_repetition5_syndrome() {
    let code = StabilizerCode::repetition(5).unwrap();
    let m = code.stabilizers().len();
    let dec = repetition_decoder(&code, vec![1; code.n()]);
    let mut optimal = 0usize;
    let mut bounded = 0usize;

    for mask in 0..(1u32 << m) {
        let syn = syndrome_bits(mask, m);
        let min_weight = brute_force_min_x_weight(&code, &syn);
        let (corr, cert) = dec.decode_certified(&syn, 250).unwrap();
        cert.validate(250).unwrap();
        cert.check_integrity(&syn, &corr).unwrap();

        assert_eq!(cert.level, LEVEL_DUAL);
        assert!(cert.flags & flags::DUAL_FEASIBLE != 0);
        assert!(cert.flags & flags::RESIDUAL_OK != 0);
        let dual = from_q16_16(cert.dual_bound);
        let primal = from_q16_16(cert.primal_cost);
        assert!(
            dual <= min_weight as f64 + 1e-9,
            "dual bound {dual} exceeds true minimum {min_weight} for syndrome {syn:?}"
        );
        assert!((primal - corr.weight() as f64).abs() < 1e-9);
        assert!(primal >= min_weight as f64 - 1e-9);
        assert_eq!(
            cert.status,
            if cert.gap() == 0 {
                STATUS_OPTIMAL
            } else {
                STATUS_BOUNDED
            }
        );
        if cert.status == STATUS_OPTIMAL {
            assert!(
                (primal - min_weight as f64).abs() < 1e-9,
                "OPTIMAL must mean minimum weight"
            );
            optimal += 1;
        } else {
            bounded += 1;
        }
    }
    assert_eq!(optimal + bounded, 1 << m);
    assert!(optimal > 0, "some syndromes are certified optimal");
    assert!(
        bounded > 0,
        "the nearest-defect bound is loose on some repetition(5) syndromes"
    );
}

#[test]
fn loose_bound_reports_bounded_with_gap() {
    let code = StabilizerCode::repetition(5).unwrap();
    let dec = repetition_decoder(&code, vec![1; code.n()]);
    // Defects on checks 1, 2, 3: minimum weight 2, greedy correction weight 2,
    // dual bound 1.5 (each defect contributes min(0.5, boundary distance)).
    let syn = vec![false, true, true, true];
    assert_eq!(brute_force_min_x_weight(&code, &syn), 2);
    let (corr, cert) = dec.decode_certified(&syn, 250).unwrap();
    assert_eq!(corr.weight(), 2);
    assert_eq!(cert.status, STATUS_BOUNDED);
    assert_eq!(from_q16_16(cert.primal_cost), 2.0);
    assert_eq!(from_q16_16(cert.dual_bound), 1.5);
    assert_eq!(cert.gap(), 32_768, "half a weight unit in Q16.16");
}

#[test]
fn single_qubit_errors_are_certified_optimal() {
    for code in [StabilizerCode::repetition(5).unwrap(), toric()] {
        let n = code.n();
        let dec = DualCertifiedDecoder::new(
            &code,
            ErrorType::X,
            vec![1; n],
            GreedyMatchingDecoder::new(&code).unwrap(),
            1,
        )
        .unwrap();
        for q in 0..n {
            let syn = syndrome_of(&code, &x_error(&code, q));
            let (_, cert) = dec.decode_certified(&syn, 250).unwrap();
            assert_eq!(cert.status, STATUS_OPTIMAL, "single X on qubit {q}");
            assert_eq!(cert.dual_bound, cert.primal_cost);
            assert_eq!(from_q16_16(cert.primal_cost), 1.0);
            assert_eq!(cert.gap(), 0);
        }
    }
}

#[test]
fn zero_syndrome_is_certified_optimal_at_zero_cost() {
    let code = StabilizerCode::repetition(3).unwrap();
    let dec = repetition_decoder(&code, vec![1; code.n()]);
    let syn = vec![false, false];
    let (corr, cert) = dec.decode_certified(&syn, 250).unwrap();
    assert!(corr.is_identity());
    assert_eq!(cert.status, STATUS_OPTIMAL);
    assert_eq!(cert.primal_cost, 0);
    assert_eq!(cert.dual_bound, 0);
}

#[test]
fn weighted_costs_flow_into_primal_and_dual() {
    let code = StabilizerCode::repetition(5).unwrap();
    // Qubit 0 is expensive; the single defect at check 0 must use it.
    let costs = vec![5, 1, 1, 1, 5];
    let dec = repetition_decoder(&code, costs.clone());
    let syn = syndrome_of(&code, &x_error(&code, 0));
    let (corr, cert) = dec.decode_certified(&syn, 250).unwrap();
    assert_eq!(corr.weight(), 1);
    assert_eq!(from_q16_16(cert.primal_cost), 5.0);
    assert_eq!(from_q16_16(cert.dual_bound), 5.0);
    assert_eq!(cert.status, STATUS_OPTIMAL);

    // A defect pair across the chain: X on qubit 2 costs 1 and is optimal.
    let syn = syndrome_of(&code, &x_error(&code, 2));
    let (_, cert) = dec.decode_certified(&syn, 250).unwrap();
    assert_eq!(from_q16_16(cert.primal_cost), 1.0);
    assert_eq!(from_q16_16(cert.dual_bound), 1.0);
    assert_eq!(cert.status, STATUS_OPTIMAL);

    // The model id changes with the costs.
    let other = repetition_decoder(&code, vec![1; code.n()]);
    let (_, cert_other) = other
        .decode_certified(&syndrome_of(&code, &x_error(&code, 0)), 250)
        .unwrap();
    assert_ne!(cert.model_id, cert_other.model_id);
}

#[test]
fn invalid_costs_are_rejected_and_deadline_is_validated() {
    let code = StabilizerCode::repetition(3).unwrap();
    let bad = DualCertifiedDecoder::new(
        &code,
        ErrorType::X,
        vec![1, 0, 1],
        GreedyMatchingDecoder::new(&code).unwrap(),
        1,
    );
    assert!(bad.is_err());
    let bad_len = DualCertifiedDecoder::new(
        &code,
        ErrorType::X,
        vec![1, 1],
        GreedyMatchingDecoder::new(&code).unwrap(),
        1,
    );
    assert!(bad_len.is_err());

    let dec = repetition_decoder(&code, vec![1; code.n()]);
    let syn = vec![true, false];
    // A deadline that the record's latency (0) respects validates; a zero
    // deadline is fine because latency starts at 0.
    let (_, cert) = dec.decode_certified(&syn, 0).unwrap();
    cert.validate(0).unwrap();
}
