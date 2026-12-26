//! Certificate simulation harness.
//!
//! Two simulations of the certificate itself:
//!
//! * **Statistical coverage** ([`coverage_experiment`]): the exact logical
//!   class distribution of a syndrome is known for small codes. Draw `samples`
//!   errors from it, form Hoeffding intervals per class at confidence
//!   `1 - alpha`, and check whether the true class probabilities are covered.
//!   This is the level-3 reliability claim measured against ground truth.
//! * **Record fault sweep** ([`record_fault_sweep`]): flip one bit in each
//!   byte of the serialized 48-byte record and classify the mutation as
//!   *detected* (an invariant or an integrity checksum rejects it) or
//!   *silent* (the record still validates). Deterministic and seeded.

use crate::certificate::{
    CERT_SIZE, Certificate, CertificateError, LEVEL_RELIABILITY, STATUS_AMBIGUOUS, STATUS_BOUNDED,
    STATUS_UNVERIFIED, correction_crc, flags, q0_16, q16_16, syndrome_crc,
};
use qcc_decode::syndrome_of;
use qcc_qec::{PauliString, StabilizerCode};

/// Per-class confidence intervals from a sampled estimate.
#[derive(Clone, Debug)]
pub struct IntervalCertificate {
    /// `(lower, upper)` probability interval per logical class.
    pub intervals: Vec<(f64, f64)>,
    /// Confidence level used (`1 - alpha`).
    pub confidence: f64,
    /// Effective sample size (number of draws).
    pub ess: u32,
}

impl IntervalCertificate {
    /// Whether `class`'s interval contains probability `p`.
    pub fn covers(&self, class: usize, p: f64) -> bool {
        self.intervals
            .get(class)
            .is_some_and(|(lo, hi)| *lo <= p && p <= *hi)
    }

    /// Index of the class with the highest lower bound (first on ties).
    pub fn best_class(&self) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (class, &(lo, _)) in self.intervals.iter().enumerate() {
            if best.is_none_or(|(_, b)| lo > b) {
                best = Some((class, lo));
            }
        }
        best.map(|(class, _)| class)
    }

    /// Conservative lower bound on `ln(P_best / P_second)` implied by the
    /// intervals: the best class (highest lower bound) must have its lower
    /// bound above every other class's upper bound. Returns `None` when the
    /// intervals do not separate a best class.
    pub fn margin_lower_bound(&self) -> Option<f64> {
        let best = self.best_class()?;
        let (lo_best, _) = *self.intervals.get(best)?;
        if lo_best <= 0.0 {
            return None;
        }
        let hi_other = self
            .intervals
            .iter()
            .enumerate()
            .filter(|(class, _)| *class != best)
            .map(|(_, &(_, hi))| hi)
            .fold(0.0f64, f64::max);
        if lo_best > hi_other {
            Some((lo_best.ln() - hi_other.max(1e-300).ln()).min(1e5))
        } else {
            None
        }
    }

    /// Store the intervals in a level-3 certificate record.
    pub fn to_certificate(&self, model_id: u32) -> Certificate {
        let mut cert = Certificate::new();
        cert.level = crate::certificate::LEVEL_RELIABILITY;
        cert.status = crate::certificate::STATUS_BOUNDED;
        cert.flags = flags::DUAL_FEASIBLE;
        cert.confidence = crate::certificate::q0_16(self.confidence);
        cert.ess = self.ess.min(u16::MAX as u32) as u16;
        cert.model_id = model_id;
        // Report the narrowest interval as the class margin (in nats).
        let best = self
            .intervals
            .iter()
            .map(|(lo, hi)| hi - lo)
            .fold(f64::INFINITY, f64::min);
        cert.class_margin = q16_16(best.min(1e5));
        cert
    }
}

/// Hoeffding interval for each class probability from `samples` multinomial
/// draws of `weights` (which must sum to one).
pub fn sampled_interval_certificate(
    weights: &[f64],
    samples: usize,
    alpha: f64,
    rng: &mut impl rand::Rng,
) -> IntervalCertificate {
    assert!(samples > 0, "need at least one sample");
    assert!((0.0..1.0).contains(&alpha), "alpha must be in (0, 1)");
    let mut counts = vec![0u32; weights.len()];
    let cumulative: Vec<f64> = weights
        .iter()
        .scan(0.0, |acc, w| {
            *acc += w;
            Some(*acc)
        })
        .collect();
    for _ in 0..samples {
        let u: f64 = rng.random::<f64>();
        let class = cumulative
            .iter()
            .position(|&c| u <= c)
            .unwrap_or(weights.len() - 1);
        counts[class] += 1;
    }
    // Hoeffding: |p_hat - p| <= sqrt(ln(2/alpha) / (2m)) w.h.p.
    let radius = (2.0f64.ln().max((2.0 / alpha).ln()) / (2.0 * samples as f64)).sqrt();
    let intervals = counts
        .iter()
        .map(|&count| {
            let p = count as f64 / samples as f64;
            ((p - radius).max(0.0), (p + radius).min(1.0))
        })
        .collect();
    IntervalCertificate {
        intervals,
        confidence: 1.0 - alpha,
        ess: samples.min(u32::MAX as usize) as u32,
    }
}

/// Result of a coverage experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct CoverageReport {
    /// Number of independent trials.
    pub trials: usize,
    /// Trials where every class probability was covered.
    pub covered: usize,
    /// Mean number of uncovered classes per trial.
    pub uncovered_per_trial: f64,
    /// Mean total interval width.
    pub mean_width: f64,
    /// Requested confidence `1 - alpha`.
    pub confidence: f64,
}

/// Repeatedly sample an interval certificate from the exact distribution and
/// check whether the true class probabilities are covered.
///
/// `weights` is the exact (normalized) class distribution of a syndrome and
/// `trials` independent certificates are simulated with `samples` draws each.
pub fn coverage_experiment(
    weights: &[f64],
    samples: usize,
    alpha: f64,
    trials: usize,
    rng: &mut impl rand::Rng,
) -> CoverageReport {
    let mut covered = 0usize;
    let mut uncovered = 0usize;
    let mut width = 0.0;
    for _ in 0..trials {
        let cert = sampled_interval_certificate(weights, samples, alpha, rng);
        let missing = weights
            .iter()
            .enumerate()
            .filter(|&(class, &p)| !cert.covers(class, p))
            .count();
        uncovered += missing;
        if missing == 0 {
            covered += 1;
        }
        width += cert.intervals.iter().map(|(lo, hi)| hi - lo).sum::<f64>();
    }
    CoverageReport {
        trials,
        covered,
        uncovered_per_trial: uncovered as f64 / trials as f64,
        mean_width: width / trials as f64,
        confidence: 1.0 - alpha,
    }
}

/// Classification of one mutated record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordFaultClass {
    /// An invariant or an integrity checksum rejected the record.
    Detected,
    /// The mutated record still validates: the fault is silent.
    Silent,
}

/// Result of [`record_fault_sweep`].
#[derive(Clone, Debug)]
pub struct FaultSweep {
    /// `(byte offset, bit, class)` for every mutation.
    pub outcomes: Vec<(usize, u8, RecordFaultClass)>,
    /// Number of detected mutations.
    pub detected: usize,
    /// Number of silent mutations.
    pub silent: usize,
}

impl FaultSweep {
    /// Byte offsets whose mutation was silent.
    pub fn silent_offsets(&self) -> Vec<usize> {
        self.outcomes
            .iter()
            .filter(|(_, _, c)| *c == RecordFaultClass::Silent)
            .map(|(off, _, _)| *off)
            .collect()
    }
}

/// Flip bit 0 of every byte of the serialized certificate and classify the
/// result after deserialization by running invariants and integrity checks.
pub fn record_fault_sweep(
    cert: &Certificate,
    syndrome: &[bool],
    correction: &PauliString,
    deadline_cycles: u16,
) -> FaultSweep {
    let original = cert.to_le_bytes();
    let mut outcomes = Vec::with_capacity(CERT_SIZE);
    let mut detected = 0;
    let mut silent = 0;
    for offset in 0..CERT_SIZE {
        let mut bytes = original;
        bytes[offset] ^= 1;
        let mutated = Certificate::from_le_bytes(&bytes);
        let verdict = if mutated.validate(deadline_cycles).is_err()
            || mutated.check_integrity(syndrome, correction).is_err()
            || mutated.syndrome_crc != syndrome_crc(syndrome)
            || mutated.correction_crc != correction_crc(correction)
        {
            detected += 1;
            RecordFaultClass::Detected
        } else {
            silent += 1;
            RecordFaultClass::Silent
        };
        outcomes.push((offset, 0, verdict));
    }
    FaultSweep {
        outcomes,
        detected,
        silent,
    }
}

/// Convenience: class probabilities normalized from exact weights.
pub fn normalized(weights: &[f64]) -> Vec<f64> {
    let total: f64 = weights.iter().sum();
    assert!(total > 0.0, "weights have zero total");
    weights.iter().map(|w| w / total).collect()
}

/// Build a validated certificate for tests and harness use.
pub fn sample_certificate(
    syndrome: &[bool],
    correction: &PauliString,
    model_id: u32,
) -> Certificate {
    let mut cert = Certificate::new();
    cert.level = crate::certificate::LEVEL_CLASS;
    cert.status = crate::certificate::STATUS_OK;
    cert.flags = flags::RESIDUAL_OK;
    cert.primal_cost = q16_16(1.0);
    cert.dual_bound = q16_16(0.5);
    cert.model_id = model_id;
    cert.syndrome_crc = syndrome_crc(syndrome);
    cert.correction_crc = correction_crc(correction);
    cert
}

/// Validate a certificate and return the error, if any.
pub fn check(cert: &Certificate, deadline: u16) -> Result<(), CertificateError> {
    cert.validate(deadline)
}

/// Build a validated level-3 (statistical reliability) record from per-class
/// confidence intervals and a concrete decision.
///
/// The record is bound to `syndrome` and `correction` by CRC and residual
/// check. It stores the interval confidence (Q0.16), the sample count as
/// `ess`, and — when the intervals separate a best class — a conservative
/// lower bound on `ln(P_best / P_second)` in `class_margin`. Status is
/// `BOUNDED` when `chosen_class` is the separated best class, `AMBIGUOUS`
/// with `CLASS_AMBIGUOUS` when it is another class or the intervals overlap,
/// and `UNVERIFIED` when the correction does not reproduce the syndrome.
#[allow(clippy::too_many_arguments)]
pub fn interval_certificate_record(
    code: &StabilizerCode,
    intervals: &IntervalCertificate,
    chosen_class: usize,
    syndrome: &[bool],
    correction: &PauliString,
    model_id: u32,
    deadline_cycles: u16,
) -> Result<Certificate, CertificateError> {
    let residual_ok = syndrome_of(code, correction) == syndrome;
    let margin = intervals.margin_lower_bound();
    let best = intervals.best_class();

    let mut cert = Certificate::new();
    cert.level = LEVEL_RELIABILITY;
    cert.confidence = q0_16(intervals.confidence);
    cert.ess = intervals.ess.min(u32::from(u16::MAX)) as u16;
    cert.model_id = model_id;
    cert.primal_cost = 0;
    cert.dual_bound = 0;
    if residual_ok {
        cert.flags |= flags::RESIDUAL_OK;
    }
    cert.class_margin = q16_16(margin.unwrap_or(0.0));
    cert.status = if !residual_ok {
        STATUS_UNVERIFIED
    } else {
        match (margin, best) {
            (Some(_), Some(b)) if b == chosen_class => STATUS_BOUNDED,
            (Some(_), Some(_)) => {
                cert.flags |= flags::CLASS_AMBIGUOUS;
                STATUS_AMBIGUOUS
            }
            _ => {
                cert.flags |= flags::CLASS_AMBIGUOUS;
                STATUS_AMBIGUOUS
            }
        }
    };
    cert.syndrome_crc = syndrome_crc(syndrome);
    cert.correction_crc = correction_crc(correction);
    cert.validate(deadline_cycles)?;
    cert.check_integrity(syndrome, correction)?;
    Ok(cert)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;

    #[test]
    fn coverage_meets_confidence_and_width_shrinks() {
        let weights = normalized(&[0.7, 0.2, 0.1]);
        let alpha = 0.05;
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let small = coverage_experiment(&weights, 64, alpha, 200, &mut rng);
        let large = coverage_experiment(&weights, 4096, alpha, 200, &mut rng);
        assert_eq!(small.trials, 200);
        // Hoeffding intervals at 95% cover the truth in the vast majority of
        // trials.
        assert!(
            small.covered as f64 / 200.0 >= 0.85,
            "coverage too low: {small:?}"
        );
        assert!(large.mean_width < small.mean_width);
        assert!(large.uncovered_per_trial <= small.uncovered_per_trial + 1e-12);
        // Determinism for a fixed seed.
        let mut a = ChaCha8Rng::seed_from_u64(7);
        let mut b = ChaCha8Rng::seed_from_u64(7);
        assert_eq!(
            coverage_experiment(&weights, 128, alpha, 20, &mut a),
            coverage_experiment(&weights, 128, alpha, 20, &mut b)
        );
    }

    #[test]
    fn interval_certificate_maps_to_a_level_3_record() {
        let weights = normalized(&[0.5, 0.5]);
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let cert = sampled_interval_certificate(&weights, 100, 0.05, &mut rng);
        assert!(cert.covers(0, 0.5));
        assert!(cert.covers(1, 0.5));
        assert!(!cert.covers(0, 0.99));
        let record = cert.to_certificate(123);
        record.validate(100).unwrap();
        assert_eq!(record.confidence, crate::certificate::q0_16(0.95));
        assert_eq!(record.ess, 100);
        assert_eq!(record.model_id, 123);
        assert_eq!(record.status, crate::certificate::STATUS_BOUNDED);
    }

    #[test]
    fn fault_sweep_detects_crc_fields_and_classifies_silent_ones() {
        let syndrome = [true, false, true, false, false, true];
        let correction = PauliString::parse("XIIZIII").unwrap();
        let cert = sample_certificate(&syndrome, &correction, 0xABCD);
        cert.validate(100).unwrap();
        let sweep = record_fault_sweep(&cert, &syndrome, &correction, 100);
        assert_eq!(sweep.outcomes.len(), CERT_SIZE);
        assert_eq!(sweep.detected + sweep.silent, CERT_SIZE);
        // CRC-bearing bytes are always detected.
        for offset in [36usize, 37, 38, 39, 40, 41, 42, 43] {
            assert!(
                !sweep.silent_offsets().contains(&offset),
                "CRC byte {offset} mutation should be detected"
            );
        }
        // The version byte is always detected by the version invariant.
        assert!(!sweep.silent_offsets().contains(&0));
        // A cleared RESIDUAL_OK flag on a non-optimal record is not caught by
        // the current invariants: that is a silent fault and is reported.
        assert!(sweep.silent_offsets().contains(&4));
        // Some metadata bytes are not protected and can be silent: that is
        // reported, not hidden.
        assert!(sweep.silent > 0);
        // Determinism.
        let again = record_fault_sweep(&cert, &syndrome, &correction, 100);
        assert_eq!(sweep.outcomes, again.outcomes);
    }
}
