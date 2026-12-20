//! Exact class probabilities and certificate generation for small codes.
//!
//! For an i.i.d. Pauli error channel and a code with at most
//! [`MAX_EXACT_QUBITS`] qubits, all `4^n` Pauli errors can be enumerated. That
//! gives the exact class log-partition values `Z_ℓ(d)` for a syndrome `d`,
//! hence the exact maximum-likelihood class, the margin between the best and
//! second-best classes, and a certificate whose bounds are exact rather than
//! heuristic.
//!
//! [`CertifiedDecoder`] wraps any [`Decoder`] and returns `(correction,
//! certificate)`. The certificate never changes the correction: it only
//! records whether the correction's logical class is the exact ML class, how
//! large the margin is, and integrity checksums.

use crate::certificate::{
    Certificate, CertificateError, LEVEL_CLASS, STATUS_AMBIGUOUS, STATUS_OPTIMAL, correction_crc,
    flags, q16_16, syndrome_crc,
};
use qcc_decode::{Decoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};

/// Largest code size for which exact enumeration is performed (`4^n`).
pub const MAX_EXACT_QUBITS: usize = 9;

/// I.i.d. single-qubit Pauli channel: each qubit independently suffers `X`,
/// `Y`, `Z` with the given probabilities (identity with the remainder).
#[derive(Clone, Debug, PartialEq)]
pub struct PauliChannel {
    /// Probability of an X error per qubit.
    pub p_x: f64,
    /// Probability of a Y error per qubit.
    pub p_y: f64,
    /// Probability of a Z error per qubit.
    pub p_z: f64,
}

impl PauliChannel {
    /// The noiseless channel.
    pub fn identity() -> Self {
        Self {
            p_x: 0.0,
            p_y: 0.0,
            p_z: 0.0,
        }
    }

    /// Depolarizing channel with total error probability `p`.
    pub fn depolarizing(p: f64) -> Self {
        Self {
            p_x: p / 3.0,
            p_y: p / 3.0,
            p_z: p / 3.0,
        }
    }

    /// Validate that probabilities are finite, non-negative, and sum to at
    /// most one.
    pub fn validate(&self) -> Result<(), CertificateError> {
        let values = [self.p_x, self.p_y, self.p_z];
        if values.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err(CertificateError::InvalidField("channel probability"));
        }
        if values.iter().sum::<f64>() > 1.0 + 1e-12 {
            return Err(CertificateError::InvalidField("channel probability sum"));
        }
        Ok(())
    }

    fn weight(&self, label: char) -> f64 {
        match label {
            'X' => self.p_x,
            'Y' => self.p_y,
            'Z' => self.p_z,
            _ => 1.0 - self.p_x - self.p_y - self.p_z,
        }
    }

    /// Stable identifier of the model (CRC of the three bit patterns).
    pub fn model_id(&self) -> u32 {
        let mut bytes = Vec::with_capacity(24);
        for p in [self.p_x, self.p_y, self.p_z] {
            bytes.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        crate::certificate::crc32(&bytes)
    }
}

/// Exact class distribution for one syndrome.
#[derive(Clone, Debug)]
pub struct ExactSummary {
    /// Probability mass per logical class (class bits: `2j` = X-class of
    /// logical `j`, `2j+1` = Z-class).
    pub class_weights: Vec<f64>,
    /// Class with maximum probability.
    pub best_class: u32,
    /// Second-best class, if any other class has positive probability.
    pub second_class: Option<u32>,
    /// `ln(P(best) / P(second))`; infinite when only one class is possible.
    pub margin: f64,
    /// Total probability of the syndrome.
    pub total: f64,
}

impl ExactSummary {
    /// Probability of a logical class conditioned on the syndrome.
    pub fn probability(&self, class: u32) -> f64 {
        self.class_weights
            .get(class as usize)
            .copied()
            .unwrap_or(0.0)
            / self.total
    }
}

/// Logical class of a Pauli error: bit `2j` is set iff it anticommutes with
/// logical Z of qubit `j`; bit `2j+1` iff it anticommutes with logical X.
pub fn logical_class(code: &StabilizerCode, error: &PauliString) -> u32 {
    let mut class = 0u32;
    for (j, z) in code.logical_z().iter().enumerate() {
        if !error.commutes_with(z) {
            class |= 1 << (2 * j);
        }
    }
    for (j, x) in code.logical_x().iter().enumerate() {
        if !error.commutes_with(x) {
            class |= 1 << (2 * j + 1);
        }
    }
    class
}

/// Enumerate all Pauli errors and accumulate exact class probabilities for
/// `syndrome` under `channel`.
pub fn exact_class_weights(
    code: &StabilizerCode,
    syndrome: &[bool],
    channel: &PauliChannel,
) -> Result<ExactSummary, CertificateError> {
    channel.validate()?;
    let n = code.n();
    if n > MAX_EXACT_QUBITS {
        return Err(CertificateError::TooManyQubits {
            n,
            limit: MAX_EXACT_QUBITS,
        });
    }
    let num_classes = 1usize << (2 * code.k());
    let mut class_weights = vec![0.0f64; num_classes];
    let mut total = 0.0f64;
    let total_errors = 4usize.pow(n as u32);
    for index in 0..total_errors {
        let mut rest = index;
        let mut error = PauliString::identity(n);
        let mut probability = 1.0f64;
        for q in 0..n {
            let label = match rest % 4 {
                0 => 'I',
                1 => 'X',
                2 => 'Z',
                _ => 'Y',
            };
            rest /= 4;
            if label != 'I' {
                error
                    .set_label(q, label)
                    .map_err(|_| CertificateError::InvalidField("error label"))?;
            }
            probability *= channel.weight(label);
        }
        if probability == 0.0 {
            continue;
        }
        if syndrome_of(code, &error).as_slice() != syndrome {
            continue;
        }
        let class = logical_class(code, &error);
        class_weights[class as usize] += probability;
        total += probability;
    }
    if total <= 0.0 {
        return Err(CertificateError::InvalidField(
            "syndrome has zero probability",
        ));
    }
    let mut best_class = 0u32;
    let mut best = -1.0f64;
    for (class, &w) in class_weights.iter().enumerate() {
        if w > best {
            best = w;
            best_class = class as u32;
        }
    }
    let mut second: Option<(u32, f64)> = None;
    for (class, &w) in class_weights.iter().enumerate() {
        if class as u32 == best_class || w <= 0.0 {
            continue;
        }
        if second.is_none_or(|(_, s)| w > s) {
            second = Some((class as u32, w));
        }
    }
    let (second_class, margin) = match second {
        Some((c, w)) => (Some(c), (best / w).ln()),
        None => (None, f64::INFINITY),
    };
    Ok(ExactSummary {
        class_weights,
        best_class,
        second_class,
        margin,
        total,
    })
}

/// A decoder plus enough code/model context to attach an exact certificate to
/// every correction.
#[derive(Clone, Debug)]
pub struct CertifiedDecoder<D> {
    code: StabilizerCode,
    channel: PauliChannel,
    inner: D,
    decoder_id: u8,
}

impl<D: Decoder> CertifiedDecoder<D> {
    /// Wrap `inner` for `code` under `channel`.
    pub fn new(code: StabilizerCode, channel: PauliChannel, inner: D, decoder_id: u8) -> Self {
        Self {
            code,
            channel,
            inner,
            decoder_id,
        }
    }

    /// The wrapped decoder.
    pub fn inner(&self) -> &D {
        &self.inner
    }

    /// Decode `syndrome` and return the correction with its exact certificate.
    ///
    /// The correction is exactly what the inner decoder returns; the
    /// certificate records whether its class is the exact ML class.
    pub fn decode_certified(
        &self,
        syndrome: &[bool],
        deadline_cycles: u16,
    ) -> Result<(PauliString, Certificate), CertificateError> {
        let summary = exact_class_weights(&self.code, syndrome, &self.channel)?;
        let correction = self
            .inner
            .decode(syndrome)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
        let class = logical_class(&self.code, &correction);
        let p_correction = summary.probability(class);
        let p_best = summary.probability(summary.best_class);
        let residual_ok = syndrome_of(&self.code, &correction) == syndrome;

        let mut cert = Certificate::new();
        cert.level = LEVEL_CLASS;
        cert.status = if class == summary.best_class {
            STATUS_OPTIMAL
        } else {
            STATUS_AMBIGUOUS
        };
        cert.decoder_id = self.decoder_id;
        if residual_ok {
            cert.flags |= flags::RESIDUAL_OK;
        }
        if class != summary.best_class {
            cert.flags |= flags::CLASS_AMBIGUOUS;
        }
        cert.primal_cost = q16_16(-p_correction.max(1e-300).ln());
        cert.dual_bound = q16_16(-p_best.max(1e-300).ln());
        cert.class_margin = q16_16(summary.margin.min(1e5));
        cert.model_id = self.channel.model_id();
        cert.syndrome_crc = syndrome_crc(syndrome);
        cert.correction_crc = correction_crc(&correction);
        cert.validate(deadline_cycles)?;
        cert.check_integrity(syndrome, &correction)?;
        Ok((correction, cert))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::certificate::{LEVEL_RELIABILITY, STATUS_TIMEOUT, from_q16_16};
    use qcc_decode::LookupDecoder;

    fn steane() -> StabilizerCode {
        StabilizerCode::steane().unwrap()
    }

    #[test]
    fn exact_distribution_is_normalized_and_peaks_at_the_error() {
        let code = steane();
        let channel = PauliChannel::depolarizing(0.05);
        let mut err = PauliString::identity(7);
        err.set_label(0, 'X').unwrap();
        let syn = syndrome_of(&code, &err);
        let summary = exact_class_weights(&code, &syn, &channel).unwrap();
        assert!(summary.total > 0.0 && summary.total <= 1.0 + 1e-12);
        let sum: f64 = summary.class_weights.iter().sum();
        assert!((sum - summary.total).abs() < 1e-12);
        // The single X error dominates, so its class must be the best class.
        assert_eq!(summary.best_class, logical_class(&code, &err));
        assert!(summary.probability(summary.best_class) > 0.8);
        assert!(summary.margin.is_finite() && summary.margin > 0.0);
        // Zero syndrome is dominated by the identity/stabilizers of class 0.
        let summary = exact_class_weights(&code, &[false; 6], &channel).unwrap();
        assert_eq!(summary.best_class, 0);
        assert!(summary.probability(0) > 0.99);
    }

    #[test]
    fn channels_validate() {
        PauliChannel::identity().validate().unwrap();
        PauliChannel::depolarizing(0.3).validate().unwrap();
        assert!(PauliChannel::depolarizing(1.5).validate().is_err());
        assert!(
            PauliChannel {
                p_x: -0.1,
                ..PauliChannel::identity()
            }
            .validate()
            .is_err()
        );
        assert_ne!(
            PauliChannel::depolarizing(0.1).model_id(),
            PauliChannel::depolarizing(0.2).model_id()
        );
        let code = steane();
        assert!(matches!(
            exact_class_weights(&code, &[false; 6], &PauliChannel::depolarizing(1.5)),
            Err(CertificateError::InvalidField(_))
        ));
    }

    #[test]
    fn exact_certificates_validate_and_flag_bad_classes() {
        let code = steane();
        let channel = PauliChannel::depolarizing(0.05);
        let lookup = LookupDecoder::from_code(&code, 1).unwrap();
        let certified = CertifiedDecoder::new(code.clone(), channel.clone(), lookup, 1);
        let mut err = PauliString::identity(7);
        err.set_label(3, 'Z').unwrap();
        let syn = syndrome_of(&code, &err);
        let (correction, cert) = certified.decode_certified(&syn, 100).unwrap();
        cert.validate(100).unwrap();
        cert.check_integrity(&syn, &correction).unwrap();
        assert_eq!(cert.status, STATUS_OPTIMAL);
        assert!(cert.primal_cost >= cert.dual_bound);
        assert!(from_q16_16(cert.class_margin) > 0.0);
        assert_eq!(cert.model_id, channel.model_id());

        // A decoder that returns a valid correction in a different logical
        // class must be flagged, not trusted.
        struct WrongClass {
            inner: LookupDecoder,
            logical_x: PauliString,
        }
        impl Decoder for WrongClass {
            fn syndrome_len(&self) -> usize {
                self.inner.syndrome_len()
            }
            fn decode(&self, syndrome: &[bool]) -> Result<PauliString, qcc_decode::DecodeError> {
                let base = self.inner.decode(syndrome)?;
                if syndrome.iter().any(|b| *b) {
                    base.mul(&self.logical_x)
                        .map_err(|e| qcc_decode::DecodeError::InvalidCode(e.to_string()))
                } else {
                    Ok(base)
                }
            }
        }
        let wrong = WrongClass {
            inner: LookupDecoder::from_code(&code, 1).unwrap(),
            logical_x: code.logical_x()[0].clone(),
        };
        let certified = CertifiedDecoder::new(code, channel, wrong, 2);
        let (_, cert) = certified.decode_certified(&syn, 100).unwrap();
        cert.validate(100).unwrap();
        assert_eq!(cert.status, STATUS_AMBIGUOUS);
        assert!(cert.flags & flags::CLASS_AMBIGUOUS != 0);
        assert!(cert.flags & flags::RESIDUAL_OK != 0);
        assert!(cert.primal_cost > cert.dual_bound);
    }

    #[test]
    fn deadline_and_level_invariants_apply_to_generated_certificates() {
        let code = steane();
        let lookup = LookupDecoder::from_code(&code, 1).unwrap();
        let certified = CertifiedDecoder::new(code, PauliChannel::depolarizing(0.01), lookup, 0);
        let (_, cert) = certified.decode_certified(&[false; 6], 0).unwrap();
        assert_eq!(cert.latency_cycles, 0);
        cert.validate(0).unwrap();
        // A level-3 record may carry confidence; below that it must not.
        let mut c = cert;
        c.level = LEVEL_RELIABILITY;
        c.confidence = 1234;
        c.validate(0).unwrap();
        c.status = STATUS_TIMEOUT;
        c.latency_cycles = 10;
        c.validate(0).unwrap();
    }
}
