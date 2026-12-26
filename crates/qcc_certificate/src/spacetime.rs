//! Level-2 class certificates for spacetime (repeated-round) decoding.
//!
//! [`SpacetimeCertifiedDecoder`] wraps
//! [`qcc_decode::SpacetimeDecoder::decode_classified`] and attaches a
//! `LEVEL_CLASS` certificate to every repeated-round decision. The record
//! carries the spacetime class evidence in decoder weight units:
//!
//! * `primal_cost` = `dual_bound` = minimum weight of a matching in the
//!   chosen logical class (zero gap: the chosen class is the minimum-weight
//!   class found by the exact per-class defect DP);
//! * `class_margin` = `second_weight - best_weight` (non-negative; zero when
//!   the runner-up class has the same minimum weight);
//! * `status = OPTIMAL` when the chosen class has a strictly smaller minimum
//!   weight than every other reachable class and the correction reproduces
//!   the detectors;
//! * `status = AMBIGUOUS` (with [`flags::CLASS_AMBIGUOUS`]) when the minimum
//!   weight is tied between classes and the choice was made by matching
//!   multiplicity or class id;
//! * `status = UNVERIFIED` if the correction does not reproduce the detector
//!   slices.
//!
//! `syndrome_crc` covers [`flatten_detector_slices`] (row-major over slices,
//! full stabilizer-syndrome width per slice) and `correction_crc` covers the
//! total data correction. The certificate never changes the correction.

use crate::certificate::{
    Certificate, CertificateError, LEVEL_CLASS, STATUS_AMBIGUOUS, STATUS_OPTIMAL,
    STATUS_UNVERIFIED, correction_crc, crc32, flags, q16_16, syndrome_crc,
};
use qcc_decode::{ClassifiedSpacetimeCorrection, ErrorType, SpacetimeDecoder};
use qcc_qec::StabilizerCode;

/// Flatten detector slices row-major into the bit vector whose CRC-32 is
/// stored in a spacetime certificate's `syndrome_crc`.
pub fn flatten_detector_slices(detector_slices: &[Vec<bool>]) -> Vec<bool> {
    let mut out = Vec::with_capacity(detector_slices.iter().map(Vec::len).sum());
    for slice in detector_slices {
        out.extend_from_slice(slice);
    }
    out
}

/// Wraps a spacetime decoder and attaches a level-2 class certificate to each
/// repeated-round correction.
#[derive(Clone, Debug)]
pub struct SpacetimeCertifiedDecoder {
    decoder: SpacetimeDecoder,
    decoder_id: u8,
    model_id: u32,
}

impl SpacetimeCertifiedDecoder {
    /// Build a certified spacetime decoder for `code`, `rounds` noisy rounds,
    /// positive per-qubit `data_costs` and positive `meas_cost`. `model_id` is
    /// derived deterministically from the error type, the round count and the
    /// cost vector.
    pub fn new(
        code: &StabilizerCode,
        error_type: ErrorType,
        rounds: usize,
        data_costs: &[u32],
        meas_cost: u32,
        decoder_id: u8,
    ) -> Result<Self, CertificateError> {
        let decoder = SpacetimeDecoder::with_costs(code, error_type, rounds, data_costs, meas_cost)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
        let mut bytes = Vec::with_capacity(5 + data_costs.len() * 4);
        bytes.push(match error_type {
            ErrorType::X => 0u8,
            ErrorType::Z => 1u8,
        });
        bytes.extend_from_slice(&(rounds as u32).to_le_bytes());
        for c in data_costs {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        bytes.extend_from_slice(&meas_cost.to_le_bytes());
        let model_id = crc32(&bytes);
        Ok(Self {
            decoder,
            decoder_id,
            model_id,
        })
    }

    /// The wrapped spacetime decoder.
    pub fn decoder(&self) -> &SpacetimeDecoder {
        &self.decoder
    }

    /// Decode `detector_slices` (the detector-event slices over
    /// `0..=rounds`) and return the class-aware decision with its level-2
    /// certificate.
    pub fn decode_certified(
        &self,
        detector_slices: &[Vec<bool>],
        deadline_cycles: u16,
    ) -> Result<(ClassifiedSpacetimeCorrection, Certificate), CertificateError> {
        let classified = self
            .decoder
            .decode_classified(detector_slices)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
        let flat = flatten_detector_slices(detector_slices);
        let residual_ok = self
            .decoder
            .residuals_match(&classified.correction, detector_slices);

        let weight_q = q16_16(classified.best_weight as f64);
        let margin = match classified.second_weight {
            Some(second) => second.saturating_sub(classified.best_weight) as f64,
            // No other class is reachable: report the same saturated margin
            // as the exact level-2 certificate.
            None => 1e5,
        };

        let mut cert = Certificate::new();
        cert.level = LEVEL_CLASS;
        cert.decoder_id = self.decoder_id;
        cert.model_id = self.model_id;
        cert.primal_cost = weight_q;
        cert.dual_bound = weight_q;
        cert.class_margin = q16_16(margin.min(1e5));
        if residual_ok {
            cert.flags |= flags::RESIDUAL_OK;
        }
        if !residual_ok {
            cert.status = STATUS_UNVERIFIED;
        } else if classified.is_weight_tied() {
            cert.status = STATUS_AMBIGUOUS;
            cert.flags |= flags::CLASS_AMBIGUOUS;
        } else {
            cert.status = STATUS_OPTIMAL;
        }
        cert.syndrome_crc = syndrome_crc(&flat);
        cert.correction_crc = correction_crc(&classified.correction.data);
        cert.validate(deadline_cycles)?;
        cert.check_integrity(&flat, &classified.correction.data)?;
        Ok((classified, cert))
    }
}
