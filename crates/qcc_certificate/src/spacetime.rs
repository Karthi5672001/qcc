//! Certificates for repeated-round (spacetime) decoding.
//!
//! Four producers live here, all measurement-error aware because the
//! spacetime detector graph includes timelike measurement-error edges:
//!
//! * [`SpacetimeCertifiedDecoder::decode_certified`] — level-2 class
//!   certificate wrapping `SpacetimeDecoder::decode_classified`.
//! * [`SpacetimeCertifiedDecoder::decode_dual_certified`] — level-1 dual
//!   certificate for the plain minimum-weight spacetime decoder. The lower
//!   bound is the exact minimum-weight spacetime T-join for at most 16
//!   defects and the nearest-defect spacetime dual above.
//! * [`CssSpacetimeCertifiedDecoder`] — two-sector CSS certificate: one
//!   level-2 record per error type plus the combined Pauli correction.
//! * [`spacetime_interval_record`] / [`spacetime_statistical_record`] —
//!   level-3 statistical reliability records (Hoeffding intervals plus the
//!   per-class [`IntervalSideTable`]) for repeated-round decisions, with an
//!   exact per-edge class distribution oracle for small instances from
//!   `qcc_decode::SpacetimeDecoder::exact_class_weights`.
//!
//! For the level-2 class record, [`SpacetimeCertifiedDecoder`] wraps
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
    Certificate, CertificateError, LEVEL_CLASS, LEVEL_DUAL, LEVEL_RELIABILITY, STATUS_AMBIGUOUS,
    STATUS_BOUNDED, STATUS_OPTIMAL, STATUS_UNVERIFIED, correction_crc, crc32, flags, q0_16, q16_16,
    syndrome_crc,
};
use crate::dual::{q16_ceil, q16_floor};
use crate::harness::{IntervalCertificate, IntervalSideTable, sampled_interval_certificate};
use qcc_decode::{
    ClassifiedSpacetimeCorrection, CssSpacetimeCorrection, ErrorType, SpacetimeClassDistribution,
    SpacetimeCorrection, SpacetimeDecoder,
};
use qcc_qec::{PauliString, StabilizerCode};
use rand::Rng;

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

impl SpacetimeCertifiedDecoder {
    /// Decode `detector_slices` with the plain minimum-weight spacetime
    /// decoder and attach a measurement-error-aware `LEVEL_DUAL` certificate.
    ///
    /// Costs are edge-weight units for the data and measurement edges:
    /// `primal_cost` = returned correction weight (data errors plus
    /// measurement flips), `dual_bound` = a valid lower bound on every
    /// consistent spacetime correction weight (exact minimum-weight T-join for
    /// at most 16 defects, nearest-defect spacetime dual above), and
    /// `gap = primal - dual`. `OPTIMAL` iff the gap is zero and the residual
    /// reproduces the detector slices, `BOUNDED` otherwise, `UNVERIFIED` on a
    /// residual mismatch.
    pub fn decode_dual_certified(
        &self,
        detector_slices: &[Vec<bool>],
        deadline_cycles: u16,
    ) -> Result<(SpacetimeCorrection, Certificate), CertificateError> {
        let correction = self
            .decoder
            .decode_detectors(detector_slices)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
        let flat = flatten_detector_slices(detector_slices);
        let residual_ok = self.decoder.residuals_match(&correction, detector_slices);
        let lower = self
            .decoder
            .dual_lower_bound(detector_slices)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
        let primal_q = q16_ceil(correction.weight as f64);
        let mut dual_q = q16_floor(lower);
        if dual_q > primal_q {
            // A valid lower bound can never exceed a feasible correction
            // weight; keep the interval ordered if the decoder returned an
            // invalid correction.
            dual_q = primal_q;
        }

        let mut cert = Certificate::new();
        cert.level = LEVEL_DUAL;
        cert.decoder_id = self.decoder_id;
        cert.model_id = self.model_id;
        cert.flags |= flags::DUAL_FEASIBLE;
        if residual_ok {
            cert.flags |= flags::RESIDUAL_OK;
        }
        cert.status = if !residual_ok {
            STATUS_UNVERIFIED
        } else if dual_q == primal_q {
            STATUS_OPTIMAL
        } else {
            STATUS_BOUNDED
        };
        cert.primal_cost = primal_q;
        cert.dual_bound = dual_q;
        cert.syndrome_crc = syndrome_crc(&flat);
        cert.correction_crc = correction_crc(&correction.data);
        cert.validate(deadline_cycles)?;
        cert.check_integrity(&flat, &correction.data)?;
        Ok((correction, cert))
    }
}

/// Decision from the two-sector certified CSS spacetime decoder.
#[derive(Clone, Debug)]
pub struct CssCertifiedDecision {
    /// Combined X/Z correction and per-sector spacetime corrections.
    pub correction: CssSpacetimeCorrection,
    /// Level-2 class certificate for the X-error sector (detected by Z checks).
    pub x_certificate: Certificate,
    /// Level-2 class certificate for the Z-error sector (detected by X checks).
    pub z_certificate: Certificate,
}

impl CssCertifiedDecision {
    /// True when either sector's certificate is ambiguous (weight-tied class)
    /// or its correction did not reproduce the detector slices.
    pub fn is_ambiguous(&self) -> bool {
        [&self.x_certificate, &self.z_certificate]
            .iter()
            .any(|cert| cert.status == STATUS_AMBIGUOUS || cert.flags & flags::CLASS_AMBIGUOUS != 0)
    }

    /// True when both sectors are `OPTIMAL` with a valid residual.
    pub fn is_optimal(&self) -> bool {
        self.x_certificate.status == STATUS_OPTIMAL && self.z_certificate.status == STATUS_OPTIMAL
    }
}

/// Two-sector certified CSS spacetime decoder.
///
/// Wraps one [`SpacetimeCertifiedDecoder`] per error type and returns the
/// combined Pauli correction with a pair of level-2 class certificates. A
/// single 48-byte record cannot carry independent X and Z class evidence, so
/// the two-sector certificate is this pair: both records bind the full
/// flattened detector slices through `syndrome_crc` and each binds its own
/// sector's pure-X / pure-Z data correction through `correction_crc`.
/// An odd (Z-type) check sector is required for the Z-error decoder.
#[derive(Clone, Debug)]
pub struct CssSpacetimeCertifiedDecoder {
    x: SpacetimeCertifiedDecoder,
    z: SpacetimeCertifiedDecoder,
    num_data: usize,
}

impl CssSpacetimeCertifiedDecoder {
    /// Build a two-sector certified spacetime decoder for `code`, `rounds`
    /// noisy rounds, positive per-qubit `data_costs` and positive `meas_cost`.
    /// Both X and Z check sectors must be graphlike.
    pub fn new(
        code: &StabilizerCode,
        rounds: usize,
        data_costs: &[u32],
        meas_cost: u32,
        decoder_id: u8,
    ) -> Result<Self, CertificateError> {
        let x = SpacetimeCertifiedDecoder::new(
            code,
            ErrorType::X,
            rounds,
            data_costs,
            meas_cost,
            decoder_id,
        )?;
        let z = SpacetimeCertifiedDecoder::new(
            code,
            ErrorType::Z,
            rounds,
            data_costs,
            meas_cost,
            decoder_id,
        )?;
        Ok(Self {
            x,
            z,
            num_data: code.n(),
        })
    }

    /// The X-sector certified decoder.
    pub fn x(&self) -> &SpacetimeCertifiedDecoder {
        &self.x
    }

    /// The Z-sector certified decoder.
    pub fn z(&self) -> &SpacetimeCertifiedDecoder {
        &self.z
    }

    /// Decode full-syndrome detector slices in both sectors and certify each.
    pub fn decode_certified(
        &self,
        detector_slices: &[Vec<bool>],
        deadline_cycles: u16,
    ) -> Result<CssCertifiedDecision, CertificateError> {
        let (x_classified, x_certificate) =
            self.x.decode_certified(detector_slices, deadline_cycles)?;
        let (z_classified, z_certificate) =
            self.z.decode_certified(detector_slices, deadline_cycles)?;
        let mut correction = PauliString::identity(self.num_data);
        for q in 0..self.num_data {
            let label = match (
                x_classified.correction.data.x(q),
                z_classified.correction.data.z(q),
            ) {
                (true, false) => Some('X'),
                (false, true) => Some('Z'),
                (true, true) => Some('Y'),
                (false, false) => None,
            };
            if let Some(label) = label {
                correction
                    .set_label(q, label)
                    .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
            }
        }
        Ok(CssCertifiedDecision {
            correction: CssSpacetimeCorrection {
                correction,
                x: x_classified.correction,
                z: z_classified.correction,
            },
            x_certificate,
            z_certificate,
        })
    }
}

/// Build a validated level-3 (`LEVEL_RELIABILITY`) certificate and its
/// per-class [`IntervalSideTable`] for a repeated-round decision.
///
/// The record stores the interval confidence (Q0.16), the sample count as
/// `ess`, and — when the intervals separate a best class — a conservative
/// lower bound on `ln(P_best / P_second)` in `class_margin`. Status is
/// `BOUNDED` when `chosen_class` is the separated best class, `AMBIGUOUS`
/// with `CLASS_AMBIGUOUS` otherwise, and `UNVERIFIED` when `decoder` does not
/// reproduce the detector slices with `correction`. `syndrome_crc` covers
/// [`flatten_detector_slices`] and `correction_crc` covers the total data
/// correction.
#[allow(clippy::too_many_arguments)]
pub fn spacetime_interval_record(
    decoder: &SpacetimeDecoder,
    detector_slices: &[Vec<bool>],
    intervals: &IntervalCertificate,
    chosen_class: u32,
    correction: &SpacetimeCorrection,
    model_id: u32,
    parent_id: u32,
    deadline_cycles: u16,
) -> Result<(Certificate, IntervalSideTable), CertificateError> {
    let flat = flatten_detector_slices(detector_slices);
    let residual_ok = decoder.residuals_match(correction, detector_slices);
    let margin = intervals.margin_lower_bound();
    let best = intervals.best_class();

    let mut cert = Certificate::new();
    cert.level = LEVEL_RELIABILITY;
    cert.confidence = q0_16(intervals.confidence);
    cert.ess = intervals.ess.min(u32::from(u16::MAX)) as u16;
    cert.model_id = model_id;
    cert.parent_id = parent_id;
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
            (Some(_), Some(b)) if b == chosen_class as usize => STATUS_BOUNDED,
            _ => {
                cert.flags |= flags::CLASS_AMBIGUOUS;
                STATUS_AMBIGUOUS
            }
        }
    };
    cert.syndrome_crc = syndrome_crc(&flat);
    cert.correction_crc = correction_crc(&correction.data);
    cert.validate(deadline_cycles)?;
    cert.check_integrity(&flat, &correction.data)?;

    let table = IntervalSideTable::from_intervals(parent_id, intervals);
    table
        .validate()
        .map_err(|_| CertificateError::InvalidField("interval side table"))?;
    Ok((cert, table))
}

/// Sample Hoeffding class intervals from an exact repeated-round class
/// distribution (for example `SpacetimeDecoder::exact_class_weights`'s
/// normalized weights) and build the level-3 record and side table with
/// [`spacetime_interval_record`].
#[allow(clippy::too_many_arguments)]
pub fn spacetime_statistical_record(
    decoder: &SpacetimeDecoder,
    detector_slices: &[Vec<bool>],
    distribution: &SpacetimeClassDistribution,
    chosen_class: u32,
    correction: &SpacetimeCorrection,
    samples: usize,
    alpha: f64,
    model_id: u32,
    parent_id: u32,
    deadline_cycles: u16,
    rng: &mut impl Rng,
) -> Result<(Certificate, IntervalSideTable), CertificateError> {
    if samples == 0 {
        return Err(CertificateError::InvalidField("samples"));
    }
    if !(0.0..1.0).contains(&alpha) || alpha.is_nan() {
        return Err(CertificateError::InvalidField("alpha"));
    }
    let weights = distribution.normalized_weights();
    let intervals = sampled_interval_certificate(&weights, samples, alpha, rng);
    spacetime_interval_record(
        decoder,
        detector_slices,
        &intervals,
        chosen_class,
        correction,
        model_id,
        parent_id,
        deadline_cycles,
    )
}
