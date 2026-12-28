//! Level-1 certificates: dual lower bounds on correction weight.
//!
//! [`DualCertifiedDecoder`] wraps a decoder for a graphlike CSS code and
//! attaches a `LEVEL_DUAL` certificate to every correction. The cost interval
//! is in correction-weight units (the integer edge costs of the decoder
//! graph):
//!
//! * `primal_cost` = weight of the returned correction;
//! * `dual_bound` = a valid lower bound on the weight of *any* correction
//!   consistent with the syndrome (see `DecoderGraph::dual_lower_bound`).
//!   For at most `EXACT_DUAL_DEFECT_LIMIT` (16) defects it is the exact
//!   minimum-weight T-join cost (tightest possible bound, subset DP); above
//!   that it is the feasible nearest-defect matching dual;
//! * `gap = primal_cost - dual_bound` is the certified optimality gap.
//!
//! If `gap == 0` and the residual is valid, the correction is certified
//! minimum-weight for the supplied costs (`STATUS_OPTIMAL`); otherwise the
//! record is `STATUS_BOUNDED`. Level-1 costs are weights; level-2 exact
//! certificates use negative log class probabilities. The `level` field says
//! which units apply.
//!
//! Fixed-point rounding keeps the interval ordered: the lower bound is
//! rounded down and the primal cost up.

use crate::certificate::{
    Certificate, CertificateError, LEVEL_DUAL, STATUS_BOUNDED, STATUS_OPTIMAL, STATUS_UNVERIFIED,
    correction_crc, crc32, flags, syndrome_crc,
};
use qcc_decode::{Decoder, DecoderGraph, ErrorType, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};

pub(crate) fn q16_floor(x: f64) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let scaled = (x * 65536.0).floor();
    if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else {
        scaled as i32
    }
}

pub(crate) fn q16_ceil(x: f64) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let scaled = (x * 65536.0).ceil();
    if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else {
        scaled as i32
    }
}

/// Wraps a graphlike CSS decoder and attaches a level-1 dual-bound
/// certificate to each correction.
#[derive(Clone, Debug)]
pub struct DualCertifiedDecoder<D> {
    code: StabilizerCode,
    graph: DecoderGraph,
    costs: Vec<u32>,
    inner: D,
    decoder_id: u8,
    model_id: u32,
}

impl<D: Decoder> DualCertifiedDecoder<D> {
    /// Wrap `inner` for `code` and `error_type` with positive integer
    /// per-qubit costs. `model_id` is derived deterministically from the
    /// error type and the cost vector.
    pub fn new(
        code: &StabilizerCode,
        error_type: ErrorType,
        costs: Vec<u32>,
        inner: D,
        decoder_id: u8,
    ) -> Result<Self, CertificateError> {
        let graph = DecoderGraph::from_css_weighted(code, error_type, &costs)
            .map_err(|_| CertificateError::InvalidField("edge costs"))?;
        let mut bytes = Vec::with_capacity(1 + costs.len() * 4);
        bytes.push(match error_type {
            ErrorType::X => 0u8,
            ErrorType::Z => 1u8,
        });
        for c in &costs {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        let model_id = crc32(&bytes);
        Ok(Self {
            code: code.clone(),
            graph,
            costs,
            inner,
            decoder_id,
            model_id,
        })
    }

    /// The wrapped decoder.
    pub fn inner(&self) -> &D {
        &self.inner
    }

    /// Decode `syndrome` and return the correction with its level-1
    /// certificate. The correction is exactly what `inner` returns.
    pub fn decode_certified(
        &self,
        syndrome: &[bool],
        deadline_cycles: u16,
    ) -> Result<(PauliString, Certificate), CertificateError> {
        let correction = self
            .inner
            .decode(syndrome)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;
        let residual_ok = syndrome_of(&self.code, &correction) == syndrome;
        let lower = self
            .graph
            .dual_lower_bound(syndrome)
            .map_err(|e| CertificateError::DecodeFailed(e.to_string()))?;

        let weight: u64 = (0..self.costs.len())
            .filter(|&q| correction.label(q) != 'I')
            .map(|q| u64::from(self.costs[q]))
            .sum();
        let primal_q = q16_ceil(weight as f64);
        let mut dual_q = q16_floor(lower);
        if dual_q > primal_q {
            // A valid dual can never exceed the cost of a feasible
            // correction; keep the interval ordered if a decoder returns an
            // invalid correction.
            dual_q = primal_q;
        }

        let mut cert = Certificate::new();
        cert.level = LEVEL_DUAL;
        cert.decoder_id = self.decoder_id;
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
        cert.model_id = self.model_id;
        cert.syndrome_crc = syndrome_crc(syndrome);
        cert.correction_crc = correction_crc(&correction);
        cert.validate(deadline_cycles)?;
        cert.check_integrity(syndrome, &correction)?;
        Ok((correction, cert))
    }
}
