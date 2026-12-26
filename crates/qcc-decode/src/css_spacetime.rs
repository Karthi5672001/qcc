//! Combined X/Z spacetime decoding for graphlike CSS codes.
//!
//! A CSS code has two independent stabilizer sectors: pure-Z checks detect X
//! errors and pure-X checks detect Z errors. Under depolarizing noise both
//! sectors fire (a Y error is an X and a Z error at once), so
//! [`CssSpacetimeDecoder`] runs one [`SpacetimeDecoder`] per error type on
//! the same full-syndrome detector slices and combines the two corrections
//! into a single Pauli string (`X` and `Z` on the same qubit becomes `Y`).
//!
//! The two sectors are decoded independently: this is the standard CSS
//! decomposition and it ignores the correlation between X and Z components
//! of a Y error. Codes must be graphlike for both error types and must have
//! at least one check of each type (repetition codes have none of the second
//! kind and must use a single-sector [`SpacetimeDecoder`]).

use crate::spacetime::{SpacetimeCorrection, SpacetimeDecoder};
use crate::{DecodeError, graph::ErrorType};
use qcc_qec::{PauliString, StabilizerCode};

/// Result of combined X/Z spacetime decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct CssSpacetimeCorrection {
    /// Total Pauli correction with X and Z components combined (`Y` on a
    /// qubit where both sectors apply a correction).
    pub correction: PauliString,
    /// X-error sector decision (detected by Z checks).
    pub x: SpacetimeCorrection,
    /// Z-error sector decision (detected by X checks).
    pub z: SpacetimeCorrection,
}

impl CssSpacetimeCorrection {
    /// Total correction weight in the decoders' edge-cost units.
    pub fn weight(&self) -> u64 {
        self.x.weight.saturating_add(self.z.weight)
    }

    /// Total number of detector events matched across both sectors.
    pub fn detectors(&self) -> usize {
        self.x.detectors + self.z.detectors
    }
}

/// Combined X/Z spacetime decoder for a graphlike CSS code.
#[derive(Clone, Debug)]
pub struct CssSpacetimeDecoder {
    x: SpacetimeDecoder,
    z: SpacetimeDecoder,
    num_data: usize,
}

impl CssSpacetimeDecoder {
    /// Unit-cost combined decoder for `code`, `rounds` noisy rounds.
    pub fn new(code: &StabilizerCode, rounds: usize) -> Result<Self, DecodeError> {
        Self::with_costs(code, rounds, &vec![1; code.n()], 1)
    }

    /// Combined decoder with per-qubit data-error costs and a measurement
    /// error cost, shared by both sectors.
    pub fn with_costs(
        code: &StabilizerCode,
        rounds: usize,
        data_costs: &[u32],
        meas_cost: u32,
    ) -> Result<Self, DecodeError> {
        let x = SpacetimeDecoder::with_costs(code, ErrorType::X, rounds, data_costs, meas_cost)?;
        let z = SpacetimeDecoder::with_costs(code, ErrorType::Z, rounds, data_costs, meas_cost)?;
        Ok(Self {
            x,
            z,
            num_data: code.n(),
        })
    }

    /// Number of noisy rounds this decoder expects.
    pub fn rounds(&self) -> usize {
        self.x.rounds()
    }

    /// Number of detector slices (`rounds + 1`).
    pub fn detector_slices(&self) -> usize {
        self.x.detector_slices()
    }

    /// Decode full-syndrome detector slices over both error types.
    pub fn decode_detectors(
        &self,
        detector_slices: &[Vec<bool>],
    ) -> Result<CssSpacetimeCorrection, DecodeError> {
        let x = self.x.decode_detectors(detector_slices)?;
        let z = self.z.decode_detectors(detector_slices)?;
        let mut correction = PauliString::identity(self.num_data);
        for q in 0..self.num_data {
            let label = match (x.data.x(q), z.data.z(q)) {
                (true, false) => Some('X'),
                (false, true) => Some('Z'),
                (true, true) => Some('Y'),
                (false, false) => None,
            };
            if let Some(label) = label {
                correction
                    .set_label(q, label)
                    .map_err(|e| DecodeError::InvalidCode(e.to_string()))?;
            }
        }
        Ok(CssSpacetimeCorrection { correction, x, z })
    }

    /// Whether both sector corrections reproduce `detector_slices`.
    pub fn residuals_match(
        &self,
        correction: &CssSpacetimeCorrection,
        detector_slices: &[Vec<bool>],
    ) -> bool {
        self.x.residuals_match(&correction.x, detector_slices)
            && self.z.residuals_match(&correction.z, detector_slices)
    }
}
