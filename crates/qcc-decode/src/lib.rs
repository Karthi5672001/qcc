//! Decoder interface and reference decoders for qcc QEC circuits (M10).
//!
//! * [`Decoder`] is the interface every decoder implements: it maps a
//!   stabilizer syndrome to a Pauli correction.
//! * [`LookupDecoder`] is an exact minimum-weight reference decoder for small
//!   codes: it enumerates Pauli errors up to a given weight and keeps the
//!   lightest correction for each syndrome.
//! * [`syndrome_of`] computes the syndrome of a Pauli error against a
//!   [`qcc_qec::StabilizerCode`].
//! * [`detection_events`] converts a sequence of syndrome rounds into the
//!   detection events a matching-style decoder consumes.
//! * [`SpacetimeDecoder`] decodes repeated-round detection events with
//!   data-error (spacelike) and measurement-error (timelike) edges.
//! * [`CssSpacetimeDecoder`] combines the X-error and Z-error spacetime
//!   sectors for graphlike CSS codes under depolarizing noise.
//!
//! # Syndrome convention
//!
//! Syndrome bit `i` is `1` iff the error anticommutes with stabilizer
//! generator `i` (i.e. the measured outcome is `-1` relative to the code
//! state). Decoders return a correction with the same syndrome as the error;
//! the residual error is therefore a logical operator or a stabilizer.

pub mod css_spacetime;
pub mod graph;
pub mod lookup;
pub mod spacetime;

pub use css_spacetime::{CssSpacetimeCorrection, CssSpacetimeDecoder};
pub use graph::{
    DecoderGraph, EXACT_DUAL_DEFECT_LIMIT, ErrorType, GreedyMatchingDecoder, syndrome_for,
};
pub use lookup::LookupDecoder;
pub use spacetime::{
    ClassWeight, ClassifiedSpacetimeCorrection, EXACT_CLASS_MATCH_LIMIT, EXACT_MATCH_LIMIT,
    MAX_CLASS_LOGICAL_QUBITS, MAX_EXACT_SPACETIME_EDGES, SpacetimeClassDistribution,
    SpacetimeCorrection, SpacetimeDecoder,
};

use qcc_qec::{PauliString, StabilizerCode};

/// Errors from decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The syndrome has the wrong number of bits for the code/decoder.
    SyndromeLength { expected: usize, got: usize },
    /// No correction is known for this syndrome.
    UnknownSyndrome,
    /// The code or lookup table is invalid.
    InvalidCode(String),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::SyndromeLength { expected, got } => {
                write!(f, "syndrome has {got} bits, expected {expected}")
            }
            DecodeError::UnknownSyndrome => write!(f, "no correction known for this syndrome"),
            DecodeError::InvalidCode(msg) => write!(f, "invalid code: {msg}"),
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<qcc_qec::CodeError> for DecodeError {
    fn from(e: qcc_qec::CodeError) -> Self {
        DecodeError::InvalidCode(e.to_string())
    }
}

/// A decoder: maps stabilizer syndromes to Pauli corrections.
pub trait Decoder {
    /// Number of syndrome bits expected by this decoder.
    fn syndrome_len(&self) -> usize;

    /// Decode one syndrome into a correction. The correction must have the
    /// same syndrome as the error that produced it.
    fn decode(&self, syndrome: &[bool]) -> Result<PauliString, DecodeError>;
}

/// Syndrome of a Pauli error against `code`: bit `i` is set iff the error
/// anticommutes with stabilizer `i`.
pub fn syndrome_of(code: &StabilizerCode, error: &PauliString) -> Vec<bool> {
    code.stabilizers()
        .iter()
        .map(|s| !error.commutes_with(s))
        .collect()
}

/// Convert syndrome rounds into detection events.
///
/// `rounds[i]` is the syndrome measured in round `i`; `expected_first` is the
/// expected syndrome of the prepared state (usually all zeros). The result is
/// the concatenation of `rounds[0] ^ expected_first` and `rounds[i] ^
/// rounds[i-1]` for `i >= 1`, i.e. exactly the bits that changed between
/// consecutive rounds. A final perfect data-readout syndrome can be appended
/// as one more round by the caller.
pub fn detection_events(rounds: &[Vec<bool>], expected_first: &[bool]) -> Vec<bool> {
    let mut out = Vec::new();
    let mut prev = expected_first.to_vec();
    for round in rounds {
        assert_eq!(round.len(), prev.len(), "syndrome rounds differ in length");
        out.extend(round.iter().zip(prev.iter()).map(|(a, b)| a ^ b));
        prev = round.clone();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_qec::StabilizerCode;

    #[test]
    fn syndrome_convention_and_detection_events() {
        let code = StabilizerCode::steane().unwrap();
        let x0 = PauliString::parse("XIIIIII").unwrap();
        let s = syndrome_of(&code, &x0);
        assert_eq!(s.len(), 6);
        // X on qubit 0 anticommutes with the first Z row {0,2,4,6}, which
        // follows the three X rows.
        assert_eq!(s.iter().filter(|b| **b).count(), 1);
        assert!(s[3]);
        // Z on qubit 0 anticommutes with the first X row {0,2,4,6}.
        let z0 = PauliString::parse("ZIIIIII").unwrap();
        let sz = syndrome_of(&code, &z0);
        assert_eq!(sz.iter().filter(|b| **b).count(), 1);
        assert!(sz[0]);

        let rounds = vec![vec![false, true], vec![true, true], vec![true, false]];
        let events = detection_events(&rounds, &[false, false]);
        assert_eq!(events, vec![false, true, true, false, false, true]);
    }
}
