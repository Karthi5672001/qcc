//! Exact minimum-weight lookup decoder for small stabilizer codes.
//!
//! # Construction
//!
//! [`LookupDecoder::from_code`] enumerates every non-identity Pauli error of
//! weight `1..=max_weight` on the code's `n` qubits, computes its syndrome
//! ([`crate::syndrome_of`]), and records the first (hence lightest, and
//! deterministic by enumeration order) error for each syndrome. The stored
//! error is the returned correction.
//!
//! The table covers at most `4^max_weight * C(n, max_weight)` candidates, so
//! this is intended for small codes (Steane, Shor, repetition, `[[4,2,2]]`, …)
//! and low weights.
//!
//! With `max_weight = floor((d-1)/2)` the decoder corrects every correctable
//! error of a distance-`d` code. For codes whose useful distance for one error
//! type is larger than the quantum distance (for example the repetition code,
//! whose quantum distance is 1 but which corrects `floor((d-1)/2)` X errors),
//! pass a larger `max_weight`.

use crate::{DecodeError, Decoder, syndrome_of};
use qcc_qec::{PauliString, StabilizerCode};

/// Exact minimum-weight lookup decoder.
#[derive(Clone, Debug)]
pub struct LookupDecoder {
    num_stabilizers: usize,
    /// Indexed by the syndrome interpreted as a binary integer
    /// (`syndrome[0]` is the least significant bit).
    table: Vec<Option<PauliString>>,
    max_weight: usize,
}

fn syndrome_index(syndrome: &[bool]) -> usize {
    let mut idx = 0usize;
    for (i, &b) in syndrome.iter().enumerate() {
        if b {
            idx |= 1 << i;
        }
    }
    idx
}

impl LookupDecoder {
    /// Build a decoder for `code` from all Pauli errors up to `max_weight`.
    pub fn from_code(code: &StabilizerCode, max_weight: usize) -> Result<Self, DecodeError> {
        code.validate()?;
        let n = code.n();
        let num_stabilizers = code.stabilizers().len();
        let table_size = 1usize
            .checked_shl(num_stabilizers as u32)
            .ok_or_else(|| DecodeError::InvalidCode("syndrome space too large".to_string()))?;
        let mut table = vec![None; table_size];
        // The zero syndrome is decoded to "no correction" (weight 0 is always
        // the minimum-weight hypothesis).
        table[0] = Some(PauliString::identity(n));
        // Enumeration order: increasing weight, then positions, then Pauli
        // choices in X, Z, Y order. `table[idx]` keeps the first entry.
        let choices = [(true, false), (false, true), (true, true)];
        for w in 1..=max_weight.min(n) {
            let mut positions: Vec<usize> = (0..w).collect();
            'combinations: loop {
                for code_word in 0..3usize.pow(w as u32) {
                    let mut p = PauliString::identity(n);
                    let mut cw = code_word;
                    for &q in &positions {
                        let (is_x, is_z) = choices[cw % 3];
                        cw /= 3;
                        let label = match (is_x, is_z) {
                            (true, false) => 'X',
                            (false, true) => 'Z',
                            _ => 'Y',
                        };
                        p.set_label(q, label)
                            .map_err(|e| DecodeError::InvalidCode(e.to_string()))?;
                    }
                    let syn = syndrome_of(code, &p);
                    let idx = syndrome_index(&syn);
                    if table[idx].is_none() {
                        table[idx] = Some(p);
                    }
                }
                let mut i = w;
                loop {
                    if i == 0 {
                        break 'combinations;
                    }
                    i -= 1;
                    if positions[i] != i + n - w {
                        positions[i] += 1;
                        for j in (i + 1)..w {
                            positions[j] = positions[j - 1] + 1;
                        }
                        break;
                    }
                }
            }
        }
        Ok(Self {
            num_stabilizers,
            table,
            max_weight,
        })
    }

    /// Maximum error weight the table was built for.
    pub fn max_weight(&self) -> usize {
        self.max_weight
    }

    /// Number of syndromes with a known correction.
    pub fn known_syndromes(&self) -> usize {
        self.table.iter().filter(|e| e.is_some()).count()
    }

    /// The correction stored for a syndrome, if any.
    pub fn correction(&self, syndrome: &[bool]) -> Option<&PauliString> {
        if syndrome.len() != self.num_stabilizers {
            return None;
        }
        self.table[syndrome_index(syndrome)].as_ref()
    }
}

impl Decoder for LookupDecoder {
    fn syndrome_len(&self) -> usize {
        self.num_stabilizers
    }

    fn decode(&self, syndrome: &[bool]) -> Result<PauliString, DecodeError> {
        if syndrome.len() != self.num_stabilizers {
            return Err(DecodeError::SyndromeLength {
                expected: self.num_stabilizers,
                got: syndrome.len(),
            });
        }
        self.table[syndrome_index(syndrome)]
            .clone()
            .ok_or(DecodeError::UnknownSyndrome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_qec::StabilizerCode;

    #[test]
    fn table_is_deterministic_and_covers_single_errors() {
        let code = StabilizerCode::steane().unwrap();
        let a = LookupDecoder::from_code(&code, 1).unwrap();
        let b = LookupDecoder::from_code(&code, 1).unwrap();
        assert_eq!(a.table, b.table);
        assert_eq!(a.max_weight(), 1);
        // Every single-qubit Pauli has a known syndrome.
        for q in 0..7 {
            for label in ['X', 'Z', 'Y'] {
                let mut labels = ['I'; 7];
                labels[q] = label;
                let e = PauliString::parse(&labels.iter().collect::<String>()).unwrap();
                let syn = crate::syndrome_of(&code, &e);
                assert!(a.decode(&syn).is_ok(), "q {q} {label}");
            }
        }
        // The zero syndrome decodes to the identity.
        assert_eq!(a.decode(&[false; 6]).unwrap(), PauliString::identity(7));
        assert!(matches!(
            a.decode(&[false; 5]),
            Err(DecodeError::SyndromeLength { .. })
        ));
    }
}
