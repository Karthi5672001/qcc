//! Pauli strings and their algebra.
//!
//! A [`PauliString`] is stored as two packed bit vectors (X and Z parts) plus
//! a phase exponent `p` in `0..4`, representing the operator
//!
//! `i^p · X^x Z^z = i^p · ⊗_q X^{x_q} Z^{z_q}`.
//!
//! Labels use the usual `I`, `X`, `Y`, `Z` characters. A parsed label string
//! is the plain tensor product of those matrices (so `Y` is the actual Pauli
//! `Y`, not `XZ`); internally that gives `Y` a phase of `i` per position, which
//! the algebra below accounts for.

use std::fmt;

/// Errors from parsing or combining Pauli strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PauliError {
    /// Two Pauli strings of different lengths were combined.
    LengthMismatch { a: usize, b: usize },
    /// A label string contains a character other than `I`, `X`, `Y`, or `Z`.
    InvalidLabel { index: usize, ch: char },
    /// A qubit index is out of range.
    QubitOutOfRange { qubit: usize, n: usize },
}

impl fmt::Display for PauliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PauliError::LengthMismatch { a, b } => {
                write!(f, "Pauli strings have different lengths ({a} vs {b})")
            }
            PauliError::InvalidLabel { index, ch } => {
                write!(f, "invalid Pauli label `{ch}` at index {index}")
            }
            PauliError::QubitOutOfRange { qubit, n } => {
                write!(f, "qubit {qubit} out of range (n = {n})")
            }
        }
    }
}

impl std::error::Error for PauliError {}

/// A Pauli string on `n` qubits (see the module docs for the representation).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PauliString {
    n: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    phase: u8,
}

impl PauliString {
    /// The identity on `n` qubits.
    pub fn identity(n: usize) -> Self {
        Self {
            n,
            x: vec![0; n.div_ceil(64)],
            z: vec![0; n.div_ceil(64)],
            phase: 0,
        }
    }

    /// Parse a label string of `I`/`X`/`Y`/`Z` characters, one per qubit.
    pub fn parse(labels: &str) -> Result<Self, PauliError> {
        let n = labels.chars().count();
        let mut p = Self::identity(n);
        let mut y_count = 0u8;
        for (q, ch) in labels.chars().enumerate() {
            match ch {
                'I' | 'i' => {}
                'X' | 'x' => p.set_x(q, true),
                'Z' | 'z' => p.set_z(q, true),
                'Y' | 'y' => {
                    p.set_x(q, true);
                    p.set_z(q, true);
                    y_count += 1;
                }
                other => {
                    return Err(PauliError::InvalidLabel {
                        index: q,
                        ch: other,
                    });
                }
            }
        }
        // The tensor product of labels is i^(#Y) · X^x Z^z.
        p.phase = y_count % 4;
        Ok(p)
    }

    /// Number of qubits.
    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// Phase exponent `p` in `0..4` (the operator is `i^p X^x Z^z`).
    pub fn phase_exponent(&self) -> u8 {
        self.phase
    }

    /// Set the phase exponent.
    pub fn set_phase_exponent(&mut self, phase: u8) {
        self.phase = phase % 4;
    }

    /// Whether this operator is Hermitian (`i^p X^x Z^z = (i^p X^x Z^z)†`).
    pub fn is_hermitian(&self) -> bool {
        // P† = i^{-p} (-1)^{x·z} X^x Z^z, so P = P† iff i^{2p} = (-1)^{x·z}.
        let y_parity = self
            .x
            .iter()
            .zip(self.z.iter())
            .map(|(a, b)| (a & b).count_ones())
            .sum::<u32>()
            % 2;
        ((self.phase as u32 + y_parity) % 2) == 0
    }

    /// The X bit of qubit `q`.
    pub fn x(&self, q: usize) -> bool {
        (self.x[q / 64] >> (q % 64)) & 1 == 1
    }

    /// The Z bit of qubit `q`.
    pub fn z(&self, q: usize) -> bool {
        (self.z[q / 64] >> (q % 64)) & 1 == 1
    }

    /// The label (`I`, `X`, `Y`, `Z`) at qubit `q`.
    pub fn label(&self, q: usize) -> char {
        match (self.x(q), self.z(q)) {
            (false, false) => 'I',
            (true, false) => 'X',
            (false, true) => 'Z',
            (true, true) => 'Y',
        }
    }

    fn set_x(&mut self, q: usize, value: bool) {
        if value {
            self.x[q / 64] |= 1 << (q % 64);
        } else {
            self.x[q / 64] &= !(1 << (q % 64));
        }
    }

    fn set_z(&mut self, q: usize, value: bool) {
        if value {
            self.z[q / 64] |= 1 << (q % 64);
        } else {
            self.z[q / 64] &= !(1 << (q % 64));
        }
    }

    /// Set qubit `q` to one of `I`, `X`, `Y`, `Z` (adjusting the phase so the
    /// operator stays the plain tensor product of labels).
    pub fn set_label(&mut self, q: usize, label: char) -> Result<(), PauliError> {
        if q >= self.n {
            return Err(PauliError::QubitOutOfRange {
                qubit: q,
                n: self.n,
            });
        }
        let had_y = self.x(q) && self.z(q);
        let new_y = matches!(label, 'Y' | 'y');
        self.set_x(q, matches!(label, 'X' | 'x' | 'Y' | 'y'));
        self.set_z(q, matches!(label, 'Z' | 'z' | 'Y' | 'y'));
        // The phase convention tracks i^(#Y): adjust when the Y count changes.
        if new_y && !had_y {
            self.phase = (self.phase + 1) % 4;
        } else if had_y && !new_y {
            self.phase = (self.phase + 3) % 4;
        }
        Ok(())
    }

    /// Product `self * other` in operator order.
    pub fn mul(&self, other: &Self) -> Result<Self, PauliError> {
        if self.n != other.n {
            return Err(PauliError::LengthMismatch {
                a: self.n,
                b: other.n,
            });
        }
        // (i^p1 X1 Z1)(i^p2 X2 Z2) = i^(p1+p2) (-1)^(z1·x2) X12 Z12.
        let mut x = Vec::with_capacity(self.x.len());
        let mut z = Vec::with_capacity(self.z.len());
        let mut cross = 0u32;
        for i in 0..self.x.len() {
            cross += (self.z[i] & other.x[i]).count_ones();
            x.push(self.x[i] ^ other.x[i]);
            z.push(self.z[i] ^ other.z[i]);
        }
        let phase = (self.phase as u32 + other.phase as u32 + 2 * (cross % 2)) % 4;
        Ok(Self {
            n: self.n,
            x,
            z,
            phase: phase as u8,
        })
    }

    /// Symplectic inner product `x1·z2 + z1·x2 (mod 2)`: 0 iff the operators
    /// commute.
    pub fn symplectic_product(&self, other: &Self) -> u8 {
        debug_assert_eq!(self.n, other.n);
        let mut acc = 0u32;
        for i in 0..self.x.len() {
            acc += ((self.x[i] & other.z[i]) ^ (self.z[i] & other.x[i])).count_ones();
        }
        (acc % 2) as u8
    }

    /// Whether the two operators commute.
    pub fn commutes_with(&self, other: &Self) -> bool {
        self.symplectic_product(other) == 0
    }

    /// Number of non-identity positions.
    pub fn weight(&self) -> usize {
        self.x
            .iter()
            .zip(self.z.iter())
            .map(|(a, b)| (a | b).count_ones() as usize)
            .sum()
    }

    /// Whether every position is the identity.
    pub fn is_identity(&self) -> bool {
        self.x.iter().chain(self.z.iter()).all(|&w| w == 0)
    }

    /// X-part bits (packed), for linear-algebra routines.
    pub fn x_bits(&self) -> &[u64] {
        &self.x
    }

    /// Z-part bits (packed), for linear-algebra routines.
    pub fn z_bits(&self) -> &[u64] {
        &self.z
    }
}

impl fmt::Display for PauliString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Operator = i^(p - w) · (tensor product of labels), where w is the
        // number of Y positions. Hermitian operators always have p - w even.
        let labels: String = (0..self.n).map(|q| self.label(q)).collect();
        let y_count = labels.chars().filter(|&c| c == 'Y').count() as u8;
        let exponent = (self.phase + 4 - y_count % 4) % 4;
        match exponent {
            0 => write!(f, "{labels}"),
            1 => write!(f, "i·{labels}"),
            2 => write!(f, "-{labels}"),
            _ => write!(f, "-i·{labels}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_display_and_weights() {
        let p = PauliString::parse("XIZY").unwrap();
        assert_eq!(p.num_qubits(), 4);
        assert_eq!(p.label(0), 'X');
        assert_eq!(p.label(1), 'I');
        assert_eq!(p.label(2), 'Z');
        assert_eq!(p.label(3), 'Y');
        assert_eq!(p.weight(), 3);
        assert_eq!(p.to_string(), "XIZY");
        assert!(p.is_hermitian());
        assert_eq!(PauliString::parse("").unwrap().num_qubits(), 0);
        assert_eq!(
            PauliString::parse("XqZ"),
            Err(PauliError::InvalidLabel { index: 1, ch: 'q' })
        );
    }

    #[test]
    fn multiplication_matches_matrix_products() {
        // Y = i X Z: X·Z has phase i and labels Y.
        let x = PauliString::parse("X").unwrap();
        let z = PauliString::parse("Z").unwrap();
        let xz = x.mul(&z).unwrap();
        assert_eq!(xz.label(0), 'Y');
        // XZ = -i Y.
        assert_eq!(xz.phase_exponent(), 0);
        assert_eq!(xz.to_string(), "-i·Y");
        assert!(!xz.is_hermitian());
        // Z·X = i Y.
        let zx = z.mul(&x).unwrap();
        assert_eq!(zx.phase_exponent(), 2);
        assert_eq!(zx.to_string(), "i·Y");
        assert!(!zx.is_hermitian());
        // X·X = I.
        assert!(x.mul(&x).unwrap().is_identity());
        // Y·Y = I.
        let y = PauliString::parse("Y").unwrap();
        let yy = y.mul(&y).unwrap();
        assert!(yy.is_identity());
        assert_eq!(yy.to_string(), "I");
        // Two Y's: tensor YY is Hermitian with no extra sign.
        let yy2 = PauliString::parse("YY").unwrap();
        assert_eq!(yy2.to_string(), "YY");
        assert!(yy2.is_hermitian());
        // X on q0 times Z on q1.
        let p = PauliString::parse("XI")
            .unwrap()
            .mul(&PauliString::parse("IZ").unwrap())
            .unwrap();
        assert_eq!(p.to_string(), "XZ");
    }

    #[test]
    fn commutation_relations() {
        let pairs = [
            ("X", "Z", false),
            ("X", "X", true),
            ("Y", "Y", true),
            ("Y", "Z", false),
            ("XX", "ZZ", true),
            ("XX", "ZI", false),
            ("XI", "IZ", true),
        ];
        for (a, b, commute) in pairs {
            let pa = PauliString::parse(a).unwrap();
            let pb = PauliString::parse(b).unwrap();
            assert_eq!(pa.commutes_with(&pb), commute, "{a} vs {b}");
            assert_eq!(pb.commutes_with(&pa), commute, "{b} vs {a}");
        }
        assert_eq!(
            PauliString::parse("X")
                .unwrap()
                .mul(&PauliString::parse("ZZ").unwrap()),
            Err(PauliError::LengthMismatch { a: 1, b: 2 })
        );
    }

    #[test]
    fn set_label_updates_phase() {
        let mut p = PauliString::parse("XX").unwrap();
        p.set_label(1, 'Y').unwrap();
        assert_eq!(p.to_string(), "XY");
        p.set_label(0, 'I').unwrap();
        assert_eq!(p.to_string(), "IY");
        p.set_label(1, 'Z').unwrap();
        assert_eq!(p.to_string(), "IZ");
        assert!(p.is_hermitian());
        assert_eq!(
            p.set_label(5, 'X'),
            Err(PauliError::QubitOutOfRange { qubit: 5, n: 2 })
        );
    }

    #[test]
    fn wide_strings_span_words() {
        let mut labels = String::new();
        for i in 0..130 {
            labels.push(match i % 3 {
                0 => 'X',
                1 => 'Z',
                _ => 'Y',
            });
        }
        let p = PauliString::parse(&labels).unwrap();
        assert_eq!(p.weight(), 130);
        assert_eq!(p.to_string(), labels);
        assert!(p.commutes_with(&p));
        assert_eq!(p.mul(&p).unwrap().weight(), 0);
    }
}
