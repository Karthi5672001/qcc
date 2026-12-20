//! Stabilizer codes: generators, logical operators, validation, and distance.
//!
//! A [`StabilizerCode`] is described by `n` physical data qubits, `k` logical
//! qubits, `n - k` independent commuting stabilizer generators, and one X and
//! one Z logical operator per logical qubit. It can be built from explicit
//! Pauli strings ([`StabilizerCode::new`]), from CSS parity-check matrices
//! ([`StabilizerCode::from_css`]), or via the built-in code constructors
//! ([`StabilizerCode::steane`], [`StabilizerCode::shor`],
//! [`StabilizerCode::repetition`], [`StabilizerCode::four_two_two`]).
//!
//! # Conventions
//!
//! * Stabilizer generators are Hermitian and store their sign in the phase.
//! * `logical_x[i]` and `logical_z[i]` are canonical representatives of the
//!   logical Pauli operators: they commute with every stabilizer,
//!   `logical_x[i]` anticommutes with `logical_z[i]` and commutes with every
//!   other logical generator.
//! * The code space is the simultaneous `+1` eigenspace of all stabilizers.

use crate::logical::LKind;
use crate::pauli::{PauliError, PauliString};
use std::fmt;

/// Errors from defining or validating a stabilizer code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodeError {
    /// The number of stabilizers does not equal `n - k`.
    StabilizerCount { n: usize, k: usize, count: usize },
    /// `k` is larger than `n`.
    TooManyLogical { n: usize, k: usize },
    /// A stabilizer or logical operator has the wrong length.
    LengthMismatch { what: &'static str, index: usize },
    /// A stabilizer is not Hermitian.
    NonHermitianStabilizer { index: usize },
    /// Two stabilizers anticommute.
    AntiCommuting { a: usize, b: usize },
    /// Stabilizers are linearly dependent (the rank is too small).
    DependentStabilizers { rank: usize, expected: usize },
    /// A logical operator anticommutes with a stabilizer.
    LogicalCommutesWithStabilizer { logical: usize, stabilizer: usize },
    /// Logical operators fail their canonical commutation relations.
    BadLogicalRelations { a: usize, b: usize },
    /// A CSS matrix is invalid (bad dimensions or `H_X H_Z^T != 0`).
    CssStructure(&'static str),
    /// A Pauli string operation failed.
    Pauli(PauliError),
}

impl fmt::Display for CodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodeError::StabilizerCount { n, k, count } => write!(
                f,
                "a [[{n},{k}]] code needs {} stabilizer(s), got {count}",
                n - k
            ),
            CodeError::TooManyLogical { n, k } => write!(f, "k = {k} is larger than n = {n}"),
            CodeError::LengthMismatch { what, index } => {
                write!(f, "{what} {index} has the wrong number of qubits")
            }
            CodeError::NonHermitianStabilizer { index } => {
                write!(f, "stabilizer {index} is not Hermitian")
            }
            CodeError::AntiCommuting { a, b } => {
                write!(f, "stabilizers {a} and {b} anticommute")
            }
            CodeError::DependentStabilizers { rank, expected } => write!(
                f,
                "stabilizers are linearly dependent: rank {rank}, expected {expected}"
            ),
            CodeError::LogicalCommutesWithStabilizer {
                logical,
                stabilizer,
            } => write!(
                f,
                "logical operator {logical} anticommutes with stabilizer {stabilizer}"
            ),
            CodeError::BadLogicalRelations { a, b } => {
                write!(
                    f,
                    "logical operators {a} and {b} violate commutation relations"
                )
            }
            CodeError::CssStructure(msg) => write!(f, "invalid CSS structure: {msg}"),
            CodeError::Pauli(e) => write!(f, "Pauli error: {e}"),
        }
    }
}

impl std::error::Error for CodeError {}

impl From<PauliError> for CodeError {
    fn from(e: PauliError) -> Self {
        CodeError::Pauli(e)
    }
}

/// A GF(2) row-echelon basis over packed bit vectors.
#[derive(Clone, Debug, Default)]
pub(crate) struct Gf2Basis {
    words: usize,
    rows: Vec<(usize, Vec<u64>)>,
}

impl Gf2Basis {
    pub(crate) fn new(words: usize) -> Self {
        Self {
            words,
            rows: Vec::new(),
        }
    }

    /// Insert a vector; returns whether it was independent.
    pub(crate) fn insert(&mut self, mut v: Vec<u64>) -> bool {
        debug_assert_eq!(v.len(), self.words);
        for &(pivot, ref row) in &self.rows {
            if (v[pivot / 64] >> (pivot % 64)) & 1 == 1 {
                for (a, b) in v.iter_mut().zip(row.iter()) {
                    *a ^= b;
                }
            }
        }
        if v.iter().all(|&w| w == 0) {
            return false;
        }
        let pivot = v
            .iter()
            .enumerate()
            .find(|&(_, &w)| w != 0)
            .map(|(i, w)| i * 64 + w.trailing_zeros() as usize)
            .expect("non-zero vector has a pivot");
        self.rows.push((pivot, v));
        self.rows.sort_by_key(|(p, _)| *p);
        true
    }

    pub(crate) fn rank(&self) -> usize {
        self.rows.len()
    }

    /// Whether `v` lies in the span of the inserted vectors.
    pub(crate) fn contains(&self, v: &[u64]) -> bool {
        let mut v = v.to_vec();
        for &(pivot, ref row) in &self.rows {
            if (v[pivot / 64] >> (pivot % 64)) & 1 == 1 {
                for (a, b) in v.iter_mut().zip(row.iter()) {
                    *a ^= b;
                }
            }
        }
        v.iter().all(|&w| w == 0)
    }
}

/// A stabilizer code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StabilizerCode {
    name: String,
    n: usize,
    k: usize,
    stabilizers: Vec<PauliString>,
    logical_x: Vec<PauliString>,
    logical_z: Vec<PauliString>,
    transversal: Vec<LKind>,
}

impl StabilizerCode {
    /// Build and validate a stabilizer code from explicit generators.
    pub fn new(
        name: impl Into<String>,
        n: usize,
        k: usize,
        stabilizers: Vec<PauliString>,
        logical_x: Vec<PauliString>,
        logical_z: Vec<PauliString>,
    ) -> Result<Self, CodeError> {
        let code = Self {
            name: name.into(),
            n,
            k,
            stabilizers,
            logical_x,
            logical_z,
            transversal: Vec::new(),
        };
        code.validate()?;
        Ok(code)
    }

    /// Build a CSS code from parity-check matrices `hx` (X stabilizers) and
    /// `hz` (Z stabilizers), given as rows of qubit indices. Logicals are
    /// supplied explicitly. `k` is derived from the ranks.
    pub fn from_css(
        name: impl Into<String>,
        n: usize,
        hx: &[Vec<usize>],
        hz: &[Vec<usize>],
        logical_x: Vec<PauliString>,
        logical_z: Vec<PauliString>,
    ) -> Result<Self, CodeError> {
        let build_row = |support: &[usize], char: char| -> Result<PauliString, CodeError> {
            let mut labels = vec!['I'; n];
            for &q in support {
                if q >= n {
                    return Err(CodeError::CssStructure("column index out of range"));
                }
                labels[q] = char;
            }
            Ok(PauliString::parse(&labels.iter().collect::<String>())?)
        };
        let mut stabilizers = Vec::with_capacity(hx.len() + hz.len());
        for row in hx {
            stabilizers.push(build_row(row, 'X')?);
        }
        for row in hz {
            stabilizers.push(build_row(row, 'Z')?);
        }
        // Orthogonality: every X row must overlap every Z row evenly.
        for x in hx {
            for z in hz {
                let common = x.iter().filter(|q| z.contains(q)).count();
                if common % 2 != 0 {
                    return Err(CodeError::CssStructure("H_X and H_Z are not orthogonal"));
                }
            }
        }
        let k = logical_x.len();
        Self::new(name, n, k, stabilizers, logical_x, logical_z)
    }

    /// Name of the code family instance.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of physical data qubits.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of logical qubits.
    pub fn k(&self) -> usize {
        self.k
    }

    /// Stabilizer generators.
    pub fn stabilizers(&self) -> &[PauliString] {
        &self.stabilizers
    }

    /// Logical X operators (one per logical qubit).
    pub fn logical_x(&self) -> &[PauliString] {
        &self.logical_x
    }

    /// Logical Z operators (one per logical qubit).
    pub fn logical_z(&self) -> &[PauliString] {
        &self.logical_z
    }

    /// Declare which logical single-qubit Clifford gates this code implements
    /// transversally (verified for the built-in codes by tests).
    pub fn with_transversal_gates(mut self, gates: &[LKind]) -> Self {
        self.transversal = gates.to_vec();
        self
    }

    /// The declared transversal single-qubit logical gates.
    pub fn transversal_gates(&self) -> &[LKind] {
        &self.transversal
    }

    /// Whether `kind` is declared transversal for this code.
    pub fn supports_transversal(&self, kind: LKind) -> bool {
        self.transversal.contains(&kind)
    }

    /// Whether every stabilizer is a pure X or pure Z operator (a CSS code).
    pub fn is_css(&self) -> bool {
        self.stabilizers.iter().all(|s| {
            let has_x = (0..self.n).any(|q| s.x(q));
            let has_z = (0..self.n).any(|q| s.z(q));
            !(has_x && has_z)
        })
    }

    /// The X-type stabilizers (all pure X), in order.
    pub fn x_stabilizers(&self) -> Vec<&PauliString> {
        self.stabilizers
            .iter()
            .filter(|s| (0..self.n).any(|q| s.x(q)) && !(0..self.n).any(|q| s.z(q)))
            .collect()
    }

    /// The Z-type stabilizers (all pure Z), in order.
    pub fn z_stabilizers(&self) -> Vec<&PauliString> {
        self.stabilizers
            .iter()
            .filter(|s| (0..self.n).any(|q| s.z(q)) && !(0..self.n).any(|q| s.x(q)))
            .collect()
    }

    /// Validate all structural properties.
    pub fn validate(&self) -> Result<(), CodeError> {
        if self.k > self.n {
            return Err(CodeError::TooManyLogical {
                n: self.n,
                k: self.k,
            });
        }
        if self.stabilizers.len() != self.n - self.k {
            return Err(CodeError::StabilizerCount {
                n: self.n,
                k: self.k,
                count: self.stabilizers.len(),
            });
        }
        if self.logical_x.len() != self.k || self.logical_z.len() != self.k {
            return Err(CodeError::CssStructure(
                "need exactly k logical X and k logical Z operators",
            ));
        }
        for (i, s) in self.stabilizers.iter().enumerate() {
            if s.num_qubits() != self.n {
                return Err(CodeError::LengthMismatch {
                    what: "stabilizer",
                    index: i,
                });
            }
            if !s.is_hermitian() {
                return Err(CodeError::NonHermitianStabilizer { index: i });
            }
        }
        for (i, l) in self
            .logical_x
            .iter()
            .chain(self.logical_z.iter())
            .enumerate()
        {
            if l.num_qubits() != self.n {
                return Err(CodeError::LengthMismatch {
                    what: "logical operator",
                    index: i,
                });
            }
            if !l.is_hermitian() {
                return Err(CodeError::NonHermitianStabilizer { index: i });
            }
        }
        for a in 0..self.stabilizers.len() {
            for b in (a + 1)..self.stabilizers.len() {
                if !self.stabilizers[a].commutes_with(&self.stabilizers[b]) {
                    return Err(CodeError::AntiCommuting { a, b });
                }
            }
        }
        let mut basis = Gf2Basis::new(2 * self.n.div_ceil(64));
        for s in &self.stabilizers {
            let mut v = s.x_bits().to_vec();
            v.extend_from_slice(s.z_bits());
            basis.insert(v);
        }
        if basis.rank() != self.stabilizers.len() {
            return Err(CodeError::DependentStabilizers {
                rank: basis.rank(),
                expected: self.stabilizers.len(),
            });
        }
        for (i, l) in self.logical_x.iter().enumerate() {
            for (j, s) in self.stabilizers.iter().enumerate() {
                if !l.commutes_with(s) {
                    return Err(CodeError::LogicalCommutesWithStabilizer {
                        logical: i,
                        stabilizer: j,
                    });
                }
            }
        }
        for (i, l) in self.logical_z.iter().enumerate() {
            for (j, s) in self.stabilizers.iter().enumerate() {
                if !l.commutes_with(s) {
                    return Err(CodeError::LogicalCommutesWithStabilizer {
                        logical: i + self.k,
                        stabilizer: j,
                    });
                }
            }
        }
        for i in 0..self.k {
            for j in 0..self.k {
                let want_anticommute = i == j;
                let xz = !self.logical_x[i].commutes_with(&self.logical_z[j]);
                if xz != want_anticommute {
                    return Err(CodeError::BadLogicalRelations { a: i, b: j });
                }
                let xx = !self.logical_x[i].commutes_with(&self.logical_x[j]);
                let zz = !self.logical_z[i].commutes_with(&self.logical_z[j]);
                if xx || zz {
                    return Err(CodeError::BadLogicalRelations { a: i, b: j });
                }
            }
        }
        // Logical X operators must be independent modulo the stabilizer group.
        let mut with_x = basis.clone();
        for l in &self.logical_x {
            let mut v = l.x_bits().to_vec();
            v.extend_from_slice(l.z_bits());
            if !with_x.insert(v) {
                return Err(CodeError::BadLogicalRelations { a: 0, b: 0 });
            }
        }
        Ok(())
    }

    /// Whether a Pauli operator commutes with every stabilizer.
    pub fn has_trivial_syndrome(&self, p: &PauliString) -> bool {
        self.stabilizers.iter().all(|s| p.commutes_with(s))
    }

    /// Whether `p` is an element of the stabilizer group (up to phase).
    pub fn in_stabilizer_group(&self, p: &PauliString) -> bool {
        let mut basis = Gf2Basis::new(2 * self.n.div_ceil(64));
        for s in &self.stabilizers {
            let mut v = s.x_bits().to_vec();
            v.extend_from_slice(s.z_bits());
            basis.insert(v);
        }
        let mut v = p.x_bits().to_vec();
        v.extend_from_slice(p.z_bits());
        basis.contains(&v)
    }

    /// Whether `p` is a non-trivial logical operator (trivial syndrome but not
    /// in the stabilizer group).
    pub fn is_logical(&self, p: &PauliString) -> bool {
        !p.is_identity() && self.has_trivial_syndrome(p) && !self.in_stabilizer_group(p)
    }

    /// Exact minimum distance by brute-force search over error weights up to
    /// `max_weight` (returns `None` if no logical operator of weight
    /// `<= max_weight` exists, or if `n` is too large to enumerate).
    ///
    /// The search visits Pauli errors of increasing weight; `3^w * C(n, w)`
    /// candidates per weight, so keep `max_weight` small (1–4) for `n` up to a
    /// few dozen.
    pub fn distance_up_to(&self, max_weight: usize) -> Option<usize> {
        let n = self.n;
        if n > 64 {
            return None;
        }
        let stabilizer_basis = {
            let mut basis = Gf2Basis::new(2 * n.div_ceil(64));
            for s in &self.stabilizers {
                let mut v = s.x_bits().to_vec();
                v.extend_from_slice(s.z_bits());
                basis.insert(v);
            }
            basis
        };
        // Non-identity Pauli choices per position.
        let choices = [(true, false), (false, true), (true, true)];
        for w in 1..=max_weight.min(n) {
            let mut positions: Vec<usize> = (0..w).collect();
            'combinations: loop {
                for code in 0..3usize.pow(w as u32) {
                    let mut p = PauliString::identity(n);
                    let mut c = code;
                    for &q in &positions {
                        let (is_x, is_z) = choices[c % 3];
                        c /= 3;
                        let label = match (is_x, is_z) {
                            (true, false) => 'X',
                            (false, true) => 'Z',
                            _ => 'Y',
                        };
                        p.set_label(q, label).ok()?;
                    }
                    if self.has_trivial_syndrome(&p) {
                        let mut v = p.x_bits().to_vec();
                        v.extend_from_slice(p.z_bits());
                        if !stabilizer_basis.contains(&v) {
                            return Some(w);
                        }
                    }
                }
                // Advance to the next combination of positions.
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
        None
    }

    /// Repetition code of length `d`: `n = d`, `k = 1`, `Z_i Z_{i+1}`
    /// stabilizers. It protects against X errors only (quantum distance 1).
    pub fn repetition(d: usize) -> Result<Self, CodeError> {
        assert!(d >= 1, "repetition code needs at least one qubit");
        let mut stabilizers = Vec::new();
        for i in 0..d.saturating_sub(1) {
            let mut labels = vec!['I'; d];
            labels[i] = 'Z';
            labels[i + 1] = 'Z';
            stabilizers.push(PauliString::parse(&labels.iter().collect::<String>())?);
        }
        let logical_x = PauliString::parse(&"X".repeat(d))?;
        let mut z = vec!['I'; d];
        z[0] = 'Z';
        let logical_z = PauliString::parse(&z.iter().collect::<String>())?;
        Ok(Self::new(
            format!("repetition[{d}]"),
            d,
            1,
            stabilizers,
            vec![logical_x],
            vec![logical_z],
        )?
        .with_transversal_gates(&[LKind::X, LKind::Z]))
    }

    /// Steane [[7,1,3]] color code (CSS).
    pub fn steane() -> Result<Self, CodeError> {
        let rows = [[0usize, 2, 4, 6], [1, 2, 5, 6], [3, 4, 5, 6]];
        let x = rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>();
        let z = x.clone();
        let logical_x = PauliString::parse("XXXXXXX")?;
        let logical_z = PauliString::parse("ZZZZZZZ")?;
        Ok(Self::from_css(
            "steane[[7,1,3]]",
            7,
            &x,
            &z,
            vec![logical_x],
            vec![logical_z],
        )?
        .with_transversal_gates(&[LKind::H, LKind::X, LKind::Y, LKind::Z]))
    }

    /// Shor [[9,1,3]] code (CSS).
    pub fn shor() -> Result<Self, CodeError> {
        let hz = vec![
            vec![0usize, 1],
            vec![1, 2],
            vec![3, 4],
            vec![4, 5],
            vec![6, 7],
            vec![7, 8],
        ];
        let hx = vec![vec![0usize, 1, 2, 3, 4, 5], vec![3, 4, 5, 6, 7, 8]];
        let logical_x = PauliString::parse("XXXXXXXXX")?;
        let logical_z = PauliString::parse("ZIIZIIZII")?;
        Ok(Self::from_css(
            "shor[[9,1,3]]",
            9,
            &hx,
            &hz,
            vec![logical_x],
            vec![logical_z],
        )?
        .with_transversal_gates(&[LKind::X, LKind::Z]))
    }

    /// [[4,2,2]] code (CSS): stabilizers `XXXX`, `ZZZZ`.
    pub fn four_two_two() -> Result<Self, CodeError> {
        let hx = vec![vec![0usize, 1, 2, 3]];
        let hz = vec![vec![0usize, 1, 2, 3]];
        let logical_x = vec![PauliString::parse("XXII")?, PauliString::parse("XIXI")?];
        let logical_z = vec![PauliString::parse("IZIZ")?, PauliString::parse("IIZZ")?];
        Self::from_css("four-two-two[[4,2,2]]", 4, &hx, &hz, logical_x, logical_z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_codes_validate() {
        let codes = [
            StabilizerCode::repetition(3).unwrap(),
            StabilizerCode::repetition(5).unwrap(),
            StabilizerCode::steane().unwrap(),
            StabilizerCode::shor().unwrap(),
            StabilizerCode::four_two_two().unwrap(),
        ];
        for code in &codes {
            code.validate().unwrap();
            assert!(code.is_css(), "{} should be CSS", code.name());
            assert_eq!(
                code.x_stabilizers().len() + code.z_stabilizers().len(),
                code.stabilizers().len()
            );
        }
        let steane = StabilizerCode::steane().unwrap();
        assert_eq!((steane.n(), steane.k()), (7, 1));
        assert_eq!(steane.distance_up_to(3), Some(3));
        let shor = StabilizerCode::shor().unwrap();
        assert_eq!(shor.distance_up_to(3), Some(3));
        let four = StabilizerCode::four_two_two().unwrap();
        assert_eq!(four.distance_up_to(2), Some(2));
        let rep3 = StabilizerCode::repetition(3).unwrap();
        assert_eq!(rep3.distance_up_to(1), Some(1));
    }

    #[test]
    fn rejects_invalid_definitions() {
        // Wrong stabilizer count.
        assert!(matches!(
            StabilizerCode::new("bad", 1, 0, vec![], vec![], vec![]),
            Err(CodeError::StabilizerCount { .. })
        ));
        // Anticommuting stabilizers.
        let x2 = PauliString::parse("XI").unwrap();
        let z2 = PauliString::parse("ZI").unwrap();
        assert!(matches!(
            StabilizerCode::new("bad", 2, 0, vec![x2, z2], vec![], vec![]),
            Err(CodeError::AntiCommuting { .. })
        ));
        // Dependent stabilizers.
        let x3 = PauliString::parse("XXX").unwrap();
        let z3 = PauliString::parse("ZZZ").unwrap();
        assert!(matches!(
            StabilizerCode::new(
                "bad",
                3,
                1,
                vec![z3.clone(), z3.clone()],
                vec![x3.clone()],
                vec![z3.clone()]
            ),
            Err(CodeError::DependentStabilizers { .. })
        ));
        let mut code = StabilizerCode::steane().unwrap();
        code.stabilizers[1] = code.stabilizers[0].clone();
        assert!(matches!(
            code.validate(),
            Err(CodeError::DependentStabilizers { .. })
        ));
        // Bad logical relations: X and Z must anticommute, but these commute.
        let xx = PauliString::parse("XX").unwrap();
        let zz = PauliString::parse("ZZ").unwrap();
        assert!(matches!(
            StabilizerCode::new("bad", 2, 1, vec![zz], vec![xx.clone()], vec![xx]),
            Err(CodeError::BadLogicalRelations { .. })
        ));
        // CSS orthogonality.
        assert!(matches!(
            StabilizerCode::from_css("bad", 2, &[vec![0]], &[vec![0]], vec![], vec![]),
            Err(CodeError::CssStructure(_))
        ));
    }

    #[test]
    fn logical_and_stabilizer_membership() {
        let code = StabilizerCode::steane().unwrap();
        assert!(code.in_stabilizer_group(&code.stabilizers()[0]));
        assert!(!code.in_stabilizer_group(&code.logical_x()[0]));
        assert!(code.is_logical(&code.logical_z()[0]));
        assert!(!code.is_logical(&PauliString::identity(7)));
        // A single-qubit error has a non-trivial syndrome and is not logical.
        let e = PauliString::parse("XIIIIII").unwrap();
        assert!(!code.has_trivial_syndrome(&e));
        assert!(!code.is_logical(&e));
    }

    #[test]
    fn gf2_basis_span_membership() {
        let mut b = Gf2Basis::new(1);
        assert!(b.insert(vec![0b1010]));
        assert!(b.insert(vec![0b0101]));
        assert!(!b.insert(vec![0b1111]));
        assert_eq!(b.rank(), 2);
        assert!(b.contains(&[0b1111]));
        assert!(!b.contains(&[0b1000]));
    }
}
