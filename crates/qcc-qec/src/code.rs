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

    /// Build a CSS code from parity-check matrices, computing its logical
    /// operators automatically.
    ///
    /// `hx` and `hz` list the qubit support of each X and Z stabilizer row.
    /// The matrices must be orthogonal (`H_X H_Z^T = 0` over GF(2)). Logical Z
    /// operators are representative vectors of `ker(H_X) / rowspace(H_Z)`,
    /// logical X operators of `ker(H_Z) / rowspace(H_X)`, then paired so that
    /// `X_i` anticommutes with `Z_i` and commutes with every other generator.
    pub fn from_css_matrices(
        name: impl Into<String>,
        n: usize,
        hx: &[Vec<usize>],
        hz: &[Vec<usize>],
    ) -> Result<Self, CodeError> {
        use crate::gf2;
        let hx_bits = rows_to_bits(hx, n);
        let hz_bits = rows_to_bits(hz, n);
        for x in &hx_bits {
            for z in &hz_bits {
                let parity = x
                    .iter()
                    .zip(z.iter())
                    .map(|(a, b)| (a & b).count_ones())
                    .sum::<u32>()
                    % 2;
                if parity != 0 {
                    return Err(CodeError::CssStructure("H_X and H_Z are not orthogonal"));
                }
            }
        }
        let kernel_x = gf2::nullspace(&hx_bits, n);
        let kernel_z = gf2::nullspace(&hz_bits, n);
        let (rowspace_x, _) = gf2::rref(hx_bits);
        let (rowspace_z, _) = gf2::rref(hz_bits);

        let mut span_z = rowspace_z.clone();
        let mut z_quotient: Vec<Vec<u64>> = Vec::new();
        for v in &kernel_x {
            if !gf2::in_span(&span_z, v) {
                span_z.push(v.clone());
                z_quotient.push(v.clone());
            }
        }
        let mut span_x = rowspace_x.clone();
        let mut x_quotient: Vec<Vec<u64>> = Vec::new();
        for v in &kernel_z {
            if !gf2::in_span(&span_x, v) {
                span_x.push(v.clone());
                x_quotient.push(v.clone());
            }
        }
        let k = z_quotient.len();
        if x_quotient.len() != k {
            return Err(CodeError::CssStructure(
                "X and Z logical quotient spaces have different dimensions",
            ));
        }

        // Pairing matrix S[i][j] = <X_i, Z_j> (X_i has only X support, Z_j only
        // Z support, so this is the ordinary GF(2) dot product).
        let words = gf2::words_for(k.max(1));
        let mut pairing = vec![0u64; k * words];
        for (i, x) in x_quotient.iter().enumerate() {
            for (j, z) in z_quotient.iter().enumerate() {
                let parity = x
                    .iter()
                    .zip(z.iter())
                    .map(|(a, b)| (a & b).count_ones())
                    .sum::<u32>()
                    % 2;
                if parity == 1 {
                    pairing[i * words + j / 64] |= 1 << (j % 64);
                }
            }
        }
        let pairing_rows: Vec<Vec<u64>> = (0..k)
            .map(|i| pairing[i * words..(i + 1) * words].to_vec())
            .collect();
        let inv = gf2::inverse(&pairing_rows, k).ok_or(CodeError::CssStructure(
            "logical pairing matrix is singular",
        ))?;

        // Z'_b = sum_c inv[c][b] Z_c.
        let mut logical_z_vectors: Vec<Vec<u64>> = Vec::with_capacity(k);
        for b in 0..k {
            let mut v = vec![0u64; gf2::words_for(n)];
            for (c_idx, z) in z_quotient.iter().enumerate() {
                if gf2::bit(&inv[c_idx], b) {
                    gf2::xor_into(&mut v, z);
                }
            }
            logical_z_vectors.push(v);
        }

        let zero = vec![0u64; gf2::words_for(n)];
        let mut stabilizers = Vec::with_capacity(hx.len() + hz.len());
        for row in hx {
            stabilizers.push(pauli_from_xz(&row_bits(row, n), &zero, n)?);
        }
        for row in hz {
            stabilizers.push(pauli_from_xz(&zero, &row_bits(row, n), n)?);
        }
        let logical_x: Vec<PauliString> = x_quotient
            .iter()
            .map(|v| pauli_from_xz(v, &zero, n))
            .collect::<Result<_, _>>()?;
        let logical_z: Vec<PauliString> = logical_z_vectors
            .iter()
            .map(|v| pauli_from_xz(&zero, v, n))
            .collect::<Result<_, _>>()?;
        // The supplied matrices may have dependent rows; keep a basis.
        let mut basis = Gf2Basis::new(2 * n.div_ceil(64));
        let mut independent = Vec::with_capacity(stabilizers.len());
        for s in stabilizers {
            let mut v = s.x_bits().to_vec();
            v.extend_from_slice(s.z_bits());
            if basis.insert(v) {
                independent.push(s);
            }
        }
        Self::new(name, n, k, independent, logical_x, logical_z)
    }

    /// Hypergraph product code of two classical parity-check matrices.
    ///
    /// `h1` is an `m1 x n1` binary matrix (rows are the support of each check)
    /// and `h2` is `m2 x n2`. The quantum code has `n1*n2 + m1*m2` qubits and
    /// `k = k1*k2 + k1^T*k2^T` logical qubits, where `k_i = n_i - rank(h_i)`
    /// and `k_i^T = m_i - rank(h_i)`.
    pub fn hypergraph_product(
        name: impl Into<String>,
        h1: &[Vec<usize>],
        n1: usize,
        h2: &[Vec<usize>],
        n2: usize,
    ) -> Result<Self, CodeError> {
        let m1 = h1.len();
        let m2 = h2.len();
        let n_v = n1 * n2;
        let n = n_v + m1 * m2;
        let mut hx: Vec<Vec<usize>> = Vec::with_capacity(m1 * n2);
        for (f1, h1_row) in h1.iter().enumerate() {
            for v2 in 0..n2 {
                let mut row = Vec::new();
                for &v1 in h1_row {
                    row.push(v1 * n2 + v2);
                }
                for (f2, col) in h2.iter().enumerate() {
                    if col.contains(&v2) {
                        row.push(n_v + f1 * m2 + f2);
                    }
                }
                row.sort_unstable();
                row.dedup();
                hx.push(row);
            }
        }
        let mut hz: Vec<Vec<usize>> = Vec::with_capacity(n1 * m2);
        for v1 in 0..n1 {
            for (f2, h2_row) in h2.iter().enumerate() {
                let mut row = Vec::new();
                for &v2 in h2_row {
                    row.push(v1 * n2 + v2);
                }
                for (f1, col) in h1.iter().enumerate() {
                    if col.contains(&v1) {
                        row.push(n_v + f1 * m2 + f2);
                    }
                }
                row.sort_unstable();
                row.dedup();
                hz.push(row);
            }
        }
        Self::from_css_matrices(name, n, &hx, &hz)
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

fn row_bits(row: &[usize], n: usize) -> Vec<u64> {
    let mut v = vec![0u64; crate::gf2::words_for(n)];
    for &q in row {
        if q < n {
            crate::gf2::set_bit(&mut v, q);
        }
    }
    v
}

fn rows_to_bits(rows: &[Vec<usize>], n: usize) -> Vec<Vec<u64>> {
    rows.iter().map(|row| row_bits(row, n)).collect()
}

fn pauli_from_xz(x: &[u64], z: &[u64], n: usize) -> Result<PauliString, CodeError> {
    let mut p = PauliString::identity(n);
    for q in 0..n {
        let (xb, zb) = (crate::gf2::bit(x, q), crate::gf2::bit(z, q));
        if xb || zb {
            let label = match (xb, zb) {
                (true, false) => 'X',
                (false, true) => 'Z',
                _ => 'Y',
            };
            p.set_label(q, label)?;
        }
    }
    Ok(p)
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

    fn cycle_matrix(n: usize) -> Vec<Vec<usize>> {
        (0..n)
            .map(|i| {
                let mut row = vec![i, (i + 1) % n];
                row.sort_unstable();
                row
            })
            .collect()
    }

    #[test]
    fn css_matrices_compute_logicals() {
        let steane_rows = vec![vec![0usize, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
        let steane =
            StabilizerCode::from_css_matrices("steane-auto", 7, &steane_rows, &steane_rows)
                .unwrap();
        assert_eq!(steane.k(), 1);
        assert_eq!(steane.distance_up_to(3), Some(3));
        steane.validate().unwrap();

        let four = StabilizerCode::from_css_matrices(
            "four",
            4,
            &[vec![0usize, 1, 2, 3]],
            &[vec![0usize, 1, 2, 3]],
        )
        .unwrap();
        assert_eq!(four.k(), 2);
        assert_eq!(four.distance_up_to(2), Some(2));
        four.validate().unwrap();

        assert!(matches!(
            StabilizerCode::from_css_matrices("bad", 2, &[vec![0]], &[vec![0]]),
            Err(CodeError::CssStructure(_))
        ));
    }

    #[test]
    fn hypergraph_product_toric_and_small_codes() {
        let cycle3 = cycle_matrix(3);
        let toric =
            StabilizerCode::hypergraph_product("toric[[18,2,3]]", &cycle3, 3, &cycle3, 3).unwrap();
        assert_eq!(toric.n(), 18);
        assert_eq!(toric.k(), 2);
        assert!(toric.is_css());
        assert_eq!(toric.distance_up_to(3), Some(3));
        toric.validate().unwrap();

        let h1 = vec![vec![0usize, 1, 2]];
        let h2 = vec![vec![0usize, 1]];
        let small = StabilizerCode::hypergraph_product("hgp-small", &h1, 3, &h2, 2).unwrap();
        assert_eq!(small.n(), 7);
        assert_eq!(small.k(), 2);
        small.validate().unwrap();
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
