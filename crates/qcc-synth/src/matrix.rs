//! Small dense complex matrices used by the synthesis algorithms.
//!
//! Synthesis internally uses the *kron* basis ordering: for a gate on
//! `(qubit 0, qubit 1, ...)`, qubit 0 is the most significant index bit. This
//! matches [`qcc_core::gate_matrix`] and tensor products. The public synthesis
//! entry points accept simulator (little-endian) matrices and bit-reverse
//! them at the boundary.

use qcc_core::C64;

/// A dense row-major complex matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<C64>,
}

impl Mat {
    /// Allocate a zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![C64::new(0.0, 0.0); rows * cols],
        }
    }

    /// The `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, C64::new(1.0, 0.0));
        }
        m
    }

    /// Build a matrix from a row-major vector of the given dimension.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<C64>) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self { rows, cols, data }
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Borrow the row-major entries.
    pub fn data(&self) -> &[C64] {
        &self.data
    }

    /// Consume the matrix and return its row-major entries.
    pub fn into_data(self) -> Vec<C64> {
        self.data
    }

    /// Get entry `(r, c)`.
    pub fn get(&self, r: usize, c: usize) -> C64 {
        self.data[r * self.cols + c]
    }

    /// Set entry `(r, c)`.
    pub fn set(&mut self, r: usize, c: usize, value: C64) {
        self.data[r * self.cols + c] = value;
    }

    /// Copy a submatrix with half-open row/column ranges.
    pub fn submatrix(&self, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>) -> Self {
        assert!(rows.end <= self.rows && cols.end <= self.cols);
        let mut out = Self::zeros(rows.len(), cols.len());
        for (i, r) in rows.enumerate() {
            for (j, c) in cols.clone().enumerate() {
                out.set(i, j, self.get(r, c));
            }
        }
        out
    }

    /// Matrix product `self * rhs`.
    pub fn mul(&self, rhs: &Mat) -> Mat {
        assert_eq!(self.cols, rhs.rows, "matrix dimension mismatch");
        let mut out = Mat::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                if a.norm_sqr() == 0.0 {
                    continue;
                }
                for j in 0..rhs.cols {
                    let v = out.get(i, j) + a * rhs.get(k, j);
                    out.set(i, j, v);
                }
            }
        }
        out
    }

    /// Conjugate transpose `self†`.
    pub fn adjoint(&self) -> Mat {
        let mut out = Mat::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(j, i, self.get(i, j).conj());
            }
        }
        out
    }

    /// Plain transpose `selfᵀ` (no complex conjugation).
    pub fn transpose(&self) -> Mat {
        let mut out = Mat::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(j, i, self.get(i, j));
            }
        }
        out
    }

    /// Element-wise complex conjugate.
    pub fn conj(&self) -> Mat {
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|z| z.conj()).collect(),
        }
    }

    /// Multiply every entry by a scalar.
    pub fn scale(&self, s: C64) -> Mat {
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|z| *z * s).collect(),
        }
    }

    /// Element-wise difference `self - rhs`.
    pub fn sub(&self, rhs: &Mat) -> Mat {
        assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(a, b)| *a - *b)
                .collect(),
        }
    }

    /// Kronecker product `self ⊗ rhs`.
    pub fn kron(&self, rhs: &Mat) -> Mat {
        let mut out = Mat::zeros(self.rows * rhs.rows, self.cols * rhs.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                let a = self.get(i, j);
                for k in 0..rhs.rows {
                    for l in 0..rhs.cols {
                        out.set(i * rhs.rows + k, j * rhs.cols + l, a * rhs.get(k, l));
                    }
                }
            }
        }
        out
    }

    /// Trace (sum of the diagonal entries).
    pub fn trace(&self) -> C64 {
        assert_eq!(self.rows, self.cols);
        (0..self.rows).map(|i| self.get(i, i)).sum()
    }

    /// Frobenius norm.
    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }

    /// Maximum entry magnitude.
    pub fn max_abs(&self) -> f64 {
        self.data.iter().map(|z| z.norm()).fold(0.0, f64::max)
    }

    /// Largest entry magnitude of `self† self - I` (0 for a unitary matrix).
    pub fn unitarity_error(&self) -> f64 {
        assert_eq!(self.rows, self.cols);
        let n = self.rows;
        let product = self.adjoint().mul(self);
        let mut err: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j {
                    C64::new(1.0, 0.0)
                } else {
                    C64::new(0.0, 0.0)
                };
                err = err.max((product.get(i, j) - target).norm());
            }
        }
        err
    }

    /// Compare two matrices up to a global phase, returning the maximum entry
    /// error after aligning phases.
    pub fn phase_equivalent_error(&self, other: &Mat) -> f64 {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let mut inner = C64::new(0.0, 0.0);
        let mut norm = 0.0;
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            inner += a.conj() * b;
            norm += a.norm_sqr();
        }
        if inner.norm() < 1e-15 || norm < 1e-15 {
            return f64::INFINITY;
        }
        let phase = inner / norm;
        let phase = phase / phase.norm();
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| (b - phase * a).norm())
            .fold(0.0, f64::max)
    }
}

impl std::ops::Index<(usize, usize)> for Mat {
    type Output = C64;

    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        &self.data[r * self.cols + c]
    }
}

impl std::ops::IndexMut<(usize, usize)> for Mat {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        &mut self.data[r * self.cols + c]
    }
}

/// Reverse the low `n` bits of `x`.
pub fn reverse_bits(mut x: usize, n: usize) -> usize {
    let mut r = 0usize;
    for _ in 0..n {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    r
}

/// Convert a `2^n x 2^n` row-major matrix from simulator/little-endian ordering
/// (basis index bit `k` is logical qubit `k`, with qubit 0 the LSB) to the
/// internal kron ordering (logical qubit 0 is the MSB).
///
/// The transform is a simultaneous bit-reversal of rows and columns:
/// `kron[i, j] = lsb[rev(i), rev(j)]`.
pub fn from_lsb_matrix(unitary: &[C64], n: usize) -> Mat {
    let dim = 1usize << n;
    assert_eq!(unitary.len(), dim * dim);
    let mut out = Mat::zeros(dim, dim);
    for i in 0..dim {
        let ri = reverse_bits(i, n);
        for j in 0..dim {
            let rj = reverse_bits(j, n);
            out.set(ri, rj, unitary[i * dim + j]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_reversal_is_an_involution() {
        for n in 0..8 {
            for x in 0..(1usize << n) {
                assert_eq!(reverse_bits(reverse_bits(x, n), n), x);
            }
        }
    }

    #[test]
    fn kron_and_mul() {
        let a = Mat::from_vec(2, 2, vec![C64::new(1.0, 0.0); 4]);
        let b = Mat::from_vec(2, 2, vec![C64::new(2.0, 0.0); 4]);
        let k = a.kron(&b);
        assert_eq!(k.rows(), 4);
        assert_eq!(k.cols(), 4);
        assert!(k.data().iter().all(|z| *z == C64::new(2.0, 0.0)));
        let i = Mat::identity(3);
        assert_eq!(i.mul(&i), i);
    }

    #[test]
    fn bit_reversal_maps_cx_to_kron_cx() {
        // Simulator matrix of cx(qubit 0 -> qubit 1) with qubit 0 as LSB:
        // |01> -> |11>, so entry (row 3, col 1) = 1.
        let mut lsb = vec![C64::new(0.0, 0.0); 16];
        lsb[0] = C64::new(1.0, 0.0);
        lsb[3 * 4 + 1] = C64::new(1.0, 0.0);
        lsb[2 * 4 + 2] = C64::new(1.0, 0.0);
        lsb[4 + 3] = C64::new(1.0, 0.0);
        let m = from_lsb_matrix(&lsb, 2);
        assert_eq!(m[(3, 2)], C64::new(1.0, 0.0));
        assert!(m.unitarity_error() < 1e-14);
    }
}
