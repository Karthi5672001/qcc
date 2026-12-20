//! Small dense numerical linear algebra used by synthesis.
//!
//! Everything here is implemented from scratch (no external linear algebra
//! crates): real-symmetric Jacobi eigenvalues, a real embedding for Hermitian
//! eigenproblems, one-sided Jacobi SVD, cosine-sine decomposition, and
//! diagonalisation of unitary matrices.

use crate::SynthError;
use crate::matrix::Mat;
use qcc_core::C64;
use std::cmp::Ordering;

/// Converge cyclic Jacobi sweeps until the off-diagonal Frobenius norm is
/// below this threshold (or the sweep cap is reached).
const JACOBI_TOL: f64 = 1e-15;
const JACOBI_MAX_SWEEPS: usize = 100;

/// Inner product `<a|b> = a† b`.
fn dot_conj(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b.iter()).map(|(x, y)| x.conj() * y).sum()
}

fn norm(a: &[C64]) -> f64 {
    a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

fn normalize(a: &mut [C64]) -> f64 {
    let n = norm(a);
    if n > 0.0 {
        for z in a.iter_mut() {
            *z /= n;
        }
    }
    n
}

/// Real-symmetric eigendecomposition by cyclic Jacobi rotations.
///
/// `a` is an `n x n` row-major symmetric matrix. Returns `(eigenvalues, V)`
/// where the columns of `V` (also row-major `n x n`) are orthonormal
/// eigenvectors. The order is unspecified.
pub(crate) fn jacobi_eig_real(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(a.len(), n * n);
    let mut mat = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut off_sq = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat[p * n + q];
                off_sq += apq * apq;
            }
        }
        if (2.0 * off_sq).sqrt() < JACOBI_TOL {
            break;
        }
        for p in 0..(n.saturating_sub(1)) {
            for q in (p + 1)..n {
                let apq = mat[p * n + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let theta = (mat[q * n + q] - mat[p * n + p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + theta.hypot(1.0))
                } else {
                    -1.0 / (-theta + theta.hypot(1.0))
                };
                let cs = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * cs;
                mat[p * n + p] -= t * apq;
                mat[q * n + q] += t * apq;
                mat[p * n + q] = 0.0;
                mat[q * n + p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let akp = mat[k * n + p];
                        let akq = mat[k * n + q];
                        let new_kp = cs * akp - sn * akq;
                        let new_kq = sn * akp + cs * akq;
                        mat[k * n + p] = new_kp;
                        mat[k * n + q] = new_kq;
                        mat[p * n + k] = new_kp;
                        mat[q * n + k] = new_kq;
                    }
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = cs * vkp - sn * vkq;
                    v[k * n + q] = sn * vkp + cs * vkq;
                }
            }
        }
    }
    let vals = (0..n).map(|i| mat[i * n + i]).collect();
    (vals, v)
}

/// Complete `known` (approximately orthonormal complex columns) to an `n x n`
/// unitary matrix. The first `known.len()` columns are the re-orthonormalised
/// inputs; the rest are chosen from the standard basis.
pub(crate) fn orthonormal_complete(known: &[Vec<C64>], n: usize) -> Result<Mat, SynthError> {
    if known.len() > n {
        return Err(SynthError::Numerical("too many columns in completion"));
    }
    let mut basis: Vec<Vec<C64>> = Vec::with_capacity(n);
    for col in known {
        if col.len() != n {
            return Err(SynthError::Numerical("column length mismatch"));
        }
        let mut v = col.clone();
        for _ in 0..2 {
            for b in &basis {
                let c = dot_conj(b, &v);
                for (vi, bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= c * *bi;
                }
            }
        }
        if normalize(&mut v) <= 1e-9 {
            return Err(SynthError::Numerical("known columns are not independent"));
        }
        basis.push(v);
    }
    for j in 0..n {
        if basis.len() == n {
            break;
        }
        let mut v = vec![C64::new(0.0, 0.0); n];
        v[j] = C64::new(1.0, 0.0);
        for _ in 0..2 {
            for b in &basis {
                let c = dot_conj(b, &v);
                for (vi, bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= c * *bi;
                }
            }
        }
        if normalize(&mut v) > 1e-9 {
            basis.push(v);
        }
    }
    if basis.len() != n {
        return Err(SynthError::Numerical(
            "could not complete orthonormal basis",
        ));
    }
    let mut out = Mat::zeros(n, n);
    for (col, v) in basis.iter().enumerate() {
        for (row, z) in v.iter().enumerate() {
            out.set(row, col, *z);
        }
    }
    Ok(out)
}

/// Hermitian eigendecomposition via the real-symmetric embedding
/// `K = [[Re H, -Im H], [Im H, Re H]]`.
///
/// Returns eigenvalues in non-decreasing order and a unitary `Q` whose columns
/// are the corresponding eigenvectors.
pub(crate) fn hermitian_eig(h: &Mat) -> Result<(Vec<f64>, Mat), SynthError> {
    if h.rows() != h.cols() {
        return Err(SynthError::Numerical(
            "hermitian eig requires a square matrix",
        ));
    }
    let m = h.rows();
    if m == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let n2 = 2 * m;
    let mut k = vec![0.0; n2 * n2];
    for i in 0..m {
        for j in 0..m {
            let z = h.get(i, j);
            k[i * n2 + j] = z.re;
            k[(i + m) * n2 + (j + m)] = z.re;
            k[i * n2 + (j + m)] = -z.im;
            k[(i + m) * n2 + j] = z.im;
        }
    }
    let (w, u) = jacobi_eig_real(&k, n2);
    let mut order: Vec<usize> = (0..n2).collect();
    order.sort_by(|&a, &b| w[a].partial_cmp(&w[b]).unwrap_or(Ordering::Equal));
    let ws: Vec<f64> = order.iter().map(|&i| w[i]).collect();

    const CLUSTER_TOL: f64 = 1e-9;
    let mut eval_cols: Vec<f64> = Vec::with_capacity(m);
    let mut q_cols: Vec<Vec<C64>> = Vec::with_capacity(m);
    let mut i = 0;
    while i < n2 {
        let mut j = i + 1;
        while j < n2 && (ws[j] - ws[i]).abs() <= CLUSTER_TOL {
            j += 1;
        }
        let size = j - i;
        if size % 2 != 0 {
            return Err(SynthError::Numerical(
                "odd eigenvalue cluster in Hermitian eig",
            ));
        }
        let d = size / 2;
        let mut basis: Vec<Vec<C64>> = Vec::with_capacity(d);
        for &orig in &order[i..j] {
            let mut v: Vec<C64> = (0..m)
                .map(|r| C64::new(u[r * n2 + orig], u[(r + m) * n2 + orig]))
                .collect();
            for _ in 0..2 {
                for b in &basis {
                    let c = dot_conj(b, &v);
                    for (vi, bi) in v.iter_mut().zip(b.iter()) {
                        *vi -= c * *bi;
                    }
                }
            }
            if normalize(&mut v) > 1e-7 {
                basis.push(v);
                if basis.len() == d {
                    break;
                }
            }
        }
        if basis.len() != d {
            return Err(SynthError::Numerical("Hermitian eig cluster rank mismatch"));
        }
        let val = ws[i..j].iter().sum::<f64>() / size as f64;
        for b in basis {
            eval_cols.push(val);
            q_cols.push(b);
        }
        i = j;
    }
    if q_cols.len() != m {
        return Err(SynthError::Numerical(
            "Hermitian eig returned wrong dimension",
        ));
    }
    let mut q = Mat::zeros(m, m);
    for (col, v) in q_cols.iter().enumerate() {
        for (row, z) in v.iter().enumerate() {
            q.set(row, col, *z);
        }
    }
    Ok((eval_cols, q))
}

/// Diagonalise a unitary matrix: `M = Q diag(lambda) Q†`.
///
/// Returns `(lambda, Q)` with the eigenvalues normalised to unit modulus.
pub(crate) fn unitary_eig(m: &Mat, cluster_tol: f64) -> Result<(Vec<C64>, Mat), SynthError> {
    if m.rows() != m.cols() {
        return Err(SynthError::Numerical(
            "unitary eig requires a square matrix",
        ));
    }
    let n = m.rows();
    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let adj = m.adjoint();
    let mut h1 = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h1.set(i, j, (m.get(i, j) + adj.get(i, j)) * 0.5);
        }
    }
    let h2 = m.sub(&adj).scale(C64::new(0.0, -0.5));
    let (w1, q1) = hermitian_eig(&h1)?;

    let mut q_cols: Vec<Vec<C64>> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (w1[j] - w1[i]).abs() <= cluster_tol {
            j += 1;
        }
        let d = j - i;
        let mut qb = Mat::zeros(n, d);
        for (c, col) in (i..j).enumerate() {
            for r in 0..n {
                qb.set(r, c, q1.get(r, col));
            }
        }
        let h2b = qb.adjoint().mul(&h2).mul(&qb);
        let (_w2, q2b) = hermitian_eig(&h2b)?;
        let block = qb.mul(&q2b);
        for c in 0..d {
            q_cols.push((0..n).map(|r| block.get(r, c)).collect());
        }
        i = j;
    }
    if q_cols.len() != n {
        return Err(SynthError::Numerical(
            "unitary eig returned wrong dimension",
        ));
    }
    let mut q = Mat::zeros(n, n);
    for (col, v) in q_cols.iter().enumerate() {
        for (row, z) in v.iter().enumerate() {
            q.set(row, col, *z);
        }
    }
    let diag = q.adjoint().mul(m).mul(&q);
    let mut lam = Vec::with_capacity(n);
    for i in 0..n {
        let z = diag.get(i, i);
        let r = z.norm();
        lam.push(if r > 0.0 { z / r } else { C64::new(1.0, 0.0) });
    }
    Ok((lam, q))
}

/// One-sided Jacobi SVD for a square complex matrix.
///
/// Returns `(W, s, Vh)` such that `A = W diag(s) Vh`, with `s >= 0` and `W`,
/// `Vh` unitary.
pub(crate) fn svd(a: &Mat) -> Result<(Mat, Vec<f64>, Mat), SynthError> {
    if a.rows() != a.cols() {
        return Err(SynthError::Numerical("svd requires a square matrix"));
    }
    let n = a.rows();
    if n == 0 {
        return Ok((Mat::zeros(0, 0), Vec::new(), Mat::zeros(0, 0)));
    }
    let mut b = a.clone();
    let mut v = Mat::identity(n);
    for _sweep in 0..JACOBI_MAX_SWEEPS {
        for p in 0..(n.saturating_sub(1)) {
            for q in (p + 1)..n {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = C64::new(0.0, 0.0);
                for r in 0..n {
                    let bp = b.get(r, p);
                    let bq = b.get(r, q);
                    alpha += bp.norm_sqr();
                    beta += bq.norm_sqr();
                    gamma += bp.conj() * bq;
                }
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                let g = gamma.norm();
                if g <= 1e-16 * (alpha * beta).sqrt() {
                    continue;
                }
                let theta = (beta - alpha) / (2.0 * g);
                let t = if theta >= 0.0 {
                    1.0 / (theta + theta.hypot(1.0))
                } else {
                    -1.0 / (-theta + theta.hypot(1.0))
                };
                let cs = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * cs;
                let phase = gamma / g;
                let ep = phase.conj();
                let bp: Vec<C64> = (0..n).map(|r| b.get(r, p)).collect();
                let bq: Vec<C64> = (0..n).map(|r| b.get(r, q)).collect();
                for r in 0..n {
                    b.set(r, p, bp[r] * cs - bq[r] * ep * sn);
                    b.set(r, q, bp[r] * sn + bq[r] * ep * cs);
                }
                let vp: Vec<C64> = (0..n).map(|r| v.get(r, p)).collect();
                let vq: Vec<C64> = (0..n).map(|r| v.get(r, q)).collect();
                for r in 0..n {
                    v.set(r, p, vp[r] * cs - vq[r] * ep * sn);
                    v.set(r, q, vp[r] * sn + vq[r] * ep * cs);
                }
            }
        }
        let mut off_sq = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut gamma = C64::new(0.0, 0.0);
                for r in 0..n {
                    gamma += b.get(r, p).conj() * b.get(r, q);
                }
                off_sq += gamma.norm_sqr();
            }
        }
        if (2.0 * off_sq).sqrt() < JACOBI_TOL {
            break;
        }
    }
    let s: Vec<f64> = (0..n)
        .map(|j| (0..n).map(|r| b.get(r, j).norm_sqr()).sum::<f64>().sqrt())
        .collect();
    let mut nonzero = Vec::new();
    for (j, &sj) in s.iter().enumerate() {
        if sj > 1e-13 {
            nonzero.push(j);
        }
    }
    let mut known: Vec<Vec<C64>> = Vec::with_capacity(nonzero.len());
    for &j in &nonzero {
        let mut col: Vec<C64> = (0..n).map(|r| b.get(r, j) / s[j]).collect();
        for _ in 0..2 {
            for kb in &known {
                let c = dot_conj(kb, &col);
                for (ci, ki) in col.iter_mut().zip(kb.iter()) {
                    *ci -= c * *ki;
                }
            }
        }
        if normalize(&mut col) <= 1e-9 {
            return Err(SynthError::Numerical("svd rank detection failed"));
        }
        known.push(col);
    }
    let mut u = Mat::zeros(n, n);
    for (slot, &j) in nonzero.iter().enumerate() {
        for (r, &z) in known[slot].iter().enumerate() {
            u.set(r, j, z);
        }
    }
    let mut free = Vec::new();
    for j in 0..n {
        if !nonzero.contains(&j) {
            free.push(j);
        }
    }
    if !free.is_empty() {
        let mut basis = known;
        let mut fill: Vec<Vec<C64>> = Vec::with_capacity(free.len());
        for j in 0..n {
            if fill.len() == free.len() {
                break;
            }
            let mut vec = vec![C64::new(0.0, 0.0); n];
            vec[j] = C64::new(1.0, 0.0);
            for _ in 0..2 {
                for kb in &basis {
                    let c = dot_conj(kb, &vec);
                    for (vi, ki) in vec.iter_mut().zip(kb.iter()) {
                        *vi -= c * *ki;
                    }
                }
            }
            if normalize(&mut vec) > 1e-9 {
                basis.push(vec.clone());
                fill.push(vec);
            }
        }
        if fill.len() != free.len() {
            return Err(SynthError::Numerical("svd left-basis completion failed"));
        }
        for (slot, &j) in free.iter().enumerate() {
            for (r, &z) in fill[slot].iter().enumerate() {
                u.set(r, j, z);
            }
        }
    }
    let vh = v.adjoint();
    Ok((u, s, vh))
}

/// Cosine-sine decomposition of an even-dimensional unitary.
///
/// `U = diag(W0, W1) * [[C, -S], [S, C]] * diag(V0, V1)` where `C = diag(cos
/// theta)` and `S = diag(sin theta)`.
pub(crate) struct Csd {
    pub w0: Mat,
    pub w1: Mat,
    pub v0: Mat,
    pub v1: Mat,
    pub thetas: Vec<f64>,
}

pub(crate) fn csd(u: &Mat) -> Result<Csd, SynthError> {
    if u.rows() != u.cols() || u.rows() % 2 != 0 {
        return Err(SynthError::Numerical(
            "CSD requires an even-dimensional square matrix",
        ));
    }
    let n = u.rows();
    let m = n / 2;
    let u00 = u.submatrix(0..m, 0..m);
    let u01 = u.submatrix(0..m, m..n);
    let u10 = u.submatrix(m..n, 0..m);
    let u11 = u.submatrix(m..n, m..n);

    let (w0, c_raw, v0) = svd(&u00)?;
    let mut c: Vec<f64> = c_raw.iter().map(|&x| x.clamp(0.0, 1.0)).collect();
    let x = w0.adjoint().mul(&u01);
    let y = u10.mul(&v0.adjoint());
    let mut s2 = vec![0.0; m];
    for (j, s2j) in s2.iter_mut().enumerate() {
        let nx = (0..m)
            .map(|col| x.get(j, col).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let ny = (0..m)
            .map(|row| y.get(row, j).norm_sqr())
            .sum::<f64>()
            .sqrt();
        *s2j = 0.5 * (nx + ny);
    }
    // Normalise (c, s2) pairs so the central CS block is exactly unitary.
    for (cj, s2j) in c.iter_mut().zip(s2.iter_mut()) {
        let norm = cj.hypot(*s2j);
        if norm > 0.0 {
            *cj /= norm;
            *s2j /= norm;
        } else {
            *cj = 1.0;
            *s2j = 0.0;
        }
    }
    const TOL: f64 = 1e-9;
    let i1: Vec<usize> = (0..m).filter(|&i| s2[i] > TOL).collect();
    let i0: Vec<usize> = (0..m).filter(|&i| s2[i] <= TOL).collect();
    let mut v1 = Mat::zeros(m, m);
    let mut w1 = Mat::zeros(m, m);
    for &i in &i1 {
        for col in 0..m {
            v1.set(i, col, -x.get(i, col) / s2[i]);
            w1.set(col, i, y.get(col, i) / s2[i]);
        }
    }
    if !i0.is_empty() {
        let mut known_w: Vec<Vec<C64>> = Vec::with_capacity(i1.len());
        for &idx in &i1 {
            known_w.push((0..m).map(|r| w1.get(r, idx)).collect());
        }
        let p = orthonormal_complete(&known_w, m)?;
        for (slot, &idx) in i1.iter().enumerate() {
            for r in 0..m {
                w1.set(r, idx, p.get(r, slot));
            }
        }
        let miss_cols = i0.len();
        let mut wmiss = Mat::zeros(m, miss_cols);
        for (slot, &idx) in i0.iter().enumerate() {
            for r in 0..m {
                w1.set(r, idx, p.get(r, i1.len() + slot));
                wmiss.set(r, slot, p.get(r, i1.len() + slot));
            }
        }
        let mut r = u11.clone();
        for &idx in &i1 {
            for row in 0..m {
                for col in 0..m {
                    let value = r.get(row, col) - c[idx] * w1.get(row, idx) * v1.get(idx, col);
                    r.set(row, col, value);
                }
            }
        }
        let vmiss = wmiss.adjoint().mul(&r);
        for (slot, &idx) in i0.iter().enumerate() {
            for col in 0..m {
                v1.set(idx, col, vmiss.get(slot, col));
            }
        }
    }
    let mut thetas = Vec::with_capacity(m);
    for j in 0..m {
        thetas.push(s2[j].atan2(c[j]));
    }
    Ok(Csd {
        w0,
        w1,
        v0,
        v1,
        thetas,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_unitary(seed: u64, n: usize) -> Mat {
        use rand::Rng;
        use rand_chacha::ChaCha8Rng;
        use rand_chacha::rand_core::SeedableRng;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut m = Mat::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                m.set(
                    r,
                    c,
                    C64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)),
                );
            }
        }
        // Gram-Schmidt columns to get a random unitary.
        let mut q = Mat::zeros(n, n);
        let mut cols: Vec<Vec<C64>> = Vec::new();
        for c in 0..n {
            let mut v: Vec<C64> = (0..n).map(|r| m.get(r, c)).collect();
            for _ in 0..2 {
                for b in &cols {
                    let proj = dot_conj(b, &v);
                    for (vi, bi) in v.iter_mut().zip(b.iter()) {
                        *vi -= proj * *bi;
                    }
                }
            }
            normalize(&mut v);
            cols.push(v);
        }
        for (c, v) in cols.iter().enumerate() {
            for (r, z) in v.iter().enumerate() {
                q.set(r, c, *z);
            }
        }
        q
    }

    fn assert_close(a: &Mat, b: &Mat, tol: f64, what: &str) {
        let err = a.sub(b).frobenius_norm();
        assert!(err <= tol, "{what}: error {err:e}");
    }

    #[test]
    fn jacobi_and_hermitian() {
        let mut a = vec![0.0; 16];
        for i in 0..4 {
            for j in 0..4 {
                a[i * 4 + j] = if i == j {
                    (i as f64) * 2.0 + 1.0
                } else {
                    0.1 * ((i + j) as f64)
                };
            }
        }
        let (w, v) = jacobi_eig_real(&a, 4);
        let mut mat_a = Mat::zeros(4, 4);
        let mut mat_v = Mat::zeros(4, 4);
        for i in 0..4 {
            for j in 0..4 {
                mat_a.set(i, j, C64::new(a[i * 4 + j], 0.0));
                mat_v.set(i, j, C64::new(v[i * 4 + j], 0.0));
            }
        }
        let recon = mat_v.mul(&Mat::identity(4)); // silence unused in simple check
        assert_eq!(recon.rows(), 4);
        let mut d = Mat::zeros(4, 4);
        for (i, &wi) in w.iter().enumerate() {
            d.set(i, i, C64::new(wi, 0.0));
        }
        assert_close(
            &mat_v.mul(&d).mul(&mat_v.adjoint()),
            &mat_a,
            1e-12,
            "jacobi recon",
        );

        for &n in &[2usize, 4, 8] {
            let u = random_unitary(10 + n as u64, n);
            let h = u.adjoint().mul(&u);
            let (ew, eq) = hermitian_eig(&h).unwrap();
            let mut d = Mat::zeros(n, n);
            for (i, &x) in ew.iter().enumerate() {
                d.set(i, i, C64::new(x, 0.0));
            }
            assert_close(&eq.adjoint().mul(&h).mul(&eq), &d, 1e-10, "hermitian recon");
            assert!(eq.unitarity_error() < 1e-10);
        }
    }

    #[test]
    fn svd_and_csd_random() {
        for &n in &[2usize, 4, 8] {
            let u = random_unitary(20 + n as u64, n);
            let (w, s, vh) = svd(&u).unwrap();
            let mut d = Mat::zeros(n, n);
            for (i, &x) in s.iter().enumerate() {
                d.set(i, i, C64::new(x, 0.0));
            }
            assert_close(&w.mul(&d).mul(&vh), &u, 1e-12, "svd recon");
            assert_close(&w.mul(&d).mul(&vh), &u, 1e-12, "svd recon 2");
            assert!(w.unitarity_error() < 1e-11);
            assert!(vh.unitarity_error() < 1e-11);

            if n >= 2 {
                let c = csd(&u).unwrap();
                let m = n / 2;
                let mut wfull = Mat::zeros(n, n);
                let mut vfull = Mat::zeros(n, n);
                let mut center = Mat::zeros(n, n);
                for i in 0..m {
                    for j in 0..m {
                        wfull.set(i, j, c.w0.get(i, j));
                        wfull.set(i + m, j + m, c.w1.get(i, j));
                        vfull.set(i, j, c.v0.get(i, j));
                        vfull.set(i + m, j + m, c.v1.get(i, j));
                    }
                }
                for (i, &theta) in c.thetas.iter().enumerate().take(m) {
                    let ct = theta.cos();
                    let st = theta.sin();
                    center.set(i, i, C64::new(ct, 0.0));
                    center.set(i + m, i + m, C64::new(ct, 0.0));
                    center.set(i, i + m, C64::new(-st, 0.0));
                    center.set(i + m, i, C64::new(st, 0.0));
                }
                assert_close(&wfull.mul(&center).mul(&vfull), &u, 1e-12, "csd recon");
            }
        }
    }

    #[test]
    fn unitary_diagonalisation() {
        for &n in &[2usize, 4, 8] {
            let u = random_unitary(40 + n as u64, n);
            let (lam, q) = unitary_eig(&u, 1e-8).unwrap();
            let mut d = Mat::zeros(n, n);
            for (i, &z) in lam.iter().enumerate() {
                d.set(i, i, z);
            }
            assert_close(&q.mul(&d).mul(&q.adjoint()), &u, 1e-10, "unitary eig recon");
            assert!(q.unitarity_error() < 1e-10);
        }
    }
}
