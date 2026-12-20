//! Two-qubit synthesis via the KAK / Cartan decomposition.
//!
//! Any two-qubit unitary is decomposed as
//!
//! `U ≃ (L1 ⊗ L2) · exp(i(a XX + b YY + c ZZ)) · (R1 ⊗ R2)`
//!
//! and the canonical interaction is emitted with the optimal number of CX
//! gates: 0, 1, 2, or 3 depending on its Weyl-chamber coordinates.

use crate::linalg::jacobi_eig_real;
use crate::matrix::Mat;
use crate::one_qubit::{M2, identity2, is_identity_up_to_phase, mul2, unitary_to_u3};
use crate::{LOne, LOp, SynthError};
use qcc_core::C64;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn mat_i() -> M2 {
    identity2()
}
fn mat_x() -> M2 {
    [[c(0.0, 0.0), c(1.0, 0.0)], [c(1.0, 0.0), c(0.0, 0.0)]]
}
fn mat_y() -> M2 {
    [[c(0.0, 0.0), c(0.0, -1.0)], [c(0.0, 1.0), c(0.0, 0.0)]]
}
fn mat_z() -> M2 {
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(-1.0, 0.0)]]
}
fn mat_h() -> M2 {
    [
        [c(FRAC_1_SQRT_2, 0.0), c(FRAC_1_SQRT_2, 0.0)],
        [c(FRAC_1_SQRT_2, 0.0), c(-FRAC_1_SQRT_2, 0.0)],
    ]
}
fn mat_sdg() -> M2 {
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(0.0, -1.0)]]
}
fn mat_rx(t: f64) -> M2 {
    let (s, co) = (t * 0.5).sin_cos();
    [[c(co, 0.0), c(0.0, -s)], [c(0.0, -s), c(co, 0.0)]]
}
fn mat_ry(t: f64) -> M2 {
    let (s, co) = (t * 0.5).sin_cos();
    [[c(co, 0.0), c(-s, 0.0)], [c(s, 0.0), c(co, 0.0)]]
}
fn mat_rz(t: f64) -> M2 {
    let (s, co) = (t * 0.5).sin_cos();
    [[c(co, -s), c(0.0, 0.0)], [c(0.0, 0.0), c(co, s)]]
}
fn dagger2(m: &M2) -> M2 {
    [
        [m[0][0].conj(), m[1][0].conj()],
        [m[0][1].conj(), m[1][1].conj()],
    ]
}

/// Result of the KAK decomposition in the kron basis convention (logical
/// qubit 0 is the first tensor factor / MSB).
#[derive(Clone, Debug)]
pub struct KakDecomposition {
    /// Weyl coordinates: `U ≃ (L1⊗L2) exp(i(a XX + b YY + c ZZ)) (R1⊗R2)`.
    pub a: f64,
    /// Second Weyl coordinate (see [`KakDecomposition::a`]).
    pub b: f64,
    /// Third Weyl coordinate (see [`KakDecomposition::a`]).
    pub c: f64,
    /// Local factor on logical qubit 0 before the interaction.
    pub left0: M2,
    /// Local factor on logical qubit 1 before the interaction.
    pub left1: M2,
    /// Local factor on logical qubit 0 after the interaction.
    pub right0: M2,
    /// Local factor on logical qubit 1 after the interaction.
    pub right1: M2,
}

fn magic_basis() -> Mat {
    let h = FRAC_1_SQRT_2;
    let z = c(0.0, 0.0);
    let mut b = Mat::zeros(4, 4);
    let rows = [
        [c(h, 0.0), z, z, c(0.0, h)],
        [z, c(0.0, h), c(h, 0.0), z],
        [z, c(0.0, h), c(-h, 0.0), z],
        [c(h, 0.0), z, z, c(0.0, -h)],
    ];
    for (r, row) in rows.iter().enumerate() {
        for (col, z) in row.iter().enumerate() {
            b.set(r, col, *z);
        }
    }
    b
}

fn determinant(m: &Mat) -> C64 {
    let n = m.rows();
    assert_eq!(n, m.cols());
    let mut a = m.data().to_vec();
    let mut det = c(1.0, 0.0);
    for col in 0..n {
        let mut pivot = col;
        for r in (col + 1)..n {
            if a[r * n + col].norm() > a[pivot * n + col].norm() {
                pivot = r;
            }
        }
        let p = a[pivot * n + col];
        if p.norm() == 0.0 {
            return c(0.0, 0.0);
        }
        if pivot != col {
            for j in 0..n {
                a.swap(col * n + j, pivot * n + j);
            }
            det = -det;
        }
        det *= p;
        for r in (col + 1)..n {
            let factor = a[r * n + col] / p;
            if factor.norm() == 0.0 {
                continue;
            }
            for j in col..n {
                let value = a[r * n + j] - factor * a[col * n + j];
                a[r * n + j] = value;
            }
        }
    }
    det
}

fn real_part(m: &Mat) -> Vec<f64> {
    m.data().iter().map(|z| z.re).collect()
}

fn from_real(v: &[f64], n: usize) -> Mat {
    Mat::from_vec(n, n, v.iter().map(|&x| c(x, 0.0)).collect())
}

/// Factor a local 2-qubit unitary `L1 ⊗ L2` into its 2x2 factors using a
/// rank-1 pivot of the reshuffled matrix.
fn factor_local(m: &Mat) -> (M2, M2) {
    let mut best = 0.0;
    let (mut a0, mut b0, mut c0, mut d0) = (0usize, 0usize, 0usize, 0usize);
    for a in 0..2 {
        for b in 0..2 {
            for cc in 0..2 {
                for d in 0..2 {
                    let v = m.get(2 * a + b, 2 * cc + d).norm_sqr();
                    if v > best {
                        best = v;
                        a0 = a;
                        b0 = b;
                        c0 = cc;
                        d0 = d;
                    }
                }
            }
        }
    }
    let pivot = m.get(2 * a0 + b0, 2 * c0 + d0);
    let mut l1 = [[c(0.0, 0.0); 2]; 2];
    let mut l2 = [[c(0.0, 0.0); 2]; 2];
    for (a, row) in l1.iter_mut().enumerate() {
        for (cc, z) in row.iter_mut().enumerate() {
            *z = m.get(2 * a + b0, 2 * cc + d0);
        }
    }
    for (b, row) in l2.iter_mut().enumerate() {
        for (d, z) in row.iter_mut().enumerate() {
            *z = m.get(2 * a0 + b, 2 * c0 + d) / pivot;
        }
    }
    (l1, l2)
}

fn real_orth_diag(nmat: &Mat) -> (Mat, [C64; 4]) {
    let a = real_part(nmat);
    let (vals, q1_vec) = jacobi_eig_real(&a, 4);
    let q1 = from_real(&q1_vec, 4);
    let bim_vec: Vec<f64> = nmat.data().iter().map(|z| z.im).collect();
    let bim = from_real(&bim_vec, 4);

    // Diagonalise the imaginary part only inside each eigenspace of the real
    // part. Since Re(N) and Im(N) commute, this yields a common orthogonal
    // diagonalisation even when one part is degenerate.
    let mut order: Vec<usize> = (0..4).collect();
    order.sort_by(|&i, &j| {
        vals[i]
            .partial_cmp(&vals[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cols: Vec<Vec<C64>> = Vec::with_capacity(4);
    let mut i = 0;
    while i < 4 {
        let mut j = i + 1;
        while j < 4 && (vals[order[j]] - vals[order[i]]).abs() <= 1e-9 {
            j += 1;
        }
        let d = j - i;
        let mut qb = Mat::zeros(4, d);
        for (c, &orig) in order[i..j].iter().enumerate() {
            for r in 0..4 {
                qb.set(r, c, q1.get(r, orig));
            }
        }
        let block = if d == 1 {
            qb
        } else {
            let btb = qb.adjoint().mul(&bim).mul(&qb);
            let btb_real: Vec<f64> = btb.data().iter().map(|z| z.re).collect();
            let (_, q2_vec) = jacobi_eig_real(&btb_real, d);
            let q2 = from_real(&q2_vec, d);
            qb.mul(&q2)
        };
        for c in 0..d {
            cols.push((0..4).map(|r| block.get(r, c)).collect());
        }
        i = j;
    }
    let mut q = Mat::zeros(4, 4);
    for (c, col) in cols.iter().enumerate() {
        for (r, z) in col.iter().enumerate() {
            q.set(r, c, *z);
        }
    }
    let transformed = q.transpose().mul(nmat).mul(&q);
    let lam = [
        transformed.get(0, 0),
        transformed.get(1, 1),
        transformed.get(2, 2),
        transformed.get(3, 3),
    ];
    if determinant(&q).re < 0.0 {
        for r in 0..4 {
            q.set(r, 0, -q.get(r, 0));
        }
    }
    (q, lam)
}

/// Decompose a 4x4 matrix (row-major, kron basis convention) with KAK.
pub fn kak_decompose(unitary: &[C64]) -> Result<KakDecomposition, SynthError> {
    if unitary.len() != 16 {
        return Err(SynthError::DimensionMismatch {
            qubits: 2,
            elements: unitary.len(),
        });
    }
    let mat = Mat::from_vec(4, 4, unitary.to_vec());
    let err = mat.unitarity_error();
    if err > 1e-7 {
        return Err(SynthError::NotUnitary { error: err });
    }
    kak_decompose_mat(&mat)
}

pub(crate) fn kak_decompose_mat(u: &Mat) -> Result<KakDecomposition, SynthError> {
    if u.rows() != 4 || u.cols() != 4 {
        return Err(SynthError::Numerical("KAK requires a 4x4 matrix"));
    }
    let det = determinant(u);
    let mut root = det.sqrt().sqrt();
    if root.norm() == 0.0 {
        return Err(SynthError::NotUnitary {
            error: f64::INFINITY,
        });
    }
    root = c(1.0, 0.0) / root;
    let us = u.scale(root);
    let b = magic_basis();
    let bd = b.adjoint();
    let m = bd.mul(&us).mul(&b);
    let nmat = m.transpose().mul(&m);
    let (q, lam) = real_orth_diag(&nmat);

    let mut d = [c(0.0, 0.0); 4];
    for k in 0..4 {
        d[k] = lam[k].sqrt();
    }
    let det_d = d[0] * d[1] * d[2] * d[3];
    if det_d.re < 0.0 {
        d[0] = -d[0];
    }
    let mut dinv_mat = Mat::zeros(4, 4);
    for (k, &dk) in d.iter().enumerate() {
        dinv_mat.set(k, k, c(1.0, 0.0) / dk);
    }
    let o2 = q.transpose();
    let o1_full = m.mul(&q).mul(&dinv_mat);
    let o1 = Mat::from_vec(4, 4, o1_full.data().iter().map(|z| c(z.re, 0.0)).collect());
    let lmat = b.mul(&o1).mul(&bd);
    let rmat = b.mul(&o2).mul(&bd);
    let (left0, left1) = factor_local(&lmat);
    let (right0, right1) = factor_local(&rmat);

    let mut mu = [0.0f64; 4];
    for k in 0..4 {
        mu[k] = d[k].arg();
    }
    let sum: f64 = mu.iter().sum();
    let wrap = (sum / (2.0 * PI)).round();
    mu[3] -= 2.0 * PI * wrap;
    let a = (mu[0] + mu[1]) * 0.5;
    let b_coord = (mu[1] + mu[3]) * 0.5;
    let c_coord = (mu[0] + mu[3]) * 0.5;
    Ok(KakDecomposition {
        a,
        b: b_coord,
        c: c_coord,
        left0,
        left1,
        right0,
        right1,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoordKind {
    Local,
    Special,
    Other,
}

fn analyze_coord(x: f64, tol: f64) -> (CoordKind, i32) {
    let q = x / FRAC_PI_2;
    let k = q.floor();
    let f = q - k;
    if f < tol || f > 1.0 - tol {
        let shift = if f < tol { k } else { k + 1.0 };
        (CoordKind::Local, shift as i32)
    } else if (f - 0.5).abs() < tol {
        (CoordKind::Special, k as i32)
    } else {
        (CoordKind::Other, 0)
    }
}

#[derive(Clone, Copy)]
enum Raw2 {
    One(usize, M2),
    Cx(usize, usize),
}

fn op1(q: usize, m: M2) -> Raw2 {
    Raw2::One(q, m)
}

fn opcx(ctrl: usize, targ: usize) -> Raw2 {
    Raw2::Cx(ctrl, targ)
}

fn pauli_factor(kx: i32, ky: i32, kz: i32) -> M2 {
    let mut a = mat_i();
    for (base, k) in [(mat_x(), kx), (mat_y(), ky), (mat_z(), kz)] {
        for _ in 0..k.rem_euclid(4) {
            a = mul2(&base, &a);
        }
    }
    a
}

fn loc_ops(angle: f64) -> [Raw2; 2] {
    let r = mat_rz(angle);
    [op1(0, r), op1(1, r)]
}

fn canonical_ops(a: f64, b: f64, c_coord: f64, tol: f64) -> (Vec<Raw2>, u8) {
    let info = [
        analyze_coord(a, tol),
        analyze_coord(b, tol),
        analyze_coord(c_coord, tol),
    ];
    let kinds = [info[0].0, info[1].0, info[2].0];
    let local_count = kinds.iter().filter(|&&k| k == CoordKind::Local).count();
    let special_count = kinds.iter().filter(|&&k| k == CoordKind::Special).count();
    let class = if local_count == 3 {
        0
    } else if special_count == 1 && local_count == 2 {
        1
    } else if local_count >= 1 {
        2
    } else {
        3
    };
    let mut shifts = [0i32; 3];
    match class {
        0 | 1 => {
            for i in 0..3 {
                shifts[i] = info[i].1;
            }
        }
        2 => {
            for i in 0..3 {
                shifts[i] = if kinds[i] == CoordKind::Local {
                    info[i].1
                } else {
                    0
                };
            }
        }
        _ => {}
    }
    let pauli = pauli_factor(shifts[0], shifts[1], shifts[2]);
    let mut ops = vec![op1(0, pauli), op1(1, pauli)];

    match class {
        0 => {}
        1 => {
            let j = kinds
                .iter()
                .position(|&k| k == CoordKind::Special)
                .unwrap_or(0);
            let h = mat_h();
            let sd = mat_sdg();
            let mut base = vec![
                op1(0, h),
                op1(1, h),
                op1(0, sd),
                op1(1, sd),
                op1(1, h),
                opcx(0, 1),
                op1(1, h),
                op1(0, h),
                op1(1, h),
            ];
            if j == 1 {
                let l = loc_ops(FRAC_PI_2);
                let ld = loc_ops(-FRAC_PI_2);
                base = [&l[..], &base[..], &ld[..]].concat();
            } else if j == 2 {
                let k: [Raw2; 2] = [op1(0, h), op1(1, h)];
                base = [&k[..], &base[..], &k[..]].concat();
            }
            ops.extend(base);
        }
        2 => {
            let j = kinds
                .iter()
                .position(|&k| k == CoordKind::Local)
                .unwrap_or(0);
            let base: Vec<Raw2> = match j {
                2 => {
                    let p = mul2(&mul2(&mat_rz(FRAC_PI_2), &mat_h()), &mat_rz(FRAC_PI_2));
                    let pd = dagger2(&p);
                    vec![
                        op1(0, p),
                        op1(1, p),
                        opcx(0, 1),
                        op1(0, mat_rx(-2.0 * a)),
                        op1(1, mat_rz(-2.0 * b)),
                        opcx(0, 1),
                        op1(0, pd),
                        op1(1, pd),
                    ]
                }
                1 => vec![
                    opcx(0, 1),
                    op1(0, mat_rx(-2.0 * a)),
                    op1(1, mat_rz(-2.0 * c_coord)),
                    opcx(0, 1),
                ],
                _ => {
                    let l = loc_ops(FRAC_PI_2);
                    let ld = loc_ops(-FRAC_PI_2);
                    let core = [
                        opcx(0, 1),
                        op1(0, mat_rx(-2.0 * b)),
                        op1(1, mat_rz(-2.0 * c_coord)),
                        opcx(0, 1),
                    ];
                    [&l[..], &core[..], &ld[..]].concat()
                }
            };
            ops.extend(base);
        }
        _ => {
            ops.extend([
                op1(0, mat_rz(-FRAC_PI_2)),
                opcx(0, 1),
                op1(0, mat_ry(2.0 * a - FRAC_PI_2)),
                op1(1, mat_rz(FRAC_PI_2 - 2.0 * c_coord)),
                opcx(1, 0),
                op1(0, mat_ry(FRAC_PI_2 - 2.0 * b)),
                opcx(0, 1),
                op1(1, mat_rz(FRAC_PI_2)),
            ]);
        }
    }
    (ops, class)
}

fn flush_pending(q: usize, pending: &mut [Option<M2>; 2], out: &mut Vec<Raw2>) {
    if let Some(m) = pending[q].take() {
        if !is_identity_up_to_phase(&m, 1e-12) {
            out.push(op1(q, m));
        }
    }
}

fn fold_ops(ops: &[Raw2]) -> Vec<Raw2> {
    let mut pending: [Option<M2>; 2] = [None, None];
    let mut out = Vec::new();
    let flush_all = |pending: &mut [Option<M2>; 2], out: &mut Vec<Raw2>| {
        flush_pending(0, pending, out);
        flush_pending(1, pending, out);
    };
    for &op in ops {
        match op {
            Raw2::One(q, m) => {
                pending[q] = Some(match pending[q] {
                    Some(prev) => mul2(&m, &prev),
                    None => m,
                });
            }
            Raw2::Cx(ctrl, targ) => {
                flush_all(&mut pending, &mut out);
                out.push(opcx(ctrl, targ));
            }
        }
    }
    flush_all(&mut pending, &mut out);
    out
}

fn raw_to_lops(raw: &[Raw2]) -> Vec<LOp> {
    raw.iter()
        .filter_map(|op| match op {
            Raw2::One(q, m) => {
                if is_identity_up_to_phase(m, 1e-12) {
                    None
                } else {
                    let (t, p, l) = unitary_to_u3(m);
                    Some(LOp::One {
                        q: *q,
                        gate: LOne::U3(t, p, l),
                    })
                }
            }
            Raw2::Cx(ctrl, targ) => Some(LOp::Cx {
                ctrl: *ctrl,
                targ: *targ,
            }),
        })
        .collect()
}

/// Synthesize a 4x4 unitary (kron convention, row-major) into logical 2-qubit
/// operations. Returns the operations, KAK data, and the optimal CX count.
pub(crate) fn kak_ops_mat(u: &Mat) -> Result<(Vec<LOp>, KakDecomposition, usize), SynthError> {
    let decomp = kak_decompose_mat(u)?;
    let (base, class) = canonical_ops(decomp.a, decomp.b, decomp.c, 1e-9);
    let mut all = vec![op1(0, decomp.right0), op1(1, decomp.right1)];
    all.extend(base);
    all.push(op1(0, decomp.left0));
    all.push(op1(1, decomp.left1));
    let folded = fold_ops(&all);
    let cx_count = folded
        .iter()
        .filter(|o| matches!(o, Raw2::Cx(_, _)))
        .count();
    let _ = class;
    Ok((raw_to_lops(&folded), decomp, cx_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn determinant_basic() {
        let i = Mat::identity(4);
        assert!((determinant(&i) - c(1.0, 0.0)).norm() < 1e-15);
        let mut m = Mat::identity(4);
        m.set(0, 1, c(1.0, 0.0));
        assert!((determinant(&m) - c(1.0, 0.0)).norm() < 1e-15);
    }
}
