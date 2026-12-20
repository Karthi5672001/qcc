//! Quantum Shannon decomposition for arbitrary n-qubit unitaries.
//!
//! The recursion applies the cosine-sine decomposition (CSD), demultiplexes
//! the two side multiplexors, and implements the three multiplexed rotations
//! with a Gray-code CNOT network. Two-qubit subproblems are handed to the
//! optimal KAK synthesiser in [`crate::kak`].

use crate::kak::kak_ops_mat;
use crate::linalg::{csd, unitary_eig};
use crate::matrix::Mat;
use crate::one_qubit::{M2, unitary_to_u3};
use crate::{LOne, LOp, SynthError};
use qcc_core::C64;

fn demux(u0: &Mat, u1: &Mat) -> Result<(Mat, Mat, Vec<C64>), SynthError> {
    if u0.rows() != u0.cols() || u0.rows() != u1.rows() || u0.cols() != u1.cols() {
        return Err(SynthError::Numerical("demux dimension mismatch"));
    }
    let m = u0.rows();
    let product = u0.mul(&u1.adjoint());
    let (lam, q) = unitary_eig(&product, 1e-8)?;
    let mut dinv = Mat::zeros(m, m);
    for (j, &z) in lam.iter().enumerate() {
        let d = 0.5 * z.arg();
        dinv.set(j, j, C64::new(d.cos(), -d.sin()));
    }
    // W = D† Q† U0.
    let w = dinv.mul(&q.adjoint()).mul(u0);
    Ok((q, w, lam))
}

#[derive(Clone, Copy)]
enum UcrKind {
    Ry,
    Rz,
}

fn ucr_ops(kind: UcrKind, angles: &[f64], k: usize) -> Vec<LOp> {
    let n = 1usize << k;
    assert_eq!(angles.len(), n);
    let mut c = angles.to_vec();
    let mut h = 1usize;
    while h < n {
        let mut i = 0usize;
        while i < n {
            for j in 0..h {
                let a = c[i + j];
                let b = c[i + j + h];
                c[i + j] = a + b;
                c[i + j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
    let inv_n = 1.0 / n as f64;
    for value in c.iter_mut() {
        *value *= inv_n;
    }
    let gate = |angle: f64| match kind {
        UcrKind::Ry => LOne::Ry(angle),
        UcrKind::Rz => LOne::Rz(angle),
    };
    if angles.windows(2).all(|w| (w[1] - w[0]).abs() <= 1e-12) {
        if angles[0].abs() > 1e-13 {
            return vec![LOp::One {
                q: 0,
                gate: gate(angles[0]),
            }];
        }
        return Vec::new();
    }
    let mut ops = Vec::with_capacity(3 * n);
    if c[0].abs() > 1e-13 {
        ops.push(LOp::One {
            q: 0,
            gate: gate(c[0]),
        });
    }
    for i in 1..n {
        let b = i.trailing_zeros() as usize;
        let p = k - 1 - b;
        ops.push(LOp::Cx {
            ctrl: 1 + p,
            targ: 0,
        });
        let idx = i ^ (i >> 1);
        if c[idx].abs() > 1e-13 {
            ops.push(LOp::One {
                q: 0,
                gate: gate(c[idx]),
            });
        }
    }
    for i in (1..n).rev() {
        let b = i.trailing_zeros() as usize;
        let p = k - 1 - b;
        ops.push(LOp::Cx {
            ctrl: 1 + p,
            targ: 0,
        });
    }
    ops
}

fn shift_ops(ops: Vec<LOp>, offset: usize) -> Vec<LOp> {
    ops.into_iter()
        .map(|op| match op {
            LOp::One { q, gate } => LOp::One {
                q: q + offset,
                gate,
            },
            LOp::Cx { ctrl, targ } => LOp::Cx {
                ctrl: ctrl + offset,
                targ: targ + offset,
            },
        })
        .collect()
}

/// Synthesize an `n`-qubit unitary (kron convention, row-major) into logical
/// operations. Uses KAK at the two-qubit base case.
pub(crate) fn qsd_ops(u: &Mat) -> Result<Vec<LOp>, SynthError> {
    let dim = u.rows();
    if dim != u.cols() || dim == 0 || !dim.is_power_of_two() {
        return Err(SynthError::Numerical(
            "QSD requires a power-of-two square matrix",
        ));
    }
    let n = dim.trailing_zeros() as usize;
    if u.phase_equivalent_error(&Mat::identity(dim)) < 1e-12 {
        return Ok(Vec::new());
    }
    if n == 1 {
        let m2: M2 = [[u.get(0, 0), u.get(0, 1)], [u.get(1, 0), u.get(1, 1)]];
        let (t, p, l) = unitary_to_u3(&m2);
        return Ok(vec![LOp::One {
            q: 0,
            gate: LOne::U3(t, p, l),
        }]);
    }
    if n == 2 {
        let (ops, _decomp, _cx) = kak_ops_mat(u)?;
        return Ok(ops);
    }

    let decomp = csd(u)?;
    let (vw, ww, lam_w) = demux(&decomp.w0, &decomp.w1)?;
    let (vr, wr, lam_r) = demux(&decomp.v0, &decomp.v1)?;
    let k = n - 1;
    let rz_r: Vec<f64> = lam_r.iter().map(|z| -z.arg()).collect();
    let rz_w: Vec<f64> = lam_w.iter().map(|z| -z.arg()).collect();
    let ry_center: Vec<f64> = decomp.thetas.iter().map(|&t| 2.0 * t).collect();

    let mut ops = Vec::new();
    // Time order is right-to-left in
    // (I⊗Vw)(Dw⊕Dw†)(I⊗Ww) · Ry_mux · (I⊗Vr)(Dr⊕Dr†)(I⊗Wr).
    ops.extend(shift_ops(qsd_ops(&wr)?, 1));
    ops.extend(ucr_ops(UcrKind::Rz, &rz_r, k));
    ops.extend(shift_ops(qsd_ops(&vr)?, 1));
    ops.extend(ucr_ops(UcrKind::Ry, &ry_center, k));
    ops.extend(shift_ops(qsd_ops(&ww)?, 1));
    ops.extend(ucr_ops(UcrKind::Rz, &rz_w, k));
    ops.extend(shift_ops(qsd_ops(&vw)?, 1));
    Ok(ops)
}
