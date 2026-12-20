//! Single-qubit synthesis: ZYZ / U3 extraction.

use qcc_core::C64;

/// A 2x2 complex matrix, row-major.
pub type M2 = [[C64; 2]; 2];

/// Multiply two 2x2 matrices (`a * b`, apply `b` first).
pub fn mul2(a: &M2, b: &M2) -> M2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// The 2x2 identity matrix.
pub fn identity2() -> M2 {
    [
        [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
        [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
    ]
}

/// Decompose a 2x2 unitary into `U3(theta, phi, lambda)` up to global phase.
///
/// The matrix is normalised to `SU(2)` by dividing by a square root of its
/// determinant, then ZYZ angles are read off. `theta` is in `[0, pi]`.
pub fn unitary_to_u3(u: &M2) -> (f64, f64, f64) {
    let det = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let inv = C64::new(1.0, 0.0) / det.sqrt();
    let a = u[0][0] * inv;
    let b = u[1][0] * inv;
    let d = u[1][1] * inv;
    const EPS: f64 = 1e-12;
    let theta = 2.0 * b.norm().atan2(a.norm());
    if b.norm() <= EPS {
        (0.0, 2.0 * d.arg(), 0.0)
    } else if a.norm() <= EPS {
        (std::f64::consts::PI, 2.0 * b.arg(), 0.0)
    } else {
        let arg_d = d.arg();
        let arg_b = b.arg();
        (theta, arg_d + arg_b, arg_d - arg_b)
    }
}

/// Evaluate `U3(theta, phi, lambda)` in the core gate convention (without the
/// global phase).
pub fn u3_matrix(theta: f64, phi: f64, lambda: f64) -> M2 {
    let (s, c) = (theta * 0.5).sin_cos();
    let (sp, cp) = phi.sin_cos();
    let (sl, cl) = lambda.sin_cos();
    let e_l = C64::new(cl, sl);
    let e_p = C64::new(cp, sp);
    [[C64::new(c, 0.0), -(e_l * s)], [e_p * s, e_p * e_l * c]]
}

/// Whether a 2x2 matrix equals the identity up to a global phase.
pub fn is_identity_up_to_phase(u: &M2, tol: f64) -> bool {
    let trace = u[0][0] + u[1][1];
    let n = trace.norm();
    if n < 1e-15 {
        return false;
    }
    let phase = trace / n;
    let mut max_err: f64 = 0.0;
    for (r, row) in u.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            let target = if r == c { phase } else { C64::new(0.0, 0.0) };
            max_err = max_err.max((*value - target).norm());
        }
    }
    max_err <= tol
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_core::{GateKind, GateMatrix, gate_matrix};

    fn mat2_from_core(m: [[C64; 2]; 2]) -> M2 {
        m
    }

    fn assert_equiv_up_to_phase(u: &M2, v: &M2) {
        let mut inner = C64::new(0.0, 0.0);
        let mut norm = 0.0;
        for r in 0..2 {
            for c in 0..2 {
                inner += u[r][c].conj() * v[r][c];
                norm += u[r][c].norm_sqr();
            }
        }
        let phase = inner / norm;
        let phase = phase / phase.norm();
        let mut max_err: f64 = 0.0;
        for r in 0..2 {
            for c in 0..2 {
                max_err = max_err.max((v[r][c] - phase * u[r][c]).norm());
            }
        }
        assert!(max_err < 1e-9, "max error {max_err:e}");
    }

    fn round_trip(u: &M2) {
        let (t, p, l) = unitary_to_u3(u);
        assert!((0.0..=std::f64::consts::PI).contains(&t));
        assert_equiv_up_to_phase(u, &u3_matrix(t, p, l));
    }

    #[test]
    fn round_trips_named_one_qubit_gates() {
        for kind in GateKind::ALL {
            if kind.arity() != 1 {
                continue;
            }
            match kind {
                GateKind::U3 => {
                    for params in [
                        [0.3, 0.2, 0.1],
                        [std::f64::consts::PI, 0.5, -1.0],
                        [1.2, -2.0, 3.0],
                    ] {
                        let GateMatrix::One(m) = gate_matrix(kind, &params) else {
                            unreachable!()
                        };
                        round_trip(&mat2_from_core(m));
                    }
                }
                GateKind::Rx | GateKind::Ry | GateKind::Rz => {
                    for theta in [0.0, 0.5, -1.7, std::f64::consts::PI] {
                        let GateMatrix::One(m) = gate_matrix(kind, &[theta]) else {
                            unreachable!()
                        };
                        round_trip(&mat2_from_core(m));
                    }
                }
                _ => {
                    let GateMatrix::One(m) = gate_matrix(kind, &[]) else {
                        unreachable!()
                    };
                    round_trip(&mat2_from_core(m));
                }
            }
        }
    }

    #[test]
    fn u3_decomposes_products() {
        let mut u = identity2();
        let gates = [
            (GateKind::H, &[][..]),
            (GateKind::Rz, &[0.4][..]),
            (GateKind::Rx, &[1.3][..]),
            (GateKind::U3, &[0.9, -0.4, 2.2][..]),
            (GateKind::Tdg, &[][..]),
        ];
        for (i, (kind, params)) in gates.iter().enumerate() {
            let GateMatrix::One(m) = gate_matrix(*kind, params) else {
                unreachable!()
            };
            let m = mat2_from_core(m);
            if i % 2 == 0 {
                u = mul2(&m, &u);
            } else {
                u = mul2(&u, &m);
            }
            round_trip(&u);
        }
    }
}
