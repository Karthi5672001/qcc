//! Single-qubit matrix helpers: 2x2 multiplication and ZYZ / U3 extraction.

use qcc_core::C64;

/// A 2x2 complex matrix, row-major.
pub type M2 = [[C64; 2]; 2];

/// Multiply two 2x2 matrices (`a * b`, i.e. apply `b` first).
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

/// Decompose a 2x2 unitary into `U3(theta, phi, lambda)` up to a global phase.
///
/// Uses the identity `U3(t, p, l) ≃ Rz(p) Ry(t) Rz(l)` (equal up to global
/// phase). The matrix is first normalised to `SU(2)` by dividing by the
/// square root of its determinant, then the ZYZ angles are read off. `theta`
/// is returned in `[0, pi]`.
pub fn unitary_to_u3(u: &M2) -> (f64, f64, f64) {
    let det = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let inv = C64::new(1.0, 0.0) / det.sqrt();
    // V = Rz(phi) Ry(theta) Rz(lambda), with
    //   V[0][0] = e^{-i(p+l)/2} cos(t/2),  V[0][1] = -e^{-i(p-l)/2} sin(t/2)
    //   V[1][0] = e^{ i(p-l)/2} sin(t/2),  V[1][1] = e^{ i(p+l)/2} cos(t/2)
    let a = u[0][0] * inv;
    let b = u[1][0] * inv;
    let d = u[1][1] * inv;
    const EPS: f64 = 1e-12;
    let theta = 2.0 * b.norm().atan2(a.norm());
    if b.norm() <= EPS {
        // Diagonal: theta = 0, V = diag(e^{-i(p+l)/2}, e^{i(p+l)/2}).
        (0.0, 2.0 * d.arg(), 0.0)
    } else if a.norm() <= EPS {
        // Anti-diagonal: theta = pi, V[1][0] = e^{i(p-l)/2}.
        (std::f64::consts::PI, 2.0 * b.arg(), 0.0)
    } else {
        let arg_d = d.arg();
        let arg_b = b.arg();
        (theta, arg_d + arg_b, arg_d - arg_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_core::{GateKind, GateMatrix, gate_matrix};

    fn assert_equiv_up_to_phase(u: &M2, v: &M2) {
        let mut inner = C64::new(0.0, 0.0);
        for r in 0..2 {
            for c in 0..2 {
                inner += u[r][c].conj() * v[r][c];
            }
        }
        let phase = inner / inner.norm();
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
        let GateMatrix::One(v) = gate_matrix(GateKind::U3, &[t, p, l]) else {
            unreachable!()
        };
        assert_equiv_up_to_phase(u, &v);
    }

    #[test]
    fn round_trips_every_named_single_qubit_gate() {
        for kind in GateKind::ALL {
            if kind.arity() != 1 {
                continue;
            }
            match kind {
                GateKind::U3 => {
                    for (t, p, l) in [
                        (0.3, 0.2, 0.1),
                        (std::f64::consts::PI, 0.5, -1.0),
                        (1.2, -2.0, 3.0),
                    ] {
                        let GateMatrix::One(m) = gate_matrix(kind, &[t, p, l]) else {
                            unreachable!()
                        };
                        round_trip(&m);
                    }
                }
                GateKind::Rx | GateKind::Ry | GateKind::Rz => {
                    for theta in [0.0, 0.5, -1.7, std::f64::consts::PI] {
                        let GateMatrix::One(m) = gate_matrix(kind, &[theta]) else {
                            unreachable!()
                        };
                        round_trip(&m);
                    }
                }
                _ => {
                    let GateMatrix::One(m) = gate_matrix(kind, &[]) else {
                        unreachable!()
                    };
                    round_trip(&m);
                }
            }
        }
    }

    #[test]
    fn round_trips_products_of_gates() {
        let mut u = identity2();
        let kinds = [
            (GateKind::H, &[][..]),
            (GateKind::Rz, &[0.4][..]),
            (GateKind::Rx, &[1.3][..]),
            (GateKind::U3, &[0.9, -0.4, 2.2][..]),
            (GateKind::Tdg, &[][..]),
        ];
        for (i, (kind, params)) in kinds.iter().enumerate() {
            let GateMatrix::One(m) = gate_matrix(*kind, params) else {
                unreachable!()
            };
            // Alternate multiplication on the left and right to get a generic
            // unitary that is not a single named gate.
            if i % 2 == 0 {
                u = mul2(&m, &u);
            } else {
                u = mul2(&u, &m);
            }
            round_trip(&u);
        }
    }
}
