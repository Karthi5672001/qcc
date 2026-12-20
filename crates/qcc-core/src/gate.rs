//! Gate definitions and matrix conventions.
//!
//! Matrix conventions
//! ------------------
//! * One-qubit gates use the standard computational basis `(|0>, |1>)`.
//! * Two-qubit gates act on operands `(a, b)` where `a` is the *first* operand
//!   and is treated as the high bit of the matrix index: row `r` corresponds to
//!   `2 * bit_a + bit_b`.
//! * `Cx` has control `a` (first operand) and target `b` (second operand).
//! * `U3(theta, phi, lambda)` follows the Qiskit convention:
//!   `[[cos(t/2), -e^{i l} sin(t/2)], [e^{i p} sin(t/2), e^{i(p+l)} cos(t/2)]]`.

use num_complex::Complex64;

/// Complex amplitude type used throughout the compiler.
pub type C64 = Complex64;

const FRAC_1_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// The gate set known to the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u16)]
pub enum GateKind {
    I = 0,
    H = 1,
    X = 2,
    Y = 3,
    Z = 4,
    S = 5,
    Sdg = 6,
    T = 7,
    Tdg = 8,
    Rx = 9,
    Ry = 10,
    Rz = 11,
    U3 = 12,
    Cx = 13,
    Cz = 14,
    Swap = 15,
    Rzz = 16,
}

impl GateKind {
    /// Number of gate kinds.
    pub const COUNT: u16 = 17;

    /// All gate kinds in discriminant order.
    pub const ALL: [GateKind; 17] = [
        GateKind::I,
        GateKind::H,
        GateKind::X,
        GateKind::Y,
        GateKind::Z,
        GateKind::S,
        GateKind::Sdg,
        GateKind::T,
        GateKind::Tdg,
        GateKind::Rx,
        GateKind::Ry,
        GateKind::Rz,
        GateKind::U3,
        GateKind::Cx,
        GateKind::Cz,
        GateKind::Swap,
        GateKind::Rzz,
    ];

    /// Decode a discriminant.
    pub const fn from_u16(v: u16) -> Option<GateKind> {
        Some(match v {
            0 => GateKind::I,
            1 => GateKind::H,
            2 => GateKind::X,
            3 => GateKind::Y,
            4 => GateKind::Z,
            5 => GateKind::S,
            6 => GateKind::Sdg,
            7 => GateKind::T,
            8 => GateKind::Tdg,
            9 => GateKind::Rx,
            10 => GateKind::Ry,
            11 => GateKind::Rz,
            12 => GateKind::U3,
            13 => GateKind::Cx,
            14 => GateKind::Cz,
            15 => GateKind::Swap,
            16 => GateKind::Rzz,
            _ => return None,
        })
    }

    /// Number of qubit operands.
    pub const fn arity(self) -> u8 {
        match self {
            GateKind::Cx | GateKind::Cz | GateKind::Swap | GateKind::Rzz => 2,
            _ => 1,
        }
    }

    /// Number of real parameters.
    pub const fn num_params(self) -> u8 {
        match self {
            GateKind::Rx | GateKind::Ry | GateKind::Rz | GateKind::Rzz => 1,
            GateKind::U3 => 3,
            _ => 0,
        }
    }

    /// Whether this gate belongs to the Clifford group.
    pub const fn is_clifford(self) -> bool {
        matches!(
            self,
            GateKind::I
                | GateKind::H
                | GateKind::X
                | GateKind::Y
                | GateKind::Z
                | GateKind::S
                | GateKind::Sdg
                | GateKind::Cx
                | GateKind::Cz
                | GateKind::Swap
        )
    }

    /// Human-readable name (also used by the QASM frontend later).
    pub const fn name(self) -> &'static str {
        match self {
            GateKind::I => "id",
            GateKind::H => "h",
            GateKind::X => "x",
            GateKind::Y => "y",
            GateKind::Z => "z",
            GateKind::S => "s",
            GateKind::Sdg => "sdg",
            GateKind::T => "t",
            GateKind::Tdg => "tdg",
            GateKind::Rx => "rx",
            GateKind::Ry => "ry",
            GateKind::Rz => "rz",
            GateKind::U3 => "u3",
            GateKind::Cx => "cx",
            GateKind::Cz => "cz",
            GateKind::Swap => "swap",
            GateKind::Rzz => "rzz",
        }
    }
}

#[inline]
fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// Dense matrix of a gate, in one of the two supported arities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GateMatrix {
    One([[C64; 2]; 2]),
    Two([[C64; 4]; 4]),
}

/// Build the dense matrix of `kind` with the given real parameters.
///
/// Panics if `params.len() != kind.num_params()`.
pub fn gate_matrix(kind: GateKind, params: &[f64]) -> GateMatrix {
    assert_eq!(
        params.len(),
        kind.num_params() as usize,
        "gate {} expects {} parameter(s), got {}",
        kind.name(),
        kind.num_params(),
        params.len()
    );

    match kind {
        GateKind::I => GateMatrix::One([[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(1.0, 0.0)]]),
        GateKind::H => GateMatrix::One([
            [c(FRAC_1_SQRT_2, 0.0), c(FRAC_1_SQRT_2, 0.0)],
            [c(FRAC_1_SQRT_2, 0.0), c(-FRAC_1_SQRT_2, 0.0)],
        ]),
        GateKind::X => GateMatrix::One([[c(0.0, 0.0), c(1.0, 0.0)], [c(1.0, 0.0), c(0.0, 0.0)]]),
        GateKind::Y => GateMatrix::One([[c(0.0, 0.0), c(0.0, -1.0)], [c(0.0, 1.0), c(0.0, 0.0)]]),
        GateKind::Z => GateMatrix::One([[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(-1.0, 0.0)]]),
        GateKind::S => GateMatrix::One([[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(0.0, 1.0)]]),
        GateKind::Sdg => GateMatrix::One([[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(0.0, -1.0)]]),
        GateKind::T => GateMatrix::One([
            [c(1.0, 0.0), c(0.0, 0.0)],
            [c(0.0, 0.0), c(FRAC_1_SQRT_2, FRAC_1_SQRT_2)],
        ]),
        GateKind::Tdg => GateMatrix::One([
            [c(1.0, 0.0), c(0.0, 0.0)],
            [c(0.0, 0.0), c(FRAC_1_SQRT_2, -FRAC_1_SQRT_2)],
        ]),
        GateKind::Rx => {
            let (s, co) = (params[0] * 0.5).sin_cos();
            GateMatrix::One([[c(co, 0.0), c(0.0, -s)], [c(0.0, -s), c(co, 0.0)]])
        }
        GateKind::Ry => {
            let (s, co) = (params[0] * 0.5).sin_cos();
            GateMatrix::One([[c(co, 0.0), c(-s, 0.0)], [c(s, 0.0), c(co, 0.0)]])
        }
        GateKind::Rz => {
            let (s, co) = (params[0] * 0.5).sin_cos();
            GateMatrix::One([[c(co, -s), c(0.0, 0.0)], [c(0.0, 0.0), c(co, s)]])
        }
        GateKind::U3 => {
            let (s, co) = (params[0] * 0.5).sin_cos();
            let (sin_p, cos_p) = params[1].sin_cos();
            let (sin_l, cos_l) = params[2].sin_cos();
            let e_l = c(cos_l, sin_l);
            let e_p = c(cos_p, sin_p);
            let e_pl = e_p * e_l;
            GateMatrix::One([[c(co, 0.0), -(e_l * s)], [e_p * s, e_pl * co]])
        }
        GateKind::Cx => {
            let z = c(0.0, 0.0);
            let o = c(1.0, 0.0);
            let mut m = [[z; 4]; 4];
            m[0][0] = o;
            m[1][1] = o;
            m[2][3] = o;
            m[3][2] = o;
            GateMatrix::Two(m)
        }
        GateKind::Cz => {
            let z = c(0.0, 0.0);
            let o = c(1.0, 0.0);
            let mut m = [[z; 4]; 4];
            m[0][0] = o;
            m[1][1] = o;
            m[2][2] = o;
            m[3][3] = c(-1.0, 0.0);
            GateMatrix::Two(m)
        }
        GateKind::Swap => {
            let z = c(0.0, 0.0);
            let o = c(1.0, 0.0);
            let mut m = [[z; 4]; 4];
            m[0][0] = o;
            m[1][2] = o;
            m[2][1] = o;
            m[3][3] = o;
            GateMatrix::Two(m)
        }
        GateKind::Rzz => {
            let (s, co) = (params[0] * 0.5).sin_cos();
            let em = c(co, -s);
            let ep = c(co, s);
            let z = c(0.0, 0.0);
            let mut m = [[z; 4]; 4];
            m[0][0] = em;
            m[1][1] = ep;
            m[2][2] = ep;
            m[3][3] = em;
            GateMatrix::Two(m)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_params(kind: GateKind) -> Vec<f64> {
        match kind.num_params() {
            0 => vec![],
            1 => vec![0.7],
            3 => vec![1.1, 0.3, 2.0],
            n => panic!("unexpected param count {n}"),
        }
    }

    fn assert_unitary(m: &GateMatrix) {
        match m {
            GateMatrix::One(a) => {
                for i in 0..2 {
                    for j in 0..2 {
                        let mut acc = C64::new(0.0, 0.0);
                        for k in 0..2 {
                            acc += a[i][k] * a[j][k].conj();
                        }
                        let want = if i == j { 1.0 } else { 0.0 };
                        assert!(
                            (acc - want).norm() < 1e-12,
                            "not unitary at ({i},{j}): {acc}"
                        );
                    }
                }
            }
            GateMatrix::Two(a) => {
                for i in 0..4 {
                    for j in 0..4 {
                        let mut acc = C64::new(0.0, 0.0);
                        for k in 0..4 {
                            acc += a[i][k] * a[j][k].conj();
                        }
                        let want = if i == j { 1.0 } else { 0.0 };
                        assert!(
                            (acc - want).norm() < 1e-12,
                            "not unitary at ({i},{j}): {acc}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_gate_is_unitary() {
        for kind in GateKind::ALL {
            let p = sample_params(kind);
            assert_unitary(&gate_matrix(kind, &p));
        }
    }

    #[test]
    fn discriminants_round_trip() {
        for kind in GateKind::ALL {
            assert_eq!(GateKind::from_u16(kind as u16), Some(kind));
        }
        assert_eq!(GateKind::from_u16(GateKind::COUNT), None);
    }

    #[test]
    fn u3_matches_known_gates() {
        // U3(0, 0, 0) = I
        assert_eq!(
            gate_matrix(GateKind::U3, &[0.0, 0.0, 0.0]),
            gate_matrix(GateKind::I, &[])
        );
        // U3(pi, 0, pi) = X
        let u = gate_matrix(
            GateKind::U3,
            &[std::f64::consts::PI, 0.0, std::f64::consts::PI],
        );
        let x = gate_matrix(GateKind::X, &[]);
        match (u, x) {
            (GateMatrix::One(a), GateMatrix::One(b)) => {
                for i in 0..2 {
                    for j in 0..2 {
                        assert!((a[i][j] - b[i][j]).norm() < 1e-12);
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn cx_swaps_target_when_control_is_one() {
        let GateMatrix::Two(m) = gate_matrix(GateKind::Cx, &[]) else {
            unreachable!()
        };
        // Basis order: 00, 01, 10, 11 (control is the high bit).
        for (input, expected) in [(0, 0), (1, 1), (2, 3), (3, 2)] {
            for (row, column) in m.iter().enumerate() {
                let want = if row == expected { 1.0 } else { 0.0 };
                assert!((column[input] - want).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn rz_pi_is_phase_not_identity_matrix() {
        let GateMatrix::One(m) = gate_matrix(GateKind::Rz, &[std::f64::consts::PI]) else {
            unreachable!()
        };
        // diag(e^{-i pi/2}, e^{i pi/2}) = diag(-i, i)
        assert!((m[0][0] - c(0.0, -1.0)).norm() < 1e-12);
        assert!((m[1][1] - c(0.0, 1.0)).norm() < 1e-12);
    }
}
