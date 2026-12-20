//! Equivalence-checking oracles.
//!
//! * [`check_unitary_equiv`] compares two unitary circuits' full `2^n x 2^n`
//!   matrices up to global phase (small circuits only).
//! * [`stabilizer_state_matches`] checks that a stabilizer tableau and a
//!   statevector describe the same state, by verifying that every stabilizer
//!   row has the boolean statevector as its `+1`/`-1` eigenstate. This scales
//!   the check to any circuit the statevector simulator can hold.

use num_complex::Complex64;
use qcc_core::{C64, Circuit, GateKind, OpCode};
use qcc_sim::{SimError, StabilizerState, StateVector};
use std::fmt;

/// Largest qubit count for which a full unitary matrix is materialised.
pub const MAX_UNITARY_QUBITS: u32 = 8;

/// Errors from verification.
#[derive(Clone, Debug, PartialEq)]
pub enum VerifyError {
    TooManyQubits { qubits: u32, limit: u32 },
    QubitMismatch { a: u32, b: u32 },
    NonUnitary(OpCode),
    Sim(SimError),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerifyError::TooManyQubits { qubits, limit } => {
                write!(
                    f,
                    "full unitary check supports at most {limit} qubits, got {qubits}"
                )
            }
            VerifyError::QubitMismatch { a, b } => {
                write!(
                    f,
                    "circuits act on different numbers of qubits ({a} vs {b})"
                )
            }
            VerifyError::NonUnitary(op) => {
                write!(
                    f,
                    "operation {} is not unitary and has no unitary matrix",
                    op.name()
                )
            }
            VerifyError::Sim(e) => write!(f, "simulation error: {e}"),
        }
    }
}

impl std::error::Error for VerifyError {}

impl From<SimError> for VerifyError {
    fn from(e: SimError) -> Self {
        VerifyError::Sim(e)
    }
}

/// Result of comparing two unitary matrices up to global phase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EquivReport {
    /// Whether `max_error <= tol` for the requested tolerance.
    pub equivalent: bool,
    /// Global phase `phi` such that `V ~= e^{i phi} U`.
    pub phase: f64,
    /// `max_ij |V_ij - e^{i phi} U_ij|`.
    pub max_error: f64,
    /// Normalised Hilbert–Schmidt overlap `|<U, V>| / dim`, in `[0, 1]`.
    pub overlap: f64,
}

/// Build the full `2^n x 2^n` unitary matrix of a unitary circuit (gates and
/// barriers), in the simulator's basis ordering (qubit 0 is the least
/// significant bit). Barriers are no-ops here.
pub fn unitary_matrix(circuit: &Circuit) -> Result<Vec<C64>, VerifyError> {
    if !circuit.is_unitary() {
        let op = circuit
            .iter()
            .find(|n| n.op.as_gate().is_none() && !n.op.is_barrier())
            .map(|n| n.op)
            .unwrap_or(OpCode::RESET);
        return Err(VerifyError::NonUnitary(op));
    }
    let n = circuit.num_qubits();
    if n > MAX_UNITARY_QUBITS {
        return Err(VerifyError::TooManyQubits {
            qubits: n,
            limit: MAX_UNITARY_QUBITS,
        });
    }
    let dim = 1usize << n;
    let mut mat = vec![Complex64::new(0.0, 0.0); dim * dim];
    let mut sv = StateVector::zero_state(n);
    for j in 0..dim {
        sv.set_basis_state(j);
        for node in circuit.iter() {
            let Some(g) = node.op.as_gate() else {
                if node.op.is_barrier() {
                    continue;
                }
                return Err(VerifyError::NonUnitary(node.op));
            };
            sv.apply_gate(g, node.qubits, node.params)?;
        }
        for (i, a) in sv.amplitudes().iter().enumerate() {
            mat[i * dim + j] = *a;
        }
    }
    Ok(mat)
}

/// Compare two square matrices of the same dimension up to global phase.
pub fn compare_unitaries(u: &[C64], v: &[C64], dim: usize, tol: f64) -> EquivReport {
    assert_eq!(u.len(), dim * dim);
    assert_eq!(v.len(), dim * dim);

    let mut inner = Complex64::new(0.0, 0.0);
    let mut norm_u_sq = 0.0;
    let mut norm_v_sq = 0.0;
    for (x, y) in u.iter().zip(v.iter()) {
        inner += x.conj() * y;
        norm_u_sq += x.norm_sqr();
        norm_v_sq += y.norm_sqr();
    }
    let denom = (norm_u_sq * norm_v_sq).sqrt();
    let overlap = if denom > 0.0 {
        (inner.norm() / denom).min(1.0)
    } else {
        0.0
    };
    if inner.norm() < 1e-12 || norm_u_sq < 1e-12 {
        return EquivReport {
            equivalent: false,
            phase: 0.0,
            max_error: f64::INFINITY,
            overlap,
        };
    }
    // If V = e^{i phi} U then <U, V> = e^{i phi} ||U||^2.
    let phase_c = inner / norm_u_sq;
    let unit_phase = phase_c / phase_c.norm();
    let max_error = u
        .iter()
        .zip(v.iter())
        .map(|(x, y)| (y - unit_phase * x).norm())
        .fold(0.0f64, f64::max);
    EquivReport {
        equivalent: max_error <= tol,
        phase: unit_phase.arg(),
        max_error,
        overlap,
    }
}

/// Compare two unitary circuits up to global phase.
pub fn check_unitary_equiv(a: &Circuit, b: &Circuit, tol: f64) -> Result<EquivReport, VerifyError> {
    if a.num_qubits() != b.num_qubits() {
        return Err(VerifyError::QubitMismatch {
            a: a.num_qubits(),
            b: b.num_qubits(),
        });
    }
    let u = unitary_matrix(a)?;
    let v = unitary_matrix(b)?;
    let dim = 1usize << a.num_qubits();
    Ok(compare_unitaries(&u, &v, dim, tol))
}

/// Convenience: `true` if the circuits are equal up to global phase within `tol`.
pub fn is_equivalent(a: &Circuit, b: &Circuit, tol: f64) -> Result<bool, VerifyError> {
    Ok(check_unitary_equiv(a, b, tol)?.equivalent)
}

/// Check that `tableau` (rows `n..2n` are the stabilizers) describes the same
/// state as the normalised statevector `sv`.
pub fn stabilizer_state_matches(
    tableau: &StabilizerState,
    sv: &StateVector,
    tol: f64,
) -> Result<bool, VerifyError> {
    let n = tableau.num_qubits();
    if sv.num_qubits() != n {
        return Err(VerifyError::QubitMismatch {
            a: n,
            b: sv.num_qubits(),
        });
    }
    if (sv.norm_sqr() - 1.0).abs() > tol {
        return Ok(false);
    }
    let rows = tableau.num_rows();
    for row in (n as usize)..rows {
        let mut cand = sv.clone();
        for q in 0..n {
            let x = tableau.row_x(row, q);
            let z = tableau.row_z(row, q);
            let g = match (x, z) {
                (true, false) => GateKind::X,
                (false, true) => GateKind::Z,
                (true, true) => GateKind::Y,
                (false, false) => continue,
            };
            cand.apply_gate(g, &[q], &[])?;
        }
        let sign = if tableau.row_sign(row) { -1.0 } else { 1.0 };
        for (c, a) in cand.amplitudes().iter().zip(sv.amplitudes()) {
            if (*c - *a * sign).norm() > tol {
                return Ok(false);
            }
        }
    }
    Ok(true)
}
