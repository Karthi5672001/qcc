//! Unitary synthesis for the qcc quantum compiler (M3).
//!
//! * [`one_qubit`]: ZYZ / `U3` extraction for arbitrary single-qubit gates.
//! * [`kak`]: optimal two-qubit synthesis via the KAK decomposition (0–3 CX).
//! * Quantum Shannon decomposition for arbitrary `n`-qubit unitaries, with
//!   two-qubit subproblems handled by KAK.
//! * [`native`]: lowering arbitrary circuits to configurable native gate
//!   bases (single-qubit `U3` / `Rz+Ry` / `Rz+Rx`, entangler `Cx` / `Cz`).
//!
//! All public synthesis APIs accept matrices in the simulator's little-endian
//! convention (matching `qcc_verify::unitary_matrix`): for `qubits[q0, q1,
//! ...]`, `qubits[0]` is the least significant bit of the basis index and
//! `qubits[k]` is bit `k`. The synthesized gates apply to those physical
//! qubits and implement the matrix up to global phase. Internally matrices are
//! bit-reversed into the kron convention (first logical qubit = MSB) used by
//! `qcc_core::gate_matrix`.
//!
//! Example:
//!
//! ```
//! use qcc_core::{Circuit, GateKind, gate_matrix, GateMatrix, C64};
//! use qcc_synth::synthesize_to_circuit;
//! let mut c = Circuit::new(1, 0);
//! c.add_gate(GateKind::H, &[0], &[]);
//! let GateMatrix::One(h) = gate_matrix(GateKind::H, &[]) else { unreachable!() };
//! let mut flat = Vec::new();
//! for row in h { flat.extend_from_slice(&row); }
//! let mut out = Circuit::new(1, 0);
//! synthesize_to_circuit(&mut out, &flat, &[0]).unwrap();
//! assert!(out.len() > 0);
//! ```

mod linalg;
mod qsd;

pub mod kak;
pub mod matrix;
pub mod native;
pub mod one_qubit;

pub use kak::{KakDecomposition, kak_decompose};
pub use matrix::Mat;
pub use native::{NativeBasis, OneQubitBasis, TwoQubitBasis, lower_to_basis};
pub use one_qubit::{M2, identity2, mul2, unitary_to_u3};

use qcc_core::{C64, Circuit, CircuitError, GateKind};
use std::fmt;

/// Errors produced by synthesis or matrix validation.
#[derive(Clone, Debug, PartialEq)]
pub enum SynthError {
    /// At least one qubit is required.
    EmptyQubits,
    /// The same physical qubit appears twice in `qubits`.
    DuplicateQubit(u32),
    /// Matrix length does not match `4^n` for `n` qubits.
    DimensionMismatch { qubits: usize, elements: usize },
    /// `1 << qubits` would overflow `usize`.
    DimensionOverflow { qubits: usize },
    /// Input matrix failed the unitarity check.
    NotUnitary { error: f64 },
    /// A numerical linear-algebra step failed on otherwise valid input.
    Numerical(&'static str),
    /// Adding a synthesized gate to a circuit failed (for example, a qubit
    /// index out of range).
    Circuit(CircuitError),
}

impl fmt::Display for SynthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SynthError::EmptyQubits => write!(f, "at least one qubit is required"),
            SynthError::DuplicateQubit(q) => write!(f, "qubit {q} appears more than once"),
            SynthError::DimensionMismatch { qubits, elements } => {
                let dim = 1usize.checked_shl(*qubits as u32).unwrap_or(0);
                write!(
                    f,
                    "matrix for {qubits} qubit(s) must have {dim}*{dim} elements, got {elements}"
                )
            }
            SynthError::DimensionOverflow { qubits } => {
                write!(f, "too many qubits for a dense matrix: {qubits}")
            }
            SynthError::NotUnitary { error } => {
                write!(f, "input matrix is not unitary (max error {error:e})")
            }
            SynthError::Numerical(message) => write!(f, "numerical failure: {message}"),
            SynthError::Circuit(e) => write!(f, "could not emit synthesized gate: {e}"),
        }
    }
}

impl std::error::Error for SynthError {}

impl From<CircuitError> for SynthError {
    fn from(e: CircuitError) -> Self {
        SynthError::Circuit(e)
    }
}

/// A synthesized gate ready to be appended to a [`Circuit`].
#[derive(Clone, Debug, PartialEq)]
pub struct SynthOp {
    /// Native IR gate kind.
    pub kind: GateKind,
    /// Physical qubit operands (in the order required by the gate).
    pub qubits: Vec<u32>,
    /// Gate parameters.
    pub params: Vec<f64>,
}

impl SynthOp {
    /// Append this gate to `circuit`.
    pub fn add_to(&self, circuit: &mut Circuit) -> Result<(), CircuitError> {
        circuit
            .try_add_gate(self.kind, &self.qubits, &self.params)
            .map(|_| ())
    }
}

/// Internal logical gate on a qubit of the synthesis subproblem.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LOne {
    U3(f64, f64, f64),
    Rz(f64),
    Ry(f64),
}

/// Internal operation on logical qubit indices `0..n`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LOp {
    One { q: usize, gate: LOne },
    Cx { ctrl: usize, targ: usize },
}

fn to_synth_ops(logical: &[LOp], qubits: &[u32]) -> Vec<SynthOp> {
    logical
        .iter()
        .map(|op| match op {
            LOp::One { q, gate } => match *gate {
                LOne::U3(t, p, l) => SynthOp {
                    kind: GateKind::U3,
                    qubits: vec![qubits[*q]],
                    params: vec![t, p, l],
                },
                LOne::Rz(a) => SynthOp {
                    kind: GateKind::Rz,
                    qubits: vec![qubits[*q]],
                    params: vec![a],
                },
                LOne::Ry(a) => SynthOp {
                    kind: GateKind::Ry,
                    qubits: vec![qubits[*q]],
                    params: vec![a],
                },
            },
            LOp::Cx { ctrl, targ } => SynthOp {
                kind: GateKind::Cx,
                qubits: vec![qubits[*ctrl], qubits[*targ]],
                params: Vec::new(),
            },
        })
        .collect()
}

fn validate_input(unitary: &[C64], qubits: &[u32]) -> Result<Mat, SynthError> {
    if qubits.is_empty() {
        return Err(SynthError::EmptyQubits);
    }
    for (i, &q) in qubits.iter().enumerate() {
        if qubits[..i].contains(&q) {
            return Err(SynthError::DuplicateQubit(q));
        }
    }
    let n = qubits.len();
    let dim = 1usize
        .checked_shl(n as u32)
        .ok_or(SynthError::DimensionOverflow { qubits: n })?;
    let expected = dim
        .checked_mul(dim)
        .ok_or(SynthError::DimensionOverflow { qubits: n })?;
    if unitary.len() != expected {
        return Err(SynthError::DimensionMismatch {
            qubits: n,
            elements: unitary.len(),
        });
    }
    let mat = matrix::from_lsb_matrix(unitary, n);
    let err = mat.unitarity_error();
    if err.is_nan() || err > 1e-7 {
        return Err(SynthError::NotUnitary { error: err });
    }
    Ok(mat)
}

/// Synthesize an arbitrary unitary acting on `qubits`.
///
/// `unitary` is a row-major `2^n x 2^n` matrix in little-endian/simulator
/// ordering relative to `qubits` (`qubits[0]` is the least significant bit,
/// matching `qcc_verify::unitary_matrix`). The returned operations act on the
/// physical qubits in `qubits` and implement `unitary` up to global phase.
///
/// The synthesis is optimal in CX count for 1 and 2 qubits (0–3 CX via KAK)
/// and uses Quantum Shannon Decomposition with KAK at the base case for
/// `n >= 3`.
pub fn synthesize_unitary(unitary: &[C64], qubits: &[u32]) -> Result<Vec<SynthOp>, SynthError> {
    let mat = validate_input(unitary, qubits)?;
    let n = qubits.len();
    let logical = if n == 2 {
        let (ops, _decomp, _cx) = kak::kak_ops_mat(&mat)?;
        ops
    } else {
        qsd::qsd_ops(&mat)?
    };
    Ok(to_synth_ops(&logical, qubits))
}

/// Synthesize a unitary and append the resulting gates to `circuit`.
pub fn synthesize_to_circuit(
    circuit: &mut Circuit,
    unitary: &[C64],
    qubits: &[u32],
) -> Result<(), SynthError> {
    for &q in qubits {
        if q >= circuit.num_qubits() {
            return Err(SynthError::Circuit(CircuitError::QubitOutOfRange {
                qubit: q,
                num_qubits: circuit.num_qubits(),
            }));
        }
    }
    let ops = synthesize_unitary(unitary, qubits)?;
    for op in &ops {
        op.add_to(circuit)?;
    }
    Ok(())
}

/// Count CX gates in a synthesized operation list.
pub fn cx_count(ops: &[SynthOp]) -> usize {
    ops.iter().filter(|op| op.kind == GateKind::Cx).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_dimensions_and_non_unitary() {
        let bad = vec![C64::new(0.0, 0.0); 3];
        assert!(matches!(
            synthesize_unitary(&bad, &[0]),
            Err(SynthError::DimensionMismatch { .. })
        ));
        let zeros = vec![C64::new(0.0, 0.0); 4];
        assert!(matches!(
            synthesize_unitary(&zeros, &[0]),
            Err(SynthError::NotUnitary { .. })
        ));
        let eye = vec![
            C64::new(1.0, 0.0),
            C64::new(0.0, 0.0),
            C64::new(0.0, 0.0),
            C64::new(1.0, 0.0),
        ];
        assert!(matches!(
            synthesize_unitary(&eye, &[0, 0]),
            Err(SynthError::DuplicateQubit(0))
        ));
        assert!(matches!(
            synthesize_unitary(&eye, &[]),
            Err(SynthError::EmptyQubits)
        ));
    }
}
