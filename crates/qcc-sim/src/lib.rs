//! Correctness oracles for the qcc compiler.
//!
//! * [`StateVector`] — dense statevector simulator for universal circuits
//!   (small qubit counts), with mid-circuit measurement and reset.
//! * [`StabilizerState`] — Aaronson–Gottesman tableau simulator for Clifford
//!   circuits with measurement and reset, scalable to thousands of qubits.
//!
//! Both simulators consume RNG draws in the same order (one `f64` per
//! measurement, including deterministic ones and those inside a reset), which
//! lets tests run both on the same seed and compare measurement records
//! exactly.

pub mod stabilizer;
pub mod statevector;

use qcc_core::{GateKind, OpCode};
use std::fmt;

pub use stabilizer::{StabilizerSimulation, StabilizerState, run_stabilizer};
pub use statevector::{MeasurementOutcome, Simulation, StateVector, run_statevector};

/// Errors from simulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimError {
    QubitOutOfRange {
        qubit: u32,
        num_qubits: u32,
    },
    DuplicateQubit {
        qubit: u32,
    },
    WrongArity {
        op: &'static str,
        expected: u8,
        got: usize,
    },
    NotClifford(GateKind),
    UnsupportedOp(OpCode),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::QubitOutOfRange { qubit, num_qubits } => {
                write!(f, "qubit {qubit} out of range (num_qubits = {num_qubits})")
            }
            SimError::DuplicateQubit { qubit } => write!(f, "duplicate operand qubit {qubit}"),
            SimError::WrongArity { op, expected, got } => {
                write!(f, "{op} expects {expected} qubit operand(s), got {got}")
            }
            SimError::NotClifford(kind) => {
                write!(
                    f,
                    "gate {} is not Clifford; stabilizer simulation cannot apply it",
                    kind.name()
                )
            }
            SimError::UnsupportedOp(op) => write!(f, "unsupported operation {}", op.name()),
        }
    }
}

impl std::error::Error for SimError {}
