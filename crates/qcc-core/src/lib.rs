//! `qcc-core` — the compact arena IR at the centre of the qcc quantum compiler.
//!
//! M0 scope: gate set and matrix conventions, the arena-based circuit IR,
//! validation, and deterministic random circuit generation. DAG analyses,
//! passes, and classical control arrive in later milestones.

pub mod circuit;
pub mod gate;
pub mod random;

pub use circuit::{
    CertPolicy, Circuit, CircuitError, Condition, MAX_BARRIER_QUBITS, Node, NodeId, NodeRef, OpCode,
};
pub use gate::{C64, GateKind, GateMatrix, gate_matrix};
