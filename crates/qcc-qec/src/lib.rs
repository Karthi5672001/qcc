//! Logical QEC IR, stabilizer codes, and logical-to-physical lowering (M8).
//!
//! * [`pauli`] — packed Pauli strings with exact multiplication phases.
//! * [`code`] — [`StabilizerCode`] definitions (generators, logical operators,
//!   validation, exact distance search) with CSS and built-in constructors.
//! * [`logical`] — the first-class [`LogicalCircuit`] IR: preparations,
//!   resets, logical Clifford gates, measurements (including multi-qubit Pauli
//!   product measurements), barriers, and nested `if ... endif` regions.
//! * [`layout`] — physical qubit allocation for one or more code blocks.
//! * [`lower`] — lower a logical program to a physical
//!   [`qcc_core::Circuit`] for a chosen code and layout.
//!
//! # Why a separate logical IR?
//!
//! Records design decision D12: logical QEC operations are real IR nodes in a
//! dedicated arena, not inlined QASM macros (per D4), and they are lowered
//! explicitly by [`lower::lower`]. Keeping them out of the compact physical
//! arena IR keeps `Node` at 12 bytes for hardware circuits while giving
//! logical programs their own opcodes, guards, and validation.

pub mod code;
mod gf2;
pub mod layout;
pub mod logical;
pub mod lower;
pub mod noise;
pub mod pauli;

pub use code::{CodeError, StabilizerCode};
pub use layout::{LayoutError, QecLayout};
pub use logical::{LKind, LOp, LOpId, LOpRef, LogicalCircuit, LogicalError, PauliLabel};
pub use lower::{LowerError, Lowered, lower, scratch_clbits};
pub use noise::{
    Fault, FaultKind, NoiseError, NoiseModel, NoisySegment, NoisySimulation,
    NoisyStabilizerSimulation, run_noisy, run_noisy_segment, run_noisy_segment_with,
    run_noisy_stabilizer, run_noisy_stabilizer_segment, run_noisy_stabilizer_segment_with,
    sample_faults,
};
pub use pauli::{PauliError, PauliString};
