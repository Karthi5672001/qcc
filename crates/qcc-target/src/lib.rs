//! Target architectures, initial layout mapping, routing, and native lowering
//! (M4).
//!
//! * [`topology::CouplingMap`] — generic undirected hardware coupling graph
//!   with line, ring, grid, star, and complete presets.
//! * [`layout::Layout`] / [`LayoutStrategy`] — injective logical-to-physical
//!   mappings, with trivial, greedy interaction-based, or fixed initial
//!   layouts.
//! * [`route::route`] — deterministic shortest-path routing: inserts SWAPs on
//!   coupling edges until every two-qubit gate acts on adjacent physical
//!   qubits. Measurements, resets, barriers, and classically guarded regions
//!   are mapped while preserving semantics.
//! * [`target::Target`] — coupling graph + native gate basis (from
//!   `qcc_synth::NativeBasis`), with a compliance checker.
//! * [`transpile`] — layout selection, routing, then native-basis lowering to
//!   a [`Target`].
//!
//! # Correctness of guarded regions
//!
//! When a non-adjacent two-qubit gate appears inside an `if` region, routing
//! inserts SWAPs inside that region (they must be conditional). Before the
//! matching `endif`, the router appends the reverse sequence of those SWAPs,
//! also inside the region, restoring the layout when the branch executes.
//! Consequently the physical layout after the region is identical whether the
//! branch executes or not.

pub mod layout;
pub mod partition;
pub mod restore;
pub mod route;
pub mod target;
pub mod topology;

pub use layout::{Layout, LayoutStrategy, choose_layout};
pub use partition::{ModuleMap, PartitionedCircuit, RemoteGate, partition};
pub use restore::{RestoreResult, restore_layout, restore_layout_owned, restore_routed};
pub use route::route;
pub use target::{Target, TargetViolation};
pub use topology::{CouplingError, CouplingMap};

use qcc_core::{Circuit, CircuitError};
use qcc_synth::lower_to_basis;
use std::fmt;

/// Errors from layout, routing, or transpilation.
#[derive(Clone, Debug, PartialEq)]
pub enum MapError {
    /// More logical qubits than physical qubits.
    TooManyQubits { logical: u32, physical: u32 },
    /// An explicit layout has the wrong number of logical qubits.
    LayoutLength { expected: usize, got: usize },
    /// A layout maps a logical qubit to an out-of-range physical qubit.
    PhysicalOutOfRange { qubit: u32, num_physical: u32 },
    /// A layout maps two logical qubits to the same physical qubit.
    DuplicatePhysicalQubit { qubit: u32 },
    /// A layout's device size does not match the coupling graph.
    PhysicalCountMismatch { layout: u32, coupling: u32 },
    /// No coupling-graph path connects two physical qubits required by a gate.
    NoRoute { from: u32, to: u32 },
    /// A classically guarded region is unbalanced (input circuit is invalid).
    UnbalancedConditional,
    /// The transformed circuit failed target compliance (an internal invariant
    /// failure, or an invalid target/circuit combination).
    Target(TargetViolation),
    /// Adding an operation to the output circuit failed.
    Circuit(CircuitError),
    /// A module map is invalid or unsupported for this circuit.
    InvalidModuleMap { reason: &'static str },
}

impl fmt::Display for MapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MapError::TooManyQubits { logical, physical } => {
                write!(
                    f,
                    "circuit needs {logical} qubits but target has {physical}"
                )
            }
            MapError::LayoutLength { expected, got } => {
                write!(f, "layout has {got} logical qubits, expected {expected}")
            }
            MapError::PhysicalOutOfRange {
                qubit,
                num_physical,
            } => write!(
                f,
                "layout maps to physical qubit {qubit}, out of range (num_qubits = {num_physical})"
            ),
            MapError::DuplicatePhysicalQubit { qubit } => {
                write!(f, "layout uses physical qubit {qubit} more than once")
            }
            MapError::PhysicalCountMismatch { layout, coupling } => {
                write!(
                    f,
                    "layout is for {layout} physical qubits but coupling graph has {coupling}"
                )
            }
            MapError::NoRoute { from, to } => {
                write!(
                    f,
                    "no coupling-graph path between physical qubits {from} and {to}"
                )
            }
            MapError::UnbalancedConditional => write!(f, "unbalanced if/endif region"),
            MapError::Target(v) => write!(f, "target compliance error: {v}"),
            MapError::Circuit(e) => write!(f, "could not emit routed gate: {e}"),
            MapError::InvalidModuleMap { reason } => write!(f, "invalid module map: {reason}"),
        }
    }
}

impl std::error::Error for MapError {}

impl From<CircuitError> for MapError {
    fn from(e: CircuitError) -> Self {
        MapError::Circuit(e)
    }
}

/// Result of routing a circuit without native lowering.
#[derive(Clone, Debug)]
pub struct RouteResult {
    /// Routed circuit acting on physical qubits (still using the original gate
    /// kinds plus inserted `swap` gates).
    pub circuit: Circuit,
    /// Initial logical-to-physical layout.
    pub initial_layout: Layout,
    /// Final logical-to-physical layout after all inserted SWAPs.
    pub final_layout: Layout,
    /// Number of physical `swap` gates inserted (including conditional
    /// restoration SWAPs inside guarded regions).
    pub swaps_inserted: usize,
}

/// Options for [`transpile`].
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TranspileOptions {
    /// Initial layout selection strategy.
    pub layout: LayoutStrategy,
}

/// Result of [`transpile`].
#[derive(Clone, Debug)]
pub struct TranspileResult {
    /// Target-compliant circuit acting on physical qubits.
    pub circuit: Circuit,
    /// Initial logical-to-physical layout.
    pub initial_layout: Layout,
    /// Final logical-to-physical layout.
    pub final_layout: Layout,
    /// Number of physical SWAPs inserted by routing before native lowering.
    pub swaps_inserted: usize,
}

/// Transpile `circuit` for `target`: choose an initial layout, route onto the
/// coupling graph, and lower all gates to the target's native basis.
pub fn transpile(
    circuit: &Circuit,
    target: &Target,
    options: &TranspileOptions,
) -> Result<TranspileResult, MapError> {
    let layout = choose_layout(circuit, &target.coupling, &options.layout)?;
    let routed = route(circuit, &target.coupling, &layout)?;
    let lowered = lower_to_basis(&routed.circuit, target.basis);
    target
        .validate_circuit(&lowered)
        .map_err(MapError::Target)?;
    Ok(TranspileResult {
        circuit: lowered,
        initial_layout: routed.initial_layout,
        final_layout: routed.final_layout,
        swaps_inserted: routed.swaps_inserted,
    })
}

/// Convenience wrapper using [`TranspileOptions::default`].
pub fn transpile_default(circuit: &Circuit, target: &Target) -> Result<TranspileResult, MapError> {
    transpile(circuit, target, &TranspileOptions::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_and_conversion() {
        let e = MapError::TooManyQubits {
            logical: 5,
            physical: 3,
        };
        assert!(e.to_string().contains("5"));
        let ce: MapError = CircuitError::TooLarge.into();
        assert!(matches!(ce, MapError::Circuit(CircuitError::TooLarge)));
    }
}
