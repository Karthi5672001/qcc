//! Target descriptions: a coupling graph plus a native gate basis.

use crate::topology::CouplingMap;
use qcc_core::{Circuit, GateKind};
use qcc_synth::{NativeBasis, OneQubitBasis, TwoQubitBasis};
use std::fmt;

/// A compilation target: physical connectivity and native gate basis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// Coupling graph over physical qubits.
    pub coupling: CouplingMap,
    /// Native gate set emitted by [`crate::transpile`].
    pub basis: NativeBasis,
}

impl Target {
    /// Combine a coupling graph with a native basis.
    pub fn new(coupling: CouplingMap, basis: NativeBasis) -> Self {
        Self { coupling, basis }
    }

    /// A line target with the given basis.
    pub fn line(num_qubits: u32, basis: NativeBasis) -> Self {
        Self::new(CouplingMap::line(num_qubits), basis)
    }

    /// A ring target with the given basis.
    pub fn ring(num_qubits: u32, basis: NativeBasis) -> Self {
        Self::new(CouplingMap::ring(num_qubits), basis)
    }

    /// A `rows x cols` grid target with the given basis.
    pub fn grid(rows: u32, cols: u32, basis: NativeBasis) -> Self {
        Self::new(CouplingMap::grid(rows, cols), basis)
    }

    /// A star target with the given basis.
    pub fn star(num_qubits: u32, basis: NativeBasis) -> Self {
        Self::new(CouplingMap::star(num_qubits), basis)
    }

    /// Number of physical qubits in the target.
    pub fn num_qubits(&self) -> u32 {
        self.coupling.num_qubits()
    }

    /// Check that every gate in `circuit` is native to this target and that
    /// every two-qubit gate acts on a directly coupled pair of physical qubits.
    pub fn validate_circuit(&self, circuit: &Circuit) -> Result<(), TargetViolation> {
        let entangler = match self.basis.two_qubit {
            TwoQubitBasis::Cx => GateKind::Cx,
            TwoQubitBasis::Cz => GateKind::Cz,
        };
        for (node_idx, node) in circuit.iter().enumerate() {
            let Some(kind) = node.op.as_gate() else {
                continue;
            };
            for &q in node.qubits {
                if q >= self.coupling.num_qubits() {
                    return Err(TargetViolation::QubitOutOfRange {
                        node: node_idx,
                        qubit: q,
                    });
                }
            }
            match kind.arity() {
                1 => {
                    if !allowed_one_qubit(kind, self.basis.one_qubit) {
                        return Err(TargetViolation::NonNativeGate {
                            node: node_idx,
                            kind,
                        });
                    }
                }
                2 => {
                    if kind != entangler {
                        return Err(TargetViolation::NonNativeGate {
                            node: node_idx,
                            kind,
                        });
                    }
                    let a = node.qubits[0];
                    let b = node.qubits[1];
                    if !self.coupling.is_adjacent(a, b) {
                        return Err(TargetViolation::NonAdjacent {
                            node: node_idx,
                            a,
                            b,
                        });
                    }
                }
                _ => {
                    return Err(TargetViolation::NonNativeGate {
                        node: node_idx,
                        kind,
                    });
                }
            }
        }
        Ok(())
    }
}

fn allowed_one_qubit(kind: GateKind, basis: OneQubitBasis) -> bool {
    match basis {
        OneQubitBasis::U3 => kind == GateKind::U3,
        OneQubitBasis::RzRy => matches!(kind, GateKind::Rz | GateKind::Ry),
        OneQubitBasis::RzRx => matches!(kind, GateKind::Rz | GateKind::Rx),
    }
}

/// A way in which a circuit does not satisfy a [`Target`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetViolation {
    /// A gate refers to a physical qubit outside the coupling map.
    QubitOutOfRange { node: usize, qubit: u32 },
    /// A gate kind is not in the target's native basis.
    NonNativeGate { node: usize, kind: GateKind },
    /// A two-qubit gate acts on a pair without a physical coupler.
    NonAdjacent { node: usize, a: u32, b: u32 },
}

impl fmt::Display for TargetViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TargetViolation::QubitOutOfRange { node, qubit } => {
                write!(f, "node {node}: qubit {qubit} out of target range")
            }
            TargetViolation::NonNativeGate { node, kind } => {
                write!(f, "node {node}: gate {} is not native", kind.name())
            }
            TargetViolation::NonAdjacent { node, a, b } => {
                write!(
                    f,
                    "node {node}: two-qubit gate on uncoupled physical qubits ({a}, {b})"
                )
            }
        }
    }
}

impl std::error::Error for TargetViolation {}
