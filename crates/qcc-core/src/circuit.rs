//! Compact, index-based circuit IR.
//!
//! The circuit is a flat arena of [`Node`]s plus two flat pools: one for
//! integer arguments (qubit ids, then clbit ids for measurements) and one for
//! real gate parameters. Nothing is heap-allocated per gate, and all handles
//! are `u32` indices, so the IR is `Send + Sync` by construction and cheap to
//! share across threads.
//!
//! Node argument layout: `[qubits..., clbits...]`. Only `measure` has a clbit
//! argument. This keeps a two-qubit gate at 12 bytes of node + 8 bytes of
//! arguments = 20 bytes per gate.

use crate::gate::GateKind;
use std::fmt;

/// Stable index of a node in a [`Circuit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u32);

/// Compact operation code stored in a [`Node`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpCode(pub(crate) u16);

impl OpCode {
    /// `measure q -> c`; arguments are `[qubit, clbit]`.
    pub const MEASURE: OpCode = OpCode(0x0100);
    /// `reset q`; arguments are `[qubit]`.
    pub const RESET: OpCode = OpCode(0x0101);

    /// Opcode for a unitary gate.
    pub const fn gate(kind: GateKind) -> Self {
        OpCode(kind as u16)
    }

    /// The gate kind, if this opcode is a gate.
    pub const fn as_gate(self) -> Option<GateKind> {
        GateKind::from_u16(self.0)
    }

    /// Whether this is a measurement.
    pub const fn is_measure(self) -> bool {
        self.0 == Self::MEASURE.0
    }

    /// Whether this is a reset.
    pub const fn is_reset(self) -> bool {
        self.0 == Self::RESET.0
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        if let Some(g) = self.as_gate() {
            g.name()
        } else if self.is_measure() {
            "measure"
        } else if self.is_reset() {
            "reset"
        } else {
            "invalid"
        }
    }
}

/// One node of the arena. 12 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    op: u16,
    arity: u8,
    n_params: u8,
    args_off: u32,
    params_off: u32,
}

/// A borrowed view of a node.
#[derive(Clone, Copy, Debug)]
pub struct NodeRef<'a> {
    pub id: NodeId,
    pub op: OpCode,
    pub qubits: &'a [u32],
    pub clbits: &'a [u32],
    pub params: &'a [f64],
}

impl NodeRef<'_> {
    /// The gate kind if this node is a unitary gate.
    pub fn gate(&self) -> Option<GateKind> {
        self.op.as_gate()
    }

    /// Whether this node is a measurement.
    pub fn is_measure(&self) -> bool {
        self.op.is_measure()
    }

    /// Whether this node is a reset.
    pub fn is_reset(&self) -> bool {
        self.op.is_reset()
    }
}

/// Errors produced while building or validating a circuit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CircuitError {
    QubitOutOfRange {
        qubit: u32,
        num_qubits: u32,
    },
    ClbitOutOfRange {
        clbit: u32,
        num_clbits: u32,
    },
    WrongArity {
        op: &'static str,
        expected: u8,
        got: usize,
    },
    WrongParamCount {
        op: &'static str,
        expected: u8,
        got: usize,
    },
    DuplicateQubit {
        op: &'static str,
        qubit: u32,
    },
    InvalidOpcode(u16),
    CorruptNode {
        node: usize,
    },
    TooLarge,
}

impl fmt::Display for CircuitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CircuitError::QubitOutOfRange { qubit, num_qubits } => {
                write!(f, "qubit {qubit} out of range (num_qubits = {num_qubits})")
            }
            CircuitError::ClbitOutOfRange { clbit, num_clbits } => {
                write!(f, "clbit {clbit} out of range (num_clbits = {num_clbits})")
            }
            CircuitError::WrongArity { op, expected, got } => {
                write!(f, "{op} expects {expected} qubit operand(s), got {got}")
            }
            CircuitError::WrongParamCount { op, expected, got } => {
                write!(f, "{op} expects {expected} parameter(s), got {got}")
            }
            CircuitError::DuplicateQubit { op, qubit } => {
                write!(f, "{op} has duplicate operand qubit {qubit}")
            }
            CircuitError::InvalidOpcode(op) => write!(f, "invalid opcode {op:#x}"),
            CircuitError::CorruptNode { node } => write!(f, "corrupt node at index {node}"),
            CircuitError::TooLarge => write!(f, "circuit exceeds u32 arena limits"),
        }
    }
}

impl std::error::Error for CircuitError {}

/// A quantum circuit: an arena of operations in program order.
///
/// Arena order is a valid topological order for the circuits the frontend and
/// builder API produce. Derived DAG indices (wire links, layers) are analyses
/// built on top of this arena rather than stored inside it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    num_qubits: u32,
    num_clbits: u32,
    nodes: Vec<Node>,
    args: Vec<u32>,
    params: Vec<f64>,
}

impl Circuit {
    /// Create an empty circuit with the given register sizes.
    pub fn new(num_qubits: u32, num_clbits: u32) -> Self {
        Self {
            num_qubits,
            num_clbits,
            nodes: Vec::new(),
            args: Vec::new(),
            params: Vec::new(),
        }
    }

    /// Number of qubits.
    pub fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    /// Number of classical bits.
    pub fn num_clbits(&self) -> u32 {
        self.num_clbits
    }

    /// Number of nodes (gates, measurements, resets).
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the circuit is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Heap bytes held by the arena (excluding allocator slack).
    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<Node>()
            + self.args.len() * std::mem::size_of::<u32>()
            + self.params.len() * std::mem::size_of::<f64>()
    }

    /// Append a unitary gate.
    ///
    /// # Panics
    /// Panics if the operands or parameters are invalid. Use
    /// [`Circuit::try_add_gate`] for a fallible version.
    pub fn add_gate(&mut self, kind: GateKind, qubits: &[u32], params: &[f64]) -> NodeId {
        self.try_add_gate(kind, qubits, params)
            .unwrap_or_else(|e| panic!("invalid gate {}: {e}", kind.name()))
    }

    /// Append a unitary gate, returning an error instead of panicking.
    pub fn try_add_gate(
        &mut self,
        kind: GateKind,
        qubits: &[u32],
        params: &[f64],
    ) -> Result<NodeId, CircuitError> {
        let arity = kind.arity() as usize;
        if qubits.len() != arity {
            return Err(CircuitError::WrongArity {
                op: kind.name(),
                expected: kind.arity(),
                got: qubits.len(),
            });
        }
        if params.len() != kind.num_params() as usize {
            return Err(CircuitError::WrongParamCount {
                op: kind.name(),
                expected: kind.num_params(),
                got: params.len(),
            });
        }
        for (i, &q) in qubits.iter().enumerate() {
            if q >= self.num_qubits {
                return Err(CircuitError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
            if qubits[..i].contains(&q) {
                return Err(CircuitError::DuplicateQubit {
                    op: kind.name(),
                    qubit: q,
                });
            }
        }
        self.push_node(
            OpCode::gate(kind),
            kind.arity(),
            kind.num_params(),
            qubits,
            &[],
            params,
        )
    }

    /// Append a computational-basis measurement of `qubit` into `clbit`.
    pub fn try_add_measure(&mut self, qubit: u32, clbit: u32) -> Result<NodeId, CircuitError> {
        if qubit >= self.num_qubits {
            return Err(CircuitError::QubitOutOfRange {
                qubit,
                num_qubits: self.num_qubits,
            });
        }
        if clbit >= self.num_clbits {
            return Err(CircuitError::ClbitOutOfRange {
                clbit,
                num_clbits: self.num_clbits,
            });
        }
        self.push_node(OpCode::MEASURE, 1, 0, &[qubit], &[clbit], &[])
    }

    /// Append a measurement. See [`Circuit::try_add_measure`].
    pub fn add_measure(&mut self, qubit: u32, clbit: u32) -> NodeId {
        self.try_add_measure(qubit, clbit)
            .unwrap_or_else(|e| panic!("invalid measure: {e}"))
    }

    /// Append a reset of `qubit` to `|0>`.
    pub fn try_add_reset(&mut self, qubit: u32) -> Result<NodeId, CircuitError> {
        if qubit >= self.num_qubits {
            return Err(CircuitError::QubitOutOfRange {
                qubit,
                num_qubits: self.num_qubits,
            });
        }
        self.push_node(OpCode::RESET, 1, 0, &[qubit], &[], &[])
    }

    /// Append a reset. See [`Circuit::try_add_reset`].
    pub fn add_reset(&mut self, qubit: u32) -> NodeId {
        self.try_add_reset(qubit)
            .unwrap_or_else(|e| panic!("invalid reset: {e}"))
    }

    fn push_node(
        &mut self,
        op: OpCode,
        arity: u8,
        n_params: u8,
        qubits: &[u32],
        clbits: &[u32],
        params: &[f64],
    ) -> Result<NodeId, CircuitError> {
        let id = self.nodes.len();
        let n_args = qubits.len() + clbits.len();
        if id >= u32::MAX as usize
            || self.args.len() + n_args > u32::MAX as usize
            || self.params.len() + params.len() > u32::MAX as usize
        {
            return Err(CircuitError::TooLarge);
        }
        let args_off = self.args.len() as u32;
        let params_off = self.params.len() as u32;
        self.args.extend_from_slice(qubits);
        self.args.extend_from_slice(clbits);
        self.params.extend_from_slice(params);
        self.nodes.push(Node {
            op: op.0,
            arity,
            n_params,
            args_off,
            params_off,
        });
        Ok(NodeId(id as u32))
    }

    /// Borrow the node with the given id.
    ///
    /// # Panics
    /// Panics if `id` is out of range.
    pub fn get(&self, id: NodeId) -> NodeRef<'_> {
        let n = &self.nodes[id.0 as usize];
        let op = OpCode(n.op);
        let nq = n.arity as usize;
        let nc = usize::from(op.is_measure());
        let off = n.args_off as usize;
        let poff = n.params_off as usize;
        NodeRef {
            id,
            op,
            qubits: &self.args[off..off + nq],
            clbits: &self.args[off + nq..off + nq + nc],
            params: &self.params[poff..poff + n.n_params as usize],
        }
    }

    /// Iterate over all nodes in program order.
    pub fn iter(&self) -> impl Iterator<Item = NodeRef<'_>> + '_ {
        (0..self.nodes.len() as u32).map(move |i| self.get(NodeId(i)))
    }

    /// Whether every node is a unitary gate (no measurements or resets).
    pub fn is_unitary(&self) -> bool {
        self.iter().all(|n| n.op.as_gate().is_some())
    }

    /// Whether every gate is Clifford. Measurements and resets are allowed.
    pub fn is_clifford(&self) -> bool {
        self.iter().all(|n| match n.op.as_gate() {
            Some(g) => g.is_clifford(),
            None => n.op.is_measure() || n.op.is_reset(),
        })
    }

    /// Check all arena invariants and operand ranges.
    pub fn validate(&self) -> Result<(), CircuitError> {
        for (idx, n) in self.nodes.iter().enumerate() {
            let op = OpCode(n.op);
            let (expected_arity, expected_params, expected_clbits) = if let Some(g) = op.as_gate() {
                (g.arity(), g.num_params(), 0usize)
            } else if op.is_measure() {
                (1, 0, 1usize)
            } else if op.is_reset() {
                (1, 0, 0usize)
            } else {
                return Err(CircuitError::InvalidOpcode(n.op));
            };
            if n.arity != expected_arity || n.n_params != expected_params {
                return Err(CircuitError::CorruptNode { node: idx });
            }
            let off = n.args_off as usize;
            let n_args = expected_arity as usize + expected_clbits;
            if off
                .checked_add(n_args)
                .is_none_or(|end| end > self.args.len())
            {
                return Err(CircuitError::CorruptNode { node: idx });
            }
            for &q in &self.args[off..off + expected_arity as usize] {
                if q >= self.num_qubits {
                    return Err(CircuitError::QubitOutOfRange {
                        qubit: q,
                        num_qubits: self.num_qubits,
                    });
                }
            }
            for &c in &self.args[off + expected_arity as usize..off + n_args] {
                if c >= self.num_clbits {
                    return Err(CircuitError::ClbitOutOfRange {
                        clbit: c,
                        num_clbits: self.num_clbits,
                    });
                }
            }
            let poff = n.params_off as usize;
            if poff
                .checked_add(n.n_params as usize)
                .is_none_or(|end| end > self.params.len())
            {
                return Err(CircuitError::CorruptNode { node: idx });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::GateKind::{Cx, H, Rz, U3};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn circuit_is_send_sync() {
        assert_send_sync::<Circuit>();
        assert_send_sync::<Node>();
        assert_send_sync::<NodeId>();
    }

    #[test]
    fn node_is_twelve_bytes() {
        assert_eq!(std::mem::size_of::<Node>(), 12);
        assert_eq!(std::mem::size_of::<NodeId>(), 4);
    }

    #[test]
    fn build_and_validate() {
        let mut c = Circuit::new(3, 2);
        let h = c.add_gate(H, &[0], &[]);
        let cx = c.add_gate(Cx, &[0, 1], &[]);
        let m = c.add_measure(1, 0);
        let r = c.add_reset(0);
        c.validate().unwrap();

        assert_eq!(c.len(), 4);
        assert_eq!(c.get(h).qubits, &[0]);
        assert_eq!(c.get(h).gate(), Some(H));
        assert_eq!(c.get(cx).qubits, &[0, 1]);
        assert_eq!(c.get(cx).clbits, &[] as &[u32]);
        assert!(c.get(m).is_measure());
        assert_eq!(c.get(m).qubits, &[1]);
        assert_eq!(c.get(m).clbits, &[0]);
        assert!(c.get(r).is_reset());
        assert!(!c.is_unitary());
        assert!(c.is_clifford());
    }

    #[test]
    fn parameters_are_stored_in_pool() {
        let mut c = Circuit::new(2, 0);
        c.add_gate(Rz, &[0], &[0.5]);
        c.add_gate(U3, &[1], &[1.0, 2.0, 3.0]);
        c.validate().unwrap();
        let nodes: Vec<_> = c.iter().collect();
        assert_eq!(nodes[0].params, &[0.5]);
        assert_eq!(nodes[1].params, &[1.0, 2.0, 3.0]);
        assert_eq!(c.params.len(), 4);
    }

    #[test]
    fn rejects_bad_operands_and_params() {
        let mut c = Circuit::new(2, 1);
        assert_eq!(
            c.try_add_gate(H, &[2], &[]),
            Err(CircuitError::QubitOutOfRange {
                qubit: 2,
                num_qubits: 2
            })
        );
        assert_eq!(
            c.try_add_gate(Cx, &[0], &[]),
            Err(CircuitError::WrongArity {
                op: "cx",
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            c.try_add_gate(Rz, &[0], &[]),
            Err(CircuitError::WrongParamCount {
                op: "rz",
                expected: 1,
                got: 0
            })
        );
        assert_eq!(
            c.try_add_gate(Cx, &[1, 1], &[]),
            Err(CircuitError::DuplicateQubit { op: "cx", qubit: 1 })
        );
        assert_eq!(
            c.try_add_measure(0, 1),
            Err(CircuitError::ClbitOutOfRange {
                clbit: 1,
                num_clbits: 1
            })
        );
        assert_eq!(
            c.try_add_reset(5),
            Err(CircuitError::QubitOutOfRange {
                qubit: 5,
                num_qubits: 2
            })
        );
        assert!(c.is_empty());
    }

    #[test]
    fn memory_budget_under_64_bytes_per_gate() {
        // 1M nodes mixing two-qubit gates, one-qubit gates, and 1/3-parameter rotations.
        let mut c = Circuit::new(4, 0);
        let n = 1_000_000usize;
        for i in 0..n {
            match i % 4 {
                0 => {
                    c.add_gate(Cx, &[0, 1], &[]);
                }
                1 => {
                    c.add_gate(H, &[2], &[]);
                }
                2 => {
                    c.add_gate(Rz, &[3], &[0.25]);
                }
                _ => {
                    c.add_gate(U3, &[(i % 4) as u32], &[0.1, 0.2, 0.3]);
                }
            }
        }
        let per_gate = c.memory_bytes() as f64 / c.len() as f64;
        assert!(
            per_gate <= 64.0,
            "IR uses {per_gate:.1} bytes/gate, budget is 64"
        );
        c.validate().unwrap();
    }
}
