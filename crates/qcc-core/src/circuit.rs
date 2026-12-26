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

/// Maximum number of qubits a single `barrier` node can cover.
///
/// Wider barriers are split into chunks by the frontend.
pub const MAX_BARRIER_QUBITS: usize = u16::MAX as usize;

impl OpCode {
    /// `measure q -> c`; arguments are `[qubit, clbit]`.
    pub const MEASURE: OpCode = OpCode(0x0100);
    /// `reset q`; arguments are `[qubit]`.
    pub const RESET: OpCode = OpCode(0x0101);
    /// `barrier q0, q1, ...`; arguments are the covered qubits (variable arity).
    pub const BARRIER: OpCode = OpCode(0x0102);
    /// Start of a classically guarded region: `if (clbits[..] == value)`.
    ///
    /// The node's argument is an index into the circuit's condition table;
    /// the region runs until the matching [`OpCode::END_IF`]. `if` nodes can
    /// nest.
    pub const IF: OpCode = OpCode(0x0103);
    /// End of a classically guarded region.
    pub const END_IF: OpCode = OpCode(0x0104);
    /// Certificate decode point: arguments are `[qubits..., policy_id]`.
    /// A classical fence: no quantum effect itself, but simulators/runtimes
    /// invoke the decoder for the covered block at this point.
    pub const DECODE: OpCode = OpCode(0x0105);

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

    /// Whether this is a barrier.
    pub const fn is_barrier(self) -> bool {
        self.0 == Self::BARRIER.0
    }

    /// Whether this starts a classically guarded region.
    pub const fn is_if(self) -> bool {
        self.0 == Self::IF.0
    }

    /// Whether this ends a classically guarded region.
    pub const fn is_end_if(self) -> bool {
        self.0 == Self::END_IF.0
    }

    /// Whether this is a certificate decode point.
    pub const fn is_decode(self) -> bool {
        self.0 == Self::DECODE.0
    }

    /// Number of real parameters for this opcode (derived, never stored).
    pub fn num_params(self) -> u8 {
        match self.as_gate() {
            Some(g) => g.num_params(),
            None => 0,
        }
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        if let Some(g) = self.as_gate() {
            g.name()
        } else if self.is_measure() {
            "measure"
        } else if self.is_reset() {
            "reset"
        } else if self.is_barrier() {
            "barrier"
        } else if self.is_if() {
            "if"
        } else if self.is_end_if() {
            "endif"
        } else if self.is_decode() {
            "decode"
        } else {
            "invalid"
        }
    }
}

/// A classical-register condition: execute the guarded region iff the
/// `width` clbits starting at `offset` form the unsigned integer `value`.
///
/// Bits are little-endian: `clbits[offset + i]` has weight `2^i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Condition {
    pub offset: u32,
    pub width: u32,
    pub value: u64,
}

/// Policy attached to a `decode` node: which block is being decoded, by
/// which decoder/model, under what deadline, and how the runtime should
/// react to the certificate gap. Stored in a side table like [`Condition`]
/// so nodes stay 12 bytes. `gap_threshold_q16` is a signed Q16.16 value;
/// `escalate_to` is a decoder id, or 0 for "no escalation".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CertPolicy {
    pub block_id: u32,
    pub decoder_id: u8,
    pub escalate_to: u8,
    pub model_id: u32,
    pub deadline_cycles: u16,
    pub gap_threshold_q16: i32,
}

/// One node of the arena. 12 bytes.
///
/// The number of parameters is derived from the opcode, so only a 16-bit
/// arity needs to be stored (gates have arity 1–2; barriers may cover many
/// qubits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    op: u16,
    arity: u16,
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
    /// Present only on `if` nodes.
    pub condition: Option<Condition>,
    /// Index into the circuit's certificate-policy table; present only on
    /// `decode` nodes.
    pub cert_policy: Option<usize>,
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

    /// Whether this node is a barrier.
    pub fn is_barrier(&self) -> bool {
        self.op.is_barrier()
    }

    /// Whether this node starts a classically guarded region.
    pub fn is_if(&self) -> bool {
        self.op.is_if()
    }

    /// Whether this node ends a classically guarded region.
    pub fn is_end_if(&self) -> bool {
        self.op.is_end_if()
    }

    /// Whether this node is a certificate decode point.
    pub fn is_decode(&self) -> bool {
        self.op.is_decode()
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
    InvalidCondition {
        offset: u32,
        width: u32,
        num_clbits: u32,
    },
    UnbalancedConditional {
        node: usize,
    },
    InvalidCertPolicy {
        policy: u32,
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
            CircuitError::InvalidCondition {
                offset,
                width,
                num_clbits,
            } => write!(
                f,
                "invalid condition: no clbits {offset}..{} in a register of size {num_clbits} (or a value that does not fit)",
                u64::from(*offset) + u64::from(*width)
            ),
            CircuitError::UnbalancedConditional { node } => {
                write!(f, "unbalanced if/endif at node {node}")
            }
            CircuitError::InvalidCertPolicy { policy } => {
                write!(
                    f,
                    "decode node references undefined certificate policy {policy}"
                )
            }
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
    conditions: Vec<Condition>,
    cert_policies: Vec<CertPolicy>,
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
            conditions: Vec::new(),
            cert_policies: Vec::new(),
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
            + self.conditions.len() * std::mem::size_of::<Condition>()
            + self.cert_policies.len() * std::mem::size_of::<CertPolicy>()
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
            u16::from(kind.arity()),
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
        self.push_node(OpCode::MEASURE, 1, &[qubit], &[clbit], &[])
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
        self.push_node(OpCode::RESET, 1, &[qubit], &[], &[])
    }

    /// Append a reset. See [`Circuit::try_add_reset`].
    pub fn add_reset(&mut self, qubit: u32) -> NodeId {
        self.try_add_reset(qubit)
            .unwrap_or_else(|e| panic!("invalid reset: {e}"))
    }

    /// Append a barrier covering `qubits`.
    ///
    /// A barrier is a compiler fence: no optimisation or scheduling pass may
    /// move operations across it on the covered qubits. It has no effect on
    /// the simulated state. Duplicate qubits are allowed (and redundant).
    ///
    /// Barriers wider than [`MAX_BARRIER_QUBITS`] are rejected with
    /// [`CircuitError::TooLarge`]; the frontend splits wider barriers into
    /// chunks.
    pub fn try_add_barrier(&mut self, qubits: &[u32]) -> Result<NodeId, CircuitError> {
        if qubits.len() > MAX_BARRIER_QUBITS {
            return Err(CircuitError::TooLarge);
        }
        for &q in qubits {
            if q >= self.num_qubits {
                return Err(CircuitError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
        }
        self.push_node(OpCode::BARRIER, qubits.len() as u16, qubits, &[], &[])
    }

    /// Append a barrier. See [`Circuit::try_add_barrier`].
    pub fn add_barrier(&mut self, qubits: &[u32]) -> NodeId {
        self.try_add_barrier(qubits)
            .unwrap_or_else(|e| panic!("invalid barrier: {e}"))
    }

    /// Append the start of a classically guarded region.
    ///
    /// Every node after this one, up to the matching
    /// [`Circuit::try_add_end_if`], is executed only if the condition holds.
    /// Regions may nest; [`Circuit::validate`] checks the pairing.
    pub fn try_add_if(&mut self, cond: Condition) -> Result<NodeId, CircuitError> {
        let width_ok = cond.width > 0
            && u64::from(cond.offset) + u64::from(cond.width) <= u64::from(self.num_clbits)
            && (cond.width >= 64 || cond.value < (1u64 << cond.width));
        if !width_ok {
            return Err(CircuitError::InvalidCondition {
                offset: cond.offset,
                width: cond.width,
                num_clbits: self.num_clbits,
            });
        }
        let cond_id = self.conditions.len();
        if cond_id >= u32::MAX as usize
            || self.nodes.len() >= u32::MAX as usize
            || self.args.len() >= u32::MAX as usize
        {
            return Err(CircuitError::TooLarge);
        }
        let args_off = self.args.len() as u32;
        self.conditions.push(cond);
        self.args.push(cond_id as u32);
        let id = self.nodes.len();
        self.nodes.push(Node {
            op: OpCode::IF.0,
            arity: 0,
            args_off,
            params_off: 0,
        });
        Ok(NodeId(id as u32))
    }

    /// Append an `if` guard. See [`Circuit::try_add_if`].
    pub fn add_if(&mut self, cond: Condition) -> NodeId {
        self.try_add_if(cond)
            .unwrap_or_else(|e| panic!("invalid if: {e}"))
    }

    /// Append the end of the innermost open classically guarded region.
    pub fn try_add_end_if(&mut self) -> Result<NodeId, CircuitError> {
        if self.nodes.len() >= u32::MAX as usize {
            return Err(CircuitError::TooLarge);
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            op: OpCode::END_IF.0,
            arity: 0,
            args_off: 0,
            params_off: 0,
        });
        Ok(NodeId(id as u32))
    }

    /// Append an `endif` marker. See [`Circuit::try_add_end_if`].
    pub fn add_end_if(&mut self) -> NodeId {
        self.try_add_end_if()
            .unwrap_or_else(|e| panic!("invalid endif: {e}"))
    }

    /// Register a certificate policy and return its side-table index.
    pub fn add_cert_policy(&mut self, policy: CertPolicy) -> usize {
        let idx = self.cert_policies.len();
        self.cert_policies.push(policy);
        idx
    }

    /// The circuit's certificate-policy table.
    pub fn cert_policies(&self) -> &[CertPolicy] {
        &self.cert_policies
    }

    /// Look up a certificate policy by side-table index.
    pub fn cert_policy(&self, idx: usize) -> Option<&CertPolicy> {
        self.cert_policies.get(idx)
    }

    /// Append a certificate decode point over `qubits` under policy
    /// `policy_idx` (see [`Circuit::add_cert_policy`]).
    pub fn try_add_decode(
        &mut self,
        policy_idx: usize,
        qubits: &[u32],
    ) -> Result<NodeId, CircuitError> {
        if policy_idx >= self.cert_policies.len() {
            return Err(CircuitError::InvalidCertPolicy {
                policy: policy_idx as u32,
            });
        }
        if qubits.len() > MAX_BARRIER_QUBITS {
            return Err(CircuitError::TooLarge);
        }
        for &q in qubits {
            if q >= self.num_qubits {
                return Err(CircuitError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
        }
        self.push_node(
            OpCode::DECODE,
            qubits.len() as u16,
            qubits,
            &[policy_idx as u32],
            &[],
        )
    }

    /// Append a certificate decode point. See [`Circuit::try_add_decode`].
    pub fn add_decode(&mut self, policy_idx: usize, qubits: &[u32]) -> NodeId {
        self.try_add_decode(policy_idx, qubits)
            .unwrap_or_else(|e| panic!("invalid decode: {e}"))
    }

    fn push_node(
        &mut self,
        op: OpCode,
        arity: u16,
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
        let np = op.num_params() as usize;
        let off = n.args_off as usize;
        let poff = n.params_off as usize;
        let condition = if op.is_if() {
            Some(self.conditions[self.args[off] as usize])
        } else {
            None
        };
        let cert_policy = if op.is_decode() {
            Some(self.args[off + nq] as usize)
        } else {
            None
        };
        NodeRef {
            id,
            op,
            qubits: &self.args[off..off + nq],
            clbits: &self.args[off + nq..off + nq + nc],
            params: &self.params[poff..poff + np],
            condition,
            cert_policy,
        }
    }

    /// Iterate over all nodes in program order.
    pub fn iter(&self) -> impl Iterator<Item = NodeRef<'_>> + '_ {
        (0..self.nodes.len() as u32).map(move |i| self.get(NodeId(i)))
    }

    /// Whether the circuit has a unitary semantics: every node is a gate or a
    /// barrier (barriers are no-ops for the represented unitary).
    pub fn is_unitary(&self) -> bool {
        self.iter()
            .all(|n| n.op.as_gate().is_some() || n.op.is_barrier())
    }

    /// Whether every gate is Clifford. Measurements, resets, barriers, and
    /// classical conditionals are allowed.
    pub fn is_clifford(&self) -> bool {
        self.iter().all(|n| match n.op.as_gate() {
            Some(g) => g.is_clifford(),
            None => {
                n.op.is_measure()
                    || n.op.is_reset()
                    || n.op.is_barrier()
                    || n.op.is_if()
                    || n.op.is_end_if()
                    || n.op.is_decode()
            }
        })
    }

    /// Check all arena invariants and operand ranges.
    pub fn validate(&self) -> Result<(), CircuitError> {
        let mut if_depth: usize = 0;
        for (idx, n) in self.nodes.iter().enumerate() {
            let op = OpCode(n.op);
            // (fixed arity or variable, number of clbit arguments, extra args)
            let (fixed_arity, n_clbits, n_extra) = if let Some(g) = op.as_gate() {
                (Some(u16::from(g.arity())), 0usize, 0usize)
            } else if op.is_measure() {
                (Some(1), 1, 0)
            } else if op.is_reset() {
                (Some(1), 0, 0)
            } else if op.is_barrier() {
                (None, 0, 0)
            } else if op.is_if() {
                (Some(0), 0, 1)
            } else if op.is_end_if() {
                (Some(0), 0, 0)
            } else if op.is_decode() {
                (None, 0, 1)
            } else {
                return Err(CircuitError::InvalidOpcode(n.op));
            };
            if let Some(expected) = fixed_arity {
                if n.arity != expected {
                    return Err(CircuitError::CorruptNode { node: idx });
                }
            }
            let nq = n.arity as usize;
            let off = n.args_off as usize;
            let n_args = nq + n_clbits + n_extra;
            if off
                .checked_add(n_args)
                .is_none_or(|end| end > self.args.len())
            {
                return Err(CircuitError::CorruptNode { node: idx });
            }
            for &q in &self.args[off..off + nq] {
                if q >= self.num_qubits {
                    return Err(CircuitError::QubitOutOfRange {
                        qubit: q,
                        num_qubits: self.num_qubits,
                    });
                }
            }
            for &c in &self.args[off + nq..off + nq + n_clbits] {
                if c >= self.num_clbits {
                    return Err(CircuitError::ClbitOutOfRange {
                        clbit: c,
                        num_clbits: self.num_clbits,
                    });
                }
            }
            let poff = n.params_off as usize;
            if poff
                .checked_add(op.num_params() as usize)
                .is_none_or(|end| end > self.params.len())
            {
                return Err(CircuitError::CorruptNode { node: idx });
            }
            if op.is_if() {
                let cond_id = self.args[off + nq + n_clbits] as usize;
                let Some(cond) = self.conditions.get(cond_id) else {
                    return Err(CircuitError::CorruptNode { node: idx });
                };
                let ok = cond.width > 0
                    && u64::from(cond.offset) + u64::from(cond.width) <= u64::from(self.num_clbits)
                    && (cond.width >= 64 || cond.value < (1u64 << cond.width));
                if !ok {
                    return Err(CircuitError::CorruptNode { node: idx });
                }
                if_depth += 1;
            } else if op.is_end_if() {
                if if_depth == 0 {
                    return Err(CircuitError::UnbalancedConditional { node: idx });
                }
                if_depth -= 1;
            } else if op.is_decode() {
                let policy_idx = self.args[off + nq] as usize;
                if policy_idx >= self.cert_policies.len() {
                    return Err(CircuitError::CorruptNode { node: idx });
                }
            }
        }
        if if_depth != 0 {
            return Err(CircuitError::UnbalancedConditional {
                node: self.nodes.len(),
            });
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
    fn decode_node_validates_and_resolves_policy() {
        let mut c = Circuit::new(3, 1);
        let policy = CertPolicy {
            block_id: 0,
            decoder_id: 1,
            escalate_to: 2,
            model_id: 42,
            deadline_cycles: 250,
            gap_threshold_q16: 32768,
        };
        let idx = c.add_cert_policy(policy);
        assert_eq!(idx, 0);
        let d = c.add_decode(idx, &[0, 1, 2]);
        c.validate().unwrap();
        let n = c.get(d);
        assert!(n.is_decode());
        assert_eq!(n.qubits, &[0, 1, 2]);
        assert_eq!(n.cert_policy, Some(0));
        assert_eq!(c.cert_policy(0), Some(&policy));
        assert!(c.is_clifford());
        assert!(!c.is_unitary());
        assert_eq!(
            c.try_add_decode(9, &[0]),
            Err(CircuitError::InvalidCertPolicy { policy: 9 })
        );
    }

    #[test]
    fn barrier_supports_many_qubits_and_validates() {
        let mut c = Circuit::new(300, 0);
        let qs: Vec<u32> = (0..300).collect();
        let id = c.add_barrier(&qs);
        c.validate().unwrap();
        let n = c.get(id);
        assert!(n.is_barrier());
        assert_eq!(n.op, OpCode::BARRIER);
        assert_eq!(n.qubits.len(), 300);
        assert!(n.params.is_empty());
        assert!(c.is_unitary());
        assert!(c.is_clifford());

        assert_eq!(
            c.try_add_barrier(&[300]),
            Err(CircuitError::QubitOutOfRange {
                qubit: 300,
                num_qubits: 300
            })
        );
        let huge = vec![0u32; MAX_BARRIER_QUBITS + 1];
        assert_eq!(c.try_add_barrier(&huge), Err(CircuitError::TooLarge));

        // Barrier arguments occupy the argument pool like qubit operands.
        let mut c2 = Circuit::new(4, 0);
        c2.add_gate(H, &[0], &[]);
        let b = c2.add_barrier(&[0, 2, 3]);
        c2.add_gate(Cx, &[0, 1], &[]);
        c2.validate().unwrap();
        assert_eq!(c2.get(b).qubits, &[0, 2, 3]);
        assert_eq!(c2.len(), 3);
    }

    #[test]
    fn conditional_guards_construct_and_validate() {
        let mut c = Circuit::new(1, 2);
        let cond = Condition {
            offset: 0,
            width: 2,
            value: 1,
        };
        let if_id = c.add_if(cond);
        c.add_gate(H, &[0], &[]);
        let end = c.add_end_if();
        c.validate().unwrap();

        let n = c.get(if_id);
        assert!(n.is_if());
        assert_eq!(n.op, OpCode::IF);
        assert_eq!(n.condition, Some(cond));
        assert!(n.qubits.is_empty());
        assert!(n.clbits.is_empty());
        assert!(n.params.is_empty());
        assert!(c.get(end).is_end_if());
        assert!(!c.is_unitary());
        assert!(c.is_clifford());
        assert_eq!(
            c.memory_bytes(),
            3 * std::mem::size_of::<Node>()
                + 2 * std::mem::size_of::<u32>() // cond id + H's qubit
                + std::mem::size_of::<Condition>()
        );

        // Invalid conditions: zero width, out of range, value too large.
        for bad in [
            Condition {
                offset: 0,
                width: 0,
                value: 0,
            },
            Condition {
                offset: 1,
                width: 2,
                value: 0,
            },
            Condition {
                offset: 0,
                width: 2,
                value: 4,
            },
        ] {
            assert!(matches!(
                c.try_add_if(bad),
                Err(CircuitError::InvalidCondition { .. })
            ));
        }

        // A maximal value for the register width is fine.
        let ok = c
            .try_add_if(Condition {
                offset: 0,
                width: 2,
                value: 3,
            })
            .unwrap();
        assert_eq!(
            c.get(ok).condition,
            Some(Condition {
                offset: 0,
                width: 2,
                value: 3
            })
        );
        c.try_add_end_if().unwrap();
        c.validate().unwrap();
    }

    #[test]
    fn validate_rejects_unbalanced_and_corrupt_conditionals() {
        // Open guard without an endif.
        let mut c = Circuit::new(1, 1);
        c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 0,
        });
        assert!(matches!(
            c.validate(),
            Err(CircuitError::UnbalancedConditional { .. })
        ));

        // Stray endif.
        let mut c = Circuit::new(1, 1);
        c.add_end_if();
        assert!(matches!(
            c.validate(),
            Err(CircuitError::UnbalancedConditional { .. })
        ));

        // A condition table entry that no longer fits the register.
        let mut c = Circuit::new(1, 1);
        c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 0,
        });
        c.add_end_if();
        c.validate().unwrap();
        c.conditions[0].width = 2;
        assert!(matches!(
            c.validate(),
            Err(CircuitError::CorruptNode { .. })
        ));

        // An out-of-range condition index in the argument pool.
        let mut c = Circuit::new(1, 1);
        let id = c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 0,
        });
        c.add_end_if();
        c.args[id.0 as usize] = 7;
        assert!(matches!(
            c.validate(),
            Err(CircuitError::CorruptNode { .. })
        ));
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
