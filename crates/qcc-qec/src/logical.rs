//! First-class logical QEC IR.
//!
//! A [`LogicalCircuit`] is an arena of logical operations on `num_qubits`
//! logical qubits and `num_clbits` classical bits. Logical operations are
//! real IR nodes (not inlined macros): gates, preparations, resets,
//! measurements (including multi-qubit Pauli product measurements), barriers,
//! and nested `if ... endif` regions with a condition side table.
//!
//! The IR is code-independent: a logical qubit is an abstract error-corrected
//! qubit. [`crate::lower`] maps a logical program onto a chosen
//! [`crate::code::StabilizerCode`] with a [`crate::layout::QecLayout`].

use qcc_core::Condition;
use std::fmt;

/// Maximum number of qubit operands of a single barrier.
pub const MAX_BARRIER_QUBITS: usize = u16::MAX as usize;

/// Kind of a logical operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum LKind {
    /// Compiler fence on the given logical qubits.
    Barrier = 0,
    /// Prepare `|0_L>`.
    PrepZ,
    /// Prepare `|+_L>`.
    PrepX,
    /// Reset to `|0_L>`.
    ResetZ,
    /// Reset to `|+_L>`.
    ResetX,
    /// Logical Hadamard (transversal where the code allows it).
    H,
    /// Logical phase gate.
    S,
    /// Logical inverse phase gate.
    Sdg,
    /// Logical Pauli X.
    X,
    /// Logical Pauli Y.
    Y,
    /// Logical Pauli Z.
    Z,
    /// Logical T gate (requires magic-state injection; M9).
    T,
    /// Logical inverse T gate.
    Tdg,
    /// Logical controlled-X.
    Cx,
    /// Logical controlled-Z.
    Cz,
    /// Logical SWAP.
    Swap,
    /// Measure logical Z, writing the outcome to a clbit.
    MeasureZ,
    /// Measure logical X, writing the outcome to a clbit.
    MeasureX,
    /// Measure logical Y, writing the outcome to a clbit.
    MeasureY,
    /// Measure a Pauli product of several logical qubits, writing the
    /// outcome to a clbit.
    PauliProductMeasure,
    /// Start of a classically guarded region.
    If,
    /// End of a classically guarded region.
    EndIf,
}

impl LKind {
    /// Number of logical qubit operands (fixed arity; barriers and Pauli
    /// product measurements carry it in the node).
    pub fn arity(self) -> u8 {
        match self {
            LKind::Barrier | LKind::If | LKind::EndIf | LKind::PauliProductMeasure => 0,
            LKind::PrepZ
            | LKind::PrepX
            | LKind::ResetZ
            | LKind::ResetX
            | LKind::H
            | LKind::S
            | LKind::Sdg
            | LKind::X
            | LKind::Y
            | LKind::Z
            | LKind::T
            | LKind::Tdg
            | LKind::MeasureZ
            | LKind::MeasureX
            | LKind::MeasureY => 1,
            LKind::Cx | LKind::Cz | LKind::Swap => 2,
        }
    }

    /// Number of clbit operands.
    pub fn num_clbits(self) -> u8 {
        match self {
            LKind::MeasureZ | LKind::MeasureX | LKind::MeasureY | LKind::PauliProductMeasure => 1,
            _ => 0,
        }
    }

    /// Whether this is a single-qubit Clifford gate.
    pub fn is_single_qubit_clifford(self) -> bool {
        matches!(
            self,
            LKind::H | LKind::S | LKind::Sdg | LKind::X | LKind::Y | LKind::Z
        )
    }

    /// Whether this is a two-qubit Clifford gate.
    pub fn is_two_qubit_clifford(self) -> bool {
        matches!(self, LKind::Cx | LKind::Cz | LKind::Swap)
    }

    /// Whether this gate is non-Clifford (needs magic states).
    pub fn is_non_clifford(self) -> bool {
        matches!(self, LKind::T | LKind::Tdg)
    }

    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => LKind::Barrier,
            1 => LKind::PrepZ,
            2 => LKind::PrepX,
            3 => LKind::ResetZ,
            4 => LKind::ResetX,
            5 => LKind::H,
            6 => LKind::S,
            7 => LKind::Sdg,
            8 => LKind::X,
            9 => LKind::Y,
            10 => LKind::Z,
            11 => LKind::T,
            12 => LKind::Tdg,
            13 => LKind::Cx,
            14 => LKind::Cz,
            15 => LKind::Swap,
            16 => LKind::MeasureZ,
            17 => LKind::MeasureX,
            18 => LKind::MeasureY,
            19 => LKind::PauliProductMeasure,
            20 => LKind::If,
            21 => LKind::EndIf,
            _ => return None,
        })
    }

    /// Short display name.
    pub fn name(self) -> &'static str {
        match self {
            LKind::Barrier => "barrier",
            LKind::PrepZ => "prepz",
            LKind::PrepX => "prepx",
            LKind::ResetZ => "resetz",
            LKind::ResetX => "resetx",
            LKind::H => "h",
            LKind::S => "s",
            LKind::Sdg => "sdg",
            LKind::X => "x",
            LKind::Y => "y",
            LKind::Z => "z",
            LKind::T => "t",
            LKind::Tdg => "tdg",
            LKind::Cx => "cx",
            LKind::Cz => "cz",
            LKind::Swap => "swap",
            LKind::MeasureZ => "measurez",
            LKind::MeasureX => "measurex",
            LKind::MeasureY => "measurey",
            LKind::PauliProductMeasure => "ppmeasure",
            LKind::If => "if",
            LKind::EndIf => "endif",
        }
    }
}

/// Pauli label used in Pauli product measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PauliLabel {
    /// Pauli X.
    X = 0,
    /// Pauli Y.
    Y = 1,
    /// Pauli Z.
    Z = 2,
}

impl PauliLabel {
    /// The single-character label.
    pub fn as_char(self) -> char {
        match self {
            PauliLabel::X => 'X',
            PauliLabel::Y => 'Y',
            PauliLabel::Z => 'Z',
        }
    }

    /// Decode the stored code.
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => PauliLabel::X,
            1 => PauliLabel::Y,
            2 => PauliLabel::Z,
            _ => return None,
        })
    }
}

/// One logical operation node (12 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LOp {
    kind: u8,
    arity: u16,
    args_off: u32,
    params_off: u32,
}

/// Stable index of an operation in a [`LogicalCircuit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LOpId(pub u32);

/// A borrowed view of one logical operation.
#[derive(Clone, Debug)]
pub struct LOpRef<'a> {
    pub id: LOpId,
    pub kind: LKind,
    /// Logical qubit operands (for `PauliProductMeasure`: the measured
    /// targets; for `If`: empty).
    pub qubits: &'a [u32],
    /// Classical operands (measurement target clbit).
    pub clbits: &'a [u32],
    /// Pauli label codes parallel to `qubits` (only for
    /// `PauliProductMeasure`; decode with [`PauliLabel::from_u32`]).
    pub paulis: &'a [u32],
    /// The condition carried by an `If` node.
    pub condition: Option<Condition>,
}

/// Errors from building or validating a logical circuit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LogicalError {
    /// A logical qubit index is out of range.
    QubitOutOfRange { qubit: u32, num_qubits: u32 },
    /// A clbit index is out of range.
    ClbitOutOfRange { clbit: u32, num_clbits: u32 },
    /// A gate was given the wrong number of operands.
    WrongArity {
        op: &'static str,
        expected: usize,
        got: usize,
    },
    /// A two-qubit gate repeats an operand.
    DuplicateQubit { op: &'static str, qubit: u32 },
    /// An operation has too many operands for the arena encoding.
    TooLarge,
    /// A Pauli product measurement has no targets, duplicate targets, or an
    /// invalid label.
    InvalidPauliProduct,
    /// A condition is invalid for the classical register.
    InvalidCondition {
        offset: u32,
        width: u32,
        num_clbits: u32,
    },
    /// An `if` or `endif` is unbalanced.
    UnbalancedConditional { op: usize },
}

impl fmt::Display for LogicalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LogicalError::QubitOutOfRange { qubit, num_qubits } => {
                write!(
                    f,
                    "logical qubit {qubit} out of range (num_qubits = {num_qubits})"
                )
            }
            LogicalError::ClbitOutOfRange { clbit, num_clbits } => {
                write!(f, "clbit {clbit} out of range (num_clbits = {num_clbits})")
            }
            LogicalError::WrongArity { op, expected, got } => {
                write!(f, "{op} expects {expected} operand(s), got {got}")
            }
            LogicalError::DuplicateQubit { op, qubit } => {
                write!(f, "{op} repeats operand {qubit}")
            }
            LogicalError::TooLarge => write!(f, "logical circuit exceeds arena limits"),
            LogicalError::InvalidPauliProduct => write!(
                f,
                "invalid Pauli product: need at least one distinct target and a valid label"
            ),
            LogicalError::InvalidCondition {
                offset,
                width,
                num_clbits,
            } => write!(
                f,
                "invalid condition: clbits {offset}..{} in a register of size {num_clbits}",
                u64::from(*offset) + u64::from(*width)
            ),
            LogicalError::UnbalancedConditional { op } => {
                write!(f, "unbalanced if/endif at operation {op}")
            }
        }
    }
}

impl std::error::Error for LogicalError {}

/// A first-class logical QEC program.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogicalCircuit {
    num_qubits: u32,
    num_clbits: u32,
    ops: Vec<LOp>,
    args: Vec<u32>,
    params: Vec<f64>,
    conditions: Vec<Condition>,
}

impl LogicalCircuit {
    /// An empty logical program.
    pub fn new(num_qubits: u32, num_clbits: u32) -> Self {
        Self {
            num_qubits,
            num_clbits,
            ops: Vec::new(),
            args: Vec::new(),
            params: Vec::new(),
            conditions: Vec::new(),
        }
    }

    /// Number of logical qubits.
    pub fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    /// Number of classical bits.
    pub fn num_clbits(&self) -> u32 {
        self.num_clbits
    }

    /// Number of operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the program is empty.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Heap bytes used by the arena.
    pub fn memory_bytes(&self) -> usize {
        self.ops.len() * std::mem::size_of::<LOp>()
            + self.args.len() * std::mem::size_of::<u32>()
            + self.params.len() * std::mem::size_of::<f64>()
            + self.conditions.len() * std::mem::size_of::<Condition>()
    }

    /// Borrow operation `id`.
    ///
    /// # Panics
    /// Panics if `id` is out of range.
    pub fn get(&self, id: LOpId) -> LOpRef<'_> {
        let op = &self.ops[id.0 as usize];
        let kind = LKind::from_u8(op.kind).expect("stored kind is valid");
        let arity = op.arity as usize;
        let off = op.args_off as usize;
        let n_clbits = kind.num_clbits() as usize;
        let (qubits, clbits, paulis) = match kind {
            LKind::PauliProductMeasure => (
                &self.args[off..off + arity],
                &self.args[off + 2 * arity..off + 2 * arity + 1],
                &self.args[off + arity..off + 2 * arity],
            ),
            _ => (
                &self.args[off..off + arity],
                &self.args[off + arity..off + arity + n_clbits],
                &[][..],
            ),
        };
        let condition = if kind == LKind::If {
            Some(self.conditions[self.args[off] as usize])
        } else {
            None
        };
        LOpRef {
            id,
            kind,
            qubits,
            clbits,
            paulis,
            condition,
        }
    }

    /// Iterate over operations in program order.
    pub fn iter(&self) -> impl Iterator<Item = LOpRef<'_>> + '_ {
        (0..self.ops.len() as u32).map(move |i| self.get(LOpId(i)))
    }

    fn check_qubits(&self, qubits: &[u32]) -> Result<(), LogicalError> {
        for &q in qubits {
            if q >= self.num_qubits {
                return Err(LogicalError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
        }
        Ok(())
    }

    fn check_clbits(&self, clbits: &[u32]) -> Result<(), LogicalError> {
        for &c in clbits {
            if c >= self.num_clbits {
                return Err(LogicalError::ClbitOutOfRange {
                    clbit: c,
                    num_clbits: self.num_clbits,
                });
            }
        }
        Ok(())
    }

    fn push(
        &mut self,
        kind: LKind,
        arity: u16,
        args: &[u32],
        params: &[f64],
    ) -> Result<LOpId, LogicalError> {
        let id = self.ops.len();
        if id >= u32::MAX as usize
            || self.args.len() + args.len() > u32::MAX as usize
            || self.params.len() + params.len() > u32::MAX as usize
        {
            return Err(LogicalError::TooLarge);
        }
        let args_off = self.args.len() as u32;
        let params_off = self.params.len() as u32;
        self.args.extend_from_slice(args);
        self.params.extend_from_slice(params);
        self.ops.push(LOp {
            kind: kind as u8,
            arity,
            args_off,
            params_off,
        });
        Ok(LOpId(id as u32))
    }

    fn add_one(&mut self, kind: LKind, q: u32) -> Result<LOpId, LogicalError> {
        self.check_qubits(&[q])?;
        self.push(kind, 1, &[q], &[])
    }

    fn add_two(&mut self, kind: LKind, a: u32, b: u32) -> Result<LOpId, LogicalError> {
        self.check_qubits(&[a, b])?;
        if a == b {
            return Err(LogicalError::DuplicateQubit {
                op: kind.name(),
                qubit: a,
            });
        }
        self.push(kind, 2, &[a, b], &[])
    }

    fn add_measure(&mut self, kind: LKind, q: u32, clbit: u32) -> Result<LOpId, LogicalError> {
        self.check_qubits(&[q])?;
        self.check_clbits(&[clbit])?;
        self.push(kind, 1, &[q, clbit], &[])
    }

    /// Append a logical barrier on `qubits`.
    pub fn add_barrier(&mut self, qubits: &[u32]) -> Result<LOpId, LogicalError> {
        if qubits.len() > MAX_BARRIER_QUBITS {
            return Err(LogicalError::TooLarge);
        }
        self.check_qubits(qubits)?;
        self.push(LKind::Barrier, qubits.len() as u16, qubits, &[])
    }

    /// Prepare `|0_L>` on `q`.
    pub fn prep_z(&mut self, q: u32) -> Result<LOpId, LogicalError> {
        self.add_one(LKind::PrepZ, q)
    }

    /// Prepare `|+_L>` on `q`.
    pub fn prep_x(&mut self, q: u32) -> Result<LOpId, LogicalError> {
        self.add_one(LKind::PrepX, q)
    }

    /// Reset `q` to `|0_L>`.
    pub fn reset_z(&mut self, q: u32) -> Result<LOpId, LogicalError> {
        self.add_one(LKind::ResetZ, q)
    }

    /// Reset `q` to `|+_L>`.
    pub fn reset_x(&mut self, q: u32) -> Result<LOpId, LogicalError> {
        self.add_one(LKind::ResetX, q)
    }

    /// Append a single-qubit logical gate (`H`, `S`, `Sdg`, `X`, `Y`, `Z`,
    /// `T`, `Tdg`).
    pub fn add_gate(&mut self, kind: LKind, q: u32) -> Result<LOpId, LogicalError> {
        assert_eq!(kind.arity(), 1, "not a one-qubit logical gate");
        assert!(!kind.is_two_qubit_clifford());
        self.add_one(kind, q)
    }

    /// Append a two-qubit logical gate (`Cx`, `Cz`, `Swap`).
    pub fn add_two_qubit(&mut self, kind: LKind, a: u32, b: u32) -> Result<LOpId, LogicalError> {
        assert_eq!(kind.arity(), 2, "not a two-qubit logical gate");
        self.add_two(kind, a, b)
    }

    /// Append a logical CNOT.
    pub fn cx(&mut self, control: u32, target: u32) -> Result<LOpId, LogicalError> {
        self.add_two(LKind::Cx, control, target)
    }

    /// Append a logical CZ.
    pub fn cz(&mut self, a: u32, b: u32) -> Result<LOpId, LogicalError> {
        self.add_two(LKind::Cz, a, b)
    }

    /// Append a logical SWAP.
    pub fn swap(&mut self, a: u32, b: u32) -> Result<LOpId, LogicalError> {
        self.add_two(LKind::Swap, a, b)
    }

    /// Append a logical measurement in the given basis, storing the outcome
    /// in `clbit` (`0` for the `+1` eigenvalue, `1` for `-1`).
    pub fn measure(&mut self, kind: LKind, q: u32, clbit: u32) -> Result<LOpId, LogicalError> {
        assert!(
            matches!(kind, LKind::MeasureZ | LKind::MeasureX | LKind::MeasureY),
            "not a logical measurement"
        );
        self.add_measure(kind, q, clbit)
    }

    /// Append a Pauli product measurement. `targets` are `(logical qubit,
    /// label)` pairs; the outcome is written to `clbit`.
    pub fn measure_pauli(
        &mut self,
        targets: &[(u32, PauliLabel)],
        clbit: u32,
    ) -> Result<LOpId, LogicalError> {
        if targets.is_empty() {
            return Err(LogicalError::InvalidPauliProduct);
        }
        let qubits: Vec<u32> = targets.iter().map(|(q, _)| *q).collect();
        self.check_qubits(&qubits)?;
        self.check_clbits(&[clbit])?;
        for (i, &q) in qubits.iter().enumerate() {
            if qubits[..i].contains(&q) {
                return Err(LogicalError::InvalidPauliProduct);
            }
        }
        let mut args = qubits.clone();
        args.extend(targets.iter().map(|(_, l)| *l as u32));
        args.push(clbit);
        self.push(LKind::PauliProductMeasure, targets.len() as u16, &args, &[])
    }

    /// Start a guarded region.
    pub fn add_if(&mut self, cond: Condition) -> Result<LOpId, LogicalError> {
        let width_ok = cond.width > 0
            && u64::from(cond.offset) + u64::from(cond.width) <= u64::from(self.num_clbits)
            && (cond.width >= 64 || cond.value < (1u64 << cond.width));
        if !width_ok {
            return Err(LogicalError::InvalidCondition {
                offset: cond.offset,
                width: cond.width,
                num_clbits: self.num_clbits,
            });
        }
        let cond_id = self.conditions.len() as u32;
        self.conditions.push(cond);
        self.push(LKind::If, 0, &[cond_id], &[])
    }

    /// End the innermost guarded region.
    pub fn add_end_if(&mut self) -> Result<LOpId, LogicalError> {
        self.push(LKind::EndIf, 0, &[], &[])
    }

    /// Check arena invariants and operand ranges.
    pub fn validate(&self) -> Result<(), LogicalError> {
        let mut depth: usize = 0;
        for (idx, op) in self.ops.iter().enumerate() {
            let kind = LKind::from_u8(op.kind).ok_or(LogicalError::TooLarge)?;
            let arity = op.arity as usize;
            let off = op.args_off as usize;
            let n_clbits = kind.num_clbits() as usize;
            let extra = if kind == LKind::PauliProductMeasure {
                arity + 1
            } else {
                n_clbits
            };
            let total = arity + extra;
            let end = off.checked_add(total).ok_or(LogicalError::TooLarge)?;
            if end > self.args.len() {
                return Err(LogicalError::TooLarge);
            }
            match kind {
                LKind::Barrier | LKind::If | LKind::EndIf | LKind::PauliProductMeasure => {}
                _ => {
                    if arity != kind.arity() as usize {
                        return Err(LogicalError::WrongArity {
                            op: kind.name(),
                            expected: kind.arity() as usize,
                            got: arity,
                        });
                    }
                }
            }
            if kind == LKind::If {
                let cond = self.conditions.get(self.args[off] as usize).ok_or(
                    LogicalError::InvalidCondition {
                        offset: 0,
                        width: 0,
                        num_clbits: self.num_clbits,
                    },
                )?;
                let ok = cond.width > 0
                    && u64::from(cond.offset) + u64::from(cond.width) <= u64::from(self.num_clbits)
                    && (cond.width >= 64 || cond.value < (1u64 << cond.width));
                if !ok {
                    return Err(LogicalError::InvalidCondition {
                        offset: cond.offset,
                        width: cond.width,
                        num_clbits: self.num_clbits,
                    });
                }
                depth += 1;
            } else if kind == LKind::EndIf {
                if depth == 0 {
                    return Err(LogicalError::UnbalancedConditional { op: idx });
                }
                depth -= 1;
            }
            if kind == LKind::PauliProductMeasure {
                let targets = &self.args[off..off + arity];
                for &q in targets {
                    if q >= self.num_qubits {
                        return Err(LogicalError::QubitOutOfRange {
                            qubit: q,
                            num_qubits: self.num_qubits,
                        });
                    }
                }
                for &p in &self.args[off + arity..off + 2 * arity] {
                    if PauliLabel::from_u32(p).is_none() {
                        return Err(LogicalError::InvalidPauliProduct);
                    }
                }
                if self.args[off + 2 * arity] >= self.num_clbits {
                    return Err(LogicalError::ClbitOutOfRange {
                        clbit: self.args[off + 2 * arity],
                        num_clbits: self.num_clbits,
                    });
                }
            } else {
                self.check_qubits(&self.args[off..off + arity])?;
                self.check_clbits(&self.args[off + arity..off + arity + n_clbits])?;
                if arity == 2 && self.args[off] == self.args[off + 1] {
                    return Err(LogicalError::DuplicateQubit {
                        op: kind.name(),
                        qubit: self.args[off],
                    });
                }
            }
        }
        if depth != 0 {
            return Err(LogicalError::UnbalancedConditional { op: self.ops.len() });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> LogicalCircuit {
        let mut c = LogicalCircuit::new(3, 2);
        c.prep_z(0).unwrap();
        c.add_gate(LKind::H, 0).unwrap();
        c.cx(0, 1).unwrap();
        c.cz(1, 2).unwrap();
        c.swap(0, 2).unwrap();
        c.add_gate(LKind::S, 1).unwrap();
        c.add_gate(LKind::Sdg, 1).unwrap();
        c.add_gate(LKind::X, 2).unwrap();
        c.add_gate(LKind::Y, 2).unwrap();
        c.add_gate(LKind::Z, 2).unwrap();
        c.add_gate(LKind::T, 0).unwrap();
        c.add_gate(LKind::Tdg, 0).unwrap();
        c.add_barrier(&[0, 1, 2]).unwrap();
        c.measure(LKind::MeasureZ, 0, 0).unwrap();
        c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 1,
        })
        .unwrap();
        c.add_gate(LKind::X, 1).unwrap();
        c.add_end_if().unwrap();
        c.measure_pauli(
            &[(0, PauliLabel::X), (1, PauliLabel::Y), (2, PauliLabel::Z)],
            1,
        )
        .unwrap();
        c
    }

    #[test]
    fn builds_and_validates() {
        let c = sample();
        c.validate().unwrap();
        assert_eq!(c.len(), 18);
        assert_eq!(c.num_qubits(), 3);
        assert_eq!(c.num_clbits(), 2);
        assert!(c.memory_bytes() > 0);
        let kinds: Vec<LKind> = c.iter().map(|o| o.kind).collect();
        assert_eq!(kinds[0], LKind::PrepZ);
        assert_eq!(kinds[4], LKind::Swap);
        let ppm = c.iter().last().unwrap();
        assert_eq!(ppm.kind, LKind::PauliProductMeasure);
        assert_eq!(ppm.qubits, &[0, 1, 2]);
        assert_eq!(ppm.paulis, &[0, 1, 2]);
        assert_eq!(ppm.clbits, &[1]);
        let if_node = c.iter().find(|o| o.kind == LKind::If).unwrap();
        assert_eq!(
            if_node.condition,
            Some(Condition {
                offset: 0,
                width: 1,
                value: 1
            })
        );
        assert!(LKind::H.is_single_qubit_clifford());
        assert!(LKind::Cx.is_two_qubit_clifford());
        assert!(!LKind::T.is_single_qubit_clifford());
        assert!(LKind::T.is_non_clifford());
    }

    #[test]
    fn rejects_invalid_operations() {
        let mut c = LogicalCircuit::new(2, 1);
        assert!(matches!(
            c.add_gate(LKind::H, 2),
            Err(LogicalError::QubitOutOfRange { .. })
        ));
        assert!(matches!(
            c.cx(0, 0),
            Err(LogicalError::DuplicateQubit { .. })
        ));
        assert!(matches!(
            c.measure(LKind::MeasureZ, 0, 1),
            Err(LogicalError::ClbitOutOfRange { .. })
        ));
        assert!(matches!(
            c.add_if(Condition {
                offset: 0,
                width: 2,
                value: 0
            }),
            Err(LogicalError::InvalidCondition { .. })
        ));
        assert!(matches!(
            c.measure_pauli(&[], 0),
            Err(LogicalError::InvalidPauliProduct)
        ));
        assert!(matches!(
            c.measure_pauli(&[(0, PauliLabel::X), (0, PauliLabel::Z)], 0),
            Err(LogicalError::InvalidPauliProduct)
        ));
        // Unbalanced guard.
        c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 0,
        })
        .unwrap();
        assert!(matches!(
            c.validate(),
            Err(LogicalError::UnbalancedConditional { .. })
        ));
        // Stray endif.
        let mut d = LogicalCircuit::new(1, 0);
        d.add_end_if().unwrap();
        assert!(matches!(
            d.validate(),
            Err(LogicalError::UnbalancedConditional { .. })
        ));
    }

    #[test]
    fn op_size_is_compact() {
        assert_eq!(std::mem::size_of::<LOp>(), 12);
        assert_eq!(std::mem::size_of::<LOpId>(), 4);
    }
}
