//! Lowering a [`LogicalCircuit`] to a physical [`Circuit`] for a chosen code.
//!
//! # Strategy
//!
//! * **Preparations** (`prepz`/`prepx`): reset the block's data qubits, then
//!   measure the stabilizers of the "wrong" type with ancillas and correct
//!   them. Stabilizer generators are first reduced to RREF so that each
//!   measured generator has a pivot qubit that appears in no other generator;
//!   a `-1` outcome is corrected with a Pauli on that pivot, which therefore
//!   does not disturb previously measured generators. This requires a CSS
//!   code.
//! * **Clifford gates**: transversal implementations (`H`, `S`, `Sdg`, `X`,
//!   `Y`, `Z` on all data qubits where the code declares them; pairwise
//!   `cx`/`cz`/`swap` between two blocks for `k = 1` codes).
//! * **Measurement**: an ancilla is entangled with the logical Pauli operator
//!   and measured; the outcome is written to the requested clbit. This works
//!   for arbitrary Pauli products over several logical qubits (one shared
//!   ancilla) and handles `Y` by basis rotation.
//! * **Resets**: measure, then conditionally apply the logical Pauli that
//!   flips the outcome.
//! * **`if ... endif`** regions are preserved; internal syndrome/measurement
//!   outcomes use scratch clbits appended after the program's clbits.
//!
//! `T`/`Tdg` are rejected until magic-state injection (M9).

use crate::layout::QecLayout;
use crate::logical::{LKind, LOpRef, LogicalCircuit, LogicalError, PauliLabel};
use crate::pauli::PauliString;
use qcc_core::{Circuit, CircuitError, Condition, GateKind};
use std::fmt;

/// Errors from lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowerError {
    /// The logical program is invalid.
    Logical(LogicalError),
    /// Building the physical circuit failed.
    Circuit(CircuitError),
    /// The requested operation requires a CSS code.
    NotCss { op: &'static str },
    /// The code has no transversal implementation for this gate.
    UnsupportedGate { gate: LKind, reason: &'static str },
    /// A Pauli product measurement could not be lowered.
    InvalidPauliProduct,
    /// The number of clbits overflows `u32`.
    TooManyClbits,
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LowerError::Logical(e) => write!(f, "invalid logical circuit: {e}"),
            LowerError::Circuit(e) => write!(f, "physical circuit error: {e}"),
            LowerError::NotCss { op } => write!(f, "{op} requires a CSS code"),
            LowerError::UnsupportedGate { gate, reason } => {
                write!(f, "cannot lower logical {}: {reason}", gate.name())
            }
            LowerError::InvalidPauliProduct => write!(f, "invalid Pauli product measurement"),
            LowerError::TooManyClbits => write!(f, "clbit count overflows u32"),
        }
    }
}

impl std::error::Error for LowerError {}

impl From<LogicalError> for LowerError {
    fn from(e: LogicalError) -> Self {
        LowerError::Logical(e)
    }
}

impl From<CircuitError> for LowerError {
    fn from(e: CircuitError) -> Self {
        LowerError::Circuit(e)
    }
}

/// Result of lowering: the physical circuit plus how many scratch clbits were
/// appended after the logical program's clbits.
#[derive(Clone, Debug, PartialEq)]
pub struct Lowered {
    /// Physical circuit on `layout.num_qubits()` qubits.
    pub circuit: Circuit,
    /// Scratch clbits allocated after the logical program's clbits.
    pub scratch_clbits: u32,
}

/// Number of scratch clbits [`lower`] would allocate for `logical`.
pub fn scratch_clbits(logical: &LogicalCircuit, layout: &QecLayout) -> u32 {
    let code = layout.code();
    logical
        .iter()
        .map(|op| match op.kind {
            LKind::PrepZ => code.x_stabilizers().len() as u32,
            LKind::PrepX => code.z_stabilizers().len() as u32,
            LKind::ResetZ | LKind::ResetX => 1,
            LKind::MeasureZ | LKind::MeasureX | LKind::MeasureY => 1,
            LKind::PauliProductMeasure => 1,
            // Encoding the magic block, its injection measurement, and the
            // teleportation measurement.
            LKind::T | LKind::Tdg => code.x_stabilizers().len() as u32 + 2,
            _ => 0,
        })
        .sum()
}

/// Lower `logical` onto `layout`.
pub fn lower(logical: &LogicalCircuit, layout: &QecLayout) -> Result<Lowered, LowerError> {
    logical.validate()?;
    if layout.num_logical() != logical.num_qubits() as usize {
        return Err(LowerError::Logical(LogicalError::QubitOutOfRange {
            qubit: logical.num_qubits(),
            num_qubits: layout.num_logical() as u32,
        }));
    }
    let scratch_need = scratch_clbits(logical, layout);
    let total_clbits = logical
        .num_clbits()
        .checked_add(scratch_need)
        .ok_or(LowerError::TooManyClbits)?;
    let mut lowerer = Lowerer {
        layout,
        out: Circuit::new(layout.num_qubits(), total_clbits),
        next_scratch: logical.num_clbits(),
    };
    for op in logical.iter() {
        lowerer.lower_op(&op)?;
    }
    debug_assert_eq!(lowerer.out.validate(), Ok(()));
    Ok(Lowered {
        circuit: lowerer.out,
        scratch_clbits: scratch_need,
    })
}

struct Lowerer<'a> {
    layout: &'a QecLayout,
    out: Circuit,
    next_scratch: u32,
}

impl Lowerer<'_> {
    fn alloc_clbit(&mut self) -> Result<u32, LowerError> {
        let c = self.next_scratch;
        if c >= self.out.num_clbits() {
            return Err(LowerError::TooManyClbits);
        }
        self.next_scratch += 1;
        Ok(c)
    }

    fn data(&self, block: usize, q: usize) -> u32 {
        self.layout.data(block, q)
    }

    /// Number of `Y` positions in a Pauli string.
    fn y_count(pauli: &PauliString) -> u32 {
        (0..pauli.num_qubits())
            .filter(|&q| pauli.label(q) == 'Y')
            .count() as u32
    }

    /// Measure a Hermitian Pauli string on one block's data qubits into
    /// `clbit` using the block's measurement ancilla.
    ///
    /// The recorded bit is `0` for the `+1` eigenvalue and `1` for `-1`.
    fn measure_block_pauli(
        &mut self,
        block: usize,
        pauli: &PauliString,
        clbit: u32,
    ) -> Result<(), LowerError> {
        if !pauli.is_hermitian() {
            return Err(LowerError::InvalidPauliProduct);
        }
        let ancilla = self.layout.measure_ancilla(block);
        let n = self.layout.code().n();
        // Rotate the support so the measured operator becomes a tensor of Z.
        for q in 0..n {
            match pauli.label(q) {
                'X' => {
                    self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                }
                'Y' => {
                    self.out
                        .add_gate(GateKind::Sdg, &[self.data(block, q)], &[]);
                    self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                }
                _ => {}
            }
        }
        for q in 0..n {
            if pauli.label(q) != 'I' {
                self.out
                    .add_gate(GateKind::Cx, &[self.data(block, q), ancilla], &[]);
            }
        }
        let flip = (pauli.phase_exponent() as u32 + 4 - (Self::y_count(pauli) % 4)) % 4;
        if flip % 2 != 0 {
            return Err(LowerError::InvalidPauliProduct);
        }
        if flip == 2 {
            self.out.add_gate(GateKind::X, &[ancilla], &[]);
        }
        self.out.add_measure(ancilla, clbit);
        self.out.add_reset(ancilla);
        for q in 0..n {
            match pauli.label(q) {
                'X' => {
                    self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                }
                'Y' => {
                    self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                    self.out.add_gate(GateKind::S, &[self.data(block, q)], &[]);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn measure_stabilizer(&mut self, block: usize, stab: &PauliString) -> Result<u32, LowerError> {
        let clbit = self.alloc_clbit()?;
        self.measure_block_pauli(block, stab, clbit)?;
        Ok(clbit)
    }

    /// Emit `if (clbit == 1) { kind(target) }`.
    fn conditional_pauli(
        &mut self,
        clbit: u32,
        kind: GateKind,
        target: u32,
    ) -> Result<(), LowerError> {
        self.out.add_if(Condition {
            offset: clbit,
            width: 1,
            value: 1,
        });
        self.out.add_gate(kind, &[target], &[]);
        self.out.add_end_if();
        Ok(())
    }

    /// Reduce stabilizer rows to RREF by left-multiplying rows, returning the
    /// reduced generators and their pivot qubits.
    fn rref_rows(&self, rows: Vec<PauliString>) -> (Vec<PauliString>, Vec<usize>) {
        let n = self.layout.code().n();
        let mut mat = rows;
        let mut pivots: Vec<Option<usize>> = vec![None; mat.len()];
        let mut next_row = 0usize;
        for col in 0..n {
            let Some(found) = (next_row..mat.len()).find(|&r| mat[r].x(col) || mat[r].z(col))
            else {
                continue;
            };
            mat.swap(next_row, found);
            pivots.swap(next_row, found);
            pivots[next_row] = Some(col);
            let pivot_row = mat[next_row].clone();
            for (r, row) in mat.iter_mut().enumerate() {
                if r != next_row && (row.x(col) || row.z(col)) {
                    *row = row
                        .mul(&pivot_row)
                        .expect("stabilizer rows have equal length");
                }
            }
            next_row += 1;
            if next_row == mat.len() {
                break;
            }
        }
        let mut out_rows = Vec::new();
        let mut out_pivots = Vec::new();
        for (row, pivot) in mat.into_iter().zip(pivots) {
            if let Some(p) = pivot {
                out_rows.push(row);
                out_pivots.push(p);
            }
        }
        (out_rows, out_pivots)
    }

    /// Reset `block`'s data to `|0...0>` and project onto the code space by
    /// measuring X stabilizers (Z stabilizers are already `+1`).
    fn encode_zero(&mut self, block: usize) -> Result<(), LowerError> {
        let code = self.layout.code();
        if !code.is_css() {
            return Err(LowerError::NotCss { op: "prepz" });
        }
        for q in 0..code.n() {
            self.out.add_reset(self.data(block, q));
        }
        let xs: Vec<PauliString> = code.x_stabilizers().into_iter().cloned().collect();
        let (rows, pivots) = self.rref_rows(xs);
        for (row, pivot) in rows.iter().zip(pivots) {
            let clbit = self.measure_stabilizer(block, row)?;
            self.conditional_pauli(clbit, GateKind::Z, self.data(block, pivot))?;
        }
        Ok(())
    }

    fn prep_z(&mut self, logical: u32) -> Result<(), LowerError> {
        let code = self.layout.code();
        if code.k() != 1 {
            return Err(LowerError::UnsupportedGate {
                gate: LKind::PrepZ,
                reason: "preparations are only supported for k = 1 codes",
            });
        }
        let block = self.layout.block_of(logical);
        self.encode_zero(block)
    }

    fn prep_x(&mut self, logical: u32) -> Result<(), LowerError> {
        let code = self.layout.code();
        if code.k() != 1 {
            return Err(LowerError::UnsupportedGate {
                gate: LKind::PrepX,
                reason: "preparations are only supported for k = 1 codes",
            });
        }
        if !code.is_css() {
            return Err(LowerError::NotCss { op: "prepx" });
        }
        let block = self.layout.block_of(logical);
        for q in 0..code.n() {
            self.out.add_reset(self.data(block, q));
            self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
        }
        let zs: Vec<PauliString> = code.z_stabilizers().into_iter().cloned().collect();
        let (rows, pivots) = self.rref_rows(zs);
        for (row, pivot) in rows.iter().zip(pivots) {
            let clbit = self.measure_stabilizer(block, row)?;
            self.conditional_pauli(clbit, GateKind::X, self.data(block, pivot))?;
        }
        Ok(())
    }

    fn physical_gate(kind: LKind) -> Option<GateKind> {
        Some(match kind {
            LKind::H => GateKind::H,
            LKind::S => GateKind::S,
            LKind::Sdg => GateKind::Sdg,
            LKind::X => GateKind::X,
            LKind::Y => GateKind::Y,
            LKind::Z => GateKind::Z,
            _ => return None,
        })
    }

    fn transversal_single(&mut self, kind: LKind, logical: u32) -> Result<(), LowerError> {
        let code = self.layout.code();
        if code.k() != 1 {
            return Err(LowerError::UnsupportedGate {
                gate: kind,
                reason: "transversal single-qubit gates are only supported for k = 1 codes",
            });
        }
        if !code.supports_transversal(kind) {
            return Err(LowerError::UnsupportedGate {
                gate: kind,
                reason: "this code has no verified transversal implementation",
            });
        }
        let gate = Self::physical_gate(kind).expect("transversal gates are Clifford");
        let block = self.layout.block_of(logical);
        for q in 0..code.n() {
            self.out.add_gate(gate, &[self.data(block, q)], &[]);
        }
        Ok(())
    }

    fn transversal_two(&mut self, kind: LKind, a: u32, b: u32) -> Result<(), LowerError> {
        let code = self.layout.code();
        if code.k() != 1 {
            return Err(LowerError::UnsupportedGate {
                gate: kind,
                reason: "transversal two-qubit gates are only supported for k = 1 codes",
            });
        }
        if !code.is_css() {
            return Err(LowerError::NotCss {
                op: "two-qubit gate",
            });
        }
        let (block_a, block_b) = (self.layout.block_of(a), self.layout.block_of(b));
        let gate = match kind {
            LKind::Cx => GateKind::Cx,
            LKind::Cz => GateKind::Cz,
            LKind::Swap => GateKind::Swap,
            _ => unreachable!("not a two-qubit gate"),
        };
        for q in 0..code.n() {
            self.out
                .add_gate(gate, &[self.data(block_a, q), self.data(block_b, q)], &[]);
        }
        Ok(())
    }

    /// Measure a logical Pauli product into `clbit` using one shared ancilla.
    fn measure_logical_pauli(
        &mut self,
        targets: &[(u32, PauliLabel)],
        clbit: u32,
    ) -> Result<(), LowerError> {
        let code = self.layout.code();
        let n = code.n();
        let num_blocks = self.layout.num_blocks();
        let mut block_paulis: Vec<Option<PauliString>> = vec![None; num_blocks];
        for &(logical, label) in targets {
            let block = self.layout.block_of(logical);
            let j = self.layout.logical_index(logical);
            let rep = match label {
                PauliLabel::X => code.logical_x()[j].clone(),
                PauliLabel::Z => code.logical_z()[j].clone(),
                PauliLabel::Y => {
                    // Y_L = i X_L Z_L exactly on the code space.
                    let x = &code.logical_x()[j];
                    let z = &code.logical_z()[j];
                    let mut y = x.mul(z).expect("equal lengths");
                    y.set_phase_exponent((y.phase_exponent() + 1) % 4);
                    y
                }
            };
            let merged = match block_paulis[block].take() {
                None => rep,
                Some(prev) => prev.mul(&rep).expect("equal lengths"),
            };
            block_paulis[block] = Some(merged);
        }
        let mut phase = 0u8;
        let mut y_positions = 0u32;
        for pauli in block_paulis.iter().flatten() {
            phase = (phase + pauli.phase_exponent()) % 4;
            y_positions += Self::y_count(pauli);
        }
        let flip = (phase as u32 + 4 - (y_positions % 4)) % 4;
        if flip % 2 != 0 {
            return Err(LowerError::InvalidPauliProduct);
        }
        let first_block = block_paulis
            .iter()
            .position(|p| p.is_some())
            .ok_or(LowerError::InvalidPauliProduct)?;
        let ancilla = self.layout.measure_ancilla(first_block);
        // Rotate Y positions so every factor is X or Z.
        for (block, pauli) in block_paulis.iter().enumerate() {
            let Some(pauli) = pauli else { continue };
            for q in 0..n {
                match pauli.label(q) {
                    'X' => {
                        self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                    }
                    'Y' => {
                        self.out
                            .add_gate(GateKind::Sdg, &[self.data(block, q)], &[]);
                        self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                    }
                    _ => {}
                }
            }
        }
        for (block, pauli) in block_paulis.iter().enumerate() {
            let Some(pauli) = pauli else { continue };
            for q in 0..n {
                if pauli.label(q) != 'I' {
                    self.out
                        .add_gate(GateKind::Cx, &[self.data(block, q), ancilla], &[]);
                }
            }
        }
        if flip == 2 {
            self.out.add_gate(GateKind::X, &[ancilla], &[]);
        }
        self.out.add_measure(ancilla, clbit);
        self.out.add_reset(ancilla);
        for (block, pauli) in block_paulis.iter().enumerate() {
            let Some(pauli) = pauli else { continue };
            for q in 0..n {
                match pauli.label(q) {
                    'X' => {
                        self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                    }
                    'Y' => {
                        self.out.add_gate(GateKind::H, &[self.data(block, q)], &[]);
                        self.out.add_gate(GateKind::S, &[self.data(block, q)], &[]);
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn measure_single(&mut self, kind: LKind, logical: u32, clbit: u32) -> Result<(), LowerError> {
        let label = match kind {
            LKind::MeasureZ => PauliLabel::Z,
            LKind::MeasureX => PauliLabel::X,
            LKind::MeasureY => PauliLabel::Y,
            _ => unreachable!("not a measurement"),
        };
        self.measure_logical_pauli(&[(logical, label)], clbit)
    }

    fn reset(&mut self, kind: LKind, logical: u32) -> Result<(), LowerError> {
        let clbit = self.alloc_clbit()?;
        let (measure, correction) = match kind {
            LKind::ResetZ => (PauliLabel::Z, LKind::X),
            LKind::ResetX => (PauliLabel::X, LKind::Z),
            _ => unreachable!("not a reset"),
        };
        self.measure_logical_pauli(&[(logical, measure)], clbit)?;
        self.out.add_if(Condition {
            offset: clbit,
            width: 1,
            value: 1,
        });
        self.transversal_single(correction, logical)?;
        self.out.add_end_if();
        Ok(())
    }

    /// Prepare the magic state `T|+_L>` (or `Tdg|+_L>`) in the scratch block.
    ///
    /// Injection: a physical ancilla is prepared in `|T>` (or `|T†>`), a
    /// logical CNOT is applied from the ancilla onto the block (CNOTs over the
    /// logical-X support), and the ancilla is measured in the X basis. The
    /// block ends in the magic state, up to a logical Z correction when the
    /// outcome is 1.
    fn prepare_magic(&mut self, kind: LKind) -> Result<(), LowerError> {
        let code = self.layout.code();
        if code.k() != 1 {
            return Err(LowerError::UnsupportedGate {
                gate: kind,
                reason: "magic-state injection is only supported for k = 1 codes",
            });
        }
        let magic = self
            .layout
            .scratch_block(0)
            .ok_or(LowerError::UnsupportedGate {
                gate: kind,
                reason: "T gates need a scratch block (QecLayout::with_scratch_blocks)",
            })?;
        if !code.supports_transversal(LKind::Z) {
            return Err(LowerError::UnsupportedGate {
                gate: kind,
                reason: "magic-state injection needs a transversal logical Z correction",
            });
        }
        self.encode_zero(magic)?;
        let ancilla = self.layout.measure_ancilla(magic);
        self.out.add_reset(ancilla);
        self.out.add_gate(GateKind::H, &[ancilla], &[]);
        match kind {
            LKind::T => self.out.add_gate(GateKind::T, &[ancilla], &[]),
            LKind::Tdg => self.out.add_gate(GateKind::Tdg, &[ancilla], &[]),
            _ => unreachable!("not a magic-state gate"),
        };
        let logical_x = &code.logical_x()[0];
        for q in 0..code.n() {
            if logical_x.x(q) {
                self.out
                    .add_gate(GateKind::Cx, &[ancilla, self.data(magic, q)], &[]);
            }
        }
        self.out.add_gate(GateKind::H, &[ancilla], &[]);
        let clbit = self.alloc_clbit()?;
        self.out.add_measure(ancilla, clbit);
        self.out.add_reset(ancilla);
        self.out.add_if(Condition {
            offset: clbit,
            width: 1,
            value: 1,
        });
        // Logical Z correction on the magic block.
        for q in 0..code.n() {
            self.out.add_gate(GateKind::Z, &[self.data(magic, q)], &[]);
        }
        self.out.add_end_if();
        Ok(())
    }

    /// Apply the logical S (or S†) correction used by T teleportation.
    ///
    /// For the k = 1 CSS codes here, `S^{⊗n} = S_L Z_L` (and likewise for
    /// S†), verified by the lowering tests; appending a transversal Z gives
    /// the exact logical correction.
    fn logical_s_correction(&mut self, block: usize, dagger: bool) -> Result<(), LowerError> {
        let code = self.layout.code();
        let gate = if dagger { GateKind::Sdg } else { GateKind::S };
        for q in 0..code.n() {
            self.out.add_gate(gate, &[self.data(block, q)], &[]);
        }
        for q in 0..code.n() {
            self.out.add_gate(GateKind::Z, &[self.data(block, q)], &[]);
        }
        Ok(())
    }

    /// Lower a logical `T`/`Tdg` by magic-state teleportation.
    fn lower_t(&mut self, kind: LKind, logical: u32) -> Result<(), LowerError> {
        let code = self.layout.code();
        if code.k() != 1 {
            return Err(LowerError::UnsupportedGate {
                gate: kind,
                reason: "T gates are only supported for k = 1 codes",
            });
        }
        self.prepare_magic(kind)?;
        let magic = self.layout.scratch_block(0).expect("prepare_magic checked");
        let target = self.layout.block_of(logical);
        // CNOT from the target block to the magic block.
        for q in 0..code.n() {
            self.out.add_gate(
                GateKind::Cx,
                &[self.data(target, q), self.data(magic, q)],
                &[],
            );
        }
        let clbit = self.alloc_clbit()?;
        let z = code.logical_z()[0].clone();
        self.measure_block_pauli(magic, &z, clbit)?;
        self.out.add_if(Condition {
            offset: clbit,
            width: 1,
            value: 1,
        });
        self.logical_s_correction(target, kind == LKind::Tdg)?;
        self.out.add_end_if();
        // The scratch block is consumed; return it to |0...0> so it can be
        // reused and so the lowered circuit's ancilla blocks are clean.
        for q in 0..code.n() {
            self.out.add_reset(self.data(magic, q));
        }
        Ok(())
    }

    fn lower_op(&mut self, op: &LOpRef<'_>) -> Result<(), LowerError> {
        match op.kind {
            LKind::Barrier => {
                let mut qubits = Vec::new();
                for &l in op.qubits {
                    let block = self.layout.block_of(l);
                    let start = block * self.layout.block_stride();
                    for p in start..(start + self.layout.block_stride()) {
                        qubits.push(p as u32);
                    }
                }
                qubits.sort_unstable();
                qubits.dedup();
                self.out.add_barrier(&qubits);
            }
            LKind::PrepZ => self.prep_z(op.qubits[0])?,
            LKind::PrepX => self.prep_x(op.qubits[0])?,
            LKind::ResetZ | LKind::ResetX => self.reset(op.kind, op.qubits[0])?,
            LKind::H | LKind::S | LKind::Sdg | LKind::X | LKind::Y | LKind::Z => {
                self.transversal_single(op.kind, op.qubits[0])?
            }
            LKind::T | LKind::Tdg => self.lower_t(op.kind, op.qubits[0])?,
            LKind::Cx | LKind::Cz | LKind::Swap => {
                self.transversal_two(op.kind, op.qubits[0], op.qubits[1])?
            }
            LKind::MeasureZ | LKind::MeasureX | LKind::MeasureY => {
                self.measure_single(op.kind, op.qubits[0], op.clbits[0])?
            }
            LKind::PauliProductMeasure => {
                let targets: Vec<(u32, PauliLabel)> = op
                    .qubits
                    .iter()
                    .zip(op.paulis.iter())
                    .map(|(&q, &p)| {
                        Ok((
                            q,
                            PauliLabel::from_u32(p).ok_or(LowerError::InvalidPauliProduct)?,
                        ))
                    })
                    .collect::<Result<_, LowerError>>()?;
                self.measure_logical_pauli(&targets, op.clbits[0])?
            }
            LKind::If => {
                self.out
                    .add_if(op.condition.expect("if node has a condition"));
            }
            LKind::EndIf => {
                self.out.add_end_if();
            }
        }
        Ok(())
    }
}
