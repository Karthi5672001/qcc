//! Physical qubit allocation for logical QEC programs.
//!
//! A [`QecLayout`] assigns every logical qubit of a [`LogicalCircuit`] to a
//! code block and every code block to a contiguous range of physical qubits:
//!
//! ```text
//! block b: [ data (n) | stabilizer ancillas (n-k) | measurement ancilla (1) ]
//! ```
//!
//! With `k` logical qubits per block, logical qubit `l` lives in block
//! `l / k` at code-logical index `l % k`. The number of logical qubits must be
//! a multiple of `k`.

use crate::code::StabilizerCode;
use std::fmt;

/// Errors from constructing a [`QecLayout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// The number of logical qubits is not a multiple of the code's `k`.
    LogicalCountNotMultipleOfK { logical: usize, k: usize },
    /// The physical qubit count does not fit in `u32`.
    TooManyPhysicalQubits,
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutError::LogicalCountNotMultipleOfK { logical, k } => write!(
                f,
                "logical qubit count {logical} is not a multiple of the code's k = {k}"
            ),
            LayoutError::TooManyPhysicalQubits => write!(f, "physical qubit count overflows u32"),
        }
    }
}

impl std::error::Error for LayoutError {}

/// Deterministic physical allocation for `num_logical` logical qubits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QecLayout {
    code: StabilizerCode,
    num_blocks: usize,
    scratch_blocks: usize,
    block_stride: usize,
}

impl QecLayout {
    /// Allocate blocks for `num_logical` logical qubits encoded with `code`.
    pub fn new(code: StabilizerCode, num_logical: usize) -> Result<Self, LayoutError> {
        Self::with_scratch_blocks(code, num_logical, 0)
    }

    /// Like [`QecLayout::new`], with `scratch_blocks` extra blocks reserved for
    /// auxiliary encoded states (for example magic states used by `T` gates).
    pub fn with_scratch_blocks(
        code: StabilizerCode,
        num_logical: usize,
        scratch_blocks: usize,
    ) -> Result<Self, LayoutError> {
        let k = code.k();
        if k == 0 || num_logical % k != 0 {
            return Err(LayoutError::LogicalCountNotMultipleOfK {
                logical: num_logical,
                k,
            });
        }
        let num_blocks = num_logical / k;
        let block_stride = code.n() + code.stabilizers().len() + 1;
        let total_blocks = num_blocks
            .checked_add(scratch_blocks)
            .ok_or(LayoutError::TooManyPhysicalQubits)?;
        let total = total_blocks
            .checked_mul(block_stride)
            .ok_or(LayoutError::TooManyPhysicalQubits)?;
        if total > u32::MAX as usize {
            return Err(LayoutError::TooManyPhysicalQubits);
        }
        Ok(Self {
            code,
            num_blocks,
            scratch_blocks,
            block_stride,
        })
    }

    /// The code used by every block.
    pub fn code(&self) -> &StabilizerCode {
        &self.code
    }

    /// Number of code blocks holding logical qubits.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Number of reserved scratch blocks.
    pub fn scratch_blocks(&self) -> usize {
        self.scratch_blocks
    }

    /// Total number of blocks (logical + scratch).
    pub fn total_blocks(&self) -> usize {
        self.num_blocks + self.scratch_blocks
    }

    /// The `idx`-th scratch block, if reserved.
    pub fn scratch_block(&self, idx: usize) -> Option<usize> {
        (idx < self.scratch_blocks).then_some(self.num_blocks + idx)
    }

    /// Number of logical qubits encoded.
    pub fn num_logical(&self) -> usize {
        self.num_blocks * self.code.k()
    }

    /// Physical qubits per block (`n + (n - k) + 1`).
    pub fn block_stride(&self) -> usize {
        self.block_stride
    }

    /// Total physical qubits required.
    pub fn num_qubits(&self) -> u32 {
        (self.total_blocks() * self.block_stride) as u32
    }

    /// Block holding logical qubit `logical`.
    pub fn block_of(&self, logical: u32) -> usize {
        logical as usize / self.code.k()
    }

    /// Index of `logical` inside its block's logical qubit set.
    pub fn logical_index(&self, logical: u32) -> usize {
        logical as usize % self.code.k()
    }

    /// Physical data qubit `q` of block `block`.
    pub fn data(&self, block: usize, q: usize) -> u32 {
        debug_assert!(q < self.code.n());
        (block * self.block_stride + q) as u32
    }

    /// All data qubits of `block`, in code order.
    pub fn data_qubits(&self, block: usize) -> Vec<u32> {
        (0..self.code.n()).map(|q| self.data(block, q)).collect()
    }

    /// Ancilla qubit used to measure stabilizer `stab` of `block`.
    pub fn stabilizer_ancilla(&self, block: usize, stab: usize) -> u32 {
        debug_assert!(stab < self.code.stabilizers().len());
        (block * self.block_stride + self.code.n() + stab) as u32
    }

    /// Scratch ancilla used by logical Pauli measurements in `block`.
    pub fn measure_ancilla(&self, block: usize) -> u32 {
        (block * self.block_stride + self.code.n() + self.code.stabilizers().len()) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_blocks_deterministically() {
        let code = StabilizerCode::steane().unwrap();
        let layout = QecLayout::new(code.clone(), 2).unwrap();
        assert_eq!(layout.num_blocks(), 2);
        assert_eq!(layout.num_logical(), 2);
        assert_eq!(layout.block_stride(), 7 + 6 + 1);
        assert_eq!(layout.num_qubits(), 2 * 14);
        assert_eq!(layout.block_of(0), 0);
        assert_eq!(layout.block_of(1), 1);
        assert_eq!(layout.logical_index(1), 0);
        assert_eq!(layout.data(1, 0), 14);
        assert_eq!(layout.data_qubits(0), (0..7).collect::<Vec<u32>>());
        assert_eq!(layout.stabilizer_ancilla(0, 0), 7);
        assert_eq!(layout.measure_ancilla(1), 2 * 14 - 1);
        assert_eq!(layout.code(), &code);
    }

    #[test]
    fn multi_logical_blocks_and_errors() {
        let code = StabilizerCode::four_two_two().unwrap();
        let layout = QecLayout::new(code, 4).unwrap();
        assert_eq!(layout.num_blocks(), 2);
        assert_eq!(layout.block_of(3), 1);
        assert_eq!(layout.logical_index(3), 1);

        let code = StabilizerCode::four_two_two().unwrap();
        assert_eq!(
            QecLayout::new(code, 3),
            Err(LayoutError::LogicalCountNotMultipleOfK { logical: 3, k: 2 })
        );
        let code = StabilizerCode::steane().unwrap();
        let with_scratch = QecLayout::with_scratch_blocks(code, 1, 2).unwrap();
        assert_eq!(with_scratch.total_blocks(), 3);
        assert_eq!(with_scratch.scratch_blocks(), 2);
        assert_eq!(with_scratch.scratch_block(0), Some(1));
        assert_eq!(with_scratch.scratch_block(1), Some(2));
        assert_eq!(with_scratch.scratch_block(2), None);
        assert_eq!(with_scratch.num_qubits(), 3 * 14);
    }
}
