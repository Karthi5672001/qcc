//! Optimization passes for the qcc compiler.
//!
//! M2 scope: the peephole pipeline — single-qubit gate fusion ([`Fuse1q`]) and
//! cancellation of adjacent self-inverse two-qubit gates ([`CancelPairs`]),
//! iterated to a fixpoint by [`peephole`].
//!
//! Every pass is correct up to global phase (verified against the M0 unitary
//! oracle in the tests) and skips classically guarded regions.

pub mod cancel;
pub mod fuse;
pub mod u3;

pub use cancel::CancelPairs;
pub use fuse::Fuse1q;
pub use u3::unitary_to_u3;

use qcc_core::Circuit;
use qcc_pass::{PassManager, PassStats};

/// Default round cap for the peephole loop (each round that changes anything
/// strictly reduces the node count, so this is only a safety net).
pub const MAX_PEEPHOLE_ROUNDS: usize = 16;

/// Run the peephole pipeline: `Fuse1q`, then `CancelPairs`, repeated until a
/// full round makes no change.
pub fn peephole(circuit: &mut Circuit) -> Vec<PassStats> {
    peephole_with_rounds(circuit, MAX_PEEPHOLE_ROUNDS)
}

/// [`peephole`] with an explicit round cap.
pub fn peephole_with_rounds(circuit: &mut Circuit, max_rounds: usize) -> Vec<PassStats> {
    let mut pm = PassManager::new();
    pm.add(Fuse1q);
    pm.add(CancelPairs);
    pm.run_until_fixpoint(circuit, max_rounds)
}
