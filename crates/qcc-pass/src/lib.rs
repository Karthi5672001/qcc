//! Pass infrastructure for the qcc compiler.
//!
//! * [`analysis`] — read-only derived data ([`Analysis`] trait, [`AnalysisCache`],
//!   and the [`WireIndex`] per-wire adjacency index).
//! * [`plan`] — sparse, deterministic [`RewritePlan`]s and their `apply`.
//! * [`manager`] — the [`Pass`] trait (`prepare` → `plan` → `commit`) and
//!   [`PassManager`].
//! * [`parallel`] — an order-preserving parallel `map` (rayon behind the
//!   `parallel` feature).
//!
//! # Pass model
//!
//! 1. `prepare` runs single-threaded and fills the [`AnalysisCache`] with the
//!    analyses the pass needs.
//! 2. `plan` is pure and read-only over `&Circuit` plus cached analyses
//!    (`Arc`s). It may run work in parallel and returns a [`RewritePlan`].
//! 3. `commit` applies the plan to the circuit. Plans are applied in a fixed
//!    order and are deterministic, so parallel planning produces byte-identical
//!    output to serial planning.
//!
//! Any commit invalidates the analysis cache.

pub mod analysis;
pub mod manager;
pub mod parallel;
pub mod plan;

pub use analysis::{
    Analysis, AnalysisCache, DecodePlan, DecodePointInfo, NONE, WireIndex, decode_points,
    gate_depth, insert_decode_points,
};
pub use manager::{Pass, PassManager, PassStats, PlanCtx};
pub use parallel::map;
pub use plan::{NewGate, RewritePlan};
