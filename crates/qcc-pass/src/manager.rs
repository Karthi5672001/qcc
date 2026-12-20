//! Pass trait and pass manager.

use crate::analysis::{Analysis, AnalysisCache};
use crate::plan::RewritePlan;
use qcc_core::Circuit;
use std::sync::Arc;

/// Context handed to [`Pass::plan`]: the circuit plus prepared analyses.
pub struct PlanCtx<'a> {
    circuit: &'a Circuit,
    cache: &'a AnalysisCache,
}

impl<'a> PlanCtx<'a> {
    /// The circuit being optimized (read-only during planning).
    pub fn circuit(&self) -> &'a Circuit {
        self.circuit
    }

    /// Fetch an analysis that [`Pass::prepare`] cached.
    ///
    /// # Panics
    /// Panics if the pass did not request this analysis in `prepare`.
    pub fn analysis<A: Analysis>(&self) -> Arc<A::Output> {
        self.cache
            .get_cached::<A>()
            .expect("pass used an analysis it did not prepare")
    }
}

/// A circuit transformation split into planning and commit.
///
/// * [`Pass::prepare`] fills the analysis cache (single-threaded).
/// * [`Pass::plan`] is pure and read-only. It may use threads internally as
///   long as results are deterministic; it must not depend on any mutable
///   state. The returned plan is applied to the circuit by the manager.
/// * [`Pass::commit`] defaults to [`RewritePlan::apply`] and is deterministic.
pub trait Pass {
    /// Short name used in reports.
    fn name(&self) -> &'static str;

    /// Compute any analyses needed by [`Pass::plan`].
    fn prepare(&self, _cache: &mut AnalysisCache, _circuit: &Circuit) {}

    /// Pure planning step.
    fn plan(&self, cx: &PlanCtx<'_>) -> RewritePlan;

    /// Apply a plan. The default rebuilds the arena deterministically.
    fn commit(&self, circuit: &mut Circuit, plan: RewritePlan) {
        plan.apply(circuit);
    }
}

/// Result of one pass invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassStats {
    pub pass: &'static str,
    pub nodes_before: usize,
    pub nodes_after: usize,
    /// Gate depth (unit-duration ASAP by qubit wires) before the pass.
    pub depth_before: usize,
    /// Gate depth after the pass.
    pub depth_after: usize,
    pub changed: bool,
}

/// Runs a sequence of passes, caching analyses between them.
#[derive(Default)]
pub struct PassManager {
    passes: Vec<Box<dyn Pass>>,
    cache: AnalysisCache,
}

impl PassManager {
    /// Create an empty manager.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a pass to the pipeline.
    pub fn add<P: Pass + 'static>(&mut self, pass: P) -> &mut Self {
        self.passes.push(Box::new(pass));
        self
    }

    /// Run every pass once.
    pub fn run(&mut self, circuit: &mut Circuit) -> Vec<PassStats> {
        let mut stats = Vec::with_capacity(self.passes.len());
        for pass in &self.passes {
            stats.push(run_one(pass.as_ref(), &mut self.cache, circuit));
        }
        stats
    }

    /// Run the pipeline until a whole round makes no change, or until
    /// `max_rounds` rounds have run. Returns stats for every invocation.
    ///
    /// Size-reducing rewrite rules (such as the peephole passes) strictly
    /// decrease the node count whenever any pass reports `changed`, so the
    /// loop always terminates; the round cap is a safety net.
    pub fn run_until_fixpoint(
        &mut self,
        circuit: &mut Circuit,
        max_rounds: usize,
    ) -> Vec<PassStats> {
        let mut all = Vec::new();
        for _ in 0..max_rounds {
            let round = self.run(circuit);
            let changed = round.iter().any(|s| s.changed);
            all.extend(round);
            if !changed {
                break;
            }
        }
        all
    }
}

fn run_one(pass: &dyn Pass, cache: &mut AnalysisCache, circuit: &mut Circuit) -> PassStats {
    let before = circuit.len();
    let depth_before = crate::analysis::gate_depth(circuit);
    pass.prepare(cache, circuit);
    let plan = {
        let cx = PlanCtx { circuit, cache };
        pass.plan(&cx)
    };
    let changed = !plan.is_empty();
    if changed {
        pass.commit(circuit, plan);
        cache.invalidate_all();
    }
    let after = circuit.len();
    let depth_after = if changed {
        crate::analysis::gate_depth(circuit)
    } else {
        depth_before
    };
    debug_assert_eq!(circuit.validate(), Ok(()));
    PassStats {
        pass: pass.name(),
        nodes_before: before,
        nodes_after: after,
        depth_before,
        depth_after,
        changed,
    }
}
