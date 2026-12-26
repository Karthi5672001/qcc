//! Composed decoder-failure budget.
//!
//! Three failure sources are composed by a conservative union bound:
//!
//! * `logical_risk` — the controller's own estimate/probability that the fast
//!   decision is in the wrong (or unverified) logical class, in `[0, 1]`;
//! * `fault_rate_upper` — the upper Wilson confidence bound on silent
//!   logical-impact classical decoder faults from a level-4 campaign
//!   ([`FaultSummary::silent_logical_rate_interval`]);
//! * `timeout_rate` — the fraction of decode jobs that missed the deadline in
//!   the deterministic queue model ([`QueueReport::missed_deadlines`] over
//!   [`QueueReport::jobs`]).
//!
//! The total is the clamped sum. It is a union bound: it assumes the three
//! failure events are not mutually exclusive, so it can be conservative. It
//! is deliberately simple and auditable — every term comes from an existing
//! certificate/fault/queue report rather than from an assumed independence
//! model.

use crate::fault::FaultSummary;
use crate::queue::QueueReport;

/// A composed decoder-failure budget (all terms in `[0, 1]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FailureBudget {
    /// Logical-class risk supplied by the controller (clamped to `[0, 1]`).
    pub logical_risk: f64,
    /// Wilson upper bound on silent logical classical faults.
    pub fault_rate_upper: f64,
    /// Fraction of queue jobs that missed their deadline.
    pub timeout_rate: f64,
    /// Clamped union-bound total.
    pub total: f64,
}

fn clamp_unit(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

/// Compose a [`FailureBudget`] from a logical risk, an optional fault-event
/// summary (its Wilson upper bound is used when events exist) and a queue
/// report.
pub fn compose_failure_budget(
    logical_risk: f64,
    summary: Option<&FaultSummary>,
    queue: &QueueReport,
) -> FailureBudget {
    let logical_risk = clamp_unit(logical_risk);
    let fault_rate_upper = summary
        .and_then(FaultSummary::silent_logical_rate_interval)
        .map(|(_, upper)| clamp_unit(upper))
        .unwrap_or(0.0);
    let timeout_rate = if queue.jobs == 0 {
        0.0
    } else {
        clamp_unit(queue.missed_deadlines as f64 / queue.jobs as f64)
    };
    let total = (logical_risk + fault_rate_upper + timeout_rate).min(1.0);
    FailureBudget {
        logical_risk,
        fault_rate_upper,
        timeout_rate,
        total,
    }
}

impl FailureBudget {
    /// Whether the union-bound total is at most `target`.
    pub fn meets_target(&self, target: f64) -> bool {
        !target.is_nan() && self.total <= target
    }
}
