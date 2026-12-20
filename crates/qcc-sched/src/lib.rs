//! Timing-aware ASAP / ALAP scheduling for qcc circuits (M5).
//!
//! The scheduler assigns every node in a [`Circuit`] a start/end time under a
//! configurable [`TimingModel`]. It respects:
//!
//! * per-qubit program order (operations sharing a qubit never overlap);
//! * two-qubit gates occupy both operands for their full duration;
//! * measurement and reset durations;
//! * classical dependencies: a measurement makes its clbit available at its
//!   end time, `if` condition evaluation waits for all condition clbits, and
//!   accesses to the same clbit are ordered in program order;
//! * `if ... endif` regions: operations inside a region cannot start before
//!   its condition is available (or before any enclosing condition), and
//!   nested regions inherit all enclosing constraints;
//! * barriers: a barrier on a set of qubits is a zero-duration synchronization
//!   point — it waits for every covered qubit and releases all of them at the
//!   same time.
//!
//! The scheduler is deterministic and linear in circuit size (plus condition
//! widths and node operands). It computes both:
//!
//! * **ASAP** (`Schedule::timing`): earliest feasible start/end for each node;
//! * **ALAP** (`Schedule::latest_start`): latest feasible start for each node
//!   without extending the ASAP makespan, hence `slack = latest_start - start`.
//!
//! # Marker timings
//!
//! Gates, measurements, resets, and barriers receive their actual ASAP/LAP
//! times. `if` markers receive their condition-evaluation time (ASAP and
//! ALAP). `endif` markers are metadata only: their ASAP time is the worst-case
//! completion time of the guarded region, and their ALAP field equals the ASAP
//! time (slack 0) because the marker itself has no downstream constraint.

pub mod schedule;
pub mod timing;

pub use schedule::schedule;
pub use timing::TimingModel;

use qcc_core::{Circuit, NodeId};
use std::fmt;

/// Errors from timing validation or scheduling.
#[derive(Clone, Debug, PartialEq)]
pub enum ScheduleError {
    /// A timing duration is negative, NaN, or infinite.
    InvalidDuration { op: &'static str, value: f64 },
    /// An `if` condition refers to clbits outside the circuit.
    InvalidCondition,
    /// The circuit has an unmatched `if` or `endif`.
    UnbalancedConditional,
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScheduleError::InvalidDuration { op, value } => {
                write!(f, "invalid duration for {op}: {value}")
            }
            ScheduleError::InvalidCondition => {
                write!(f, "if condition refers to clbits outside the circuit")
            }
            ScheduleError::UnbalancedConditional => write!(f, "unbalanced if/endif region"),
        }
    }
}

impl std::error::Error for ScheduleError {}

/// ASAP start/end time of one node.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct OpTiming {
    /// Earliest start time.
    pub start: f64,
    /// Earliest end time (`start + duration` for timed operations;
    /// `start` for zero-duration markers and barriers).
    pub end: f64,
}

impl OpTiming {
    /// Operation duration (`end - start`).
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }
}

/// ASAP timings and ALAP latest starts for a whole circuit.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    timings: Vec<OpTiming>,
    latest_starts: Vec<f64>,
    makespan: f64,
}

impl Schedule {
    /// Number of scheduled nodes (equal to `circuit.len()`).
    pub fn len(&self) -> usize {
        self.timings.len()
    }

    /// Whether the circuit had no nodes.
    pub fn is_empty(&self) -> bool {
        self.timings.is_empty()
    }

    /// ASAP timing of a node.
    ///
    /// # Panics
    /// Panics if `node` is out of range.
    pub fn timing(&self, node: NodeId) -> OpTiming {
        self.timings[node.0 as usize]
    }

    /// All ASAP timings in node order.
    pub fn timings(&self) -> &[OpTiming] {
        &self.timings
    }

    /// ALAP latest start of a node.
    ///
    /// # Panics
    /// Panics if `node` is out of range.
    pub fn latest_start(&self, node: NodeId) -> f64 {
        self.latest_starts[node.0 as usize]
    }

    /// All ALAP latest starts in node order.
    pub fn latest_starts(&self) -> &[f64] {
        &self.latest_starts
    }

    /// ALAP slack of a node: `latest_start - asap_start`.
    ///
    /// Non-negative for timed operations and barriers/`if` markers.
    pub fn slack(&self, node: NodeId) -> f64 {
        self.latest_starts[node.0 as usize] - self.timings[node.0 as usize].start
    }

    /// Total schedule makespan (maximum ASAP end time).
    pub fn makespan(&self) -> f64 {
        self.makespan
    }

    /// Whether `node` lies on a critical path for the given tolerance
    /// (`slack <= tol` and positive duration).
    pub fn is_critical(&self, node: NodeId, tol: f64) -> bool {
        let timing = self.timing(node);
        timing.duration() > 0.0 && self.slack(node) <= tol
    }
}

/// Convenience: schedule `circuit` and return only its makespan.
pub fn makespan(circuit: &Circuit, model: &TimingModel) -> Result<f64, ScheduleError> {
    Ok(schedule(circuit, model)?.makespan())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display() {
        let e = ScheduleError::InvalidDuration {
            op: "cx",
            value: -1.0,
        };
        assert!(e.to_string().contains("cx"));
        assert!(
            ScheduleError::InvalidCondition
                .to_string()
                .contains("clbits")
        );
        assert!(
            ScheduleError::UnbalancedConditional
                .to_string()
                .contains("if")
        );
    }

    #[test]
    fn op_timing_duration() {
        let t = OpTiming {
            start: 2.0,
            end: 5.0,
        };
        assert_eq!(t.duration(), 3.0);
    }
}
