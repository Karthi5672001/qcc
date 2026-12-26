//! Forward (ASAP) and backward (ALAP) list scheduling.

use crate::{OpTiming, Schedule, ScheduleError, TimingModel};
use qcc_core::{Circuit, NodeId};

struct GuardFrame {
    /// Earliest time at which operations in this guarded region may start
    /// (the condition evaluation time plus any enclosing constraint).
    ready: f64,
    /// Worst-case ASAP completion time of operations in this region.
    max_end: f64,
}

struct BackGuardFrame {
    /// Minimum latest start among events inside the region (and nested
    /// conditions). This caps the region's condition-evaluation time.
    bound: f64,
}

fn condition_range(
    cond: qcc_core::Condition,
    num_clbits: usize,
) -> Result<(usize, usize), ScheduleError> {
    let lo = cond.offset as usize;
    let hi = lo
        .checked_add(cond.width as usize)
        .ok_or(ScheduleError::InvalidCondition)?;
    if hi > num_clbits {
        return Err(ScheduleError::InvalidCondition);
    }
    Ok((lo, hi))
}

/// Compute an ASAP and ALAP schedule for `circuit` under `model`.
pub fn schedule(circuit: &Circuit, model: &TimingModel) -> Result<Schedule, ScheduleError> {
    model.validate()?;
    let n = circuit.len();
    let nq = circuit.num_qubits() as usize;
    let nc = circuit.num_clbits() as usize;
    let mut timings = vec![OpTiming::default(); n];
    let mut makespan: f64 = 0.0;

    // ---------------- forward ASAP pass ----------------
    let mut q_avail = vec![0.0f64; nq];
    // Earliest time the clbit may be accessed again (end of the previous
    // access; reads occupy the clbit at their evaluation instant).
    let mut c_busy = vec![0.0f64; nc];
    let mut guards: Vec<GuardFrame> = Vec::new();

    for (idx, timing) in timings.iter_mut().enumerate() {
        let node = circuit.get(NodeId(idx as u32));
        if node.is_if() {
            let cond = node.condition.ok_or(ScheduleError::UnbalancedConditional)?;
            let (lo, hi) = condition_range(cond, nc)?;
            let g_ready = guards.last().map_or(0.0, |g| g.ready);
            let mut t = g_ready;
            for &busy in &c_busy[lo..hi] {
                t = t.max(busy);
            }
            for busy in &mut c_busy[lo..hi] {
                *busy = t;
            }
            *timing = OpTiming { start: t, end: t };
            makespan = makespan.max(t);
            if let Some(parent) = guards.last_mut() {
                parent.max_end = parent.max_end.max(t);
            }
            guards.push(GuardFrame {
                ready: t,
                max_end: t,
            });
        } else if node.is_end_if() {
            let frame = guards.pop().ok_or(ScheduleError::UnbalancedConditional)?;
            *timing = OpTiming {
                start: frame.max_end,
                end: frame.max_end,
            };
            makespan = makespan.max(frame.max_end);
            if let Some(parent) = guards.last_mut() {
                parent.max_end = parent.max_end.max(frame.max_end);
            }
        } else {
            let g_ready = guards.last().map_or(0.0, |g| g.ready);
            if node.is_barrier() {
                let mut t = g_ready;
                for &q in node.qubits {
                    t = t.max(q_avail[q as usize]);
                }
                for &q in node.qubits {
                    q_avail[q as usize] = t;
                }
                *timing = OpTiming { start: t, end: t };
                makespan = makespan.max(t);
                if let Some(frame) = guards.last_mut() {
                    frame.max_end = frame.max_end.max(t);
                }
            } else if node.is_decode() {
                // Timed barrier: classical decode service occupies the
                // covered qubits for the decode duration.
                let dur = model.decode_duration();
                let mut t = g_ready;
                for &q in node.qubits {
                    t = t.max(q_avail[q as usize]);
                }
                let end = t + dur;
                for &q in node.qubits {
                    q_avail[q as usize] = end;
                }
                *timing = OpTiming { start: t, end };
                makespan = makespan.max(end);
                if let Some(frame) = guards.last_mut() {
                    frame.max_end = frame.max_end.max(end);
                }
            } else if let Some(kind) = node.op.as_gate() {
                let dur = model.gate_duration(kind);
                let mut start = g_ready;
                for &q in node.qubits {
                    start = start.max(q_avail[q as usize]);
                }
                let end = start + dur;
                for &q in node.qubits {
                    q_avail[q as usize] = end;
                }
                *timing = OpTiming { start, end };
                makespan = makespan.max(end);
                if let Some(frame) = guards.last_mut() {
                    frame.max_end = frame.max_end.max(end);
                }
            } else if node.is_measure() {
                let q = node.qubits[0] as usize;
                let c = node.clbits[0] as usize;
                let dur = model.measure_duration();
                let start = g_ready.max(q_avail[q]).max(c_busy[c]);
                let end = start + dur;
                q_avail[q] = end;
                c_busy[c] = end;
                *timing = OpTiming { start, end };
                makespan = makespan.max(end);
                if let Some(frame) = guards.last_mut() {
                    frame.max_end = frame.max_end.max(end);
                }
            } else if node.is_reset() {
                let q = node.qubits[0] as usize;
                let dur = model.reset_duration();
                let start = g_ready.max(q_avail[q]);
                let end = start + dur;
                q_avail[q] = end;
                *timing = OpTiming { start, end };
                makespan = makespan.max(end);
                if let Some(frame) = guards.last_mut() {
                    frame.max_end = frame.max_end.max(end);
                }
            } else {
                unreachable!("unknown opcode in validated circuit");
            }
        }
    }
    if !guards.is_empty() {
        return Err(ScheduleError::UnbalancedConditional);
    }

    // ---------------- backward ALAP pass ----------------
    // For each qubit / clbit, the latest end time allowed for the previous
    // operation before the already-processed successor(s).
    let mut q_deadline = vec![makespan; nq];
    let mut c_limit = vec![makespan; nc];
    let mut latest_starts = vec![0.0f64; n];
    let mut bguards: Vec<BackGuardFrame> = Vec::new();

    for idx in (0..n).rev() {
        let node = circuit.get(NodeId(idx as u32));
        if node.is_end_if() {
            bguards.push(BackGuardFrame { bound: makespan });
            latest_starts[idx] = timings[idx].start;
            continue;
        }
        if node.is_if() {
            let frame = bguards.pop().ok_or(ScheduleError::UnbalancedConditional)?;
            let cond = node.condition.ok_or(ScheduleError::UnbalancedConditional)?;
            let (lo, hi) = condition_range(cond, nc)?;
            let mut t = frame.bound;
            for &limit in &c_limit[lo..hi] {
                t = t.min(limit);
            }
            for limit in &mut c_limit[lo..hi] {
                *limit = t;
            }
            latest_starts[idx] = t;
            if let Some(parent) = bguards.last_mut() {
                parent.bound = parent.bound.min(t);
            }
            continue;
        }
        if node.is_barrier() {
            let mut s = makespan;
            if !node.qubits.is_empty() {
                for &q in node.qubits {
                    s = s.min(q_deadline[q as usize]);
                }
                for &q in node.qubits {
                    q_deadline[q as usize] = s;
                }
            }
            latest_starts[idx] = s;
            if let Some(frame) = bguards.last_mut() {
                frame.bound = frame.bound.min(s);
            }
            continue;
        }
        if node.is_decode() {
            let dur = model.decode_duration();
            let mut s = makespan;
            for &q in node.qubits {
                s = s.min(q_deadline[q as usize] - dur);
            }
            if node.qubits.is_empty() {
                s = makespan - dur;
            }
            for &q in node.qubits {
                q_deadline[q as usize] = s;
            }
            latest_starts[idx] = s;
            if let Some(frame) = bguards.last_mut() {
                frame.bound = frame.bound.min(s);
            }
            continue;
        }
        if let Some(kind) = node.op.as_gate() {
            let dur = model.gate_duration(kind);
            let mut s = makespan;
            for &q in node.qubits {
                s = s.min(q_deadline[q as usize] - dur);
            }
            for &q in node.qubits {
                q_deadline[q as usize] = s;
            }
            latest_starts[idx] = s;
            if let Some(frame) = bguards.last_mut() {
                frame.bound = frame.bound.min(s);
            }
        } else if node.is_measure() {
            let q = node.qubits[0] as usize;
            let c = node.clbits[0] as usize;
            let dur = model.measure_duration();
            let s = (q_deadline[q] - dur).min(c_limit[c] - dur);
            q_deadline[q] = s;
            c_limit[c] = s;
            latest_starts[idx] = s;
            if let Some(frame) = bguards.last_mut() {
                frame.bound = frame.bound.min(s);
            }
        } else if node.is_reset() {
            let q = node.qubits[0] as usize;
            let dur = model.reset_duration();
            let s = q_deadline[q] - dur;
            q_deadline[q] = s;
            latest_starts[idx] = s;
            if let Some(frame) = bguards.last_mut() {
                frame.bound = frame.bound.min(s);
            }
        } else {
            unreachable!("unknown opcode in validated circuit");
        }
    }
    if !bguards.is_empty() {
        return Err(ScheduleError::UnbalancedConditional);
    }

    debug_assert!(latest_starts.len() == n);
    Ok(Schedule {
        timings,
        latest_starts,
        makespan,
    })
}
