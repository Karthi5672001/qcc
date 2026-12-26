//! Read-only analyses and the analysis cache.

use qcc_core::{Circuit, NodeId};
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::Arc;

/// A derived, read-only analysis of a circuit.
pub trait Analysis: 'static {
    type Output: Send + Sync + 'static;
    fn compute(circuit: &Circuit) -> Self::Output;
}

/// Lazily computed analyses, shared as `Arc`s.
///
/// The manager invalidates everything after a pass commits a change. Passes
/// declare what they need in [`crate::Pass::prepare`] (which may mutate the
/// cache); [`crate::PlanCtx::analysis`] only reads cached entries so planning
/// stays parallel-safe.
#[derive(Default)]
pub struct AnalysisCache {
    entries: HashMap<TypeId, Arc<dyn Any + Send + Sync>>,
}

impl AnalysisCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the cached analysis, computing it first if necessary.
    pub fn get<A: Analysis>(&mut self, circuit: &Circuit) -> Arc<A::Output> {
        let key = TypeId::of::<A>();
        if let Some(entry) = self.entries.get(&key) {
            return entry
                .clone()
                .downcast::<A::Output>()
                .expect("analysis entry type matches its TypeId");
        }
        let value = Arc::new(A::compute(circuit));
        self.entries.insert(key, value.clone());
        value
    }

    /// Return an already-computed analysis, if present.
    pub fn get_cached<A: Analysis>(&self) -> Option<Arc<A::Output>> {
        self.entries.get(&TypeId::of::<A>()).cloned().map(|entry| {
            entry
                .downcast::<A::Output>()
                .expect("analysis entry type matches its TypeId")
        })
    }

    /// Whether `A` is cached.
    pub fn contains<A: Analysis>(&self) -> bool {
        self.entries.contains_key(&TypeId::of::<A>())
    }

    /// Drop every cached analysis.
    pub fn invalidate_all(&mut self) {
        self.entries.clear();
    }

    /// Drop one cached analysis.
    pub fn invalidate<A: Analysis>(&mut self) {
        self.entries.remove(&TypeId::of::<A>());
    }

    /// Number of cached analyses.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Sentinel meaning "no node" in [`WireIndex`] link arrays.
pub const NONE: u32 = u32::MAX;

/// Gate depth of a circuit under unit-duration ASAP scheduling by qubit wires.
///
/// Every gate, measurement, and reset occupies one time step on each of its
/// qubits; its level is one more than the maximum level seen so far on those
/// qubits. Barriers and `if`/`endif` markers do not add a step, so this is a
/// pure unitary/DAG depth metric — it ignores hardware durations and classical
/// condition latency (the scheduler in M5 will compute real timing).
pub fn gate_depth(circuit: &Circuit) -> usize {
    let nq = circuit.num_qubits() as usize;
    let mut level = vec![0usize; nq];
    let mut max_level = 0usize;
    for node in circuit.iter() {
        let counts = node.op.as_gate().is_some() || node.is_measure() || node.is_reset();
        if !counts {
            continue;
        }
        let mut l = 0usize;
        for &q in node.qubits {
            l = l.max(level[q as usize]);
        }
        l += 1;
        for &q in node.qubits {
            level[q as usize] = l;
        }
        max_level = max_level.max(l);
    }
    max_level
}

/// Per-wire adjacency index. Program (arena) order is topological order.
///
/// Each node that touches qubits (gates, measurements, resets) is linked to
/// its immediate predecessor and successor on each of its operands (up to two,
/// since only gates of arity 1–2, measurements and resets are linked).
///
/// Fences:
/// * `if` / `endif` markers change the wire "epoch", so no link ever crosses a
///   classically guarded region, and nodes inside a region are marked
///   [`WireIndex::is_guarded`].
/// * A `barrier` breaks links on every qubit it covers.
/// * Measurements and resets are linked nodes, so gates on either side of them
///   are never adjacent on the wire.
///
/// Two gates that share a qubit and are consecutive on its wire commute with
/// every operation on other qubits between them in program order — the index
/// makes "adjacent up to disjoint commutation" a constant-time query.
pub struct WireIndex {
    prev: Vec<[u32; 2]>,
    next: Vec<[u32; 2]>,
    guarded: Vec<bool>,
}

impl WireIndex {
    /// Build the index for `circuit`.
    pub fn build(circuit: &Circuit) -> Self {
        let n = circuit.len();
        let nq = circuit.num_qubits() as usize;
        let mut prev = vec![[NONE; 2]; n];
        let mut next = vec![[NONE; 2]; n];
        let mut guarded = vec![false; n];
        let mut last = vec![NONE; nq];
        let mut last_epoch = vec![0u64; nq];
        let mut epoch: u64 = 0;
        let mut depth: usize = 0;

        for i in 0..n {
            let id = NodeId(i as u32);
            let node = circuit.get(id);
            if node.is_if() {
                epoch = epoch.wrapping_add(1);
                depth += 1;
                guarded[i] = true;
                continue;
            }
            if node.is_end_if() {
                epoch = epoch.wrapping_add(1);
                depth = depth.saturating_sub(1);
                guarded[i] = true;
                continue;
            }
            if depth > 0 {
                guarded[i] = true;
            }
            if node.is_barrier() || node.is_decode() {
                // Barriers and certificate decode points are fences: no
                // optimisation may move an operation across them on the
                // covered qubits.
                for &q in node.qubits {
                    last[q as usize] = NONE;
                    last_epoch[q as usize] = epoch;
                }
                continue;
            }
            let linkable =
                node.op.as_gate().is_some() || node.op.is_measure() || node.op.is_reset();
            if !linkable {
                continue;
            }
            debug_assert!(node.qubits.len() <= 2);
            for (slot, &q) in node.qubits.iter().enumerate() {
                let q = q as usize;
                if last_epoch[q] == epoch {
                    let p = last[q];
                    if p != NONE {
                        prev[i][slot] = p;
                        let pnode = circuit.get(NodeId(p));
                        let p_slot = if pnode.qubits[0] as usize == q {
                            0
                        } else {
                            debug_assert!(pnode.qubits.get(1) == Some(&(q as u32)));
                            1
                        };
                        next[p as usize][p_slot] = i as u32;
                    }
                }
                last[q] = i as u32;
                last_epoch[q] = epoch;
            }
        }
        Self {
            prev,
            next,
            guarded,
        }
    }

    /// Number of nodes covered by the index.
    pub fn len(&self) -> usize {
        self.prev.len()
    }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.prev.is_empty()
    }

    /// Whether `node` is an `if`/`endif` marker or lies inside a guarded region.
    pub fn is_guarded(&self, node: NodeId) -> bool {
        self.guarded[node.0 as usize]
    }

    /// Immediate predecessor of `node` on the wire of operand `slot`.
    pub fn prev(&self, node: NodeId, slot: usize) -> Option<NodeId> {
        let p = self.prev[node.0 as usize][slot];
        (p != NONE).then_some(NodeId(p))
    }

    /// Immediate successor of `node` on the wire of operand `slot`.
    pub fn next(&self, node: NodeId, slot: usize) -> Option<NodeId> {
        let n = self.next[node.0 as usize][slot];
        (n != NONE).then_some(NodeId(n))
    }
}

impl Analysis for WireIndex {
    type Output = WireIndex;

    fn compute(circuit: &Circuit) -> Self::Output {
        Self::build(circuit)
    }
}

/// One certificate decode point found in a circuit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodePointInfo {
    pub node: NodeId,
    /// Side-table index into `Circuit::cert_policies`.
    pub policy: usize,
    /// Qubits the decode point covers.
    pub qubits: Vec<u32>,
}

/// All certificate decode points in a circuit, in program order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodePlan {
    pub points: Vec<DecodePointInfo>,
}

impl Analysis for DecodePlan {
    type Output = DecodePlan;

    fn compute(circuit: &Circuit) -> Self::Output {
        Self {
            points: decode_points(circuit),
        }
    }
}

/// Scan `circuit` for `decode` nodes.
pub fn decode_points(circuit: &Circuit) -> Vec<DecodePointInfo> {
    circuit
        .iter()
        .filter(|n| n.is_decode())
        .map(|n| DecodePointInfo {
            node: n.id,
            policy: n.cert_policy.expect("decode node carries a policy index"),
            qubits: n.qubits.to_vec(),
        })
        .collect()
}

/// Rebuild `circuit` with decode points inserted after every barrier (if
/// `at_barriers`) and always at the end, all under a fresh copy of `policy`.
/// Returns the node indices of the inserted decode nodes in the new circuit.
pub fn insert_decode_points(
    circuit: &mut Circuit,
    policy: qcc_core::CertPolicy,
    at_barriers: bool,
) -> Vec<usize> {
    let old = std::mem::replace(
        circuit,
        Circuit::new(circuit.num_qubits(), circuit.num_clbits()),
    );
    let mut out = Circuit::new(old.num_qubits(), old.num_clbits());
    for p in old.cert_policies() {
        out.add_cert_policy(*p);
    }
    let policy_idx = out.add_cert_policy(policy);
    let all_qubits: Vec<u32> = (0..old.num_qubits()).collect();
    let mut inserted = Vec::new();
    for node in old.iter() {
        if let Some(kind) = node.op.as_gate() {
            out.add_gate(kind, node.qubits, node.params);
        } else if node.is_measure() {
            out.add_measure(node.qubits[0], node.clbits[0]);
        } else if node.is_reset() {
            out.add_reset(node.qubits[0]);
        } else if node.is_barrier() {
            out.add_barrier(node.qubits);
            // A decode point goes immediately after the barrier: the barrier
            // marks the end of a syndrome-extraction round.
            if at_barriers {
                inserted.push(out.len());
                out.add_decode(policy_idx, &all_qubits);
            }
        } else if node.is_if() {
            out.add_if(node.condition.expect("if node has a condition"));
        } else if node.is_end_if() {
            out.add_end_if();
        } else if node.is_decode() {
            out.add_decode(node.cert_policy.expect("decode policy"), node.qubits);
        }
    }
    inserted.push(out.len());
    out.add_decode(policy_idx, &all_qubits);
    *circuit = out;
    inserted
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcc_core::random::{RandomCircuitConfig, random_circuit};
    use qcc_core::{Condition, GateKind};

    fn gate(kind: GateKind, qubits: &[u32]) -> impl Fn(&mut Circuit) -> NodeId + '_ {
        move |c: &mut Circuit| c.add_gate(kind, qubits, &[])
    }

    #[test]
    fn links_follow_wire_order_across_disjoint_gates() {
        // x q0 ; h q1 ; z q0 ; cx q0 q1
        let mut c = Circuit::new(2, 0);
        let x = gate(GateKind::X, &[0])(&mut c);
        let h = gate(GateKind::H, &[1])(&mut c);
        let z = gate(GateKind::Z, &[0])(&mut c);
        let cx = gate(GateKind::Cx, &[0, 1])(&mut c);
        let w = WireIndex::build(&c);
        assert_eq!(w.next(x, 0), Some(z));
        assert_eq!(w.prev(z, 0), Some(x));
        assert_eq!(w.next(z, 0), Some(cx));
        assert_eq!(w.next(h, 0), Some(cx));
        assert_eq!(w.prev(cx, 0), Some(z));
        assert_eq!(w.prev(cx, 1), Some(h));
        assert_eq!(w.next(x, 1), None); // x has only one operand slot
        assert_eq!(w.prev(x, 0), None);
    }

    #[test]
    fn barrier_measure_and_reset_break_links() {
        let mut c = Circuit::new(2, 1);
        let a = gate(GateKind::X, &[0])(&mut c);
        let b = c.add_barrier(&[0]);
        let d = gate(GateKind::X, &[0])(&mut c);
        let m = c.add_measure(0, 0);
        let e = gate(GateKind::Z, &[0])(&mut c);
        let r = c.add_reset(0);
        let f = gate(GateKind::Y, &[0])(&mut c);
        let w = WireIndex::build(&c);
        assert_eq!(w.next(a, 0), None, "barrier blocks the wire");
        assert_eq!(w.next(d, 0), Some(m));
        assert_eq!(w.next(m, 0), Some(e));
        assert_eq!(w.next(e, 0), Some(r));
        assert_eq!(w.next(r, 0), Some(f));
        // The barrier itself is not linked.
        assert_eq!(w.next(b, 0), None);
        assert_eq!(w.prev(b, 0), None);
        // A barrier only blocks the qubits it covers.
        let mut c = Circuit::new(2, 0);
        let q0a = gate(GateKind::X, &[0])(&mut c);
        c.add_barrier(&[1]);
        let q0b = gate(GateKind::X, &[0])(&mut c);
        let w = WireIndex::build(&c);
        assert_eq!(w.next(q0a, 0), Some(q0b));
    }

    #[test]
    fn guards_fence_wires_and_mark_regions() {
        let mut c = Circuit::new(1, 1);
        let before = gate(GateKind::H, &[0])(&mut c);
        let if_id = c.add_if(Condition {
            offset: 0,
            width: 1,
            value: 1,
        });
        let inside1 = gate(GateKind::X, &[0])(&mut c);
        let inside2 = gate(GateKind::X, &[0])(&mut c);
        let end = c.add_end_if();
        let after = gate(GateKind::H, &[0])(&mut c);
        let w = WireIndex::build(&c);

        assert!(!w.is_guarded(before));
        assert!(w.is_guarded(if_id));
        assert!(w.is_guarded(inside1));
        assert!(w.is_guarded(inside2));
        assert!(w.is_guarded(end));
        assert!(!w.is_guarded(after));

        // No link crosses any guard marker.
        assert_eq!(w.next(before, 0), None);
        assert_eq!(w.prev(after, 0), None);
        // Nodes inside the same guarded region are linked to each other.
        assert_eq!(w.next(inside1, 0), Some(inside2));
        assert_eq!(w.prev(inside2, 0), Some(inside1));
    }

    #[test]
    fn random_circuits_keep_links_consistent() {
        let cfg = RandomCircuitConfig::general(5, 300);
        for seed in 0..10u64 {
            let c = random_circuit(seed, &cfg);
            let w = WireIndex::build(&c);
            for i in 0..c.len() {
                let id = NodeId(i as u32);
                let node = c.get(id);
                let linked = node.op.as_gate().is_some() || node.is_measure() || node.is_reset();
                if !linked {
                    continue;
                }
                for (slot, &q) in node.qubits.iter().enumerate() {
                    if let Some(nx) = w.next(id, slot) {
                        let nn = c.get(nx);
                        assert!((nx.0 as usize) > i);
                        let nx_slot = if nn.qubits[0] == q { 0 } else { 1 };
                        assert_eq!(nn.qubits[nx_slot], q);
                        assert_eq!(w.prev(nx, nx_slot), Some(id));
                    }
                    if let Some(pv) = w.prev(id, slot) {
                        let pn = c.get(pv);
                        assert!((pv.0 as usize) < i);
                        let pv_slot = if pn.qubits[0] == q { 0 } else { 1 };
                        assert_eq!(pn.qubits[pv_slot], q);
                        assert_eq!(w.next(pv, pv_slot), Some(id));
                    }
                }
            }
            // The last node on each wire has no successor.
            let mut last: Vec<Option<NodeId>> = vec![None; c.num_qubits() as usize];
            for i in 0..c.len() {
                let id = NodeId(i as u32);
                let node = c.get(id);
                if node.op.as_gate().is_some() || node.is_measure() || node.is_reset() {
                    for &q in node.qubits {
                        last[q as usize] = Some(id);
                    }
                }
            }
            for (q, lid) in last.iter().enumerate() {
                if let Some(id) = lid {
                    let node = c.get(*id);
                    let slot = if node.qubits[0] as usize == q { 0 } else { 1 };
                    assert_eq!(w.next(*id, slot), None, "seed {seed} qubit {q}");
                }
            }
        }
    }

    #[test]
    fn gate_depth_counts_layers_on_wires() {
        use qcc_core::GateKind::{H, X};
        let mut c = Circuit::new(2, 0);
        // Layer 1: x q0 ; h q1 (disjoint). Layer 2: x q0 ; x q1. Layer 3: x q0.
        c.add_gate(X, &[0], &[]);
        c.add_gate(H, &[1], &[]);
        c.add_gate(X, &[0], &[]);
        c.add_gate(X, &[1], &[]);
        c.add_gate(X, &[0], &[]);
        assert_eq!(gate_depth(&c), 3);

        // Two-qubit gates synchronize both wires.
        let mut c = Circuit::new(2, 0);
        c.add_gate(X, &[0], &[]);
        c.add_gate(GateKind::Cx, &[0, 1], &[]);
        c.add_gate(X, &[1], &[]);
        assert_eq!(gate_depth(&c), 3);

        // Barriers and empty circuits do not add depth.
        let mut c = Circuit::new(1, 0);
        assert_eq!(gate_depth(&c), 0);
        c.add_barrier(&[0]);
        assert_eq!(gate_depth(&c), 0);
        c.add_gate(H, &[0], &[]);
        c.add_barrier(&[0]);
        assert_eq!(gate_depth(&c), 1);
    }

    #[test]
    fn analysis_cache_computes_once_and_invalidates() {
        let mut cache = AnalysisCache::new();
        let mut c = Circuit::new(1, 0);
        c.add_gate(GateKind::H, &[0], &[]);
        assert!(cache.is_empty());
        let a = cache.get::<WireIndex>(&c);
        assert_eq!(cache.len(), 1);
        let b = cache.get::<WireIndex>(&c);
        assert!(Arc::ptr_eq(&a, &b), "second get must return the cached Arc");
        assert!(cache.contains::<WireIndex>());
        cache.invalidate_all();
        assert!(cache.is_empty());
        assert!(cache.get_cached::<WireIndex>().is_none());

        let c1 = cache.get::<WireIndex>(&c);
        cache.invalidate::<WireIndex>();
        let c2 = cache.get::<WireIndex>(&c);
        assert!(!Arc::ptr_eq(&c1, &c2), "invalidate forces recomputation");
    }
}
